//! A decode step of one sequence over what the MTP block drafts.

use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use cudarc::driver::{CudaContext, CudaStream};
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_cuda::kernels::nemo::GEMV_MAX_ROWS;
use llmcuda_gguf::GgufFile;
use llmcuda_sched::request::RequestId;
use smallvec::SmallVec;

use super::super::{NemoModel, NemoMtp, NemoPass, NemoState};
use super::load::{NemoRuntime, Sequence};
use crate::cache::residents::Residents;
use crate::drafting::length::{Costs, Prior, Step};
use crate::drafting::rows_kept;
use crate::drafting::together::Pace;
use crate::sampling::picker::{Generated, Stopped};
use crate::serving::runtime::{RuntimeConfig, RuntimeError};

/// Before a step has been timed: `bench_nemo_mtp` on a Quadro RTX 8000, after
/// 434 tokens.
///
/// The block claims a little too much. The line is a logistic fit of 2,400
/// tokens of six greedy texts traced by that bench: of those it gives 0.75,
/// the model chose 0.55, and of those it gives 0.95 and more, 0.93.
pub const DRAFTS: Prior = Prior {
    passes: &[8.9, 11.7, 14.3, 16.9],
    drafts: &[1.13, 2.25, 3.37],
    slope: 0.75,
    shift: -0.51,
};

/// What a runtime that drafts has for it.
pub(super) struct Drafting {
    pub(super) mtp: NemoMtp,
    /// Tokens of a draft at most, and at least for any to be verified.
    most: usize,
    least: usize,
    /// How sure of a token the block has to be for it to be verified.
    pub(super) p_min: f32,
    drafted: Vec<(u32, f32)>,
    pub(super) costs: Costs,
    /// The pace of two sequences that share a pass.
    pub(super) pace: Pace,
}

impl Drafting {
    /// Load the block in the file at `path`, to draft as `runtime` says.
    pub(super) fn load(
        ctx: &Arc<CudaContext>,
        stream: &Arc<CudaStream>,
        path: &Path,
        model: &NemoModel,
        runtime: &RuntimeConfig,
    ) -> Result<Self, RuntimeError> {
        let file = GgufFile::open(path)?;
        let costs = Costs::new(DRAFTS);
        Ok(Self {
            mtp: NemoMtp::load(ctx, stream, &file, model)?,
            most: runtime.mtp_drafts.min(GEMV_MAX_ROWS - 1),
            least: runtime.draft_n_min,
            p_min: runtime.draft_p_min,
            drafted: Vec::with_capacity(GEMV_MAX_ROWS),
            pace: Pace::new(&costs),
            costs,
        })
    }

    /// The most tokens to draft for `seq` now: as many as its text has been
    /// worth, short of the request's last token, of the next retention
    /// boundary, which a pass never crosses, and of the sequence's end.
    pub(super) fn room(&self, residents: &Residents<NemoState>, seq: &Sequence) -> usize {
        let at = seq.state.position();
        let room = (self.most)
            .min(seq.lengths.drafted())
            .min(seq.output.left().saturating_sub(1))
            .min(seq.state.capacity().saturating_sub(at + 1));
        let room = residents.before_boundary(at, room + 1) - 1;
        if room < self.least { 0 } else { room }
    }
}

/// Milliseconds since `then`.
pub(super) fn since(then: Instant) -> f32 {
    then.elapsed().as_secs_f32() * 1e3
}

impl NemoRuntime {
    /// Take the MTP block over the rows of `seq` it has not read, whose
    /// tokens are all known, but for the last `leave`, if there are more than
    /// `most`.
    ///
    /// The last of those tokens is taken for an ordinary one. Should it begin
    /// an image, one draft is a little worse for it.
    pub(super) fn catch_up(
        &mut self,
        seq: &mut Sequence,
        most: usize,
        leave: usize,
    ) -> Result<(), RuntimeError> {
        let Some(drafting) = &self.drafting else {
            return Ok(());
        };
        let (at, unread) = (seq.state.position(), seq.state.unread());
        if unread <= most {
            return Ok(());
        }
        let tokens = seq.tokens[at + 1 - unread..=at - leave].iter();
        let tokens: SmallVec<[u32; 32]> = tokens.map(|&t| t as u32).collect();
        let (stream, model, mtp) = (&self.stream, &self.model, &drafting.mtp);
        self.pass
            .catch_up(stream, model, mtp, &mut seq.state, &tokens)?;
        Ok(())
    }

    /// One decode step of `seq`: `token` and what is drafted after it in one
    /// pass, whose rows stand for as long as each one's choice is the draft
    /// the next was fed.
    ///
    /// Every row's token is chosen as it is without drafts, by the same
    /// arithmetic to the bit and, where it is sampled, with the same draws.
    pub(super) fn decode_drafted(
        &mut self,
        id: RequestId,
        token: i32,
        seq: &mut Sequence,
        generated: &mut Generated,
        stopped: &mut Stopped,
    ) -> Result<(), RuntimeError> {
        let at = seq.state.position();
        seq.tokens.push(token);
        let drafting = self.drafting.as_mut().expect("the caller has seen it");
        let most = drafting.room(&self.residents, seq);
        let (stream, model) = (&self.stream, &self.model);
        let began = Instant::now();
        drafting.drafted.clear();
        if most > 0 {
            let unread = &seq.tokens[at + 1 - seq.state.unread()..];
            self.pass_tokens.clear();
            self.pass_tokens.extend(unread.iter().map(|&t| t as u32));
            let (lengths, costs, p_min) = (&seq.lengths, &drafting.costs, drafting.p_min);
            let more = |so_far: &[(u32, f32)]| {
                so_far.len() < most
                    && so_far.last().is_none_or(|d| d.1 >= p_min)
                    && lengths.goes_on(costs, so_far.iter().map(|d| d.1))
            };
            let (tokens, drafted) = (&self.pass_tokens, &mut drafting.drafted);
            self.pass.draft(
                stream,
                model,
                &drafting.mtp,
                &mut seq.state,
                tokens,
                more,
                drafted,
            )?;
        }
        let said = drafting.drafted.iter().map(|d| d.1);
        let sure = said.take_while(|&said| said >= drafting.p_min);
        let verified = match seq.lengths.verified(&drafting.costs, sure) {
            few if few < drafting.least => 0,
            verified => verified,
        };
        let first = drafting.drafted.first().copied();
        let drafted = drafting.drafted.len();
        let window: SmallVec<[i32; GEMV_MAX_ROWS]> = core::iter::once(token)
            .chain(drafting.drafted[..verified].iter().map(|d| d.0 as i32))
            .collect();
        self.catch_up(seq, NemoPass::UNREAD, 0)?;
        let drafting_ms = since(began);

        let rows = window.len();
        let (stream, model) = (&self.stream, &self.model);
        let began = Instant::now();
        self.pass_tokens.clear();
        self.pass_tokens.extend(window.iter().map(|&t| t as u32));
        self.pass
            .verify(stream, model, &mut seq.state, &self.pass_tokens)?;
        let greedy = match seq.picker.greedy() {
            true => self.pass.greedy(stream, model, rows)?,
            false => Vec::new(),
        };
        let (kept, next) = self.choose(id, seq, &window, 0, &greedy, generated, stopped)?;
        let step = Step {
            drafted,
            drafting: drafting_ms,
            rows,
            // Each row's choice was waited for, so this is the pass's time.
            passing: since(began),
            tokens: kept,
            first: first.map(|(token, sure)| (sure, token as i32 == next)),
        };
        self.keep(seq, &window, 0, kept)?;
        let drafting = self.drafting.as_mut().expect("as above");
        seq.lengths.observe(&mut drafting.costs, step);
        Ok(())
    }

    /// Choose the tokens after the rows of `window` in the last pass, whose
    /// rows from `from` on those are, for as long as each is the one the next
    /// row was fed: how many rows stand, and the token after the first.
    /// `greedy` has every row's likeliest token, if any sequence of the pass
    /// wants those.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn choose(
        &mut self,
        id: RequestId,
        seq: &mut Sequence,
        window: &[i32],
        from: usize,
        greedy: &[i32],
        generated: &mut Generated,
        stopped: &mut Stopped,
    ) -> Result<(usize, i32), RuntimeError> {
        let mut next = None;
        let kept = rows_kept(window, |row| {
            let chosen = if seq.picker.greedy() {
                greedy[from + row]
            } else {
                let at = (from + row) * self.host_logits.len();
                let logits = self.pass.logits(&self.stream);
                Cuda::copy_to_host(&self.stream, &logits, at, &mut self.host_logits)?;
                seq.picker.pick(&mut self.host_logits, &mut self.scratch)
            };
            next.get_or_insert(chosen);
            seq.output.emit(&self.eos, id, chosen, generated, stopped);
            Ok::<_, RuntimeError>((chosen, seq.output.finished()))
        })?;
        Ok((kept, next.expect("a row that nobody drafted")))
    }

    /// Leave `seq` as it is after the first `kept` rows of `window`, which are
    /// the last pass's from `from` on; before anything else is run, for the
    /// pass's scratch still has them.
    pub(super) fn keep(
        &mut self,
        seq: &mut Sequence,
        window: &[i32],
        from: usize,
        kept: usize,
    ) -> Result<(), RuntimeError> {
        let stream = &self.stream;
        if self.drafting.is_some() {
            self.pass.note(stream, &mut seq.state, from, kept)?;
        }
        if kept < window.len() {
            let rows = window.len();
            self.pass.stand(stream, &mut seq.state, from, rows, kept)?;
        }
        seq.tokens.extend_from_slice(&window[1..kept]);
        seq.tally.add(window.len(), kept);
        self.residents
            .checkpoint(&seq.state, stream, &mut seq.checkpoints)?;
        Ok(())
    }
}
