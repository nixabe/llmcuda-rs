//! The publisher's MTP block, which drafts: one more layer over the trunk's
//! last rows, in a file of its own.
//!
//! The block's row at a position is made of the trunk's row there, as the
//! head reads it, and the embedding of the token after it, each through a
//! norm and one matrix over both; and its logits are of the token after
//! that. The layer is an attention layer with routed experts like the
//! trunk's, but over one residual stream, which here is the first of three
//! whose others are never read. To draft further it reads its own last row
//! in the trunk's place.
//!
//! Its file repeats the model's embedding and head, in Q8_0. The model's own
//! are used for both: the head's drafts are kept as often
//! (docs/BENCHMARKS.md), and it is 0.8 GiB that are on the card already.
//!
//! So that it reads what it was trained on, its cache is kept to the
//! trunk's rows: those a draft left are written over as the trunk's own
//! come ([`DraftState`](super::state::DraftState) has those it has not read
//! yet), and a prompt goes through it whole.
//!
//! Ported from llama.cpp at 0fd7adf8e: `build_mtp` in
//! `src/models/nemochonk.cpp`.

use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaSlice, CudaStream};
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_cuda::kernels::moe_low::{LowActivation, LowExperts};
use llmcuda_cuda::kernels::nemo::{GEMV_MAX_ROWS, StreamWrite};
use llmcuda_gguf::GgufFile;
use llmcuda_model::{ModelConfig, NemoConfig, NemoFfn};
use smallvec::{SmallVec, smallvec};

use super::dims::Dims;
use super::layer::{Run, Share, Shares, Then};
use super::load::{ALONE, Loader, Place, Upload};
use super::model::{Layer, Mixer, NemoModel, Read};
use super::pass::NemoPass;
use super::share::Aid;
use super::state::{DraftState, LayerState, NemoState, UNREAD_ROWS};
use super::step::Wrote;
use super::verify::DRAFTED_TOGETHER;
use super::weights::{Matrix, Products};
use super::{Res, err};

/// The streams after the input projection: its two halves' sum alone.
const ENTER: StreamWrite = StreamWrite {
    mix: [0.0; 9],
    weight: ALONE,
};

/// The block's weights on the device.
pub struct NemoMtp {
    /// What it reads of the token's embedding, the first stream, and of the
    /// trunk's row, the second.
    token: (Read, Matrix),
    trunk: (Read, Matrix),
    layer: Layer,
    experts: LowExperts,
    head: Read,
}

impl NemoMtp {
    /// Read the block in `file` for `model`.
    pub fn load(
        ctx: &Arc<CudaContext>,
        stream: &Arc<CudaStream>,
        file: &GgufFile,
        model: &NemoModel,
    ) -> Res<Self> {
        Self::load_with(ctx, stream, file, model, &mut Upload)
    }

    /// [`Self::load`], the weights put on the device by `to`.
    pub fn load_with(
        ctx: &Arc<CudaContext>,
        stream: &Arc<CudaStream>,
        file: &GgufFile,
        model: &NemoModel,
        to: &mut impl Place,
    ) -> Res<Self> {
        let (c, nemo) = (&model.config, &model.nemo);
        check(file, c)?;
        let (n, l) = (c.hidden_size as usize, c.num_layers as usize);
        let name = |s: &str| format!("blk.{l}.nextn.{s}.weight");
        let mut loader = Loader {
            file,
            stream,
            to,
            alone: true,
            half: None,
        };
        let [of_token, of_trunk] = loader.halves(&name("eh_proj"), n, n)?;
        let layer = loader.layer(c, nemo, l, true, NemoFfn::Moe)?;
        let formats = layer.experts().ok_or_else(|| err("no experts"))?.formats;
        let activation = LowActivation::TanhReluSquared {
            limit: NemoConfig::RELU_LIMIT,
        };
        let shape = Dims::new(c, nemo)?.experts;
        let mut read = |weight, norm: &str| -> Res<Read> {
            Ok(Read {
                weight,
                norm: loader.floats(&name(norm), n)?,
            })
        };
        Ok(Self {
            token: (read(ALONE, "enorm")?, of_token),
            trunk: (read([0.0, 1.0, 0.0], "hnorm")?, of_trunk),
            head: read(ALONE, "shared_head_norm")?,
            layer,
            experts: LowExperts::new(ctx, stream, shape, activation, &[formats]).map_err(err)?,
        })
    }

    /// Bytes on the card of the block in `file`.
    pub(in crate::models::nemochonk) fn bytes_for(file: &GgufFile) -> u64 {
        let tensors = file.tensors().iter();
        let on_card =
            tensors.filter(|t| !matches!(&t.name[..], "token_embd.weight" | "output.weight"));
        on_card.map(|t| t.n_bytes).sum()
    }
}

/// Whether `file` is of a model like the one it drafts for.
fn check(file: &GgufFile, model: &ModelConfig) -> Res<()> {
    let drafter = ModelConfig::from_gguf(file).map_err(err)?;
    if !drafter.has_mtp {
        return Err(err("the drafter's file declares no MTP block"));
    }
    let same = [
        ("layers", drafter.num_layers, model.num_layers),
        ("hidden width", drafter.hidden_size, model.hidden_size),
        ("vocabulary", drafter.vocab_size, model.vocab_size),
    ];
    match same.iter().find(|(_, a, b)| a != b) {
        Some((what, a, b)) => Err(err(format!("the drafter's {what} is {a}, the model's {b}"))),
        None => Ok(()),
    }
}

/// The trunk's rows the block reads: some of one buffer, then of another.
struct Trunk<'a> {
    first: &'a CudaSlice<f32>,
    of_first: usize,
    rest: Option<&'a CudaSlice<f32>>,
}

/// What is wanted of the block's rows.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Wanted {
    /// What the ones after them read of them: it is one layer, so its keys
    /// and values.
    Cache,
    /// The head's input of each too.
    Rows,
}

impl NemoPass {
    /// See [`Self::note`]: a pass of drafts still fits after that many.
    pub const UNREAD: usize = UNREAD_ROWS - GEMV_MAX_ROWS;

    /// The block over the rows [`Self::pair`] made the streams of, those of
    /// `shares`.
    fn over<'a>(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &NemoModel,
        mtp: &'a NemoMtp,
        shares: Shares<'a>,
        wanted: Wanted,
    ) -> Res<()> {
        // The block is whole on this card, also where the layers are halves.
        let apart = self.joint.take();
        let done = self.over_alone(stream, model, mtp, shares, wanted);
        self.joint = apart;
        done
    }

    fn over_alone<'a>(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &NemoModel,
        mtp: &'a NemoMtp,
        mut shares: Shares<'a>,
        wanted: Wanted,
    ) -> Res<()> {
        let rows = shares.iter().map(|share| share.rows).sum();
        let reads = [Some((&mtp.token.0, false)), Some((&mtp.trunk.0, false))];
        self.exchange(stream, model, None, reads, rows, None)?;
        let (scratch, parts) = (&self.scratch, &self.parts);
        let (fp32, library) = (&mut self.fp32, &mut self.library);
        let mut p = Products::new(stream, model, scratch, fp32, library, parts, rows);
        p.run(&mtp.token.1, &self.x, &self.parts.out)?;
        p.run(&mtp.trunk.1, &self.routed, &self.parts.out2)?;
        let enter = Some(Wrote {
            write: &ENTER,
            experts: true,
            part: false,
        });
        if let (Wanted::Cache, Mixer::Attention(w)) = (wanted, &mtp.layer.mixer) {
            let reads = [Some((&mtp.layer.read, false)), None];
            self.exchange(stream, model, enter, reads, rows, None)?;
            let (scratch, parts) = (&self.scratch, &self.parts);
            let (fp32, library) = (&mut self.fp32, &mut self.library);
            let mut p = Products::new(stream, model, scratch, fp32, library, parts, rows);
            return self.mixer.remember(&mut p, w, &mut shares, &self.x);
        }
        self.step(stream, model, enter, Then::Layer(&mtp.layer), rows, None)?;
        let run = Run {
            layer: &mtp.layer,
            experts: &mtp.experts,
            shares,
            then: Then::Head(&mtp.head),
            l: model.first + model.layers.len(),
            kept: None,
        };
        self.layer(stream, model, run, rows, &mut None, None)
    }

    /// The streams the block enters with.
    fn pair(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &NemoModel,
        embeddings: &[f32],
        trunk: Trunk<'_>,
    ) -> Res<()> {
        let n = model.hidden();
        let mut embedded = self.scratch.get(stream, &self.parts.embedded);
        self.upload(stream, embeddings, &mut embedded)?;
        let mut h = self.scratch.get(stream, &self.parts.h);
        let (first, k, rest) = (trunk.first, trunk.of_first, trunk.rest);
        let rows = embeddings.len() / n;
        let kernels = &model.nemo_kernels;
        kernels.pair(stream, &embedded, first, rest, &mut h, k, rows, n)?;
        Ok(())
    }

    /// Take the block over the prompt's piece of `rows` tokens that the last
    /// pass took the trunk over: all of it but the trunk's last row, which
    /// waits for its token.
    pub fn follow(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &NemoModel,
        mtp: &NemoMtp,
        state: &mut NemoState,
        rows: usize,
    ) -> Res<()> {
        self.follow_for(stream, model, mtp, state, rows, Wanted::Cache)
    }

    /// [`Self::follow`] to the block's end, which nothing reads of a prompt:
    /// for a test, that finds its rows in [`Self::hidden`].
    pub fn follow_through(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &NemoModel,
        mtp: &NemoMtp,
        state: &mut NemoState,
        rows: usize,
    ) -> Res<()> {
        self.follow_for(stream, model, mtp, state, rows, Wanted::Rows)
    }

    fn follow_for(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &NemoModel,
        mtp: &NemoMtp,
        state: &mut NemoState,
        rows: usize,
        wanted: Wanted,
    ) -> Res<()> {
        let n = model.hidden();
        let position = state.position;
        let draft = state.draft.as_mut().ok_or_else(|| err("no draft state"))?;
        draft.whole(position - rows)?;
        let before = draft.unread;
        if before > 1 {
            return Err(err(format!("{before} rows unread before a prompt's piece")));
        }
        let count = rows - 1 + before;
        let hidden = self.scratch.get(stream, &self.x.full);
        if count > 0 {
            let embeddings = core::mem::take(&mut self.embeddings);
            let trunk = Trunk {
                first: &draft.trunk,
                of_first: before,
                rest: Some(&hidden),
            };
            let paired = self.pair(stream, model, &embeddings[(1 - before) * n..], trunk);
            self.embeddings = embeddings;
            paired?;
        }
        let last = (rows - 1) * n;
        Cuda::copy(stream, &hidden, last, &mut draft.trunk, 0, n).map_err(err)?;
        let first = draft.read;
        (draft.read, draft.unread) = (first + count, 1);
        if count == 0 {
            return Ok(());
        }
        let shares = alone(&mut draft.cache, first, count);
        self.over(stream, model, mtp, shares, wanted)
    }

    /// Leave `rows` rows of the last pass, a narrow one, from its row `from`
    /// on, for the block to read: `state`'s own. With [`NemoState::unread`] at [`Self::UNREAD`] or more
    /// it has first to [`Self::catch_up`].
    pub fn note(
        &mut self,
        stream: &Arc<CudaStream>,
        state: &mut NemoState,
        from: usize,
        rows: usize,
    ) -> Res<()> {
        let hidden = self.scratch.get(stream, &self.x.full);
        let draft = state.draft.as_mut().ok_or_else(|| err("no draft state"))?;
        let n = draft.trunk.len() / UNREAD_ROWS;
        if draft.unread + rows > UNREAD_ROWS {
            return Err(err("more rows unread than are kept"));
        }
        let at = draft.unread * n;
        Cuda::copy(stream, &hidden, from * n, &mut draft.trunk, at, rows * n).map_err(err)?;
        draft.unread += rows;
        Ok(())
    }

    /// Take the block over the trunk's rows it has not read, the first of
    /// them that `tokens` are the ones after. The rest, at most
    /// [`GEMV_MAX_ROWS`], stay to be read.
    pub fn catch_up(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &NemoModel,
        mtp: &NemoMtp,
        state: &mut NemoState,
        tokens: &[u32],
    ) -> Res<()> {
        self.catch_up_for(stream, model, mtp, state, tokens, Wanted::Cache)
    }

    fn catch_up_for(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &NemoModel,
        mtp: &NemoMtp,
        state: &mut NemoState,
        tokens: &[u32],
        wanted: Wanted,
    ) -> Res<()> {
        let rows = tokens.len();
        let n = model.hidden();
        let draft = state.draft.as_mut().ok_or_else(|| err("no draft state"))?;
        draft.whole(state.position)?;
        let left = draft.unread.checked_sub(rows);
        let left = left.filter(|&left| left <= GEMV_MAX_ROWS);
        let left = left.ok_or_else(|| {
            let unread = draft.unread;
            err(format!("{rows} tokens for {unread} rows unread"))
        })?;
        if rows == 0 {
            return Ok(());
        }
        let mut embeddings = Vec::with_capacity(rows * n);
        for &t in tokens {
            model.embedding(t, &mut embeddings);
        }
        let trunk = Trunk {
            first: &draft.trunk,
            of_first: rows,
            rest: None,
        };
        self.pair(stream, model, &embeddings, trunk)?;
        let first = draft.read;
        (draft.read, draft.unread) = (first + rows, left);
        if left > 0 {
            // To the front, by way of a buffer nothing holds now.
            let mut aside = self.scratch.get(stream, &self.last.full);
            let (trunk, len) = (&mut draft.trunk, left * n);
            Cuda::copy(stream, trunk, rows * n, &mut aside, 0, len).map_err(err)?;
            Cuda::copy(stream, &aside, 0, trunk, 0, len).map_err(err)?;
        }
        let shares = alone(&mut draft.cache, first, rows);
        self.over(stream, model, mtp, shares, wanted)
    }

    /// Draft what follows `tokens`, the ones after each of the trunk's rows
    /// that the block has not read: a token at a time, each with how likely
    /// the block has it, while `more` of those so far says to.
    #[allow(clippy::too_many_arguments)]
    pub fn draft(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &NemoModel,
        mtp: &NemoMtp,
        state: &mut NemoState,
        tokens: &[u32],
        more: impl FnMut(&[(u32, f32)]) -> bool,
        drafted: &mut Vec<(u32, f32)>,
    ) -> Res<()> {
        self.draft_aided(stream, model, mtp, state, tokens, more, drafted, None)
    }

    /// [`Self::draft`], with an `aid` some rows of the head another card's.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn draft_aided(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &NemoModel,
        mtp: &NemoMtp,
        state: &mut NemoState,
        tokens: &[u32],
        mut more: impl FnMut(&[(u32, f32)]) -> bool,
        drafted: &mut Vec<(u32, f32)>,
        mut aid: Option<Aid<'_>>,
    ) -> Res<()> {
        drafted.clear();
        if !more(drafted) {
            return Ok(());
        }
        if tokens.is_empty() {
            return Err(err("no row to draft from"));
        }
        let n = model.hidden();
        self.catch_up_for(stream, model, mtp, state, tokens, Wanted::Rows)?;
        let mut rows = tokens.len();
        loop {
            // The head's input is also what the next token's row reads.
            let hidden = self.scratch.get(stream, &self.x.full);
            let mut last = self.scratch.get(stream, &self.last.full);
            let from = (rows - 1) * n;
            Cuda::copy(stream, &hidden, from, &mut last, 0, n).map_err(err)?;
            self.head(stream, model, 1, aid.as_mut())?;
            drafted.push(self.surest(stream, model, 1)?[0]);
            let at = state.position + drafted.len() - 1;
            if at >= state.capacity || !more(drafted) {
                return Ok(());
            }
            let mut embedding = Vec::with_capacity(n);
            model.embedding(drafted[drafted.len() - 1].0, &mut embedding);
            let trunk = Trunk {
                first: &last,
                of_first: 1,
                rest: None,
            };
            self.pair(stream, model, &embedding, trunk)?;
            rows = 1;
            let draft = state.draft.as_mut().ok_or_else(|| err("no draft state"))?;
            let shares = alone(&mut draft.cache, at, 1);
            self.over(stream, model, mtp, shares, Wanted::Rows)?;
        }
    }

    /// Draft the next token of one or two sequences in one pass of the block,
    /// each with how likely it has it: `tokens` are the ones after each of
    /// their rows it has not read, at most [`GEMV_MAX_ROWS`] together.
    pub fn draft_together(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &NemoModel,
        mtp: &NemoMtp,
        states: &mut [&mut NemoState],
        tokens: &[&[u32]],
    ) -> Res<SmallVec<[(u32, f32); DRAFTED_TOGETHER]>> {
        self.draft_together_aided(stream, model, mtp, states, tokens, None)
    }

    /// [`Self::draft_together`], as [`Self::draft_aided`].
    pub(super) fn draft_together_aided(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &NemoModel,
        mtp: &NemoMtp,
        states: &mut [&mut NemoState],
        tokens: &[&[u32]],
        mut aid: Option<Aid<'_>>,
    ) -> Res<SmallVec<[(u32, f32); DRAFTED_TOGETHER]>> {
        let rows: usize = tokens.iter().map(|t| t.len()).sum();
        if states.len() != tokens.len() || rows > GEMV_MAX_ROWS {
            return Err(err(format!("{rows} rows to draft from together")));
        }
        let n = model.hidden();
        let mut drafts: SmallVec<[&mut DraftState; DRAFTED_TOGETHER]> = SmallVec::new();
        let mut embeddings = core::mem::take(&mut self.embeddings);
        embeddings.clear();
        for (state, tokens) in states.iter_mut().zip(tokens) {
            let position = state.position;
            let draft = state.draft.as_mut().ok_or_else(|| err("no draft state"))?;
            draft.whole(position)?;
            if tokens.is_empty() || tokens.len() != draft.unread {
                return Err(err("not every row a sequence is drafted from"));
            }
            for &t in *tokens {
                model.embedding(t, &mut embeddings);
            }
            drafts.push(draft);
        }
        let (first, rest) = match &drafts[..] {
            [first] => (first, None),
            [first, second] => (first, Some(&second.trunk)),
            _ => return Err(err("one or two sequences are drafted for together")),
        };
        let trunk = Trunk {
            first: &first.trunk,
            of_first: first.unread,
            rest,
        };
        let paired = self.pair(stream, model, &embeddings, trunk);
        self.embeddings = embeddings;
        paired?;
        let shares = drafts.iter_mut().map(|draft| {
            let (first, rows) = (draft.read, draft.unread);
            (draft.read, draft.unread) = (first + rows, 0);
            Share {
                state: &mut draft.cache,
                first,
                rows,
            }
        });
        self.over(stream, model, mtp, shares.collect(), Wanted::Rows)?;
        let hidden = self.scratch.get(stream, &self.x.full);
        let mut last = self.scratch.get(stream, &self.last.full);
        let mut end = 0;
        for (i, tokens) in tokens.iter().enumerate() {
            end += tokens.len();
            Cuda::copy(stream, &hidden, (end - 1) * n, &mut last, i * n, n).map_err(err)?;
        }
        self.head(stream, model, tokens.len(), aid.as_mut())?;
        self.surest(stream, model, tokens.len())
    }
}

/// The rows of a pass that is one sequence's.
fn alone(state: &mut LayerState, first: usize, rows: usize) -> Shares<'_> {
    smallvec![Share { state, first, rows }]
}
