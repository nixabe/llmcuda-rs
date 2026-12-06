//! The MTP block: one more attention layer and routed feed-forward, with
//! its own caches, that drafts the tokens after the next from the trunk's
//! residual.
//!
//! A row of it is a token and a residual `h`: the token at position `p`
//! with the trunk's wide residual (before the final mixer) at `p - 1`,
//! zeros at the start, and its logits predict the token at `p + 1`. Each
//! is RMS-normalized, the two are projected to one residual a stream
//! (`nextn.eh_proj`), the block runs as any attention layer does, and its
//! own final mixer and the shared output matrix make the logits
//! (llama.cpp `src/models/qwen4exp.cpp`, `graph_mtp`).
//!
//! The block has two uses, which read two different `h`:
//!
//! - **Catch-up** ([`Run::mtp_catch_up`]): every position the trunk
//!   commits is given to the block with the trunk's own residual one
//!   position back, so that its caches hold the whole sequence. This runs
//!   after every committed pass, prefill and decode alike.
//! - **A draft chain** ([`Qwen4Pass::draft`]): from the last committed
//!   position, the block's own output residual is the next row's `h`, the
//!   token it predicted the next row's token. The rows a chain writes are
//!   scratch: catch-up writes them again from the trunk once they are
//!   verified, and [`Qwen4Pass::end_draft`] puts the block's open indexer
//!   block back as the chain found it.
//!
//! Mixing the two — a chain's residual left in the caches, or a chain
//! started from anything but the trunk's last residual — drafts from the
//! wrong context without failing.
//!
//! A sequence with images has no MTP rows: its positions are not the
//! block's to rotate, and it decodes a token a step.

use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream};
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_model::weights::Role;

use super::{Mat, MixerWeights, Qwen4Error, Qwen4Model, Qwen4Pass, Qwen4State, Run, err};

/// What the block reads besides a layer's weights, which are held with the
/// trunk's at index `num_layers`.
pub(super) struct MtpWeights {
    /// `[hidden][2 * hidden]`.
    pub(super) eh_proj: Mat,
    pub(super) enorm: CudaSlice<f32>,
    /// `[streams][hidden]`.
    pub(super) hnorm: CudaSlice<f32>,
    /// The block's own final mixer.
    pub(super) head: MixerWeights,
}

/// A sequence's MTP state besides the block's caches, which are the last of
/// the state's attention caches and indexer keys.
pub(super) struct MtpState {
    /// The trunk's residual at the last committed position: the next
    /// row's `h`. Carried, and checkpointed.
    pub(super) pending: CudaSlice<f32>,
    /// A chain's last output residual.
    chain: CudaSlice<f32>,
    /// The block's open indexer block as a chain found it.
    carry: CudaSlice<f32>,
    /// Whether the block's caches hold every committed position.
    live: bool,
    /// What [`Qwen4State::hold`] kept: the carried buffers, the position
    /// and the n-gram window.
    held: Vec<CudaSlice<f32>>,
    held_position: usize,
    held_recent: Vec<u32>,
}

impl MtpState {
    pub(super) fn new(stream: &Arc<CudaStream>, model: &Qwen4Model) -> Result<Self, Qwen4Error> {
        let f = |len: usize| Cuda::alloc_zeros::<f32>(stream, len).map_err(err);
        Ok(Self {
            pending: f(model.streams.wide())?,
            chain: f(model.streams.wide())?,
            carry: f(model.indexer.dim)?,
            live: true,
            held: Vec::new(),
            held_position: 0,
            held_recent: Vec::new(),
        })
    }

    /// The sequence has rows the block was not given: no drafting from it.
    pub(super) fn retire(&mut self) {
        self.live = false;
    }
}

/// Where a row's `h` is read from.
enum Source {
    /// The scratch's rows: a pass's worth, for catch-up.
    Rows,
    /// The trunk's last committed residual.
    Pending,
    /// The chain's last output.
    Chain,
}

impl Qwen4Model {
    /// Whether the MTP block was loaded.
    pub fn has_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    /// Floats a sequence carries for the MTP block: its indexer's open
    /// block and the residual it reads next. A checkpoint's share.
    pub(crate) fn mtp_carried_floats(&self) -> usize {
        if self.mtp.is_some() {
            self.indexer.dim + self.streams.wide()
        } else {
            0
        }
    }
}

impl Qwen4State {
    /// Whether this sequence can be drafted for: the block is loaded and
    /// its caches hold every position.
    pub fn mtp_live(&self) -> bool {
        self.mtp.as_ref().is_some_and(|m| m.live)
    }

    /// Keep a copy, on the device, of everything this state overwrites as
    /// it advances, to come back to with [`Self::take_back`]: before a
    /// pass over tokens that may not all be kept.
    pub fn hold(&mut self, stream: &Arc<CudaStream>) -> Result<(), Qwen4Error> {
        let Some(mut held) = self.mtp.as_mut().map(|m| std::mem::take(&mut m.held)) else {
            return Err(err("a sequence without the MTP block holds nothing"));
        };
        let mut at = 0usize;
        let copied = self.each_carried(&mut |buffer| {
            if at == held.len() {
                held.push(Cuda::alloc_zeros::<f32>(stream, buffer.len()).map_err(err)?);
            }
            Cuda::copy(stream, buffer, 0, &mut held[at], 0, buffer.len()).map_err(err)?;
            at += 1;
            Ok(())
        });
        let position = self.position;
        let mtp = self.mtp.as_mut().expect("checked");
        mtp.held = held;
        mtp.held_position = position;
        mtp.held_recent.clear();
        mtp.held_recent.extend_from_slice(&self.recent);
        copied
    }

    /// Go back to what [`Self::hold`] kept. The caches keep their rows,
    /// which are written again as the sequence advances.
    pub fn take_back(&mut self, stream: &Arc<CudaStream>) -> Result<(), Qwen4Error> {
        let Some(held) = self.mtp.as_mut().map(|m| std::mem::take(&mut m.held)) else {
            return Err(err("a sequence without the MTP block holds nothing"));
        };
        let mut at = 0usize;
        let copied = self.each_carried_mut(&mut |buffer| {
            let Some(from) = held.get(at) else {
                return Err(err("nothing was held"));
            };
            Cuda::copy(stream, from, 0, buffer, 0, from.len()).map_err(err)?;
            at += 1;
            Ok(())
        });
        let mtp = self.mtp.as_mut().expect("checked");
        mtp.held = held;
        self.position = mtp.held_position;
        self.recent.clear();
        self.recent.extend_from_slice(&mtp.held_recent);
        copied
    }
}

impl Run<'_> {
    /// The block over this pass's `t` rows, `tokens` at positions from
    /// `at`, into `residual`. The state's `d_position` holds `at` for
    /// `self.pass`.
    fn mtp_block(
        &mut self,
        state: &mut Qwen4State,
        tokens: &[u32],
        at: usize,
        h: Source,
    ) -> Result<(), Qwen4Error> {
        let (t, m) = (self.t, self.m);
        let g = m.streams;
        let n = g.hidden;
        let (Some(w), Some(ms)) = (m.mtp.as_ref(), state.mtp.as_ref()) else {
            return Err(err("the MTP block is not loaded"));
        };
        let table = m
            .file
            .tensor_bytes(Role::TokenEmbedding.suffix())
            .ok_or_else(|| err("the token embedding is missing"))?;
        self.s.host_rows.clear();
        Qwen4Model::host_rows(table, m.embd_ty, n, tokens, &mut self.s.host_rows);
        Cuda::copy_from_host(self.stream, &self.s.host_rows, &mut self.s.embedding, 0)
            .map_err(err)?;
        let h = match h {
            Source::Rows => self.a(&self.s.mtp_h),
            Source::Pending => self.a(&ms.pending),
            Source::Chain => self.a(&ms.chain),
        };
        self.k
            .gq
            .mtp_input(
                self.stream,
                self.a(&self.s.embedding),
                h,
                self.a(&w.enorm),
                self.a(&w.hnorm),
                self.a(&self.s.mtp_cols),
                t,
                (n, g.streams),
                m.eps,
            )
            .map_err(err)?;
        self.project(
            &w.eh_proj,
            self.a(&self.s.mtp_cols),
            2 * n,
            t * g.streams,
            self.a(&self.s.qa),
            self.a(&self.s.residual),
        )?;
        self.pos = at;
        // The block's weights follow the trunk's layers', its caches the
        // trunk's attention layers'.
        let (layer, slot) = (m.config.num_layers as usize, state.kv.len() - 1);
        self.layer(state, tokens, layer, 0, slot)?;
        self.mark("mtp")
    }

    /// Give the block the rows of the pass in `residual`, `tokens` at
    /// positions from `at`, each with the trunk's residual one position
    /// back, and keep the last for the row after. Overwrites `residual`.
    pub(super) fn mtp_catch_up(
        &mut self,
        state: &mut Qwen4State,
        tokens: &[u32],
        at: usize,
    ) -> Result<(), Qwen4Error> {
        let (t, wide) = (self.t, self.m.streams.wide());
        let Some(ms) = state.mtp.as_mut() else {
            return Err(err("the MTP block is not loaded"));
        };
        Cuda::copy(self.stream, &ms.pending, 0, &mut self.s.mtp_h, 0, wide).map_err(err)?;
        if t > 1 {
            let (residual, rows) = (&self.s.residual, &mut self.s.mtp_h);
            Cuda::copy(self.stream, residual, 0, rows, wide, (t - 1) * wide).map_err(err)?;
        }
        Cuda::copy(
            self.stream,
            &self.s.residual,
            (t - 1) * wide,
            &mut ms.pending,
            0,
            wide,
        )
        .map_err(err)?;
        self.mtp_block(state, tokens, at, Source::Rows)
    }

    /// Every row's logits from `mixed`, as a head's mixer left it.
    pub(super) fn head_rows(&mut self, logits: &CudaSlice<f32>) -> Result<(), Qwen4Error> {
        let (t, m) = (self.t, self.m);
        let n = m.streams.hidden;
        self.project(
            &m.lm_head,
            self.a(&self.s.mixed),
            n,
            t,
            self.a(&self.s.qa),
            self.a(logits),
        )?;
        self.mark("head")
    }
}

impl Qwen4Pass {
    /// Every row's logits of the last [`Self::run_rows`], `[tokens][vocab]`.
    pub fn row_logits(&self) -> Option<&CudaSlice<f32>> {
        self.row_logits.as_ref()
    }

    /// Run `tokens` as [`Self::run`] does, leaving every row's logits in
    /// [`Self::row_logits`] and the MTP block's caches as they were: for a
    /// window whose rows may not all be kept. [`Qwen4State::hold`] first;
    /// then [`Self::catch_up`] if they all are, and
    /// [`Qwen4State::take_back`] and [`Self::run`] over those kept if not.
    pub fn run_rows(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &Qwen4Model,
        state: &mut Qwen4State,
        tokens: &[u32],
    ) -> Result<(), Qwen4Error> {
        if tokens.len() != self.tokens {
            return Err(err("a window is one pass"));
        }
        self.prepare_rows(stream, model)?;
        self.run_inner(stream, model, state, tokens, None, &mut |_, _, _| {}, false)
    }

    /// Make [`Self::row_logits`], `tokens` rows of logits, if
    /// [`Self::run_rows`] has not: the runtime calls it at load.
    pub fn prepare_rows(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &Qwen4Model,
    ) -> Result<(), Qwen4Error> {
        if self.row_logits.is_none() {
            let len = self.tokens * model.config.vocab_size as usize;
            self.row_logits = Some(Cuda::alloc_zeros::<f32>(stream, len).map_err(err)?);
        }
        Ok(())
    }

    /// Give the MTP block the rows of the [`Self::run_rows`] just made
    /// over `tokens`, all of which are kept.
    pub fn catch_up(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &Qwen4Model,
        state: &mut Qwen4State,
        tokens: &[u32],
    ) -> Result<(), Qwen4Error> {
        let t = self.tokens;
        if tokens.len() != t || state.position < t {
            return Err(err("catch-up follows a window of this pass"));
        }
        let at = state.position - t;
        let mut slot = model.scratch.borrow_mut();
        let s = slot.as_mut().expect("a pass was built");
        let mut run = Run {
            stream,
            m: model,
            k: &model.kernels,
            s,
            t,
            pos: at,
            pass: 0,
            group: 1,
            profile: None,
            on: &mut |_, _, _| {},
        };
        run.mtp_catch_up(state, tokens, at)
    }

    /// One step of a draft chain, on the one-row pass: `token` at the
    /// position `step` past the sequence's, with the trunk's last residual
    /// for `step` 0 and the chain's own after. Leaves the logits of the
    /// token after it in [`Self::logits`]. [`Self::end_draft`] after the
    /// chain's last step.
    pub fn draft(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &Qwen4Model,
        state: &mut Qwen4State,
        token: u32,
        step: usize,
    ) -> Result<(), Qwen4Error> {
        if self.tokens != 1 {
            return Err(err("a draft chain runs on the one-row pass"));
        }
        let at = state.position + step;
        if at >= state.max_seq || token >= model.config.vocab_size {
            return Err(err(format!(
                "a draft of token {token} at position {at} of {}",
                state.max_seq
            )));
        }
        let (Some(w), true) = (model.mtp.as_ref(), state.mtp_live()) else {
            return Err(err("this sequence has no MTP rows to draft from"));
        };
        let wide = model.streams.wide();
        let block = state.index.len() - 1;
        if step == 0 {
            let ms = state.mtp.as_mut().expect("live");
            let open = &state.index[block].1;
            Cuda::copy(stream, open, 0, &mut ms.carry, 0, open.len()).map_err(err)?;
        }
        let p = at as i32;
        Cuda::copy_from_host(stream, &[p, p], &mut state.d_position, 0).map_err(err)?;
        let mut slot = model.scratch.borrow_mut();
        let s = slot.as_mut().expect("a pass was built");
        let mut run = Run {
            stream,
            m: model,
            k: &model.kernels,
            s,
            t: 1,
            pos: at,
            pass: 0,
            group: 1,
            profile: None,
            on: &mut |_, _, _| {},
        };
        let h = if step == 0 {
            Source::Pending
        } else {
            Source::Chain
        };
        run.mtp_block(state, &[token], at, h)?;
        let ms = state.mtp.as_mut().expect("live");
        Cuda::copy(stream, &run.s.residual, 0, &mut ms.chain, 0, wide).map_err(err)?;
        run.mix(&w.head, false)?;
        run.head_rows(&self.logits)
    }

    /// Put the MTP block's open indexer block back as the chain found it.
    /// The rows the chain wrote are written again by catch-up.
    pub fn end_draft(
        &mut self,
        stream: &Arc<CudaStream>,
        state: &mut Qwen4State,
    ) -> Result<(), Qwen4Error> {
        let block = state.index.len() - 1;
        let Some(ms) = state.mtp.as_ref() else {
            return Err(err("the MTP block is not loaded"));
        };
        let open = &mut state.index[block].1;
        Cuda::copy(stream, &ms.carry, 0, open, 0, ms.carry.len()).map_err(err)
    }
}
