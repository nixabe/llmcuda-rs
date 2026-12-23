//! The step: its scratch, and what a caller reads of it.

use std::sync::Arc;

use super::super::device::kernels::inkling::{DEC_ATTN_PARTS, DEC_ROW_POINTERS, DG_MAX_ROWS};
use super::super::device::{Buffer, Stream};
use super::super::{InklingModel, Res, bad};

/// The most sequences one decode step advances.
pub(crate) const MAX_DECODE_ROWS: usize = DG_MAX_ROWS;

/// Scratch for decode steps of exactly `rows` sequences.
pub struct InklingDecode {
    pub(super) model: Arc<InklingModel>,
    /// The memory its buffers are carved from, when they are.
    _arena: Option<Arc<super::super::Arena>>,
    pub(super) rows: usize,
    pub(super) profile: Option<super::super::Profile>,
    pub(super) route_log: Option<Vec<i32>>,
    pub(super) d_tokens: super::super::Buf<i32>,
    /// Host room for a step's embedding rows.
    pub(super) host_embd: Vec<f32>,
    pub(super) d_pos: super::super::Buf<i32>,
    /// `[slots][rows][6]` device addresses, rebuilt each step.
    pub(super) ptrs: super::super::Buf<u64>,
    pub(super) host_ptrs: Vec<u64>,
    /// The same table for the kernel that writes keys and values, with a
    /// q8_0 slot's cache entries naming the row's place in `k_stage` and
    /// `v_stage` instead: the rows are written there in binary16 and
    /// quantized into the cache from there.
    pub(super) ptrs_w: super::super::Buf<u64>,
    pub(super) host_ptrs_w: Vec<u64>,
    pub(super) k_stage: super::super::Buf<u16>,
    pub(super) v_stage: super::super::Buf<u16>,
    /// Each slot's ring rows this step, the same for every sequence in it.
    pub(super) rings: Vec<Option<usize>>,
    /// Whether each slot's caches are q8_0 this step, likewise.
    pub(super) q8: Vec<bool>,
    pub(super) host_pos: Vec<i32>,
    /// `[first row, rows]` a pack of a sequence's rows that a full layer's
    /// attention walks its cache for once; empty when no row shares.
    pub(super) host_packs: Vec<i32>,
    pub(super) packs: super::super::Buf<i32>,
    pub(super) embedded: super::super::Buf<f32>,
    pub(super) h: super::super::Buf<f32>,
    pub(super) prelude: super::super::Buf<f32>,
    pub(super) blocks: super::super::Buf<f32>,
    pub(super) bank: super::super::Buf<f32>,
    pub(super) messages: super::super::Buf<f32>,
    pub(super) work: super::super::Buf<f32>,
    pub(super) inputs_h: super::super::Buf<u16>,
    pub(super) proj: super::super::Buf<f32>,
    pub(super) gated_h: super::super::Buf<u16>,
    /// Decode attention's partials, `[rows][heads][parts][dim + 2]`.
    pub(super) attn_part: super::super::Buf<f32>,
    pub(super) o_raw: super::super::Buf<f32>,
    pub(super) ffn_inp: super::super::Buf<f32>,
    pub(super) x_work: super::super::Buf<f32>,
    pub(super) inv: super::super::Buf<f32>,
    pub(super) gate: super::super::Buf<f32>,
    pub(super) route_logits: super::super::Buf<f32>,
    pub(super) x_h: super::super::Buf<u16>,
    pub(super) ids: super::super::Buf<i32>,
    pub(super) route_weights: super::super::Buf<f32>,
    pub(super) hidden_h: super::super::Buf<u16>,
    pub(super) partial: super::super::Buf<f32>,
    pub(super) x_mix: super::super::Buf<f32>,
    pub(super) final_norm: super::super::Buf<f32>,
    /// `[taps][rows][n]`: what `InklingModel::keep_features` asked for.
    pub(super) features: Option<super::super::Buf<f32>>,
    pub(super) final_h: super::super::Buf<u16>,
    pub(super) head_logits: super::super::Buf<f32>,
    /// Present on a step built for windows ([`Self::with_windows`]).
    pub(super) windows: Option<Windows>,
}

/// What a step that verifies drafted tokens keeps beside an ordinary one's.
pub(super) struct Windows {
    /// `[rows]`: rows before each that are the same sequence's.
    pub(super) host_offsets: Vec<i32>,
    pub(super) offsets: super::super::Buf<i32>,
    /// Every slot's saved convolution inputs, `[slots][rows][width]`.
    pub(super) save: super::super::Buf<f32>,
    pub(super) width: usize,
    pub(super) host_keep: Vec<i32>,
    pub(super) keep: super::super::Buf<i32>,
    /// Rows of each sequence in the step in flight; empty when none is.
    pub(super) lens: Vec<usize>,
}

impl InklingDecode {
    /// Allocate for steps of exactly `rows` sequences.
    pub fn new(model: &Arc<InklingModel>, stream: &Arc<Stream>, rows: usize) -> Res<Self> {
        Self::build(model, stream, rows, false, &mut super::super::Carve::Own)
    }

    /// Allocate for steps of exactly `rows` rows that may be several
    /// consecutive positions of one sequence ([`Self::step_windows`]).
    pub fn with_windows(model: &Arc<InklingModel>, stream: &Arc<Stream>, rows: usize) -> Res<Self> {
        Self::build(model, stream, rows, true, &mut super::super::Carve::Own)
    }

    /// Steps of every width from `widest` down to one, `[widest - w]` the
    /// one of `w` rows, that run one at a time: every buffer of each is
    /// carved from one [`super::super::Arena`] sized for the widest. `windows` as
    /// [`Self::with_windows`].
    ///
    /// What a step writes — its logits and features, and with windows the
    /// convolution inputs [`Self::commit`] reads — is overwritten by the
    /// next step of the family to run, of whatever width, so it must be
    /// read, and a windowed step committed, before then. A server does.
    pub fn family(
        model: &Arc<InklingModel>,
        stream: &Arc<Stream>,
        widest: usize,
        windows: bool,
    ) -> Res<Vec<Self>> {
        let widths: Vec<usize> = (1..=widest).rev().collect();
        super::super::family(stream, &widths, |rows, carve, _: Option<&Self>| {
            Self::build(model, stream, rows, windows, carve)
        })
    }

    fn build(
        model: &Arc<InklingModel>,
        stream: &Arc<Stream>,
        rows: usize,
        windows: bool,
        carve: &mut super::super::Carve<'_>,
    ) -> Res<Self> {
        if rows == 0 || rows > DG_MAX_ROWS {
            return Err(bad(format!("a decode step takes 1..={DG_MAX_ROWS} rows")));
        }
        let c = &model.config;
        let k = &model.k;
        let n = c.hidden_size as usize;
        let (heads, dim) = (c.attention.q_heads as usize, c.attention.head_dim as usize);
        let moe = c.moe().expect("routed experts");
        let (topk, ff) = (
            moe.experts_per_token as usize,
            moe.expert_intermediate as usize,
        );
        let block_states = (c.num_layers / k.res_block) as usize + 1;
        let bank_states = ((k.loop_end - k.loop_start) / k.res_block) as usize;
        let ldo = model
            .layers
            .iter()
            .map(|l| l.decode.offsets.ldo as usize)
            .max()
            .unwrap_or(0);
        let slots = model.slots();
        let arena = carve.arena();
        let carve = std::cell::RefCell::new(carve);
        let f = |len: usize| carve.borrow_mut().take::<f32>(stream, len);
        let hf = |len: usize| carve.borrow_mut().take::<u16>(stream, len);
        let int = |len: usize| carve.borrow_mut().take::<i32>(stream, len);
        let ptr = |len: usize| carve.borrow_mut().take::<u64>(stream, len);
        Ok(Self {
            model: model.clone(),
            _arena: arena,
            rows,
            profile: None,
            route_log: None,
            d_tokens: int(rows)?,
            host_embd: Vec::with_capacity(if model.embeds_on_host() { rows * n } else { 0 }),
            d_pos: int(rows)?,
            ptrs: ptr(slots * rows * DEC_ROW_POINTERS)?,
            host_ptrs: vec![0; slots * rows * DEC_ROW_POINTERS],
            ptrs_w: ptr(slots * rows * DEC_ROW_POINTERS)?,
            host_ptrs_w: vec![0; slots * rows * DEC_ROW_POINTERS],
            k_stage: hf(rows * model.kv_width())?,
            v_stage: hf(rows * model.kv_width())?,
            rings: vec![None; slots],
            q8: vec![false; slots],
            host_pos: vec![0; rows],
            host_packs: Vec::with_capacity(2 * rows),
            packs: int(2 * rows)?,
            embedded: f(rows * n)?,
            h: f(rows * n)?,
            prelude: f(rows * n)?,
            blocks: f(block_states * rows * n)?,
            bank: f(bank_states * rows * n)?,
            messages: f((k.loop_end - k.loop_start) as usize * 4 * rows * n)?,
            work: f(3 * rows * n)?,
            inputs_h: hf(3 * rows * n)?,
            proj: f(rows * ldo)?,
            gated_h: hf(rows * heads * dim)?,
            attn_part: f(rows * heads * DEC_ATTN_PARTS * (dim + 2))?,
            o_raw: f(rows * n)?,
            ffn_inp: f(rows * n)?,
            x_work: f(rows * n)?,
            inv: f(rows * 6)?,
            gate: f(rows * 3 * k.gate_rank as usize)?,
            route_logits: f(rows * moe.num_experts as usize)?,
            x_h: hf(rows * n)?,
            ids: int(rows * topk)?,
            route_weights: f(rows * topk)?,
            hidden_h: hf(rows * topk * ff)?,
            partial: f(rows * topk * n)?,
            x_mix: f(rows * n)?,
            final_norm: f(rows * n)?,
            features: match model.feature_taps.len() {
                0 => None,
                taps => Some(f(taps * rows * n)?),
            },
            final_h: hf(rows * n)?,
            head_logits: f(rows * c.vocab_size as usize)?,
            windows: if windows {
                let width = 2 * (model.kv_width() + n);
                Some(Windows {
                    host_offsets: vec![0; rows],
                    offsets: int(rows)?,
                    save: f(slots * rows * width)?,
                    width,
                    host_keep: vec![0; rows],
                    keep: int(rows)?,
                    lens: Vec::with_capacity(rows),
                })
            } else {
                None
            },
        })
    }

    /// Record the experts of every routing from here on; see
    /// [`super::super::InklingPass::log_routes`].
    pub fn log_routes(&mut self) {
        self.route_log = Some(Vec::new());
    }

    /// What [`Self::log_routes`] has recorded.
    pub fn routes(&self) -> &[i32] {
        self.route_log.as_deref().unwrap_or(&[])
    }

    /// Start timing stages; see [`super::super::InklingPass::enable_profiling`].
    pub fn enable_profiling(&mut self) {
        self.profile = Some(super::super::Profile::start());
    }

    /// Seconds per stage since profiling was enabled, in first-seen order.
    pub fn stage_seconds(&mut self) -> Res<&[(&'static str, f64)]> {
        match self.profile.as_mut() {
            Some(p) => {
                p.resolve()?;
                Ok(&p.stages)
            }
            None => Ok(&[]),
        }
    }

    pub(super) fn mark(&mut self, stream: &Arc<Stream>, stage: &'static str) -> Res {
        match self.profile.as_mut() {
            Some(p) => p.mark(stream, stage),
            None => Ok(()),
        }
    }

    /// The final normalized hidden states of the last step, `[rows][n]`.
    pub fn hidden(&self) -> &Buffer<f32> {
        &self.final_norm
    }

    /// The hidden states of the last step the model was told to keep
    /// (`InklingModel::keep_features`), `[taps][rows][n]`, a row a step
    /// row.
    pub fn features(&self) -> Option<&Buffer<f32>> {
        self.features.as_deref()
    }

    /// The logits [`Self::logits`] last computed, `[rows][vocab]`.
    pub fn head_logits(&self) -> &Buffer<f32> {
        &self.head_logits
    }
}
