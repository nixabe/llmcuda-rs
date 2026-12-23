//! The pass: its scratch, and what a caller reads of it.

use std::mem::ManuallyDrop;
use std::sync::Arc;

use super::super::device::kernels::inkling::InkDispatch;
use super::super::device::viewslice::subslice;
use super::super::device::{Buffer, Stream};
use super::error::{Res, bad};
use super::memory::{Arena, Buf, Carve, family};
use super::model::InklingModel;
use super::profile::Profile;
use super::state::InklingState;

/// A pass's expert-sorted scratch, a row a dispatch slot.
pub(super) struct MoeScratch {
    /// Slots it holds.
    pub(super) slots: usize,
    /// The gathered activations, binary16.
    pub(super) xs: Buf<u16>,
    /// The merged gate/up projection, and once SiTU has read it the down
    /// projection: the two are the same width and never live together.
    pub(super) outputs: Buf<f32>,
    /// SiTU's output, binary16.
    pub(super) hidden_h: Buf<u16>,
}

/// Scratch for passes of exactly `rows` rows.
pub struct InklingPass {
    pub(super) model: Arc<InklingModel>,
    /// The memory its buffers are carved from, when they are.
    pub(super) _arena: Option<Arc<Arena>>,
    pub(super) rows: usize,
    pub(super) profile: Option<Profile>,
    pub(super) d_tokens: Buf<i32>,
    /// Host room for a pass's embedding rows; see
    /// [`InklingModel::keep_embeddings_on_host`].
    pub(super) host_embd: Vec<f32>,
    pub(super) h: Buf<f32>,
    pub(super) input: Buf<f32>,
    pub(super) prelude: Buf<f32>,
    /// `[states][rows][n]`: the residual blocks, then the current state.
    pub(super) blocks: Buf<f32>,
    pub(super) bank: Buf<f32>,
    pub(super) mixed: Buf<f32>,
    pub(super) messages: Buf<f32>,
    /// An attention input's controlled state, one at a time; later the
    /// feed-forward input's.
    pub(super) controlled: Buf<f32>,
    /// An attention input normalized, one at a time on its way to
    /// `normed_h`; later the feed-forward input normalized.
    pub(super) normed: Buf<f32>,
    pub(super) normed_h: [Buf<u16>; 3],
    pub(super) pair_h: Buf<u16>,
    pub(super) ctrl_gate: Buf<f32>,
    pub(super) ctrl_gate_h: Buf<u16>,
    pub(super) q: Buf<f32>,
    pub(super) k_raw: Buf<f32>,
    pub(super) v_raw: Buf<f32>,
    pub(super) k: Buf<f32>,
    pub(super) v: Buf<f32>,
    /// A pass's keys or values rounded to binary16, on their way into a
    /// q8_0 cache.
    pub(super) kv_stage: Buf<u16>,
    pub(super) r: Buf<f32>,
    pub(super) sink: Buf<f32>,
    pub(super) k_taps: Buf<f32>,
    pub(super) v_taps: Buf<f32>,
    /// The reference path's bias table, allocated the first time that
    /// path runs: `rows * heads * (extent + 1)` floats nothing else needs.
    pub(super) table: Option<Buffer<f32>>,
    pub(super) attended: Buf<f32>,
    pub(super) gate: Buf<f32>,
    pub(super) gated: Buf<f32>,
    pub(super) gated_h: Buf<u16>,
    pub(super) o_raw: Buf<f32>,
    pub(super) attn_out: Buf<f32>,
    pub(super) ffn_inp: Buf<f32>,
    pub(super) x_mix: Buf<f32>,
    pub(super) logits: Buf<f32>,
    pub(super) ids: Buf<i32>,
    pub(super) route_weights: Buf<f32>,
    /// Expert ids of every routing since [`Self::log_routes`], for tests.
    pub(super) route_log: Option<Vec<i32>>,
    pub(super) dispatch: InkDispatch,
    /// The expert-sorted scratch, this pass's own or a wider pass's.
    pub(super) moe_scratch: Arc<std::sync::Mutex<MoeScratch>>,
    pub(super) final_norm: Buf<f32>,
    /// `[taps][rows][n]`: what `InklingModel::keep_features` asked for.
    pub(super) features: Option<Buf<f32>>,
    pub(super) final_h: Buf<u16>,
    pub(super) head_logits: Buf<f32>,
}

/// A run of consecutive positions of one sequence within a pass.
pub struct Segment<'a> {
    /// The sequence.
    pub state: &'a mut InklingState,
    /// Rows of the pass it takes.
    pub rows: usize,
}

/// A row range of a `[rows][width]` buffer.
///
/// # Safety
/// As [`subslice`]: the range is inside `base` and the view does not outlive
/// it.
pub(super) unsafe fn rows_of<T: llmcuda_backend::Element>(
    stream: &Arc<Stream>,
    base: &Buffer<T>,
    row0: usize,
    rows: usize,
    width: usize,
) -> ManuallyDrop<Buffer<T>> {
    unsafe { subslice(stream, base, row0 * width, rows * width) }
}

/// Rows of a pass whose inputs are given: `rows` rows of `from`, starting
/// at its row `first`, in place of the pass's rows from `at`.
#[derive(Clone, Copy)]
pub struct GivenRows<'a> {
    /// The first row of the pass these replace.
    pub at: usize,
    /// `[..][hidden]` fp32 rows.
    pub from: &'a Buffer<f32>,
    /// The first row of `from` to take.
    pub first: usize,
    /// How many.
    pub rows: usize,
}

impl InklingPass {
    /// Allocate for passes of exactly `rows` rows.
    pub fn new(model: &Arc<InklingModel>, stream: &Arc<Stream>, rows: usize) -> Res<Self> {
        Self::with_logit_rows(model, stream, rows, rows)
    }

    /// As [`Self::new`], with room for the logits of only `logit_rows` rows
    /// at a time: a row of logits is the vocabulary wide, and a server reads
    /// one a pass.
    pub fn with_logit_rows(
        model: &Arc<InklingModel>,
        stream: &Arc<Stream>,
        rows: usize,
        logit_rows: usize,
    ) -> Res<Self> {
        Self::build(model, stream, rows, logit_rows, None, &mut Carve::Own)
    }

    /// Passes of each of `widths`, widest first, that run one at a time:
    /// every buffer of each is carved from one [`Arena`] sized for the
    /// widest, and the narrower read and write the widest's expert
    /// scratch.
    ///
    /// That scratch — the gathered activations and the experts' outputs, a
    /// row a dispatch slot — is the bulk of a pass, and a dispatch has a
    /// padded tile for every expert a pair can reach, so a one-row pass
    /// needs nine tiles of it. Nothing in it outlives a layer application.
    ///
    /// What a pass writes — its hidden states, features and logits — is
    /// overwritten by the next pass of the family to run, of whatever
    /// width, so it must be read before then. A server's prefill does.
    pub fn family(
        model: &Arc<InklingModel>,
        stream: &Arc<Stream>,
        widths: &[usize],
        logit_rows: usize,
    ) -> Res<Vec<Self>> {
        family(stream, widths, |rows, carve, widest: Option<&Self>| {
            Self::build(
                model,
                stream,
                rows,
                logit_rows,
                widest.map(|w| &w.moe_scratch),
                carve,
            )
        })
    }

    pub(super) fn build(
        model: &Arc<InklingModel>,
        stream: &Arc<Stream>,
        rows: usize,
        logit_rows: usize,
        shared: Option<&Arc<std::sync::Mutex<MoeScratch>>>,
        carve: &mut Carve<'_>,
    ) -> Res<Self> {
        let c = &model.config;
        // Several kernels take a block a row on a grid axis that ends at
        // 65535.
        if rows == 0 || rows > 65_535 {
            return Err(bad(format!("a pass takes 1..=65535 rows, not {rows}")));
        }
        let k = &model.k;
        let n = c.hidden_size as usize;
        let (heads, dim) = (c.attention.q_heads as usize, c.attention.head_dim as usize);
        let kv = model.kv_width();
        let moe = c.moe().expect("routed experts");
        let (experts, topk, ff) = (
            moe.num_experts as usize,
            moe.experts_per_token as usize,
            moe.expert_intermediate as usize,
        );
        let block_states = (c.num_layers / k.res_block) as usize + 1;
        let bank_states = ((k.loop_end - k.loop_start) / k.res_block) as usize;
        let dispatch = InkDispatch::new(stream, rows, topk, experts)?;
        let slots = dispatch.slots();
        let arena = carve.arena();
        let carve = std::cell::RefCell::new(carve);
        let f = |len: usize| carve.borrow_mut().take::<f32>(stream, len);
        let hf = |len: usize| carve.borrow_mut().take::<u16>(stream, len);
        let int = |len: usize| carve.borrow_mut().take::<i32>(stream, len);
        let taps = model.config.attention.kv_heads as usize * k.conv_taps as usize;
        Ok(Self {
            model: model.clone(),
            _arena: arena,
            rows,
            profile: None,
            d_tokens: int(rows)?,
            host_embd: Vec::with_capacity(if model.embeds_on_host() { rows * n } else { 0 }),
            h: f(rows * n)?,
            input: f(rows * n)?,
            prelude: f(rows * n)?,
            blocks: f(block_states * rows * n)?,
            bank: f(bank_states * rows * n)?,
            mixed: f(3 * rows * n)?,
            messages: f(4 * rows * n)?,
            controlled: f(rows * n)?,
            normed: f(rows * n)?,
            normed_h: [hf(rows * n)?, hf(rows * n)?, hf(rows * n)?],
            pair_h: hf(rows * 2 * n)?,
            ctrl_gate: f(rows * k.gate_rank as usize)?,
            ctrl_gate_h: hf(rows * k.gate_rank as usize)?,
            q: f(rows * heads * dim)?,
            k_raw: f(rows * kv)?,
            v_raw: f(rows * kv)?,
            k: f(rows * kv)?,
            v: f(rows * kv)?,
            kv_stage: hf(if model.kv_q8 || model.k.sliding_q8 {
                rows * kv
            } else {
                0
            })?,
            r: f(rows * heads * k.relative_length as usize)?,
            sink: f(rows * heads)?,
            k_taps: f(rows * taps)?,
            v_taps: f(rows * taps)?,
            table: None,
            attended: f(rows * heads * dim)?,
            gate: f(rows * heads * dim)?,
            gated: f(rows * heads * dim)?,
            gated_h: hf(rows * heads * dim)?,
            o_raw: f(rows * n)?,
            attn_out: f(rows * n)?,
            ffn_inp: f(rows * n)?,
            x_mix: f(rows * n)?,
            logits: f(rows * experts)?,
            ids: int(rows * topk)?,
            route_weights: f(rows * topk)?,
            route_log: None,
            moe_scratch: match shared {
                Some(scratch) => {
                    if scratch.lock().expect("scratch lock").slots < slots {
                        return Err(bad(
                            "a pass sharing expert scratch must not be wider than the pass that owns it",
                        ));
                    }
                    scratch.clone()
                }
                None => Arc::new(std::sync::Mutex::new(MoeScratch {
                    slots,
                    xs: hf(slots * n)?,
                    outputs: f(slots * (2 * ff).max(n))?,
                    hidden_h: hf(slots * ff)?,
                })),
            },
            dispatch,
            final_norm: f(rows * n)?,
            features: match model.feature_taps.len() {
                0 => None,
                taps => Some(f(taps * rows * n)?),
            },
            final_h: hf(rows * n)?,
            head_logits: f(logit_rows.min(rows) * c.vocab_size as usize)?,
        })
    }

    /// Record the experts of every routing from here on: `[rows][top_k]`
    /// per layer application, in execution order. A diagnostic; it reads
    /// the device back at every layer.
    pub fn log_routes(&mut self) {
        self.route_log = Some(Vec::new());
    }

    /// What [`Self::log_routes`] has recorded.
    pub fn routes(&self) -> &[i32] {
        self.route_log.as_deref().unwrap_or(&[])
    }

    /// Start timing stages: every stage boundary records a CUDA event from
    /// here on, and each pass first waits for the previous one's events.
    pub fn enable_profiling(&mut self) {
        self.profile = Some(Profile::start());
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

    /// Close the stage that just ran.
    pub(super) fn mark(&mut self, stream: &Arc<Stream>, stage: &'static str) -> Res {
        match self.profile.as_mut() {
            Some(p) => p.mark(stream, stage),
            None => Ok(()),
        }
    }

    /// The final normalized hidden states of the last pass, `[rows][n]`.
    pub fn hidden(&self) -> &Buffer<f32> {
        &self.final_norm
    }

    /// The hidden states of the last pass the model was told to keep
    /// (`InklingModel::keep_features`), `[taps][rows][n]`.
    pub fn features(&self) -> Option<&Buffer<f32>> {
        self.features.as_deref()
    }

    /// The logits [`Self::logits`] last computed, `[rows][vocab]`.
    pub fn head_logits(&self) -> &Buffer<f32> {
        &self.head_logits
    }
}
