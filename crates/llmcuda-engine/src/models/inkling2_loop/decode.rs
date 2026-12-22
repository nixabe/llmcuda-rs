//! The decode shape of the `inkling2_loop` forward: a handful of rows, each
//! the next position of its own sequence.
//!
//! [`super::InklingPass`] runs this shape correctly and slowly — its
//! launches are sized for hundreds of rows, and at one row a layer is some
//! sixty of them. Here a layer is about a dozen: the attention inputs, one
//! or two projection packs, keys and values into the cache, attention, the
//! output projection, everything up to the routing, the two expert
//! projections, and the tail. The contractions are the decode GEMM
//! ([`llmcuda_cuda::kernels::inkling::DecodeGemm`]): the arithmetic class of
//! the prefill path — binary16 activations, the binary16 of each stored
//! weight, fp32 accumulation — in a different summation order, so the two
//! paths agree to rounding and not to the bit.

use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream};
use llmcuda_cuda::kernels::hgemm::{
    HalfWeight, Q8_RECORD_ROWS, Q8_RECORDS, bf16_half_exponent, q8_records,
};
use llmcuda_cuda::kernels::inkling::{
    ControlWeights, DEC_ATTN_PARTS, DEC_ROW_POINTERS, DG_BLOCK_ROWS, DG_MAX_ROWS, DecodeWindow,
    ProjOffsets,
};
use llmcuda_gguf::GgmlType;
use llmcuda_model::ModelConfig;

use super::{Dense, ExpertStack, InklingModel, InklingState, Loader, Res, bad};
use crate::viewslice::subslice;

/// The split-Q8_0 projections of one layer, stacked: `[rows][n]`, in
/// records where the backend contracts them, each projection then starting
/// a tile.
struct PackQ8 {
    q: CudaSlice<i8>,
    scales: CudaSlice<u16>,
    records: bool,
    rows: usize,
    b1: usize,
    b2: usize,
}

/// The bf16 projections of one layer, stacked.
struct PackBf16 {
    bytes: CudaSlice<u8>,
    exponent: i32,
    rows: usize,
    b1: usize,
    b2: usize,
}

/// A loop controller's weights as fp32: down, gain, forget.
type ControlF32 = [CudaSlice<f32>; 3];

/// One layer's attention projections packed for the decode GEMM, and the
/// small tensors the fused kernels read in one piece.
///
/// A pack stacks the projections that share a format, grouped by the input
/// they read (the query's, the key's, the value's), each group padded to
/// whole GEMM blocks so one launch contracts all of them. Both packs write
/// one output row, the Q8_0 pack's rows first.
pub(super) struct DecodeLayer {
    q8: Option<PackQ8>,
    bf16: Option<PackBf16>,
    /// Per projection, in the order of the `PACK_*` indices: whether it is
    /// in the bf16 pack, and its first row there.
    placed: Vec<(bool, usize)>,
    offsets: ProjOffsets,
    /// `[1 or 3][n]`.
    norms: CudaSlice<f32>,
    /// The Q, K and V controllers, each tensor the three concatenated.
    ctrl_qkv: Option<ControlF32>,
    ctrl_ffn: Option<ControlF32>,
}

/// A projection's index in a pack: the field order of `ProjOffsets`.
pub(super) const PACK_Q: usize = 0;
pub(super) const PACK_REL: usize = 1;
pub(super) const PACK_SINK: usize = 2;
pub(super) const PACK_GATE: usize = 3;
pub(super) const PACK_K: usize = 4;
pub(super) const PACK_V: usize = 5;
pub(super) const PACK_K_TAPS: usize = 6;
pub(super) const PACK_V_TAPS: usize = 7;

impl DecodeLayer {
    /// Projection `index`'s `rows` rows of the Q8_0 pack as a matrix of
    /// their own — views, valid while this pack lives — or `None` when the
    /// projection is not in that pack.
    pub(super) fn q8_rows(
        &self,
        stream: &Arc<CudaStream>,
        index: usize,
        rows: usize,
        n: usize,
    ) -> Option<Dense> {
        let (is_bf16, row) = *self.placed.get(index)?;
        let pack = self.q8.as_ref().filter(|_| !is_bf16)?;
        // In records a projection is whole tiles: it starts one (`load`
        // places it so), and its last is padded with rows of zeros that are
        // the pack's own.
        let rows = if pack.records {
            rows.next_multiple_of(Q8_RECORD_ROWS)
        } else {
            rows
        };
        if row + rows > pack.rows || (pack.records && !row.is_multiple_of(Q8_RECORD_ROWS)) {
            return None;
        }
        // SAFETY: the rows are inside the pack (checked above, and a pack
        // holds `rows * n` codes and a scale per 32, a tile of records the
        // bytes its sixteen rows would hold row-major), and the layer that
        // holds the result holds the pack.
        Some(unsafe {
            Dense::Q8 {
                q: super::Buf::View(subslice(stream, &pack.q, row * n, rows * n)),
                scales: super::Buf::View(subslice(
                    stream,
                    &pack.scales,
                    row * n / 32,
                    rows * n / 32,
                )),
                records: pack.records,
            }
        })
    }

    pub(super) fn load(l: &mut Loader<'_>, layer: u32, config: &ModelConfig) -> Res<Self> {
        let k = config
            .get::<llmcuda_model::InklingConfig>()
            .copied()
            .expect("an inkling2_loop configuration");
        let n = config.hidden_size as usize;
        let (heads, kv_heads, dim) = (
            config.attention.q_heads as usize,
            config.attention.kv_heads as usize,
            config.attention.head_dim as usize,
        );
        let sliding = k.is_sliding(layer);
        let taps = kv_heads * k.conv_taps as usize;
        let name = |s: &str| format!("blk.{layer}.{s}");
        // (tensor, rows, input group); the field order of `ProjOffsets`.
        let mut wanted = vec![
            ("attn_q.weight", heads * dim, 0),
            ("attn_rel.weight", heads * k.relative_length as usize, 0),
            ("attn_sink_proj.weight", heads, 0),
            ("attn_gate.weight", heads * dim, 0),
            ("attn_k.weight", kv_heads * dim, 1),
            ("attn_v.weight", kv_heads * dim, 2),
        ];
        if !sliding {
            wanted.push(("attn_k_conv_proj.weight", taps, 1));
            wanted.push(("attn_v_conv_proj.weight", taps, 2));
        }

        let (mut q8_q, mut q8_s, mut bf) = (Vec::<i8>::new(), Vec::<u16>::new(), Vec::<u8>::new());
        let records = Q8_RECORDS && n.is_multiple_of(32);
        let mut q8_bounds = [0usize; 3];
        let mut bf_bounds = [0usize; 3];
        // (pack is bf16, row within the pack) per wanted tensor.
        let mut placed = vec![(false, 0usize); wanted.len()];
        for group in 0..3 {
            for (index, (tensor, rows, g)) in wanted.iter().enumerate() {
                if *g != group {
                    continue;
                }
                let (ty, bytes, elements) = l.info(&name(tensor))?;
                if elements != rows * n {
                    return Err(bad(format!("{}: unexpected shape", name(tensor))));
                }
                match ty {
                    GgmlType::Q8_0 => {
                        if records {
                            // Each projection from a tile's first row, so
                            // that its rows are a matrix in records of its
                            // own for the prefill GEMM.
                            let rows = (q8_q.len() / n).next_multiple_of(Q8_RECORD_ROWS);
                            q8_q.resize(rows * n, 0);
                            q8_s.resize(rows * n / 32, 0);
                        }
                        placed[index] = (false, q8_q.len() / n);
                        for block in bytes.as_chunks::<34>().0 {
                            q8_s.push(u16::from_le_bytes([block[0], block[1]]));
                            q8_q.extend(block[2..].iter().map(|b| *b as i8));
                        }
                    }
                    GgmlType::Bf16 => {
                        placed[index] = (true, bf.len() / (2 * n));
                        bf.extend_from_slice(bytes);
                    }
                    GgmlType::F32 => {
                        placed[index] = (true, bf.len() / (2 * n));
                        for c in bytes.as_chunks::<4>().0 {
                            let b = u32::from_le_bytes(*c);
                            let rounded = (b.wrapping_add(0x7FFF + ((b >> 16) & 1)) >> 16) as u16;
                            bf.extend_from_slice(&rounded.to_le_bytes());
                        }
                    }
                    other => {
                        return Err(bad(format!(
                            "{}: {} has no decode projection",
                            name(tensor),
                            other.name()
                        )));
                    }
                }
            }
            // Whole GEMM blocks per input group, so a block reads one plane.
            let q8_rows = (q8_q.len() / n).next_multiple_of(DG_BLOCK_ROWS);
            q8_q.resize(q8_rows * n, 0);
            q8_s.resize(q8_rows * n / 32, 0);
            q8_bounds[group] = q8_rows;
            let bf_rows = (bf.len() / (2 * n)).next_multiple_of(DG_BLOCK_ROWS);
            bf.resize(bf_rows * n * 2, 0);
            bf_bounds[group] = bf_rows;
        }
        let (q8_rows, bf_rows) = (q8_bounds[2], bf_bounds[2]);
        let at = |index: usize| {
            let (is_bf, row) = placed[index];
            (if is_bf { q8_rows + row } else { row }) as i32
        };
        let offsets = ProjOffsets {
            ldo: (q8_rows + bf_rows) as i32,
            q: at(0),
            rel: at(1),
            sink: at(2),
            gate: at(3),
            k: at(4),
            v: at(5),
            k_taps: if sliding { -1 } else { at(6) },
            v_taps: if sliding { -1 } else { at(7) },
        };
        l.bytes += q8_q.len() + q8_s.len() * 2 + bf.len();
        let q8 = if q8_rows > 0 {
            if records {
                (q8_q, q8_s) = q8_records(&q8_q, &q8_s, q8_rows, n);
            }
            Some(PackQ8 {
                q: Cuda::upload(l.stream, &q8_q)?,
                scales: Cuda::upload(l.stream, &q8_s)?,
                records,
                rows: q8_rows,
                b1: q8_bounds[0],
                b2: q8_bounds[1],
            })
        } else {
            None
        };
        let bf16 = if bf_rows > 0 {
            Some(PackBf16 {
                exponent: bf16_half_exponent(&bf),
                bytes: Cuda::upload(l.stream, &bf)?,
                rows: bf_rows,
                b1: bf_bounds[0],
                b2: bf_bounds[1],
            })
        } else {
            None
        };

        let norm_names: &[&str] = if sliding {
            &["attn_norm.weight"]
        } else {
            &[
                "attn_q_inp_norm.weight",
                "attn_k_inp_norm.weight",
                "attn_v_inp_norm.weight",
            ]
        };
        let mut norms = Vec::with_capacity(norm_names.len() * n);
        for tensor in norm_names {
            norms.extend(l.host_floats(&name(tensor), n)?);
        }

        let rank = k.gate_rank as usize;
        let mut control = |which: &[&str]| -> Res<ControlF32> {
            let mut parts = [Vec::new(), Vec::new(), Vec::new()];
            for w in which {
                for (part, (suffix, len)) in parts.iter_mut().zip([
                    ("down", rank * 2 * n),
                    ("gain", n * rank),
                    ("forget", n * rank),
                ]) {
                    part.extend(
                        l.host_floats(&name(&format!("loop_{w}_ctrl_{suffix}.weight")), len)?,
                    );
                }
            }
            l.bytes += parts.iter().map(|p| p.len() * 4).sum::<usize>();
            Ok([
                Cuda::upload(l.stream, &parts[0])?,
                Cuda::upload(l.stream, &parts[1])?,
                Cuda::upload(l.stream, &parts[2])?,
            ])
        };
        let looped = (k.loop_start..k.loop_end).contains(&layer);
        let ctrl_qkv = looped.then(|| control(&["q", "k", "v"])).transpose()?;
        let ctrl_ffn = looped.then(|| control(&["ffn"])).transpose()?;
        l.bytes += norms.len() * 4;
        Ok(Self {
            q8,
            bf16,
            placed,
            offsets,
            norms: Cuda::upload(l.stream, &norms)?,
            ctrl_qkv,
            ctrl_ffn,
        })
    }
}

fn control(c: &ControlF32, rank: usize) -> ControlWeights<'_> {
    ControlWeights {
        down: &c[0],
        gain: &c[1],
        forget: &c[2],
        rank,
    }
}

fn stack_of(e: &super::Experts) -> (HalfWeight<'_>, Option<&CudaSlice<f32>>) {
    e.half()
}

fn dense_half(d: &Dense) -> HalfWeight<'_> {
    d.half()
}

/// The most sequences one decode step advances.
pub(crate) const MAX_DECODE_ROWS: usize = DG_MAX_ROWS;

/// Scratch for decode steps of exactly `rows` sequences.
pub struct InklingDecode {
    model: Arc<InklingModel>,
    /// The memory its buffers are carved from, when they are.
    _arena: Option<Arc<super::Arena>>,
    rows: usize,
    profile: Option<super::Profile>,
    route_log: Option<Vec<i32>>,
    d_tokens: super::Buf<i32>,
    /// Host room for a step's embedding rows.
    host_embd: Vec<f32>,
    d_pos: super::Buf<i32>,
    /// `[slots][rows][6]` device addresses, rebuilt each step.
    ptrs: super::Buf<u64>,
    host_ptrs: Vec<u64>,
    /// The same table for the kernel that writes keys and values, with a
    /// q8_0 slot's cache entries naming the row's place in `k_stage` and
    /// `v_stage` instead: the rows are written there in binary16 and
    /// quantized into the cache from there.
    ptrs_w: super::Buf<u64>,
    host_ptrs_w: Vec<u64>,
    k_stage: super::Buf<u16>,
    v_stage: super::Buf<u16>,
    /// Each slot's ring rows this step, the same for every sequence in it.
    rings: Vec<Option<usize>>,
    /// Whether each slot's caches are q8_0 this step, likewise.
    q8: Vec<bool>,
    host_pos: Vec<i32>,
    /// `[first row, rows]` a pack of a sequence's rows that a full layer's
    /// attention walks its cache for once; empty when no row shares.
    host_packs: Vec<i32>,
    packs: super::Buf<i32>,
    embedded: super::Buf<f32>,
    h: super::Buf<f32>,
    prelude: super::Buf<f32>,
    blocks: super::Buf<f32>,
    bank: super::Buf<f32>,
    messages: super::Buf<f32>,
    work: super::Buf<f32>,
    inputs_h: super::Buf<u16>,
    proj: super::Buf<f32>,
    gated_h: super::Buf<u16>,
    /// Decode attention's partials, `[rows][heads][parts][dim + 2]`.
    attn_part: super::Buf<f32>,
    o_raw: super::Buf<f32>,
    ffn_inp: super::Buf<f32>,
    x_work: super::Buf<f32>,
    inv: super::Buf<f32>,
    gate: super::Buf<f32>,
    route_logits: super::Buf<f32>,
    x_h: super::Buf<u16>,
    ids: super::Buf<i32>,
    route_weights: super::Buf<f32>,
    hidden_h: super::Buf<u16>,
    partial: super::Buf<f32>,
    x_mix: super::Buf<f32>,
    final_norm: super::Buf<f32>,
    /// `[taps][rows][n]`: what `InklingModel::keep_features` asked for.
    features: Option<super::Buf<f32>>,
    final_h: super::Buf<u16>,
    head_logits: super::Buf<f32>,
    /// Present on a step built for windows ([`Self::with_windows`]).
    windows: Option<Windows>,
}

/// What a step that verifies drafted tokens keeps beside an ordinary one's.
struct Windows {
    /// `[rows]`: rows before each that are the same sequence's.
    host_offsets: Vec<i32>,
    offsets: super::Buf<i32>,
    /// Every slot's saved convolution inputs, `[slots][rows][width]`.
    save: super::Buf<f32>,
    width: usize,
    host_keep: Vec<i32>,
    keep: super::Buf<i32>,
    /// Rows of each sequence in the step in flight; empty when none is.
    lens: Vec<usize>,
}

impl InklingDecode {
    /// Allocate for steps of exactly `rows` sequences.
    pub fn new(model: &Arc<InklingModel>, stream: &Arc<CudaStream>, rows: usize) -> Res<Self> {
        Self::build(model, stream, rows, false, &mut super::Carve::Own)
    }

    /// Allocate for steps of exactly `rows` rows that may be several
    /// consecutive positions of one sequence ([`Self::step_windows`]).
    pub fn with_windows(
        model: &Arc<InklingModel>,
        stream: &Arc<CudaStream>,
        rows: usize,
    ) -> Res<Self> {
        Self::build(model, stream, rows, true, &mut super::Carve::Own)
    }

    /// Steps of every width from `widest` down to one, `[widest - w]` the
    /// one of `w` rows, that run one at a time: every buffer of each is
    /// carved from one [`super::Arena`] sized for the widest. `windows` as
    /// [`Self::with_windows`].
    ///
    /// What a step writes — its logits and features, and with windows the
    /// convolution inputs [`Self::commit`] reads — is overwritten by the
    /// next step of the family to run, of whatever width, so it must be
    /// read, and a windowed step committed, before then. A server does.
    pub fn family(
        model: &Arc<InklingModel>,
        stream: &Arc<CudaStream>,
        widest: usize,
        windows: bool,
    ) -> Res<Vec<Self>> {
        let widths: Vec<usize> = (1..=widest).rev().collect();
        super::family(stream, &widths, |rows, carve, _: Option<&Self>| {
            Self::build(model, stream, rows, windows, carve)
        })
    }

    fn build(
        model: &Arc<InklingModel>,
        stream: &Arc<CudaStream>,
        rows: usize,
        windows: bool,
        carve: &mut super::Carve<'_>,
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
    /// [`super::InklingPass::log_routes`].
    pub fn log_routes(&mut self) {
        self.route_log = Some(Vec::new());
    }

    /// What [`Self::log_routes`] has recorded.
    pub fn routes(&self) -> &[i32] {
        self.route_log.as_deref().unwrap_or(&[])
    }

    /// Start timing stages; see [`super::InklingPass::enable_profiling`].
    pub fn enable_profiling(&mut self) {
        self.profile = Some(super::Profile::start());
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

    fn mark(&mut self, stream: &Arc<CudaStream>, stage: &'static str) -> Res {
        match self.profile.as_mut() {
            Some(p) => p.mark(stream, stage),
            None => Ok(()),
        }
    }

    /// The final normalized hidden states of the last step, `[rows][n]`.
    pub fn hidden(&self) -> &CudaSlice<f32> {
        &self.final_norm
    }

    /// The hidden states of the last step the model was told to keep
    /// (`InklingModel::keep_features`), `[taps][rows][n]`, a row a step
    /// row.
    pub fn features(&self) -> Option<&CudaSlice<f32>> {
        self.features.as_deref()
    }

    /// The logits [`Self::logits`] last computed, `[rows][vocab]`.
    pub fn head_logits(&self) -> &CudaSlice<f32> {
        &self.head_logits
    }

    #[allow(clippy::too_many_lines)]
    fn layer(
        &mut self,
        stream: &Arc<CudaStream>,
        slot: usize,
        layer_index: usize,
        live: &mut usize,
        messages: Option<usize>,
    ) -> Res {
        let model = self.model.clone();
        let layer = &model.layers[layer_index];
        let d = &layer.decode;
        let c = &model.config;
        let kc = &model.k;
        let n = c.hidden_size as usize;
        let rows = self.rows;
        let (heads, kv_heads, dim) = (
            c.attention.q_heads as usize,
            c.attention.kv_heads as usize,
            c.attention.head_dim as usize,
        );
        let taps = kc.conv_taps as usize;
        let rank = kc.gate_rank as usize;
        let eps = f32::from_bits(kc.rms_eps_bits);
        let moe = c.moe().expect("routed experts");
        let (experts, topk, ff) = (
            moe.num_experts as usize,
            moe.experts_per_token as usize,
            moe.expert_intermediate as usize,
        );
        let ptrs = unsafe {
            subslice(
                stream,
                &self.ptrs,
                slot * rows * DEC_ROW_POINTERS,
                rows * DEC_ROW_POINTERS,
            )
        };
        // This layer's loop messages, `[4][rows][n]` of the pass's set.
        let msgs = messages
            .map(|g| unsafe { subslice(stream, &self.messages, g * 4 * rows * n, 4 * rows * n) });
        let (ctrl_qkv, ctrl_ffn) = if msgs.is_some() {
            let missing = || bad("messages outside the loop");
            (
                Some(d.ctrl_qkv.as_ref().ok_or_else(missing)?),
                Some(d.ctrl_ffn.as_ref().ok_or_else(missing)?),
            )
        } else {
            (None, None)
        };

        let distinct = model.dec.inputs(
            stream,
            &self.h,
            &self.blocks,
            layer
                .attn_query
                .as_ref()
                .map(|q| (q, if layer.sliding { 1 } else { 3 })),
            ctrl_qkv.and(msgs.as_deref()),
            &d.norms,
            &mut self.work,
            &mut self.inputs_h,
            &mut self.inv,
            n,
            *live,
            eps,
            rows,
        )?;
        self.mark(stream, "attn inputs: mix, norm")?;
        if let Some(w) = ctrl_qkv {
            model.dec.control(
                stream,
                &mut self.work,
                msgs.as_deref().expect("messages with the controllers"),
                control(w, rank),
                &d.norms,
                &mut self.inputs_h,
                &self.inv,
                &mut self.gate,
                n,
                3,
                eps,
                false,
                rows,
            )?;
        }
        self.mark(stream, "attn inputs: controllers")?;
        // One input: every projection reads plane 0.
        let ldo = d.offsets.ldo as usize;
        if let Some(p) = &d.q8 {
            let (b1, b2) = if distinct == 1 {
                (p.rows, p.rows)
            } else {
                (p.b1, p.b2)
            };
            model.dg.dense(
                stream,
                if p.records {
                    HalfWeight::Q8Records {
                        q: &p.q,
                        scales: &p.scales,
                    }
                } else {
                    HalfWeight::Q8_0 {
                        q: &p.q,
                        scales: &p.scales,
                    }
                },
                &self.inputs_h,
                &mut self.proj,
                p.rows,
                n,
                rows,
                ldo,
                rows,
                b1,
                b2,
            )?;
        }
        if let Some(p) = &d.bf16 {
            let (b1, b2) = if distinct == 1 {
                (p.rows, p.rows)
            } else {
                (p.b1, p.b2)
            };
            let base = d.q8.as_ref().map_or(0, |q| q.rows);
            let mut out = unsafe { subslice(stream, &self.proj, base, rows * ldo - base) };
            model.dg.dense(
                stream,
                HalfWeight::Bf16 {
                    bytes: &p.bytes,
                    exponent: p.exponent,
                },
                &self.inputs_h,
                &mut out,
                p.rows,
                n,
                rows,
                ldo,
                rows,
                b1,
                b2,
            )?;
        }

        self.mark(stream, "projection packs")?;
        // A q8_0 slot's rows are written in binary16 to the stage - row 0
        // of the place each row's write entry names, hence the one-row
        // "ring" - and quantized into the cache from there.
        let q8 = self.q8[slot];
        let ptrs_w = unsafe {
            subslice(
                stream,
                if q8 { &self.ptrs_w } else { &self.ptrs },
                slot * rows * DEC_ROW_POINTERS,
                rows * DEC_ROW_POINTERS,
            )
        };
        model.dec.kv(
            stream,
            &self.proj,
            &ptrs_w,
            &self.d_pos,
            &layer.k_conv,
            &layer.v_conv,
            d.offsets,
            kv_heads,
            dim,
            taps,
            f32::from_bits(kc.qk_clip_bits),
            eps,
            if q8 { Some(1) } else { self.rings[slot] },
            Self::window(self.windows.as_ref(), stream, slot, rows, model.kv_width()).as_ref(),
            rows,
        )?;
        if q8 {
            for (which, stage) in [&self.k_stage, &self.v_stage].into_iter().enumerate() {
                model.dec.kv_q8(
                    stream,
                    stage,
                    &ptrs,
                    &self.d_pos,
                    which,
                    kv_heads,
                    self.rings[slot],
                    rows,
                )?;
            }
        }
        self.mark(stream, "keys and values")?;
        let (window, extent) = if layer.sliding {
            (kc.sliding_window as usize, kc.sliding_window as usize)
        } else {
            (0, kc.relative_extent as usize)
        };
        model.dec.attn(
            stream,
            &self.proj,
            &ptrs,
            &self.d_pos,
            &layer.q_clip,
            &layer.rel_clip,
            &layer.rel_bias,
            &mut self.attn_part,
            &mut self.gated_h,
            d.offsets,
            heads,
            kv_heads,
            dim,
            kc.relative_length as usize,
            window,
            extent,
            f32::from_bits(kc.qk_clip_bits),
            f32::from_bits(kc.relative_clip_bits),
            (!layer.sliding).then(|| {
                (
                    f32::from_bits(kc.log_scale_alpha_bits),
                    kc.log_scale_floor as f32,
                )
            }),
            self.rings[slot],
            rows,
            q8,
            (!self.host_packs.is_empty()).then(|| (&*self.packs, self.host_packs.len() / 2)),
        )?;
        self.mark(stream, "attention")?;
        let whole = layer.o.rows.next_multiple_of(DG_BLOCK_ROWS);
        model.dg.dense(
            stream,
            dense_half(&layer.o.w),
            &self.gated_h,
            &mut self.o_raw,
            layer.o.rows,
            layer.o.k,
            rows,
            n,
            rows,
            whole,
            whole,
        )?;

        self.mark(stream, "output projection")?;
        let opens = (layer_index as u32).is_multiple_of(kc.res_block);
        let gate_up_nv = matches!(layer.gate_up.w, ExpertStack::Nvfp4 { .. });
        let down_nv = matches!(layer.down.w, ExpertStack::Nvfp4 { .. });
        let msg = ctrl_ffn
            .and(msgs.as_deref())
            .map(|m| unsafe { subslice(stream, m, 3 * rows * n, rows * n) });
        model.dec.ffn_in(
            stream,
            &self.o_raw,
            &self.h,
            &layer.attn_conv,
            &ptrs,
            &mut self.blocks,
            &layer.ffn_query,
            msg.as_deref(),
            &layer.ffn_norm,
            &mut self.ffn_inp,
            &mut self.x_work,
            &mut self.x_h,
            &mut self.inv,
            n,
            *live,
            opens,
            taps,
            gate_up_nv,
            eps,
            Self::window(self.windows.as_ref(), stream, slot, rows, model.kv_width()).as_ref(),
            rows,
        )?;
        self.mark(stream, "ffn input: conv, mix, norm")?;
        if let (Some(w), Some(msg)) = (ctrl_ffn, msg.as_deref()) {
            model.dec.control(
                stream,
                &mut self.x_work,
                msg,
                control(w, rank),
                &layer.ffn_norm,
                &mut self.x_h,
                &self.inv,
                &mut self.gate,
                n,
                1,
                eps,
                gate_up_nv,
                rows,
            )?;
        }
        self.mark(stream, "ffn input: controller")?;
        model.dec.route(
            stream,
            &self.x_work,
            &layer.router,
            &layer.route_bias,
            &mut self.route_logits,
            &mut self.ids,
            &mut self.route_weights,
            n,
            experts,
            topk,
            f32::from_bits(kc.expert_weights_scale_bits),
            rows,
        )?;
        *live += usize::from(opens);

        self.mark(stream, "routing")?;
        if let Some(log) = self.route_log.as_mut() {
            log.extend(Cuda::download(stream, &self.ids)?);
        }
        let pairs = rows * topk;
        let (w, escale) = stack_of(&layer.gate_up);
        model.dg.gate_up(
            stream,
            w,
            experts,
            &self.ids,
            escale,
            &self.x_h,
            &mut self.hidden_h,
            2 * ff,
            n,
            pairs,
            topk,
            down_nv,
            f32::from_bits(kc.situ_beta_bits),
            f32::from_bits(kc.situ_linear_beta_bits),
        )?;
        self.mark(stream, "expert gate/up")?;
        let (w, escale) = stack_of(&layer.down);
        model.dg.down(
            stream,
            w,
            experts,
            &self.ids,
            escale,
            &self.hidden_h,
            &self.route_weights,
            &mut self.partial,
            n,
            ff,
            pairs,
        )?;
        self.mark(stream, "expert down")?;
        model.dec.ffn_out(
            stream,
            &self.partial,
            &self.ffn_inp,
            &layer.ffn_conv,
            &ptrs,
            &mut self.h,
            n,
            topk,
            taps,
            Self::window(self.windows.as_ref(), stream, slot, rows, model.kv_width()).as_ref(),
            rows,
        )?;
        self.mark(stream, "layer tail")?;
        Ok(())
    }

    /// Advance every sequence by one token and leave the final normalized
    /// hidden states in [`Self::hidden`].
    pub fn step(
        &mut self,
        stream: &Arc<CudaStream>,
        states: &mut [&mut InklingState],
        tokens: &[i32],
    ) -> Res {
        if let Some(w) = self.windows.as_mut() {
            w.lens.clear();
        }
        self.run(stream, states, None, tokens)?;
        for state in states.iter_mut() {
            state.position += 1;
        }
        Ok(())
    }

    /// Run `lens[i]` consecutive positions of sequence `i` in one step:
    /// its next token and the tokens drafted after it, `tokens` holding
    /// them sequence by sequence. Every row is computed as a step of its
    /// own would compute it. No sequence advances until [`Self::commit`]
    /// says how many of its rows are kept; keys and values the rows wrote
    /// past that are overwritten before anything reads them.
    pub fn step_windows(
        &mut self,
        stream: &Arc<CudaStream>,
        states: &mut [&mut InklingState],
        lens: &[usize],
        tokens: &[i32],
    ) -> Res {
        if self.windows.is_none() {
            return Err(bad("this step was not built for windows"));
        }
        if lens.len() != states.len() || lens.contains(&0) {
            return Err(bad("a window holds at least one row of its sequence"));
        }
        self.run(stream, states, Some(lens), tokens)?;
        let w = self.windows.as_mut().expect("checked above");
        w.lens.clear();
        w.lens.extend_from_slice(lens);
        Ok(())
    }

    /// After [`Self::step_windows`]: sequence `i` keeps its first `keep[i]`
    /// rows (at least one) and advances by that many positions.
    pub fn commit(
        &mut self,
        stream: &Arc<CudaStream>,
        states: &mut [&mut InklingState],
        keep: &[usize],
    ) -> Res {
        let model = self.model.clone();
        let rows = self.rows;
        let Some(w) = self.windows.as_mut() else {
            return Err(bad("this step was not built for windows"));
        };
        if w.lens.is_empty() || keep.len() != w.lens.len() || states.len() != w.lens.len() {
            return Err(bad(
                "commit follows a step of windows, one count a sequence",
            ));
        }
        w.host_keep.fill(0);
        let mut row = 0;
        for (kept, len) in keep.iter().zip(&w.lens) {
            if *kept == 0 || kept > len {
                return Err(bad("a window keeps between one and all of its rows"));
            }
            w.host_keep[row] = *kept as i32;
            row += len;
        }
        Cuda::copy_from_host(stream, &w.host_keep, &mut w.keep, 0)?;
        model.dec.commit(
            stream,
            &self.ptrs,
            &w.save,
            &w.keep,
            model.kv_width(),
            model.config.hidden_size as usize,
            model.k.conv_taps as usize,
            model.slots(),
            rows,
        )?;
        for (state, kept) in states.iter_mut().zip(keep) {
            state.position += kept;
        }
        w.lens.clear();
        Ok(())
    }

    /// The window arguments of one layer application's kernels, when the
    /// step in flight holds windows.
    fn window<'a>(
        windows: Option<&'a Windows>,
        stream: &Arc<CudaStream>,
        slot: usize,
        rows: usize,
        kv: usize,
    ) -> Option<DecodeWindow<'a>> {
        let w = windows.filter(|w| !w.lens.is_empty())?;
        let plane = (slot * rows * w.width * size_of::<f32>()) as u64;
        Some(DecodeWindow {
            offsets: &w.offsets,
            save: Cuda::address(&w.save, stream).raw() + plane,
            width: w.width,
            kv,
        })
    }

    /// One step over `self.rows` rows: a row a sequence, or with `lens` that
    /// many consecutive rows of each. Positions are left where they were.
    fn run(
        &mut self,
        stream: &Arc<CudaStream>,
        states: &mut [&mut InklingState],
        lens: Option<&[usize]>,
        tokens: &[i32],
    ) -> Res {
        let model = self.model.clone();
        let c = &model.config;
        let kc = &model.k;
        let n = c.hidden_size as usize;
        let rows = self.rows;
        let plane = rows * n;
        let total: usize = lens.map_or(states.len(), |lens| lens.iter().sum());
        if tokens.len() != rows || total != rows {
            return Err(bad(format!("the step holds exactly {rows} rows")));
        }
        if tokens.iter().any(|t| *t < 0 || *t as u32 >= c.vocab_size) {
            return Err(bad("a token id is outside the vocabulary"));
        }
        let slots = model.slots();
        let kv_width = model.kv_width();
        let mut row = 0;
        for (index, state) in states.iter().enumerate() {
            let len = lens.map_or(1, |lens| lens[index]);
            if state.position + len > state.capacity {
                return Err(bad("a sequence would outgrow its cache"));
            }
            if len > state.max_pass_rows {
                return Err(bad(
                    "a window is wider than the sequence's ring caches allow",
                ));
            }
            for offset in 0..len {
                self.host_pos[row] = (state.position + offset) as i32;
                if let Some(w) = self.windows.as_mut() {
                    w.host_offsets[row] = offset as i32;
                }
                for (slot, s) in state.slots.iter().enumerate() {
                    // One launch covers every row, so the rows must agree on
                    // where a position lives.
                    if row == 0 {
                        self.rings[slot] = s.ring;
                        self.q8[slot] = s.q8;
                    } else if self.rings[slot] != s.ring || self.q8[slot] != s.q8 {
                        return Err(bad(
                            "sequences in one step were built with different caches",
                        ));
                    }
                    let at = (slot * rows + row) * DEC_ROW_POINTERS;
                    self.host_ptrs[at] = Cuda::address(&s.k, stream).raw();
                    self.host_ptrs[at + 1] = Cuda::address(&s.v, stream).raw();
                    self.host_ptrs[at + 2] = Cuda::address(&s.k_carry, stream).raw();
                    self.host_ptrs[at + 3] = Cuda::address(&s.v_carry, stream).raw();
                    self.host_ptrs[at + 4] = Cuda::address(&s.attn_carry, stream).raw();
                    self.host_ptrs[at + 5] = Cuda::address(&s.ffn_carry, stream).raw();
                    if s.q8 {
                        let stage = (row * kv_width * size_of::<u16>()) as u64;
                        self.host_ptrs_w[at] = Cuda::address(&self.k_stage, stream).raw() + stage;
                        self.host_ptrs_w[at + 1] =
                            Cuda::address(&self.v_stage, stream).raw() + stage;
                        self.host_ptrs_w[at + 2..at + 6]
                            .copy_from_slice(&self.host_ptrs[at + 2..at + 6]);
                    }
                }
                row += 1;
            }
        }
        debug_assert_eq!(self.host_ptrs.len(), slots * rows * DEC_ROW_POINTERS);
        // A window's rows read one cache: a full layer walks it once for
        // as many of them as a walk has queries to spare.
        self.host_packs.clear();
        let attention = &c.attention;
        let cap = model.dec.rows_a_pack(
            attention.q_heads as usize,
            attention.kv_heads as usize,
            attention.head_dim as usize,
            model.k.relative_length as usize,
        );
        if let Some(lens) = lens.filter(|lens| cap > 1 && lens.iter().any(|len| *len > 1)) {
            let mut row = 0;
            for (state, &len) in states.iter().zip(lens) {
                let mut at = 0;
                while at < len {
                    let keys = llmcuda_cuda::kernels::inkling::InklingDecodeKernels::full_span_keys(
                        state.position + at,
                    );
                    let mut count = 1;
                    while at + count < len
                        && count < cap
                        && llmcuda_cuda::kernels::inkling::InklingDecodeKernels::full_span_keys(
                            state.position + at + count,
                        ) == keys
                    {
                        count += 1;
                    }
                    self.host_packs.extend([(row + at) as i32, count as i32]);
                    at += count;
                }
                row += len;
            }
            Cuda::copy_from_host(stream, &self.host_packs, &mut self.packs, 0)?;
        }
        if let Some(w) = self.windows.as_mut() {
            // Marks the step in flight as one of windows for `layer`.
            w.lens.clear();
            if let Some(lens) = lens {
                w.lens.extend_from_slice(lens);
                Cuda::copy_from_host(stream, &w.host_offsets, &mut w.offsets, 0)?;
            }
        }
        if let Some(p) = self.profile.as_mut() {
            p.restart(stream)?;
        }
        Cuda::copy_from_host(stream, &self.host_ptrs, &mut self.ptrs, 0)?;
        if self.q8.iter().any(|q| *q) {
            Cuda::copy_from_host(stream, &self.host_ptrs_w, &mut self.ptrs_w, 0)?;
        }
        Cuda::copy_from_host(stream, &self.host_pos, &mut self.d_pos, 0)?;
        Cuda::copy_from_host(stream, tokens, &mut self.d_tokens, 0)?;
        model.embed(
            stream,
            tokens,
            &self.d_tokens,
            &mut self.embedded,
            &mut self.host_embd,
        )?;
        let eps = f32::from_bits(kc.rms_eps_bits);
        model.ops.rms_norm(
            stream,
            &self.embedded,
            &model.tok_norm,
            &mut self.h,
            rows,
            n,
            eps,
        )?;

        self.mark(stream, "embed")?;
        let layers = c.num_layers as usize;
        let (start, end) = (kc.loop_start as usize, kc.loop_end as usize);
        let mut live = 0usize;
        let mut visit = 0usize;
        for layer in 0..start {
            model.keep_feature(stream, visit, &self.h, self.features.as_deref_mut())?;
            visit += 1;
            self.layer(stream, layer, layer, &mut live, None)?;
        }
        Cuda::copy_all(stream, &self.h, &mut self.prelude)?;
        let prelude_live = live;
        for layer in start..end {
            model.keep_feature(stream, visit, &self.h, self.features.as_deref_mut())?;
            visit += 1;
            self.layer(stream, layer, layer, &mut live, None)?;
        }
        for pass in 1..kc.loop_count as usize {
            let banked = live - prelude_live - 1;
            {
                let src = unsafe {
                    subslice(
                        stream,
                        &self.blocks,
                        (prelude_live + 1) * plane,
                        banked * plane,
                    )
                };
                let mut dst = unsafe { subslice(stream, &self.bank, 0, banked * plane) };
                Cuda::copy_all(stream, &*src, &mut *dst)?;
                let mut out = unsafe { subslice(stream, &self.bank, banked * plane, plane) };
                Cuda::copy_all(stream, &self.h, &mut *out)?;
            }
            Cuda::copy_all(stream, &self.prelude, &mut self.h)?;
            live = prelude_live;
            // The bank is the pass's whole input, so every layer's messages
            // are known before the first of them runs: one launch.
            model.kernels.mix_groups(
                stream,
                &self.bank,
                &model.loop_msg_queries,
                &mut self.messages,
                n,
                banked + 1,
                4,
                rows,
                end - start,
            )?;
            self.mark(stream, "loop messages")?;
            for layer in start..end {
                let slot = layers + (pass - 1) * (end - start) + (layer - start);
                model.keep_feature(stream, visit, &self.h, self.features.as_deref_mut())?;
                visit += 1;
                self.layer(stream, slot, layer, &mut live, Some(layer - start))?;
            }
        }
        for layer in end..layers {
            model.keep_feature(stream, visit, &self.h, self.features.as_deref_mut())?;
            visit += 1;
            self.layer(stream, layer, layer, &mut live, None)?;
        }

        {
            let mut top = unsafe { subslice(stream, &self.blocks, live * plane, plane) };
            Cuda::copy_all(stream, &self.h, &mut *top)?;
        }
        model.kernels.mix(
            stream,
            &self.blocks,
            &model.out_query,
            &mut self.x_mix,
            n,
            live + 1,
            1,
            rows,
        )?;
        model.ops.rms_norm(
            stream,
            &self.x_mix,
            &model.out_norm,
            &mut self.final_norm,
            rows,
            n,
            eps,
        )?;
        model.keep_feature(
            stream,
            visit,
            &self.final_norm,
            self.features.as_deref_mut(),
        )?;
        self.mark(stream, "output mix and norm")?;
        Ok(())
    }

    /// Logits of every row of the last step over the real vocabulary,
    /// soft-capped, into [`Self::head_logits`].
    pub fn logits(&mut self, stream: &Arc<CudaStream>) -> Res {
        let model = self.model.clone();
        let n = model.config.hidden_size as usize;
        let vocab = model.config.vocab_size as usize;
        let rows = self.rows;
        model
            .hg
            .to_half(stream, &self.final_norm, &mut self.final_h, rows * n)?;
        let whole = vocab.next_multiple_of(DG_BLOCK_ROWS);
        model.dg.dense(
            stream,
            dense_half(&model.head.w),
            &self.final_h,
            &mut self.head_logits,
            vocab,
            n,
            rows,
            vocab,
            rows,
            whole,
            whole,
        )?;
        let cap = f32::from_bits(model.k.softcap_bits);
        if cap != 0.0 {
            model
                .kernels
                .softcap(stream, &mut self.head_logits, rows * vocab, cap)?;
        }
        self.mark(stream, "head")?;
        Ok(())
    }
}
