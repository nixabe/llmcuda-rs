//! Per-stream MoE scratch buffers and the shared expert's int8 repack.

use super::*;

/// Which half of the MoE path a [`MoeBuffers`] was allocated for.
///
/// The dense `qwen35` FFN runs on [`MoeKernels::shared_expert`] and
/// [`MoeKernels::shared_expert_mma`] — the same computation the shared expert
/// is, at 34x the intermediate width — and touches none of the routing,
/// sorting, or dispatch buffers. Allocating them anyway would cost about
/// 445 MiB per worker at a 4,096-token prefill and 17,408-wide FFN, for
/// tables no launch would ever read.
///
/// So the scope is recorded rather than assumed, and the routed entry points
/// reject a shared-only set by name. A zero-length `sorted_token_ids` handed
/// to `moe_align_block_size` would not fail; it would silently dispatch
/// nothing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BufferScope {
    /// Every buffer: routing, dispatch, the routed GEMM, and the shared
    /// expert.
    Routed,
    /// The shared-expert path only.
    SharedOnly,
}

/// Every buffer the MoE path touches, allocated once.
///
/// Nothing here is sized by a per-step value. `valid_tokens` is the device
/// scalar the kernels gate on, and `num_tokens_post_pad` is the
/// data-dependent size the dispatch kernel produces — held in device memory
/// so no launch shape ever has to wait for it.
pub struct MoeBuffers {
    /// Which half of the path this set was allocated for.
    pub(super) scope: BufferScope,
    pub(super) topk_ids: CudaSlice<i32>,
    pub(super) topk_weights: CudaSlice<f32>,
    pub(super) sorted_token_ids: CudaSlice<i32>,
    pub(super) expert_ids: CudaSlice<i32>,
    /// Live-row count for each `block_size`-wide dispatch bucket, written
    /// alongside `expert_ids` by `moe_align_block_size`.
    ///
    /// No expert kernel reads it. It is the observable form of the dispatch
    /// kernel's collision handling, which `moe_differential.rs` asserts on
    /// directly.
    pub(super) bucket_live: CudaSlice<i32>,
    /// Per-expert selection counts, handed from the dispatch kernel's
    /// counting pass to its scatter pass. Device-side only: no host ever
    /// reads it, which is what lets the two passes be separate launches
    /// without breaking graph capture.
    pub(super) expert_counts: CudaSlice<i32>,
    pub(super) num_tokens_post_pad: CudaSlice<i32>,
    pub(super) valid_tokens: CudaSlice<i32>,
    /// What `valid_tokens` was last set to. See
    /// [`MoeKernels::set_valid_tokens`].
    pub(super) valid_published: i32,
    pub(super) inter: CudaSlice<f32>,
    pub(super) partial: CudaSlice<f32>,
    pub(super) shared_inter: CudaSlice<f32>,
    /// This step's activations quantized to int8, and one scale per 32.
    ///
    /// Quantized **once per layer**, not once per block: `grid.x` is
    /// `intermediate / 64`, so every block that shares a dispatch block would
    /// otherwise redo the same sweep, and the redundant fp32 reads would cost
    /// more traffic than the weights the kernel exists to stream.
    /// A narrow pass's activations as 22-bit integers, for the integer K-quant
    /// kernels (`moe_kq`): the layer's input a token, and `inter` a slot.
    pub(super) kq_x: Option<KqActivations>,
    pub(super) kq_inter: Option<KqActivations>,
    pub(super) xq: CudaSlice<i8>,
    pub(super) xq_scales: CudaSlice<f32>,
    /// `xq_scales[b]` times the sum of block `b`'s int8: what a K-quant's
    /// per-sub-block minimum contracts against. See [`super::super::moe_kq`].
    pub(super) xq_sums: CudaSlice<f32>,
    /// The gate/up output quantized to int8 for the down projection.
    ///
    /// One row per dispatch *slot*, not per token: the down projection
    /// contracts a slot's own intermediate vector, and padding slots are
    /// staged as zero rather than read.
    pub(super) iq: CudaSlice<i8>,
    pub(super) iq_scales: CudaSlice<f32>,
    /// As `xq_sums`, of `iq`.
    pub(super) iq_sums: CudaSlice<f32>,
    /// FP16 activation and intermediate staging for `moe_kq`'s fp16
    /// tensor-core path (zero-length for narrow/decode and shared-only passes).
    pub(super) xh: CudaSlice<u16>,
    /// Whether `xh` already holds the next routed pass's input. See
    /// [`Self::stage_input`].
    pub(super) input_staged: bool,
    pub(super) ih: CudaSlice<u16>,
    /// The shared expert's gate projection, held until `up` is ready to be
    /// combined with it. The fp32 kernel needs no such buffer because it
    /// computes both halves in one block and fuses the SwiGLU inline.
    pub(super) shared_gate_out: CudaSlice<f32>,
    /// `silu(gate) * up`, its own buffer rather than either operand's so the
    /// SwiGLU kernel's three pointers can stay `__restrict__`.
    pub(super) shared_swiglu: CudaSlice<f32>,
    /// The shared expert's SwiGLU output quantized for its down projection.
    pub(super) siq: CudaSlice<i8>,
    pub(super) siq_scales: CudaSlice<f32>,
}

impl MoeBuffers {
    /// Which half of the path this set was allocated for.
    pub fn scope(&self) -> BufferScope {
        self.scope
    }

    pub(super) fn require_routed(&self, entry: &'static str) -> Result<(), MoeError> {
        match self.scope {
            BufferScope::Routed => Ok(()),
            BufferScope::SharedOnly => Err(MoeError::SharedOnlyBuffers { entry }),
        }
    }

    /// Selected expert ids, `[max_tokens][experts_per_token]`.
    pub fn topk_ids(&self) -> &CudaSlice<i32> {
        &self.topk_ids
    }

    /// Renormalized routing weights, same layout as [`Self::topk_ids`], and
    /// indexed by the flat `(token, k)` id the dispatch tables carry.
    pub fn topk_weights(&self) -> &CudaSlice<f32> {
        &self.topk_weights
    }

    /// Flat `(token, k)` ids grouped by expert and padded to `block_size`.
    pub fn sorted_token_ids(&self) -> &CudaSlice<i32> {
        &self.sorted_token_ids
    }

    /// Expert owning each `block_size`-sized run, or `-1` for inactive.
    pub fn expert_ids(&self) -> &CudaSlice<i32> {
        &self.expert_ids
    }

    /// Live-row count for each `block_size`-sized run. See the field's own
    /// comment.
    pub fn bucket_live(&self) -> &CudaSlice<i32> {
        &self.bucket_live
    }

    /// The single-element device scalar holding `num_tokens_post_pad`.
    pub fn num_tokens_post_pad(&self) -> &CudaSlice<i32> {
        &self.num_tokens_post_pad
    }

    /// The single-element device scalar holding this step's token count.
    pub fn valid_tokens(&self) -> &CudaSlice<i32> {
        &self.valid_tokens
    }

    /// The per-`(token, k)` routed contributions, `[max_flat_pairs][hidden]`,
    /// already scaled by their routing weight.
    ///
    /// What [`MoeKernels::grouped_forward_partial`] leaves behind, for a
    /// caller that sums them itself. Slot `(t, k)` starts at
    /// `(t * experts_per_token + k) * hidden`; summing ascending in `k` is
    /// what reproduces the reference's order.
    pub fn partial(&self) -> &CudaSlice<f32> {
        &self.partial
    }

    /// Where the producer of the next routed pass's input writes it in fp16,
    /// `[max_tokens][hidden]`, to save that pass the conversion: taking this
    /// is a promise to. `None` where the wide fp16 kernels do not run.
    pub fn stage_input(&mut self) -> Option<&mut CudaSlice<u16>> {
        if self.xh.is_empty() {
            return None;
        }
        self.input_staged = true;
        Some(&mut self.xh)
    }

    /// Take back a [`Self::stage_input`] no pass has read.
    pub fn unstage_input(&mut self) {
        self.input_staged = false;
    }

    /// The shared expert's activated intermediate, `[max_tokens]
    /// [intermediate]`, between its gate/up and down projections.
    pub fn shared_inter(&self) -> &CudaSlice<f32> {
        &self.shared_inter
    }

    /// Total device bytes held.
    ///
    /// Every allocation, including the int8 staging buffers: noise at the
    /// MoE model's 512-wide expert, but at the dense model's 17,408-wide FFN
    /// `siq` and `iq` alone are 143 MiB at a 4,096-token prefill.
    pub fn bytes(&self) -> usize {
        (self.topk_ids.len()
            + self.sorted_token_ids.len()
            + self.expert_ids.len()
            + self.bucket_live.len()
            + self.expert_counts.len()
            + self.num_tokens_post_pad.len()
            + self.valid_tokens.len())
            * size_of::<i32>()
            + (self.topk_weights.len()
                + self.inter.len()
                + self.partial.len()
                + self.shared_inter.len()
                + self.xq_scales.len()
                + self.iq_scales.len()
                + self.shared_gate_out.len()
                + self.shared_swiglu.len()
                + self.siq_scales.len())
                * size_of::<f32>()
            + self.kq_x.as_ref().map_or(0, KqActivations::bytes)
            + self.kq_inter.as_ref().map_or(0, KqActivations::bytes)
            + (self.xh.len() + self.ih.len()) * size_of::<u16>()
            + self.xq.len()
            + self.iq.len()
            + self.siq.len()
    }
}

/// One layer's shared expert repacked for the integer tensor cores.
///
/// About 3.4 MB per layer — three `intermediate * hidden` matrices as int8
/// plus one fp16 scale per 32, against the Q8_0 the block already holds.
/// Trivial beside the 692 MB of routed experts, which is why this one gets a
/// repack where those get shared-memory staging: a second copy of the routed
/// stacks would not fit beside the model, and a second copy of this one is
/// noise.
///
/// **The scales stay at the width the file stores them in.** Widening them to
/// fp32 is free of rounding and free of benefit — a Q8_0 block's scale *is* an
/// fp16 — and it costs 1.125 bytes an element against 1.0625. On the routed
/// model that is 0.1 MB in a layer of 725 and nobody would notice; on
/// `qwen35`, where this same struct holds a 17,408-wide dense FFN and the
/// decode step is a streaming problem, it was 1.01 GiB of every token read.
/// See [`MmaKernels::repack_q8_0_half`].
pub struct SharedExpertInt8 {
    pub(super) gate_q: CudaSlice<i8>,
    pub(super) gate_s: CudaSlice<u16>,
    pub(super) up_q: CudaSlice<i8>,
    pub(super) up_s: CudaSlice<u16>,
    pub(super) down_q: CudaSlice<i8>,
    pub(super) down_s: CudaSlice<u16>,
}

impl SharedExpertInt8 {
    /// Repack all three matrices. `elements` is `intermediate * hidden`, the
    /// same for each — `down` is the transpose of the other two, not a
    /// different size.
    pub fn repack(
        ctx: &Arc<CudaContext>,
        stream: &Arc<CudaStream>,
        gate: QuantTensor<'_>,
        up: QuantTensor<'_>,
        down: QuantTensor<'_>,
        elements: usize,
    ) -> Result<Self, MoeError> {
        for (which, t) in [("gate", gate), ("up", up), ("down", down)] {
            if t.quant != ExpertQuant::Q8_0 {
                return Err(MoeError::UnsupportedGeometry {
                    geometry: Box::new(MoeGeometry::qwen3_6(16, 1)),
                    reason: match which {
                        "gate" => "shared gate is not Q8_0",
                        "up" => "shared up is not Q8_0",
                        _ => "shared down is not Q8_0",
                    },
                });
            }
        }
        let mma = MmaKernels::new(ctx).map_err(MoeError::Mma)?;
        // The source is already resident — `QuantTensor` carries a device
        // slice — so this repacks in place on the card rather than round
        // tripping through the host.
        let one = |src: &CudaSlice<u8>| -> Result<(CudaSlice<i8>, CudaSlice<u16>), MoeError> {
            let mut q = Cuda::alloc_zeros::<i8>(stream, elements)?;
            let mut sc = Cuda::alloc_zeros::<u16>(stream, elements / 32)?;
            mma.repack_q8_0_half(stream, src, &mut q, &mut sc, elements)
                .map_err(MoeError::Mma)?;
            Ok((q, sc))
        };
        let (gate_q, gate_s) = one(gate.bytes)?;
        let (up_q, up_s) = one(up.bytes)?;
        let (down_q, down_s) = one(down.bytes)?;
        Ok(Self {
            gate_q,
            gate_s,
            up_q,
            up_s,
            down_q,
            down_s,
        })
    }

    /// The gate projection's quants and its per-32 scales.
    ///
    /// Exposed so a caller with its own kernel over this layout — the dense
    /// FFN's narrow-batch GEMV — can read it without going through
    /// [`MoeKernels::shared_expert_mma`], which is a GEMM and wastes 63/64 of
    /// its tile at one token.
    pub fn gate(&self) -> (&CudaSlice<i8>, &CudaSlice<u16>) {
        (&self.gate_q, &self.gate_s)
    }

    /// The up projection's quants and scales. See [`Self::gate`].
    pub fn up(&self) -> (&CudaSlice<i8>, &CudaSlice<u16>) {
        (&self.up_q, &self.up_s)
    }

    /// The down projection's quants and scales. See [`Self::gate`].
    pub fn down(&self) -> (&CudaSlice<i8>, &CudaSlice<u16>) {
        (&self.down_q, &self.down_s)
    }

    /// Device bytes held.
    pub fn bytes(&self) -> usize {
        self.gate_q.len()
            + self.up_q.len()
            + self.down_q.len()
            + (self.gate_s.len() + self.up_s.len() + self.down_s.len()) * size_of::<u16>()
    }
}
