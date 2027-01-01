//! The buffers a pass works in, sized for its rows.

use std::mem::ManuallyDrop;
use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaSlice, CudaStream};
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_cuda::kernels::attention::AttnDecodeScratch;
use llmcuda_model::K2Config;
use llmcuda_model::config::ModelConfig;

use super::error::AttentionBlockError;

/// Query rows below this run one at a time through the flash-decode split.
///
/// Sixteen because that is the widest speculative verify pass the serving
/// target builds — `(drafts + 1) * sequences`, four times three, with room —
/// and because the crossover is well above it: the row loop costs `t` decode
/// launches of about 13 us against the GQA-shared kernel's flat ~433 us, so
/// it stays ahead until roughly thirty rows. A real prefill chunk is 512 and
/// never takes this path.
pub(super) const ROW_DECODE_MAX_QUERY: usize = 16;

/// The per-pass buffers every Gated Attention layer needs, owned once.
///
/// These are pure scratch: each is written and consumed inside a single
/// layer's [`GatedAttentionBlock::forward`](super::block::GatedAttentionBlock::forward) and carries nothing across layers.
/// The ten layers run strictly in sequence, so one set serves all of them, and
/// holding one set instead of ten is the difference between 1.68 MB and
/// 0.17 MB of VRAM per token of context.
///
/// That is not a micro-optimization at this geometry. `q_dim` is 4,096 —
/// sixteen heads of 256 — and seven of these buffers are that wide, so a
/// private copy per layer would be the single largest consumer of per-token
/// memory in the engine, larger than the Gated DeltaNet block and the MoE
/// dispatch put together. `GdnBlock` is shared across its thirty layers the
/// same way.
pub struct AttnScratch {
    pub(super) tokens: usize,
    /// Whether a pass writes `out`. See [`Self::set_residual_sum`].
    pub(super) residual_sum: bool,
    pub(crate) normed: CudaSlice<f32>,
    pub(super) packed: CudaSlice<f32>,
    pub(crate) query: CudaSlice<f32>,
    pub(crate) gate: CudaSlice<f32>,
    pub(super) query_normed: CudaSlice<f32>,
    pub(crate) query_roped: CudaSlice<f32>,
    pub(crate) key: CudaSlice<f32>,
    pub(super) key_normed: CudaSlice<f32>,
    pub(crate) key_roped: CudaSlice<f32>,
    pub(crate) value: CudaSlice<f32>,
    pub(crate) pregate: CudaSlice<f32>,
    pub(super) gate_sigmoid: CudaSlice<f32>,
    pub(crate) gated: CudaSlice<f32>,
    pub(crate) projected: CudaSlice<f32>,
    /// Activations quantized once per contraction width and reused by every
    /// projection that shares it. Allocated on first use, then kept.
    pub(super) xq: Option<(CudaSlice<i8>, CudaSlice<f32>)>,
    /// The fp16 tensor-core operand, when [`Self::enable_half_gemm`] was
    /// called: a prefill-width pass then stages here instead of `xq`.
    pub(super) half: Option<crate::models::qwen35moe::block::half::HalfStage>,
    /// Per-slice partials for the flash-decoding path. Sized by the head
    /// geometry rather than by `tokens`, and used only at `n_query == 1`, but
    /// held here because this is the struct with a stream to allocate from and
    /// the one already shared by all ten attention layers.
    pub(crate) decode: Vec<AttnDecodeScratch>,
    /// One absolute position per row, for [`ROW_DECODE_MAX_QUERY`].
    pub(super) row_positions: CudaSlice<i32>,
    pub(crate) k2: Option<crate::models::k2_horizon::block::K2ValueScratch>,
}

/// An [`AttnScratch`] narrowed by [`AttnScratch::narrowed`].
pub(crate) struct NarrowedScratch<'a> {
    pub(super) sc: &'a mut AttnScratch,
    full: Option<FullScratch>,
}

/// The buffers a [`NarrowedScratch`] swapped out, to swap back.
struct FullScratch {
    pub(super) tokens: usize,
    f32s: [CudaSlice<f32>; 14],
    pub(super) row_positions: CudaSlice<i32>,
}

impl NarrowedScratch<'_> {
    /// The narrowed scratch.
    pub(crate) fn scratch(&mut self) -> &mut AttnScratch {
        self.sc
    }
}

impl Drop for NarrowedScratch<'_> {
    fn drop(&mut self) {
        let Some(full) = self.full.take() else { return };
        for (slot, original) in self.sc.token_buffers().into_iter().zip(full.f32s) {
            // The view does not own its memory: forgetting it is what keeps
            // the original allocation from being freed twice.
            std::mem::forget(std::mem::replace(slot, original));
        }
        std::mem::forget(std::mem::replace(
            &mut self.sc.row_positions,
            full.row_positions,
        ));
        self.sc.tokens = full.tokens;
    }
}

impl AttnScratch {
    /// Choose whether the blocks using this scratch leave their input plus
    /// their output in `out` (the default). Off, `out` is not written, for a
    /// caller whose residual is another sum of [`Self::projected`].
    pub fn set_residual_sum(&mut self, sum: bool) {
        self.residual_sum = sum;
    }

    /// Run the tensor-core-width projections of every block using this
    /// scratch on the fp16 tensor cores, bf16 tensors included. See
    /// [`crate::models::qwen35moe::block::half`].
    pub fn enable_half_gemm(
        &mut self,
        ctx: &Arc<CudaContext>,
        config: &ModelConfig,
    ) -> Result<(), AttentionBlockError> {
        let hidden = config.hidden_size as usize;
        let a = &config.attention;
        let q_dim = a.q_heads as usize * a.head_dim as usize;
        let kv_dim = a.kv_heads as usize * a.head_dim as usize;
        let stream = Cuda::default_stream(ctx);
        let mut half = crate::models::qwen35moe::block::half::HalfStage::new(ctx)?;
        for (n, k) in [(2 * q_dim, hidden), (kv_dim, hidden), (hidden, q_dim)] {
            half.reserve(&stream, self.tokens, n, k)?;
        }
        self.half = Some(half);
        Ok(())
    }

    /// Allocate for a fixed token count, once per [`crate::models::qwen35moe::forward::Forward`].
    pub fn new(
        stream: &Arc<CudaStream>,
        config: &ModelConfig,
        tokens: usize,
    ) -> Result<Self, AttentionBlockError> {
        let hidden = config.hidden_size as usize;
        let a = &config.attention;
        let q_dim = a.q_heads as usize * a.head_dim as usize;
        let kv_dim = a.kv_heads as usize * a.head_dim as usize;
        // K2-Horizon's mixer (`block::k2`) projects query and gate separately
        // and norms in place, so it never reads these four; at its 2048-token
        // pass they were 136 MiB.
        let gated_attention_only = |len: usize| {
            if config.has::<K2Config>() { 1 } else { len }
        };
        Ok(Self {
            k2: if config.has::<K2Config>() {
                Some(crate::models::k2_horizon::block::K2ValueScratch::new(
                    stream, config, tokens,
                )?)
            } else {
                None
            },
            tokens,
            normed: Cuda::alloc_zeros::<f32>(stream, tokens * hidden)?,
            packed: Cuda::alloc_zeros::<f32>(stream, gated_attention_only(tokens * 2 * q_dim))?,
            query: Cuda::alloc_zeros::<f32>(stream, tokens * q_dim)?,
            gate: Cuda::alloc_zeros::<f32>(stream, tokens * q_dim)?,
            query_normed: Cuda::alloc_zeros::<f32>(stream, gated_attention_only(tokens * q_dim))?,
            query_roped: Cuda::alloc_zeros::<f32>(stream, tokens * q_dim)?,
            key: Cuda::alloc_zeros::<f32>(stream, tokens * kv_dim)?,
            key_normed: Cuda::alloc_zeros::<f32>(stream, gated_attention_only(tokens * kv_dim))?,
            key_roped: Cuda::alloc_zeros::<f32>(stream, tokens * kv_dim)?,
            value: Cuda::alloc_zeros::<f32>(stream, tokens * kv_dim)?,
            pregate: Cuda::alloc_zeros::<f32>(stream, tokens * q_dim)?,
            gate_sigmoid: Cuda::alloc_zeros::<f32>(stream, gated_attention_only(tokens * q_dim))?,
            gated: Cuda::alloc_zeros::<f32>(stream, tokens * q_dim)?,
            projected: Cuda::alloc_zeros::<f32>(stream, tokens * hidden)?,
            xq: None,
            half: None,
            residual_sum: true,
            // Prefill uses only entry zero; batched decode needs one entry per
            // independent sequence. The engine serves three and the isolated
            // width sweep exercises up to eight.
            // Allocating one ~4.6 MiB split-K arena per prefill token made a
            // 2,048-row pass reserve roughly 9.5 GiB for scratch it never
            // indexed. Keep the fixed serving maximum instead.
            decode: (0..tokens.min(8))
                .map(|_| AttnDecodeScratch::new(stream, a.q_heads as usize, a.head_dim as usize))
                .collect::<Result<Vec<_>, _>>()?,
            row_positions: Cuda::alloc_zeros::<i32>(stream, tokens.max(1))?,
        })
    }

    /// The token count this scratch was sized for.
    pub fn tokens(&self) -> usize {
        self.tokens
    }

    /// Every buffer sized by the token count, in one fixed order.
    fn token_buffers(&mut self) -> [&mut CudaSlice<f32>; 14] {
        [
            &mut self.normed,
            &mut self.packed,
            &mut self.query,
            &mut self.gate,
            &mut self.query_normed,
            &mut self.query_roped,
            &mut self.key,
            &mut self.key_normed,
            &mut self.key_roped,
            &mut self.value,
            &mut self.pregate,
            &mut self.gate_sigmoid,
            &mut self.gated,
            &mut self.projected,
        ]
    }

    /// This scratch as if it had been built for `rows` tokens: every
    /// token-sized buffer is swapped for an exact-length view of its first
    /// `rows` rows until the guard drops, which swaps the full buffers back
    /// (on unwind too). Nothing is allocated or copied, and every length
    /// check that holds for a `rows`-token scratch holds here.
    ///
    /// The quantized-activation mirror (`xq`) is left alone, so a narrowed
    /// pass must stage through the fp16 operand (`half`) — which checks its
    /// buffers as lower bounds — or allocate a mirror of its own width.
    ///
    /// # Panics
    ///
    /// If `rows` is zero or more than [`Self::tokens`].
    pub(crate) fn narrowed(
        &mut self,
        stream: &Arc<CudaStream>,
        rows: usize,
    ) -> NarrowedScratch<'_> {
        let tokens = self.tokens;
        assert!(
            (1..=tokens).contains(&rows),
            "narrowing a {tokens}-token attention scratch to {rows} rows"
        );
        let view = |b: &CudaSlice<f32>| {
            let len = b.len() / tokens * rows;
            // SAFETY: `len <= b.len()`, and the view never outlives `b`: the
            // guard swaps `b` back in, and forgets the view, before it lets go
            // of `self`.
            ManuallyDrop::into_inner(unsafe {
                crate::device::cuda::viewslice::subslice(stream, b, 0, len)
            })
        };
        let f32s = self.token_buffers().map(|b| {
            let v = view(b);
            std::mem::replace(b, v)
        });
        // SAFETY: as above; `row_positions` holds `tokens.max(1) >= rows`
        // entries, one per row.
        let rows_view = ManuallyDrop::into_inner(unsafe {
            crate::device::cuda::viewslice::subslice(stream, &self.row_positions, 0, rows)
        });
        let row_positions = std::mem::replace(&mut self.row_positions, rows_view);
        self.tokens = rows;
        NarrowedScratch {
            sc: self,
            full: Some(FullScratch {
                tokens,
                f32s,
                row_positions,
            }),
        }
    }

    /// `attn_norm-N`: the input RMSNorm, `[tokens][hidden]`.
    pub fn normed_input(&self) -> &CudaSlice<f32> {
        &self.normed
    }
    /// `Qcur_full-N`: the packed query+gate projection, `[tokens][2*q_dim]`.
    pub fn packed_query_gate(&self) -> &CudaSlice<f32> {
        &self.packed
    }
    /// `Qcur_reshaped-N`: the deinterleaved query, `[tokens][q_heads][head_dim]`.
    pub fn query(&self) -> &CudaSlice<f32> {
        &self.query
    }
    /// `gate_reshaped-N`: the deinterleaved output gate, same shape.
    pub fn gate(&self) -> &CudaSlice<f32> {
        &self.gate
    }
    /// `Qcur_normed-N`: the query after its per-head RMSNorm.
    pub fn query_normed(&self) -> &CudaSlice<f32> {
        &self.query_normed
    }
    /// `Qcur-N`: the query after partial rotary.
    pub fn query_roped(&self) -> &CudaSlice<f32> {
        &self.query_roped
    }
    /// `Kcur-N` (first record): the raw key projection, `[tokens][kv_dim]`.
    pub fn key(&self) -> &CudaSlice<f32> {
        &self.key
    }
    /// `Kcur_normed-N`: the key after its per-head RMSNorm.
    pub fn key_normed(&self) -> &CudaSlice<f32> {
        &self.key_normed
    }
    /// `Kcur-N` (second record): the key after partial rotary.
    pub fn key_roped(&self) -> &CudaSlice<f32> {
        &self.key_roped
    }
    /// `Vcur-N`: the value projection. Neither normed nor rotated.
    pub fn value(&self) -> &CudaSlice<f32> {
        &self.value
    }
    /// `attn_pregate-N`: attention output before the gate.
    pub fn pregate(&self) -> &CudaSlice<f32> {
        &self.pregate
    }
    /// `gate_sigmoid-N`: `sigmoid(gate)`.
    pub fn gate_sigmoid(&self) -> &CudaSlice<f32> {
        &self.gate_sigmoid
    }
    /// `attn_gated-N`: the gated attention output.
    pub fn gated(&self) -> &CudaSlice<f32> {
        &self.gated
    }
    /// `attn_output-N`: the output projection, before the residual add.
    pub fn projected(&self) -> &CudaSlice<f32> {
        &self.projected
    }
}

/// Which scratch buffer [`GatedAttentionBlock::quantize_activations`] reads.
///
/// The quantizer needs `&mut self` for the destination and `&self` for the
/// source, and both are fields of the same block. Naming the source instead of
/// passing it sidesteps the borrow rather than working around it with a clone.
#[derive(Clone, Copy)]
pub(super) enum ScratchPick {
    /// `normed` — the RMSNormed residual stream, shared by q+gate, k and v.
    Normed,
    /// `gated` — the sigmoid-gated core output, read only by the output
    /// projection, which contracts over `q_dim` rather than `hidden`.
    Gated,
}
