//! The pass: its scratch, and a piece of one sequence through every layer.

use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaFunction, CudaSlice, CudaStream};
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_cuda::kernels::attention::AttnDecodeScratch;
use llmcuda_cuda::kernels::lm_head::{LmHeadGeometry, LmHeadKernels};
use llmcuda_cuda::kernels::qwen4::Qwen4Kernels;
use llmcuda_cuda::kernels::qwen4_attn;
use llmcuda_cuda::kernels::qwen4_attn::MaskedAttention;
use llmcuda_cuda::kernels::qwen4_step::{BATCH_SLOTS, Qwen4SelectKernels, Qwen4StepKernels};
use llmcuda_cuda::kernels::qwen4_wide::Qwen4WideKernels;
use llmcuda_model::config::LayerKind;

use super::super::left::Left;
use super::super::{Qwen4Error, err};
use super::batch::{BatchHead, Greedy};
use super::layers::Logits;
use super::model::{EngramTable, Qwen4Model};
use super::state::Qwen4State;
use super::widths::MIN_PARTIAL_ROWS;
use crate::models::qwen35moe::block::attention::{
    AttentionKernelSet, AttnScratch, GatedAttentionBlock, KvCache,
};
use crate::models::qwen35moe::block::gdn::{GdnBlock, GdnGeometry};
use crate::models::qwen35moe::block::half::HalfStage;
use crate::models::qwen35moe::block::moe::MoeBlock;
use crate::models::qwen35moe::forward::moe_block_size;

/// Names a pass's intermediate tensors as the reference's tap does.
pub type Waypoint<'a> = &'a mut dyn FnMut(&str, usize, &CudaSlice<f32>);

pub(super) const NO_LAYER: usize = usize::MAX;

/// Which buffer a combine adds to the streams.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum BlockOut {
    /// The token embedding, at unit weight.
    Embedding,
    Gdn,
    Attention,
    Ffn,
}

/// The kernels and scratch for passes of exactly `tokens` positions.
pub struct Qwen4Pass {
    pub(super) tokens: usize,
    /// Positions the run in progress holds: `tokens`, or fewer for a prompt
    /// piece run through a wide pass ([`Self::takes`]).
    pub(super) rows: usize,
    pub(super) q4: Qwen4Kernels,
    /// The narrow pass's own kernels: the mixer in two launches and the
    /// indexer's rotation across threads. `None` for a pass wide enough to
    /// take the tensor cores.
    pub(super) step: Option<Qwen4StepKernels>,
    /// The indexer's selection in two launches, scored across the card,
    /// and a wide pass's block keys a block of the grid each.
    pub(super) select: Qwen4SelectKernels,
    /// Whether a wide pass's block keys are made on one block instead
    /// (`LLMCUDA_QWEN4_POOL_SERIAL=1`): the same keys.
    pub(super) pool_serial: bool,
    /// Whether a wide pass scores every block in fp32 instead of on the
    /// tensor cores with the near ones settled in fp32
    /// (`LLMCUDA_QWEN4_SCORE_FP32=1`): the same blocks.
    pub(super) score_fp32: bool,
    /// The fp16 tensor-core GEMM for the bf16 projections — the n-gram
    /// embedding's two and the indexer's two — in a pass wide enough to
    /// take the tensor cores.
    pub(super) half: Option<HalfStage>,
    pub(super) gdn: GdnBlock,
    pub(super) attention: Vec<GatedAttentionBlock>,
    pub(super) attn_scratch: AttnScratch,
    pub(super) moe: MoeBlock,
    pub(super) lm_head: LmHeadKernels,
    pub(super) embed_q8_0: CudaFunction,
    pub(super) embed_quant: CudaFunction,

    pub(super) d_tokens: CudaSlice<i32>,
    pub(super) embedding: CudaSlice<f32>,
    pub(super) residual: CudaSlice<f32>,
    pub(super) normalized: CudaSlice<f32>,
    /// What a wide pass keeps of the norm in place of `normalized`: a factor
    /// a (position, stream) row ([`Qwen4WideKernels::combine_norm`]).
    pub(super) inv_rms: CudaSlice<f32>,
    /// Whether `half` holds the mixer's output for the next
    /// [`Self::index`], which stages it otherwise.
    pub(super) index_staged: bool,
    /// The fused launches of a pass at tensor-core width.
    pub(super) wide: Option<Qwen4WideKernels>,
    pub(super) bottleneck: CudaSlice<f32>,
    pub(super) inject: CudaSlice<f32>,
    pub(super) gate: CudaSlice<f32>,
    pub(super) mixed: CudaSlice<f32>,
    /// What a block writes besides the output this path reads.
    pub(super) discard: CudaSlice<f32>,
    /// Zeros: the residual's starting value, and the injection weights that
    /// make its first combine a plain add of the embedding.
    pub(super) zero_wide: CudaSlice<f32>,
    pub(super) zero_inject: CudaSlice<f32>,
    pub(super) ffn_out: CudaSlice<f32>,
    pub(super) final_hidden: CudaSlice<f32>,
    pub(super) last_hidden: CudaSlice<f32>,
    pub(super) logits: CudaSlice<f32>,
    /// What a batched step adds: a head over every row. See
    /// [`Self::enable_batch`].
    pub(super) batch: Option<BatchHead>,
    /// Which sequences of a batched step read sparsely at the layer running.
    pub(super) batch_sparse: Vec<bool>,
    /// Whether a batched step runs what belongs to a sequence — its
    /// indexer's pool and selection, its attention read — a sequence at a
    /// time (`LLMCUDA_QWEN4_BATCH_SERIAL=1`), where it otherwise runs each
    /// for every sequence in one launch: the same tokens, for A/B.
    pub(super) batch_serial: bool,
    /// The one-launch attention read of a narrow pass's rows or a batched
    /// step's sequences (`Qwen4SelectKernels::read_batch_raw`), where the
    /// attention blocks take it and `LLMCUDA_QWEN4_READ_SERIAL=1` does not
    /// ask for a gather and a read a row: partials for a launch of rows,
    /// and what each row reads, `[rows][3]` — the cache rows its block list
    /// names, the row the rest start at, and the rows read.
    pub(super) read: Option<(AttnDecodeScratch, CudaSlice<i32>)>,
    pub(super) read_shape_host: Vec<i32>,

    /// Longest sequence the indexer's score scratch covers; see
    /// [`Self::reserve`].
    pub(super) max_positions: usize,
    pub(super) index_keys: CudaSlice<f32>,
    pub(super) index_queries: CudaSlice<f32>,
    pub(super) index_scores: CudaSlice<f32>,
    /// The sequence's block keys in binary16, for a wide pass's
    /// tensor-core scoring: rewritten a layer.
    pub(super) index_half: CudaSlice<u32>,
    pub(super) index_blocks: CudaSlice<i32>,
    pub(super) index_last: CudaSlice<i32>,
    pub(super) index_last_host: Vec<i32>,
    /// The rows one query reads, gathered: a cache of the indexer's budget.
    pub(super) gathered: KvCache,
    /// The one-launch sparse read, for a pass at least a query tile wide,
    /// and each row's block bitmap, `[tokens][mask_words]`.
    pub(super) masked: Option<MaskedAttention>,
    pub(super) index_mask: CudaSlice<u32>,
    pub(super) mask_words: usize,
    /// How the masked read walks the keys before a query tile's open
    /// block: the blocks some row of the tile reads, two a step.
    /// `LLMCUDA_QWEN4_SKIP=1` steps a key tile at a time over the ones no
    /// row reads, and `=0` scans every one, for A/B; those two are the
    /// same bits, and the list the same sums in other groups
    /// (`qwen4_cuda_kernels_differential.rs`).
    pub(super) mask_walk: qwen4_attn::Walk,

    pub(super) host: HostRows,
    pub(super) engram_rows: CudaSlice<i32>,
    pub(super) engram_emb: CudaSlice<f32>,
    pub(super) engram_key: CudaSlice<f32>,
    pub(super) engram_value: CudaSlice<f32>,
    pub(super) engram_gate: CudaSlice<f32>,
    pub(super) engram_gated: CudaSlice<f32>,
    pub(super) engram_normalized: CudaSlice<f32>,
    pub(super) engram_conv: CudaSlice<f32>,
    pub(super) greedy: Greedy,
    /// What of [`Self::logits`] and [`Self::batch_logits`] the last run made.
    pub(super) left: Left,
    /// A block output not yet added to the streams ([`Self::combine`]).
    pub(super) pending: Option<BlockOut>,

    /// The MTP block's rows before its projection,
    /// `[tokens][streams][2 * hidden]`, and the trunk residual each reads,
    /// `[tokens][wide]`. One float each without the block.
    pub(super) mtp_cols: CudaSlice<f32>,
    pub(super) mtp_h: CudaSlice<f32>,
}

/// What a pass uploads, on the host: with room for its widest run from the
/// start, so that no run allocates.
pub(super) struct HostRows {
    /// Token ids, and the table rows a kernel gathers.
    pub(super) ids: Vec<i32>,
    /// The n-gram table rows the positions hash to, `heads` a position.
    pub(super) table: Vec<u32>,
    /// One position's window: its token and the ones before it.
    pub(super) window: Vec<Option<u32>>,
    /// Those table rows' floats, for a table the host reads.
    pub(super) embedding: Vec<f32>,
}

impl HostRows {
    fn new(tokens: usize, model: &Qwen4Model) -> Self {
        let e = model.engram.as_ref();
        let heads = e.map_or(0, |e| e.shape.heads);
        let read_here = e.filter(|e| !matches!(e.table, EngramTable::Device(_)));
        Self {
            ids: Vec::with_capacity(tokens * heads.max(1)),
            table: Vec::with_capacity(tokens * heads),
            window: Vec::with_capacity(e.map_or(0, |e| e.config.ngram as usize)),
            embedding: Vec::with_capacity(read_here.map_or(0, |e| tokens * e.shape.embedding())),
        }
    }
}

impl Qwen4Pass {
    /// Compile the kernels and allocate the scratch for `tokens` positions.
    pub fn new(
        ctx: &Arc<CudaContext>,
        stream: &Arc<CudaStream>,
        model: &Qwen4Model,
        tokens: usize,
    ) -> Result<Self, Qwen4Error> {
        if tokens == 0 {
            return Err(err("a pass needs at least one position"));
        }
        let config = &model.config;
        let g = model.streams;
        let (n, wide) = (g.hidden, g.wide());

        let mut gdn =
            GdnBlock::new(ctx, GdnGeometry::from_config(config, tokens, model.eps)).map_err(err)?;
        // The residual is the streams', and the combine adds the block's
        // output to it.
        gdn.set_residual_sum(false);
        // A wide pass's Q8_0 projections outside the attention block take
        // the fp16 tensor cores, not the integer ones: the Gated DeltaNet's
        // and, more to the point, the mixers', whose 8,192-wide input by a
        // few hundred output rows is a shape the integer kernel tiles badly
        // (0.59 ms a launch against 0.22). It is also the closer path: the
        // activations are rounded to fp16, not quantized to int8.
        // `LLMCUDA_HALF_GEMM=0` keeps the integer path, for A/B. The
        // attention block's four stay on it: measured the same either way.
        if crate::models::qwen35moe::block::half::enabled_for(true)
            && GdnBlock::uses_tensor_cores(tokens)
        {
            gdn.enable_half_gemm(ctx).map_err(err)?;
            for (rows, k) in [(g.rank, wide), (g.streams, wide), (wide, g.rank)] {
                gdn.reserve_half(stream, tokens, rows, k).map_err(err)?;
            }
            // The MTP block's input projection: a row a position and stream.
            if model.has_mtp() {
                gdn.reserve_half(stream, tokens * g.streams, n, 2 * n)
                    .map_err(err)?;
            }
        }
        let attn_kernels = Arc::new(AttentionKernelSet::new(ctx, config, tokens).map_err(err)?);
        let mut attention = Vec::new();
        let mut slot = 0;
        for layer in 0..config.num_layers {
            if config.layer_kind(layer) != LayerKind::GatedAttention {
                continue;
            }
            attention.push(
                GatedAttentionBlock::from_shared(
                    Arc::clone(&attn_kernels),
                    stream,
                    Arc::clone(&model.attention[slot]),
                    config,
                    layer,
                    tokens,
                    model.eps,
                    model.rope_theta,
                )
                .map_err(err)?,
            );
            slot += 1;
        }
        // The MTP block's layer, whose weights follow the trunk's.
        if model.has_mtp() {
            attention.push(
                GatedAttentionBlock::from_shared(
                    Arc::clone(&attn_kernels),
                    stream,
                    Arc::clone(&model.attention[slot]),
                    config,
                    config.num_layers,
                    tokens,
                    model.eps,
                    model.rope_theta,
                )
                .map_err(err)?,
            );
        }
        let moe_geometry = MoeBlock::geometry_for(config, moe_block_size(tokens), tokens)
            .expect("checked at load");
        let moe = MoeBlock::new(ctx, stream, moe_geometry, model.eps).map_err(err)?;
        let lm_head = LmHeadKernels::new(
            ctx,
            LmHeadGeometry {
                hidden: n,
                vocab: config.vocab_size as usize,
                max_tokens: 1,
            },
        )
        .map_err(err)?;
        let rust = llmcuda_cuda::kernels::load_rust_kernels(ctx).map_err(err)?;

        let zeros = |len: usize| Cuda::alloc_zeros::<f32>(stream, len).map_err(err);
        let e = model.engram.as_ref().map(|e| e.shape);
        let emb = e.map_or(0, |e| e.embedding());
        let heads = e.map_or(0, |e| e.heads);
        let engram_wide = if e.is_some() { tokens * wide } else { 0 };
        let read = {
            let serial = std::env::var("LLMCUDA_QWEN4_READ_SERIAL").as_deref() == Ok("1");
            // Wider passes read through the mask; the rows of a piece
            // narrower than a query tile are what this serves.
            let rows = tokens.min(qwen4_attn::MIN_ROWS);
            match attention.first() {
                Some(block) if !serial && block.batch_read_geometry(model.indexer).is_some() => {
                    let a = config.attention;
                    Some((
                        AttnDecodeScratch::new_batch(
                            stream,
                            a.q_heads as usize,
                            a.head_dim as usize,
                            rows.min(BATCH_SLOTS),
                        )
                        .map_err(err)?,
                        Cuda::alloc_zeros::<i32>(stream, rows * 3).map_err(err)?,
                    ))
                }
                _ => None,
            }
        };
        Ok(Self {
            tokens,
            rows: tokens,
            q4: Qwen4Kernels::new(ctx).map_err(err)?,
            step: if !GdnBlock::uses_tensor_cores(tokens) && Qwen4StepKernels::serves(g) {
                Some(Qwen4StepKernels::new(ctx).map_err(err)?)
            } else {
                None
            },
            select: Qwen4SelectKernels::new(ctx).map_err(err)?,
            pool_serial: std::env::var("LLMCUDA_QWEN4_POOL_SERIAL").as_deref() == Ok("1"),
            score_fp32: std::env::var("LLMCUDA_QWEN4_SCORE_FP32").as_deref() == Ok("1"),
            half: {
                // What a wide pass projects through bf16 tensors: the
                // n-gram embedding into its key and value, and the mixed
                // residual into the indexer's keys and queries.
                let mut shapes = Vec::new();
                if let Some(e) = &model.engram
                    && e.key.half().is_some()
                    && e.value.half().is_some()
                {
                    let emb = e.shape.embedding();
                    shapes.extend([(g.wide(), emb), (g.hidden, emb)]);
                }
                if let Some(w) = model.indexers.first()
                    && w.k_proj.half().is_some()
                    && w.q_proj.half().is_some()
                {
                    let ix = model.indexer;
                    shapes.extend([(ix.dim, g.hidden), (ix.heads * ix.dim, g.hidden)]);
                }
                if GdnBlock::uses_tensor_cores(tokens) && !shapes.is_empty() {
                    let mut half = HalfStage::new(ctx).map_err(err)?;
                    for (rows, k) in shapes {
                        half.reserve(stream, tokens, rows, k).map_err(err)?;
                    }
                    Some(half)
                } else {
                    None
                }
            },
            gdn,
            attention,
            attn_scratch: {
                let mut sc = AttnScratch::new(stream, config, tokens).map_err(err)?;
                sc.set_residual_sum(false);
                if crate::models::qwen35moe::block::half::enabled_for(true)
                    && GdnBlock::uses_tensor_cores(tokens)
                    && model
                        .attention
                        .iter()
                        .any(|w| w.has_non_q8_half_projection())
                {
                    sc.enable_half_gemm(ctx, config).map_err(err)?;
                }
                sc
            },
            moe,
            lm_head,
            embed_q8_0: Cuda::kernel(&rust, "embed_q8_0").map_err(err)?,
            embed_quant: Cuda::kernel(&rust, "fwd_embed_quant").map_err(err)?,
            d_tokens: Cuda::alloc_zeros::<i32>(stream, tokens).map_err(err)?,
            embedding: zeros(tokens * n)?,
            residual: zeros(tokens * wide)?,
            normalized: zeros(tokens * wide)?,
            inv_rms: zeros(tokens * g.streams)?,
            index_staged: false,
            wide: if GdnBlock::uses_tensor_cores(tokens) && Qwen4WideKernels::serves(g) {
                Some(Qwen4WideKernels::new(ctx).map_err(err)?)
            } else {
                None
            },
            bottleneck: zeros(tokens * g.rank)?,
            inject: zeros(tokens * g.streams)?,
            gate: zeros(tokens * wide)?,
            mixed: zeros(tokens * n)?,
            discard: zeros(tokens * n)?,
            zero_wide: zeros(tokens * wide)?,
            zero_inject: zeros(tokens * g.streams)?,
            ffn_out: zeros(tokens * n)?,
            final_hidden: zeros(tokens * n)?,
            last_hidden: zeros(n)?,
            logits: zeros(config.vocab_size as usize)?,
            batch: None,
            batch_sparse: Vec::with_capacity(tokens.min(64)),
            batch_serial: std::env::var("LLMCUDA_QWEN4_BATCH_SERIAL").as_deref() == Ok("1"),
            read,
            read_shape_host: Vec::with_capacity(tokens.min(qwen4_attn::MIN_ROWS) * 3),
            max_positions: 0,
            index_keys: zeros(tokens * model.indexer.dim)?,
            index_queries: zeros(tokens * model.indexer.heads * model.indexer.dim)?,
            index_scores: zeros(1)?,
            index_half: Cuda::alloc_zeros::<u32>(stream, 1).map_err(err)?,
            index_blocks: Cuda::alloc_zeros::<i32>(stream, tokens * model.indexer.keep)
                .map_err(err)?,
            index_last: Cuda::alloc_zeros::<i32>(stream, tokens).map_err(err)?,
            index_last_host: vec![0; tokens],
            gathered: KvCache::new(stream, config, model.indexer.max_rows_read()).map_err(err)?,
            masked: if tokens >= qwen4_attn::MIN_ROWS && MaskedAttention::serves(model.indexer) {
                let a = config.attention;
                MaskedAttention::new(
                    ctx,
                    a.q_heads as usize,
                    a.kv_heads as usize,
                    a.head_dim as usize,
                )
                .map_err(err)?
            } else {
                None
            },
            index_mask: Cuda::alloc_zeros::<u32>(stream, 1).map_err(err)?,
            mask_words: 0,
            mask_walk: match std::env::var("LLMCUDA_QWEN4_SKIP").as_deref() {
                Ok("0") => qwen4_attn::Walk::Scan,
                Ok("1") => qwen4_attn::Walk::Skip,
                Ok("2") if MaskedAttention::lists(model.indexer) => qwen4_attn::Walk::List,
                // Whether a warp can take a row depends on the sequence's
                // length too: settled in `reserve`.
                _ if MaskedAttention::lists(model.indexer) => qwen4_attn::Walk::Rows,
                _ => qwen4_attn::Walk::Skip,
            },
            host: HostRows::new(tokens, model),
            engram_rows: Cuda::alloc_zeros::<i32>(stream, (tokens * heads).max(1)).map_err(err)?,
            engram_emb: zeros((tokens * emb).max(1))?,
            engram_key: zeros(engram_wide.max(1))?,
            engram_value: zeros(if e.is_some() { tokens * n } else { 1 })?,
            engram_gate: zeros(if e.is_some() { tokens * g.streams } else { 1 })?,
            engram_gated: zeros(engram_wide.max(1))?,
            engram_normalized: zeros(engram_wide.max(1))?,
            engram_conv: zeros(engram_wide.max(1))?,
            greedy: Greedy::new(stream, 1)?,
            left: Left::Nothing,
            pending: None,
            mtp_cols: zeros(if model.has_mtp() {
                tokens * 2 * wide
            } else {
                1
            })?,
            mtp_h: zeros(if model.has_mtp() { tokens * wide } else { 1 })?,
        })
    }

    /// Whether this pass runs a piece of `rows` positions: its own width,
    /// or for a pass wide enough to take the tensor cores any count from
    /// [`MIN_PARTIAL_ROWS`] up to it.
    ///
    /// A row's arithmetic does not depend on how many rows run beside it or
    /// on the pass's width: a piece through two wide passes of different
    /// widths is the same to the bit. It is not the pass built for exactly
    /// its length to the bit — one contraction is summed in another order —
    /// and int8 rounding makes of that what it makes of any two tensor-core
    /// passes (`qwen4_long.rs`).
    pub fn takes(&self, rows: usize) -> bool {
        rows == self.tokens || (MIN_PARTIAL_ROWS..=self.tokens).contains(&rows)
    }

    /// Run every projection in fp32: drop the int8 tensor-core forms the
    /// attention and MoE blocks take at prefill widths, which quantize
    /// activations and so make a wide pass differ from a narrow one by that
    /// quantization. With them off, any cut of a prompt into passes computes
    /// the same arithmetic, which is what the cut-invariance gates compare.
    pub fn disable_tensor_cores(&mut self) {
        self.half = None;
        self.gdn.disable_tensor_cores();
        self.moe.disable_tensor_cores();
        for block in &mut self.attention {
            block.disable_tensor_cores();
        }
    }

    /// Whether this forward chooses a greedy token on the device
    /// ([`Self::greedy`], [`Self::greedy_batch`]).
    pub const CHOOSES_GREEDY: bool = true;

    /// Positions per pass.
    pub fn tokens(&self) -> usize {
        self.tokens
    }

    /// Make room to score the blocks of sequences of up to `max_seq`
    /// positions: a float a block and row of this pass, and nothing while no
    /// sequence has more blocks than the indexer keeps. Grows, never shrinks.
    ///
    /// Called when a sequence is admitted, for every pass that will run it —
    /// [`Self::run`] refuses a sequence longer than was reserved for rather
    /// than allocate.
    pub fn reserve(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &Qwen4Model,
        max_seq: usize,
    ) -> Result<(), Qwen4Error> {
        let ix = model.indexer;
        if max_seq > self.max_positions {
            if max_seq / ix.block > ix.keep {
                self.index_scores =
                    Cuda::alloc_zeros::<f32>(stream, self.tokens * (max_seq / ix.block))
                        .map_err(err)?;
                if Qwen4SelectKernels::settles(ix, self.tokens) {
                    self.index_half = Cuda::alloc_zeros::<u32>(
                        stream,
                        Qwen4SelectKernels::half_len(ix, max_seq / ix.block),
                    )
                    .map_err(err)?;
                }
                if self.masked.is_some() {
                    self.mask_words = MaskedAttention::mask_words(ix, max_seq);
                    // A sequence whose block numbers pass sixteen bits
                    // keeps the tile's list ascending.
                    if self.mask_walk == qwen4_attn::Walk::Rows
                        && !MaskedAttention::rows(ix, self.mask_words)
                    {
                        self.mask_walk = qwen4_attn::Walk::List;
                    }
                    self.index_mask = Cuda::alloc_zeros::<u32>(
                        stream,
                        MaskedAttention::mask_len(ix, self.tokens, self.mask_words),
                    )
                    .map_err(err)?;
                }
            }
            self.max_positions = max_seq;
        }
        Ok(())
    }

    /// Bytes that [`Self::reserve`] of each of `passes` would ask the device
    /// for.
    pub fn growth<'a>(
        passes: impl Iterator<Item = &'a Self>,
        model: &Qwen4Model,
        max_seq: usize,
    ) -> usize {
        let ix = model.indexer;
        let blocks = max_seq / ix.block;
        let of = |pass: &Self| {
            if max_seq <= pass.max_positions || blocks <= ix.keep {
                return 0;
            }
            let half = match Qwen4SelectKernels::settles(ix, pass.tokens) {
                true => Qwen4SelectKernels::half_len(ix, blocks),
                false => 0,
            };
            let mask = pass.masked.as_ref().map_or(0, |_| {
                let words = MaskedAttention::mask_words(ix, max_seq);
                MaskedAttention::mask_len(ix, pass.tokens, words)
            });
            size_of::<f32>() * (pass.tokens * blocks + half + mask)
        };
        passes.map(of).sum()
    }

    /// The logits of the last position of the last run, if it made them: not
    /// a piece that was not asked for any, a window or batched step, whose
    /// rows are [`Self::row_logits`], or a run that failed.
    pub fn logits(&self) -> Option<&CudaSlice<f32>> {
        self.left.last().is_ok().then_some(&self.logits)
    }

    /// The hidden states the LM head reads, every position of the last pass:
    /// llama.cpp's `result_norm`.
    pub fn final_hidden(&self) -> &CudaSlice<f32> {
        &self.final_hidden
    }

    /// Run `tokens` — exactly [`Self::tokens`] of them — as the next
    /// positions of `state`, leaving the last position's logits in
    /// [`Self::logits`].
    pub fn run(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &Qwen4Model,
        state: &mut Qwen4State,
        tokens: &[u32],
    ) -> Result<(), Qwen4Error> {
        let quiet: Waypoint<'_> = &mut |_, _, _| {};
        self.run_inner(stream, model, state, tokens, quiet, true, Logits::Last)
    }

    /// `tokens` — a whole number of [`Self::tokens`] — as that many
    /// passes, one after another: the same as calling [`Self::run`] on
    /// each. The HIP forward runs such a group layer by layer, to share
    /// work done once a layer; this one has none to share.
    pub fn run_group(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &Qwen4Model,
        state: &mut Qwen4State,
        tokens: &[u32],
    ) -> Result<(), Qwen4Error> {
        self.run_piece(stream, model, state, tokens, true)
    }

    /// A piece of a prompt, as [`Self::run`] takes it or, of several
    /// passes, [`Self::run_group`]. With `logits`, those of its last
    /// position are left in [`Self::logits`]. Without, as for every piece
    /// but a prompt's last, there are none, and what only they read is not
    /// run: the head, and all of the last layer that neither the sequence
    /// nor its MTP block keeps. The state is the same bits either way.
    pub fn run_piece(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &Qwen4Model,
        state: &mut Qwen4State,
        tokens: &[u32],
        logits: bool,
    ) -> Result<(), Qwen4Error> {
        self.left = Left::Nothing;
        let width = self.tokens;
        if tokens.len() > width && !tokens.len().is_multiple_of(width) {
            return Err(err(format!(
                "a group of {width}-position passes, got {} positions",
                tokens.len()
            )));
        }
        let mut left = tokens;
        loop {
            let (piece, after) = left.split_at(left.len().min(width));
            let wanted = match logits && after.is_empty() {
                true => Logits::Last,
                false => Logits::Nothing,
            };
            let quiet: Waypoint<'_> = &mut |_, _, _| {};
            self.run_inner(stream, model, state, piece, quiet, true, wanted)?;
            if after.is_empty() {
                return Ok(());
            }
            left = after;
        }
    }

    /// Room for [`Self::run_group`]: nothing here, which runs a group one
    /// pass at a time.
    pub fn reserve_group(
        &mut self,
        _stream: &Arc<CudaStream>,
        _model: &Qwen4Model,
        _passes: usize,
    ) -> Result<(), Qwen4Error> {
        Ok(())
    }

    /// As [`Self::run`], handing each named intermediate to `on` as it is
    /// produced. The names are the reference's (`llmcuda_kernels::qwen4`).
    ///
    /// A narrow pass runs its mixers one operation a launch here, so that
    /// each has its tensor to hand over; [`Self::run`] runs them in two
    /// launches that never write the gate. The two agree to a reduction's
    /// order (`qwen4_cuda_kernels_differential.rs`, and `qwen4_forward.rs`
    /// at the logits).
    pub fn run_with_waypoints(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &Qwen4Model,
        state: &mut Qwen4State,
        tokens: &[u32],
        on: Waypoint<'_>,
    ) -> Result<(), Qwen4Error> {
        self.run_inner(stream, model, state, tokens, on, false, Logits::Last)
    }
}
