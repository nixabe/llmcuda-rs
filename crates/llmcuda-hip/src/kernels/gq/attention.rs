//! Gated attention over the cache: the heads' normalization and rotation,
//! and the split softmax and its merge.

use std::sync::Arc;

use llmcuda_backend::{Backend, DeviceAddress, KernelLaunch, PushArg};

use super::{GqError, GqKernels, Mrope, Span, grid, q8_cache_row_bytes};
use crate::dev::{Cuda, CudaStream};

/// Bytes one position's row of an attention cache takes: binary16, or with
/// `q8` q8_0 ([`q8_cache_row_bytes`]).
fn cache_row_bytes(kv_heads: usize, head_dim: usize, q8: bool) -> usize {
    if q8 {
        q8_cache_row_bytes(kv_heads, head_dim)
    } else {
        kv_heads * head_dim * 2
    }
}

/// The blocks a sparse pass's queries read, as the indexer chose them:
/// `[tokens][keep]` block ids, a block `block` rows of the cache.
#[derive(Clone, Copy, Debug)]
pub struct SparseRows<'a> {
    /// The ids, from [`GqKernels::index_select`].
    pub blocks: Span<'a>,
    /// Blocks a query reads.
    pub keep: usize,
    /// Rows a block.
    pub block: usize,
}

impl GqKernels {
    /// Normalize and rotate `tokens` positions' query and key heads, and
    /// write keys and values to the cache at `slot0`, binary16 or with `q8`
    /// q8_0 ([`q8_cache_row_bytes`] a position). See `gq_qk_prep`.
    ///
    /// `qfull` is `[tokens][q_heads][2 * head_dim]`, `kraw` and `vraw`
    /// `[tokens][kv_heads][head_dim]`, the norms `head_dim`, `q`
    /// `[tokens][q_heads][head_dim]`; the caches hold `slot0 + tokens` rows.
    /// With `q_heads` zero, `qfull` and `q` are not touched and the cache
    /// rows are the same.
    #[allow(clippy::too_many_arguments)]
    pub fn qk_prep(
        &self,
        stream: &Arc<CudaStream>,
        qfull: Span<'_>,
        kraw: Span<'_>,
        vraw: Span<'_>,
        q_norm: Span<'_>,
        k_norm: Span<'_>,
        q: Span<'_>,
        k_cache: Span<'_>,
        v_cache: Span<'_>,
        tokens: usize,
        (q_heads, kv_heads, head_dim): (usize, usize, usize),
        rope_dim: usize,
        theta: f32,
        eps: f32,
        pos0: usize,
        slot0: usize,
        q8: bool,
        mrope: Option<Mrope<'_>>,
    ) -> Result<(), GqError> {
        if head_dim > 1024
            || head_dim % 32 != 0
            || rope_dim > head_dim
            || !rope_dim.is_multiple_of(2)
        {
            return Err(GqError::Shape(format!(
                "qk_prep: head_dim {head_dim}, rope_dim {rope_dim}"
            )));
        }
        if tokens == 0 {
            return Ok(());
        }
        let cache = (slot0 + tokens) * cache_row_bytes(kv_heads, head_dim, q8);
        let qfull = qfull.floats(
            "qk_prep: the queries and gates",
            tokens * q_heads * 2 * head_dim,
        )?;
        let kraw = kraw.floats("qk_prep: the keys", tokens * kv_heads * head_dim)?;
        let vraw = vraw.floats("qk_prep: the values", tokens * kv_heads * head_dim)?;
        let q_norm = q_norm.floats("qk_prep: the query norm", head_dim)?;
        let k_norm = k_norm.floats("qk_prep: the key norm", head_dim)?;
        let q = q.floats("qk_prep: the rotated queries", tokens * q_heads * head_dim)?;
        let k_cache = k_cache.hold::<u8>("qk_prep: the key cache", cache)?;
        let v_cache = v_cache.hold::<u8>("qk_prep: the value cache", cache)?;
        let (triples, s1, s2) = Mrope::args(mrope, "qk_prep: the rows' positions", tokens)?;
        let (qh, kvh, d, rd, p0, s0, q8) = (
            q_heads as i32,
            kv_heads as i32,
            head_dim as i32,
            rope_dim as i32,
            pos0 as i32,
            slot0 as i32,
            i32::from(q8),
        );
        let mut l = Cuda::launch(stream, &self.qk_prep);
        l.arg(&qfull)
            .arg(&kraw)
            .arg(&vraw)
            .arg(&q_norm)
            .arg(&k_norm)
            .arg(&q)
            .arg(&k_cache)
            .arg(&v_cache)
            .arg(&qh)
            .arg(&kvh)
            .arg(&d)
            .arg(&rd)
            .arg(&theta)
            .arg(&eps)
            .arg(&p0)
            .arg(&s0)
            .arg(&q8)
            .arg(&triples)
            .arg(&s1)
            .arg(&s2);
        // SAFETY: twenty arguments in the kernel's order; a block a
        // (position, head) below `tokens`, a thread an element of the head,
        // reading its position's triple if there are any and writing cache
        // row `slot0 + position`: the extents checked above.
        unsafe { l.launch(grid(tokens, q_heads + kv_heads, 1, head_dim, 0)) }?;
        Ok(())
    }

    /// Splits [`Self::attention`] divides a query's rows into, given the
    /// most rows any query of the pass reads.
    pub fn attention_splits(tokens: usize, max_rows: usize) -> usize {
        // Enough blocks to fill the card's 64 compute units a few times
        // over, never a split under 64 rows.
        let want = (256 / tokens.max(1)).max(1);
        want.min(max_rows.div_ceil(64)).clamp(1, 64)
    }

    /// Gated attention of `tokens` query positions at `pos0..` over the
    /// cache, head_dim 256: dense (every row up to the query's own) or,
    /// with `sparse`, over each query's chosen blocks and the open block.
    /// `out = attention * sigmoid(gate)`, `[tokens][q_heads][256]`.
    /// `q` and `qfull` are as [`Self::qk_prep`] leaves them; `part_o` and
    /// `part_ml` are scratch of `tokens * q_heads * splits * 256` and
    /// `tokens * q_heads * splits * 2` floats.
    ///
    /// The caches are binary16, or with `q8` q8_0, as [`Self::qk_prep`]
    /// writes them, and hold the `pos0 + tokens` rows written so far. A
    /// sparse query's block ids are the indexer's, each a block the query
    /// sees.
    #[allow(clippy::too_many_arguments)]
    pub fn attention(
        &self,
        stream: &Arc<CudaStream>,
        q: Span<'_>,
        qfull: Span<'_>,
        k_cache: Span<'_>,
        v_cache: Span<'_>,
        sparse: Option<SparseRows<'_>>,
        part_o: Span<'_>,
        part_ml: Span<'_>,
        out: Span<'_>,
        tokens: usize,
        (q_heads, kv_heads, head_dim): (usize, usize, usize),
        pos0: usize,
        splits: usize,
        q8: bool,
    ) -> Result<(), GqError> {
        if head_dim != 256 || q_heads % kv_heads != 0 || q_heads / kv_heads > 32 {
            return Err(GqError::Shape(format!(
                "attention: {q_heads} query heads over {kv_heads} of {head_dim}"
            )));
        }
        if tokens == 0 {
            return Ok(());
        }
        if splits == 0 {
            return Err(GqError::Shape("attention: no splits".into()));
        }
        let group = q_heads / kv_heads;
        let heads = tokens * q_heads;
        let cache = (pos0 + tokens) * cache_row_bytes(kv_heads, head_dim, q8);
        let q = q.floats("attention: the queries", heads * head_dim)?;
        let qfull = qfull.floats("attention: the queries and gates", heads * 2 * head_dim)?;
        let k_cache = k_cache.hold::<u8>("attention: the key cache", cache)?;
        let v_cache = v_cache.hold::<u8>("attention: the value cache", cache)?;
        let part_o = part_o.floats("attention: the splits' outputs", heads * splits * head_dim)?;
        let part_ml =
            part_ml.floats("attention: the splits' maxima and sums", heads * splits * 2)?;
        let out = out.floats("attention: the output", heads * head_dim)?;
        let (blocks, keep, block, is_sparse) = match sparse {
            Some(s) => {
                if s.block == 0 {
                    return Err(GqError::Shape("attention: blocks of no rows".into()));
                }
                let ids = s.blocks.ints("attention: the block ids", tokens * s.keep)?;
                (ids, s.keep as i32, s.block as i32, 1i32)
            }
            None => (DeviceAddress::from_raw(0), 0, 1, 0),
        };
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let (qh, kvh, p0, sp) = (q_heads as i32, kv_heads as i32, pos0 as i32, splits as i32);
        let part = if q8 {
            &self.attn_part_256_q8
        } else {
            &self.attn_part_256
        };
        let mut l = Cuda::launch(stream, part);
        l.arg(&q)
            .arg(&k_cache)
            .arg(&v_cache)
            .arg(&blocks)
            .arg(&is_sparse)
            .arg(&keep)
            .arg(&block)
            .arg(&part_o)
            .arg(&part_ml)
            .arg(&qh)
            .arg(&kvh)
            .arg(&p0)
            .arg(&sp)
            .arg(&scale);
        // SAFETY: fourteen arguments in the kernel's order; a block a
        // (position, cache head, split), reading cache rows up to the
        // position's own and writing its split's partial: the extents
        // checked above, the block ids the indexer's.
        unsafe { l.launch(grid(tokens, kv_heads, splits, 32 * group, 0)) }?;
        drop(l);
        let d = head_dim as i32;
        let mut l = Cuda::launch(stream, &self.attn_merge);
        l.arg(&part_o)
            .arg(&part_ml)
            .arg(&qfull)
            .arg(&out)
            .arg(&qh)
            .arg(&d)
            .arg(&sp);
        // SAFETY: seven arguments in the kernel's order; a block a
        // (position, query head), a thread an element: the extents checked
        // above.
        unsafe { l.launch(grid(tokens, q_heads, 1, head_dim, 0)) }?;
        Ok(())
    }
}
