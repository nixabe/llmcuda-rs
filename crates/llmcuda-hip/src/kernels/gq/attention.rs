//! Gated attention over the cache: the heads' normalization and rotation,
//! and the split softmax and its merge.

use std::sync::Arc;

use llmcuda_backend::{Backend, DeviceAddress, KernelLaunch, PushArg};

use super::{GqError, GqKernels, grid};
use crate::dev::{Cuda, CudaStream};

impl GqKernels {
    /// Normalize and rotate `tokens` positions' query and key heads, and
    /// write keys and values to the cache at `slot0`, binary16 or with `q8`
    /// q8_0 ([`q8_cache_row_bytes`] a position). See `gq_qk_prep`.
    ///
    /// # Safety
    /// `qfull` covers `tokens * q_heads * 2 * head_dim`, `kraw` and `vraw`
    /// `tokens * kv_heads * head_dim`, the norms `head_dim`, `q` `tokens *
    /// q_heads * head_dim` and the caches `slot0 + tokens` rows.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qk_prep(
        &self,
        stream: &Arc<CudaStream>,
        qfull: DeviceAddress,
        kraw: DeviceAddress,
        vraw: DeviceAddress,
        q_norm: DeviceAddress,
        k_norm: DeviceAddress,
        q: DeviceAddress,
        k_cache: DeviceAddress,
        v_cache: DeviceAddress,
        tokens: usize,
        (q_heads, kv_heads, head_dim): (usize, usize, usize),
        rope_dim: usize,
        theta: f32,
        eps: f32,
        pos0: usize,
        slot0: usize,
        q8: bool,
    ) -> Result<(), GqError> {
        if head_dim > 1024 || head_dim % 32 != 0 || rope_dim > head_dim || rope_dim % 2 != 0 {
            return Err(GqError::Shape(format!(
                "qk_prep: head_dim {head_dim}, rope_dim {rope_dim}"
            )));
        }
        if tokens == 0 {
            return Ok(());
        }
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
            .arg(&q8);
        // SAFETY: seventeen arguments in the kernel's order.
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
    /// with `blocks`, sparse over `keep` chosen blocks of `block` rows and
    /// the open block. `out = attention * sigmoid(gate)`, `[tokens][q_heads][256]`.
    /// `part_o` and `part_ml` are scratch of `tokens * q_heads * splits * 256`
    /// and `tokens * q_heads * splits * 2` floats.
    ///
    /// The caches are binary16, or with `q8` q8_0 as [`Self::qk_prep`]
    /// writes them.
    ///
    /// # Safety
    /// The caches hold every row a query reads; `blocks` `tokens * keep`
    /// block ids; the rest as sized above.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn attention(
        &self,
        stream: &Arc<CudaStream>,
        q: DeviceAddress,
        qfull: DeviceAddress,
        k_cache: DeviceAddress,
        v_cache: DeviceAddress,
        sparse: Option<(DeviceAddress, usize, usize)>,
        part_o: DeviceAddress,
        part_ml: DeviceAddress,
        out: DeviceAddress,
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
        let group = q_heads / kv_heads;
        let (blocks, keep, block, is_sparse) = match sparse {
            Some((b, keep, block)) => (b, keep as i32, block as i32, 1i32),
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
        // SAFETY: fourteen arguments in the kernel's order.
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
        // SAFETY: seven arguments in the kernel's order.
        unsafe { l.launch(grid(tokens, q_heads, 1, head_dim, 0)) }?;
        Ok(())
    }
}
