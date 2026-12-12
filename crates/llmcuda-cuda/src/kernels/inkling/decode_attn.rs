//! [`InklingDecodeKernels`] decode attention and its windows.

use super::*;

impl InklingDecodeKernels {
    /// Attention of every row over its cache, clips and output gate
    /// included; `out` is binary16 `[rows][heads][dim]`. `log` is the
    /// logarithmic position scale of a full-attention layer.
    ///
    /// `packs`, `[first row, rows]` a pack and how many, groups
    /// consecutive rows of one sequence whose [`Self::full_span_keys`]
    /// agree, at most [`Self::rows_a_pack`] a pack: on a full-attention
    /// layer each pack's cache is walked once. Elsewhere it is ignored.
    #[allow(clippy::too_many_arguments)]
    pub fn attn(
        &self,
        stream: &Arc<CudaStream>,
        proj: &CudaSlice<f32>,
        ptrs: &CudaSlice<u64>,
        pos: &CudaSlice<i32>,
        q_clip: &CudaSlice<f32>,
        rel_clip: &CudaSlice<f32>,
        rel_bias: &CudaSlice<f32>,
        part: &mut CudaSlice<f32>,
        out: &mut CudaSlice<u16>,
        o: ProjOffsets,
        heads: usize,
        kv_heads: usize,
        dim: usize,
        n_rel: usize,
        window: usize,
        extent: usize,
        qk_clip: f32,
        rel_bound: f32,
        log: Option<(f32, f32)>,
        ring: Option<usize>,
        rows: usize,
        q8: bool,
        packs: Option<(&CudaSlice<i32>, usize)>,
    ) -> Result<(), InklingError> {
        let mask = row_mask(ring)?;
        if dim > 128 || !dim.is_multiple_of(4) || n_rel > 32 || !heads.is_multiple_of(kv_heads) {
            return Err(InklingError::Shape("decode attention head geometry"));
        }
        need("dec attn proj", proj.len(), rows * o.ldo as usize)?;
        need("dec attn ptrs", ptrs.len(), rows * DEC_ROW_POINTERS)?;
        need("dec attn pos", pos.len(), rows)?;
        need("dec attn q_clip", q_clip.len(), heads * dim)?;
        need("dec attn rel_clip", rel_clip.len(), heads * n_rel)?;
        need("dec attn rel_bias", rel_bias.len(), extent * n_rel)?;
        need("dec attn out", out.len(), rows * heads * dim)?;
        let mode = self.attn_mode.load(core::sync::atomic::Ordering::Relaxed);
        let mma = dim == 128
            && n_rel == 16
            && heads / kv_heads <= 8
            && (mode == DecodeAttention::Mma as u8
                || (mode == DecodeAttention::MmaFull as u8 && window == 0));
        if q8 && (!mma || !kv_heads.is_multiple_of(2)) {
            return Err(InklingError::Shape(
                "a q8_0 cache is read by the tensor-core decode attention alone",
            ));
        }
        // Scalar: a block a 256-position chunk of a sliding window; a full
        // layer's span has no bound, so its blocks take every eighth chunk
        // each. Tensor cores: a warp a span of the keys.
        let (nz, min_keys) = match (mma, window > 0) {
            (true, true) => DEC_ATTN_SLIDING,
            (true, false) => (DEC_ATTN_PARTS, DEC_ATTN_FULL_MIN_KEYS),
            (false, true) => (window.div_ceil(256).min(DEC_ATTN_SCALAR_PARTS), 0),
            (false, false) => (DEC_ATTN_SCALAR_PARTS, 0),
        };
        need("dec attn part", part.len(), rows * heads * nz * (dim + 2))?;
        let (kv, d, nr, w, e) = (
            kv_heads as i32,
            dim as i32,
            n_rel as i32,
            window as i32,
            extent as i32,
        );
        let (alpha, floor) = log.unwrap_or((-1.0, 1.0));
        let packed = match (packs, &self.attn_packed) {
            (Some((table, count)), Some(kernels))
                if mma
                    && window == 0
                    && count < rows
                    && self.rows_a_pack(heads, kv_heads, dim, n_rel) > 1 =>
            {
                need("dec attn packs", table.len(), 2 * count)?;
                Some((table, count, if q8 { &kernels.1 } else { &kernels.0 }))
            }
            _ => None,
        };
        if let Some((table, count, kernel)) = packed {
            let h = heads as i32;
            let mut b = Cuda::launch(stream, kernel);
            b.arg(proj)
                .arg(ptrs)
                .arg(pos)
                .arg(table)
                .arg(q_clip)
                .arg(rel_clip)
                .arg(rel_bias)
                .arg(&mut *part)
                .arg(&o.ldo)
                .arg(&o.q)
                .arg(&o.rel)
                .arg(&o.sink)
                .arg(&h)
                .arg(&kv)
                .arg(&e)
                .arg(&qk_clip)
                .arg(&rel_bound)
                .arg(&alpha)
                .arg(&floor)
                .arg(&mask)
                .arg(&min_keys);
            // SAFETY: lengths checked; the packs name rows of the step, each
            // pack's of one sequence; a warp a partial of a pack.
            unsafe { b.launch(cfg((kv_heads, count, nz), 32, 0)) }?;
        }
        if mma && packed.is_none() {
            let h = heads as i32;
            let mut b = Cuda::launch(
                stream,
                if q8 {
                    &self.attn_mma_q8
                } else {
                    &self.attn_mma
                },
            );
            b.arg(proj)
                .arg(ptrs)
                .arg(pos)
                .arg(q_clip)
                .arg(rel_clip)
                .arg(rel_bias)
                .arg(&mut *part)
                .arg(&o.ldo)
                .arg(&o.q)
                .arg(&o.rel)
                .arg(&o.sink)
                .arg(&h)
                .arg(&kv)
                .arg(&w)
                .arg(&e)
                .arg(&qk_clip)
                .arg(&rel_bound)
                .arg(&alpha)
                .arg(&floor)
                .arg(&mask)
                .arg(&min_keys);
            // SAFETY: lengths checked; caches reached through the pointer
            // table; a warp a partial, `nz` of them a (head, row).
            unsafe { b.launch(cfg((kv_heads, rows, nz), 32, 0)) }?;
        }
        if mma {
            let nz = nz as i32;
            let mut b = Cuda::launch(stream, &self.attn_merge_live);
            b.arg(&*part)
                .arg(proj)
                .arg(pos)
                .arg(&mut *out)
                .arg(&o.ldo)
                .arg(&o.gate)
                .arg(&nz)
                .arg(&w)
                .arg(&min_keys);
            // SAFETY: part was just written for this grid; out
            // length-checked.
            unsafe { b.launch(cfg((heads, rows, 1), 128, 0)) }?;
            return Ok(());
        } else {
            let mut b = Cuda::launch(stream, &self.attn);
            b.arg(proj)
                .arg(ptrs)
                .arg(pos)
                .arg(q_clip)
                .arg(rel_clip)
                .arg(rel_bias)
                .arg(&mut *part)
                .arg(&o.ldo)
                .arg(&o.q)
                .arg(&o.rel)
                .arg(&o.sink)
                .arg(&kv)
                .arg(&d)
                .arg(&nr)
                .arg(&w)
                .arg(&e)
                .arg(&qk_clip)
                .arg(&rel_bound)
                .arg(&alpha)
                .arg(&floor)
                .arg(&mask);
            // SAFETY: lengths checked; caches reached through the pointer
            // table.
            unsafe { b.launch(cfg((heads, rows, nz), 256, 0)) }?;
        }
        let nz = nz as i32;
        let mut b = Cuda::launch(stream, &self.attn_merge);
        b.arg(&*part)
            .arg(proj)
            .arg(&mut *out)
            .arg(&o.ldo)
            .arg(&o.gate)
            .arg(&d)
            .arg(&nz);
        // SAFETY: part was just written for this grid; out length-checked.
        unsafe { b.launch(cfg((heads, rows, 1), dim as u32, 0)) }?;
        Ok(())
    }
}

/// A decode step that holds windows: consecutive positions of one
/// sequence, verified together.
#[derive(Clone, Copy)]
pub struct DecodeWindow<'a> {
    /// `[rows]`: how many rows before each belong to the same sequence.
    pub offsets: &'a CudaSlice<i32>,
    /// Device address of this layer application's `[rows][width]` plane of
    /// saved convolution inputs.
    pub save: u64,
    /// Floats a row saves: its key, value, attention-output and
    /// feed-forward inputs, `2 * (kv + n)`.
    pub width: usize,
    /// The key (and value) width.
    pub kv: usize,
}

/// A window's kernel arguments: a null for the absent table, the save
/// plane's address, and its row width.
pub(super) fn window_args(
    window: Option<&DecodeWindow<'_>>,
    rows: usize,
) -> Result<(u64, u64, i32), InklingError> {
    match window {
        Some(w) => {
            need("dec window offsets", w.offsets.len(), rows)?;
            Ok((0, w.save, w.width as i32))
        }
        None => Ok((0, 0, 0)),
    }
}
