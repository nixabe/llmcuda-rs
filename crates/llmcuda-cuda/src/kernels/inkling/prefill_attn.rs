//! [`InklingKernels`] prefill attention, dispatch and the MoE glue.

use super::*;

impl InklingKernels {
    /// Run prefill on the plain reference kernels: the scalar attention
    /// instead of the tensor-core one, the one-thread-a-sum fp32 projection
    /// instead of the tiled one. For A/B measurement and differential tests.
    pub fn use_reference_kernels(&self, on: bool) {
        self.reference
            .store(on, core::sync::atomic::Ordering::Relaxed);
    }

    /// Attention of `tokens` consecutive rows over their sequence's cache
    /// (the attention loop of `inkling::hidden_states`): the rows sit at
    /// positions `pos[0]..`, and the caches already hold them. `window == 0`
    /// is full attention; `ring` is the caches' row count when they are
    /// rings (position `j` at row `j % ring`), `None` when they hold every
    /// position. At head_dim 128 this is the tensor-core kernel:
    /// queries and probabilities as hi + lo binary16 pairs, fp32
    /// accumulation.
    #[allow(clippy::too_many_arguments)]
    pub fn attn(
        &self,
        stream: &Arc<CudaStream>,
        q: &CudaSlice<f32>,
        k_cache: &CudaSlice<u16>,
        v_cache: &CudaSlice<u16>,
        table: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        pos: &CudaSlice<i32>,
        window: usize,
        extent: usize,
        heads: usize,
        kv_heads: usize,
        dim: usize,
        tokens: usize,
        ring: Option<usize>,
        q8: bool,
    ) -> Result<(), InklingError> {
        if dim > 128 || !heads.is_multiple_of(kv_heads) {
            return Err(InklingError::Shape("attention head geometry"));
        }
        let mask = row_mask(ring)?;
        self.check_q8(q8, dim, kv_heads)?;
        need("attn q", q.len(), tokens * heads * dim)?;
        need("attn out", out.len(), tokens * heads * dim)?;
        need("attn table", table.len(), tokens * heads * (extent + 1))?;
        need("attn pos", pos.len(), 1)?;
        let (w, e, kv, d) = (window as i32, extent as i32, kv_heads as i32, dim as i32);
        let scale = 1.0 / (dim as f32).sqrt();
        if dim == 128 && !self.reference.load(core::sync::atomic::Ordering::Relaxed) {
            let (hd, n) = (heads as i32, tokens as i32);
            let mut b = Cuda::launch(
                stream,
                if q8 {
                    &self.attn_mma_q8
                } else {
                    &self.attn_mma
                },
            );
            let null = 0u64;
            b.arg(q)
                .arg(k_cache)
                .arg(v_cache)
                .arg(table)
                .arg(&null)
                .arg(&null)
                .arg(&null)
                .arg(&mut *out)
                .arg(pos)
                .arg(&w)
                .arg(&e)
                .arg(&hd)
                .arg(&kv)
                .arg(&n)
                .arg(&scale)
                .arg(&mask);
            // SAFETY: lengths checked; the caller's caches cover every
            // position up to the last row's, and the kernel reads no key
            // past it.
            unsafe { b.launch(cfg((heads, tokens.div_ceil(ATTN_MMA_ROWS), 1), 32, 0)) }?;
            return Ok(());
        }
        let mut b = Cuda::launch(stream, &self.attn);
        b.arg(q)
            .arg(k_cache)
            .arg(v_cache)
            .arg(table)
            .arg(&mut *out)
            .arg(pos)
            .arg(&w)
            .arg(&e)
            .arg(&kv)
            .arg(&d)
            .arg(&scale)
            .arg(&mask);
        // SAFETY: lengths checked; the caller's caches cover every position
        // up to the last row's, which only it can know.
        unsafe { b.launch(cfg((heads, tokens, 1), 256, 0)) }?;
        Ok(())
    }

    /// A q8_0 cache is read by the tensor-core kernel alone, and its rows
    /// must be whole 16-byte runs.
    fn check_q8(&self, q8: bool, dim: usize, kv_heads: usize) -> Result<(), InklingError> {
        if q8
            && (dim != 128
                || !kv_heads.is_multiple_of(2)
                || self.reference.load(core::sync::atomic::Ordering::Relaxed))
        {
            return Err(InklingError::Shape(
                "a q8_0 cache needs head_dim 128, an even number of key-value heads and the tensor-core attention",
            ));
        }
        Ok(())
    }

    /// Quantize `rows` rows of binary16 keys or values, from row `src_row`
    /// of `src` (`[rows][kv_heads * 128]`), into q8_0 cache rows of `dst`
    /// from row `dst_row` on: per 32-element block `d = amax / 127` and
    /// `q = round(x / d)`, llama.cpp's `quantize_row_q8_0_ref`. A cache row
    /// is [`kv_q8_row_bytes`] bytes, held in `dst` as binary16-sized units.
    #[allow(clippy::too_many_arguments)]
    pub fn kv_q8_rows(
        &self,
        stream: &Arc<CudaStream>,
        src: &CudaSlice<u16>,
        src_row: usize,
        dst: &mut CudaSlice<u16>,
        dst_row: usize,
        rows: usize,
        kv_heads: usize,
    ) -> Result<(), InklingError> {
        let (width, row_units) = (kv_heads * 128, kv_q8_row_bytes(kv_heads) / 2);
        need("kv q8 src", src.len(), (src_row + rows) * width)?;
        need("kv q8 dst", dst.len(), (dst_row + rows) * row_units)?;
        if rows == 0 {
            return Ok(());
        }
        let src_ptr = Cuda::address(src, stream).raw() + (src_row * width * 2) as u64;
        let dst_ptr = Cuda::address(dst, stream).raw() + (dst_row * row_units * 2) as u64;
        let (null, n, kv, which, mask) = (0u64, rows as i32, kv_heads as i32, 0i32, i32::MAX);
        let mut b = Cuda::launch(stream, &self.kv_q8);
        b.arg(&src_ptr)
            .arg(&dst_ptr)
            .arg(&null)
            .arg(&null)
            .arg(&n)
            .arg(&kv)
            .arg(&which)
            .arg(&mask);
        // SAFETY: both ranges were length-checked above; the grid masks
        // every block past `rows`.
        unsafe { b.launch(cfg(((rows * kv_heads * 4).div_ceil(128), 1, 1), 128, 0)) }?;
        Ok(())
    }

    /// Whether [`Self::attn_fused`] serves this geometry: the tensor-core
    /// kernel with the bias computed in it, in place of
    /// [`Self::rel_table`] and [`Self::attn`].
    pub fn fuses_the_bias(&self, dim: usize, n_rel: usize) -> bool {
        dim == 128 && n_rel == 16 && !self.reference.load(core::sync::atomic::Ordering::Relaxed)
    }

    /// [`Self::attn`] with the relative-position bias computed in the
    /// kernel from the rows' features `r` (`[tokens][heads][16]`), their
    /// sink logits and the layer's `rel_bias` (`[extent][16]`), for the
    /// distances each row reaches. Same scores as the table gives.
    #[allow(clippy::too_many_arguments)]
    pub fn attn_fused(
        &self,
        stream: &Arc<CudaStream>,
        q: &CudaSlice<f32>,
        k_cache: &CudaSlice<u16>,
        v_cache: &CudaSlice<u16>,
        r: &CudaSlice<f32>,
        sink: &CudaSlice<f32>,
        rel_bias: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        pos: &CudaSlice<i32>,
        window: usize,
        extent: usize,
        heads: usize,
        kv_heads: usize,
        tokens: usize,
        ring: Option<usize>,
        q8: bool,
    ) -> Result<(), InklingError> {
        let dim = 128;
        if !heads.is_multiple_of(kv_heads) {
            return Err(InklingError::Shape("attention head geometry"));
        }
        let mask = row_mask(ring)?;
        self.check_q8(q8, dim, kv_heads)?;
        need("attn q", q.len(), tokens * heads * dim)?;
        need("attn out", out.len(), tokens * heads * dim)?;
        need("attn r", r.len(), tokens * heads * 16)?;
        need("attn sink", sink.len(), tokens * heads)?;
        need("attn rel_bias", rel_bias.len(), extent * 16)?;
        need("attn pos", pos.len(), 1)?;
        let (w, e, kv, hd, n) = (
            window as i32,
            extent as i32,
            kv_heads as i32,
            heads as i32,
            tokens as i32,
        );
        let scale = 1.0 / (dim as f32).sqrt();
        let null = 0u64;
        let mut b = Cuda::launch(
            stream,
            if q8 {
                &self.attn_mma_q8
            } else {
                &self.attn_mma
            },
        );
        b.arg(q)
            .arg(k_cache)
            .arg(v_cache)
            .arg(&null)
            .arg(r)
            .arg(sink)
            .arg(rel_bias)
            .arg(&mut *out)
            .arg(pos)
            .arg(&w)
            .arg(&e)
            .arg(&hd)
            .arg(&kv)
            .arg(&n)
            .arg(&scale)
            .arg(&mask);
        // SAFETY: lengths checked; the caller's caches cover every position
        // up to the last row's, and the kernel reads no key past it.
        unsafe { b.launch(cfg((heads, tokens.div_ceil(ATTN_MMA_ROWS), 1), 32, 0)) }?;
        Ok(())
    }

    /// Group the routed pairs by expert. `ids` is `[tokens][topk]`.
    pub fn dispatch(
        &self,
        stream: &Arc<CudaStream>,
        ids: &CudaSlice<i32>,
        d: &mut InkDispatch,
    ) -> Result<(), InklingError> {
        need("dispatch ids", ids.len(), d.tokens * d.topk)?;
        let pairs = (d.tokens * d.topk) as i32;
        let (experts, capacity, tile) = (d.experts as i32, d.owners.len() as i32, d.tile as i32);
        let per_expert = cfg((d.experts, 1, 1), 128, 0);
        // SAFETY: one block an expert with disjoint counts and padded runs;
        // the capacity includes one padded run per expert.
        unsafe {
            Cuda::launch(stream, &self.dispatch_count)
                .arg(ids)
                .arg(&mut d.counts)
                .arg(&pairs)
                .launch(per_expert)?;
            Cuda::launch(stream, &self.dispatch_prefix)
                .arg(&d.counts)
                .arg(&mut d.starts)
                .arg(&mut d.owners)
                .arg(&experts)
                .arg(&capacity)
                .arg(&tile)
                .launch(cfg((1, 1, 1), 128, 0))?;
            Cuda::launch(stream, &self.dispatch_gather)
                .arg(ids)
                .arg(&d.counts)
                .arg(&d.starts)
                .arg(&mut d.sorted)
                .arg(&pairs)
                .arg(&tile)
                .launch(per_expert)?;
        }
        Ok(())
    }

    /// Expert-sorted binary16 activations, `[slots][n]`, and `slot_of`.
    pub fn gather_half(
        &self,
        stream: &Arc<CudaStream>,
        x: &CudaSlice<f32>,
        d: &mut InkDispatch,
        xs: &mut CudaSlice<u16>,
        n: usize,
    ) -> Result<(), InklingError> {
        need("gather x", x.len(), d.tokens * n)?;
        need("gather xs", xs.len(), d.slots() * n)?;
        let (n_i, topk) = (n as i32, d.topk as i32);
        let (pairs, tile) = ((d.tokens * d.topk) as i32, d.tile as i32);
        let grid = cfg((d.slots(), n.div_ceil(256), 1), 256, 0);
        let mut b = Cuda::launch(stream, &self.gather_half);
        b.arg(x)
            .arg(&d.sorted)
            .arg(&d.owners)
            .arg(&mut *xs)
            .arg(&mut d.slot_of)
            .arg(&n_i)
            .arg(&topk)
            .arg(&pairs)
            .arg(&tile);
        // SAFETY: lengths checked; live slots hold pair ids below `pairs` or
        // the sentinel, and each pair id occupies exactly one slot.
        unsafe { b.launch(grid) }?;
        Ok(())
    }

    /// SiTU over every live slot's merged gate/up row, binary16 out
    /// (`inkling::situ`).
    #[allow(clippy::too_many_arguments)]
    pub fn situ_half(
        &self,
        stream: &Arc<CudaStream>,
        gate_up: &CudaSlice<f32>,
        d: &InkDispatch,
        out: &mut CudaSlice<u16>,
        width: usize,
        beta: f32,
        linear_beta: f32,
    ) -> Result<(), InklingError> {
        need("situ gate_up", gate_up.len(), d.slots() * 2 * width)?;
        need("situ out", out.len(), d.slots() * width)?;
        let (w, tile) = (width as i32, d.tile as i32);
        let mut b = Cuda::launch(stream, &self.situ_half);
        b.arg(gate_up)
            .arg(&d.owners)
            .arg(&mut *out)
            .arg(&w)
            .arg(&tile)
            .arg(&beta)
            .arg(&linear_beta);
        // SAFETY: lengths checked against the grid.
        unsafe { b.launch(cfg((d.slots(), width.div_ceil(256), 1), 256, 0)) }?;
        Ok(())
    }

    /// `out[t] = sum_j weights[t][j] * y[slot_of[t][j]]`, ascending `j`.
    pub fn moe_combine(
        &self,
        stream: &Arc<CudaStream>,
        y: &CudaSlice<f32>,
        weights: &CudaSlice<f32>,
        d: &InkDispatch,
        out: &mut CudaSlice<f32>,
        n: usize,
    ) -> Result<(), InklingError> {
        need("combine y", y.len(), d.slots() * n)?;
        need("combine weights", weights.len(), d.tokens * d.topk)?;
        need("combine out", out.len(), d.tokens * n)?;
        let (n_i, topk) = (n as i32, d.topk as i32);
        let mut b = Cuda::launch(stream, &self.moe_combine);
        b.arg(y)
            .arg(weights)
            .arg(&d.slot_of)
            .arg(&mut *out)
            .arg(&n_i)
            .arg(&topk);
        // SAFETY: lengths checked; `slot_of` was written for every pair by
        // `gather_half` over the same dispatch.
        unsafe { b.launch(cfg((n.div_ceil(256), d.tokens, 1), 256, 0)) }?;
        Ok(())
    }

    /// `x = cap * tanh(x / cap)` over the first `count` values.
    pub fn softcap(
        &self,
        stream: &Arc<CudaStream>,
        x: &mut CudaSlice<f32>,
        count: usize,
        cap: f32,
    ) -> Result<(), InklingError> {
        need("softcap x", x.len(), count)?;
        let c = count as i64;
        let mut b = Cuda::launch(stream, &self.softcap);
        b.arg(&mut *x).arg(&c).arg(&cap);
        // SAFETY: length checked.
        unsafe { b.launch(cfg((count.div_ceil(256), 1, 1), 256, 0)) }?;
        Ok(())
    }
}
