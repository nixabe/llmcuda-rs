//! [`InklingDecodeKernels`] inputs, control, routing and KV writes.

use super::*;

impl InklingDecodeKernels {
    /// Load the entry points.
    pub fn new(ctx: &Arc<CudaContext>) -> Result<Self, InklingError> {
        let m = super::super::load_rust_kernels(ctx)?;
        let mma = Cuda::load(
            ctx,
            &Cuda::compile(
                ctx,
                crate::dev::source("inkling attention", ATTN_MMA_SRC),
                "inkling attention",
            )
            .map_err(|_| InklingError::Shape("the attention kernel failed to compile"))?,
        )?;
        Ok(Self {
            attn_mma: Cuda::kernel(&mma, "ink_dec_attn_mma")?,
            attn_mma_q8: Cuda::kernel(&mma, "ink_dec_attn_mma_q8")?,
            attn_packed: Cuda::kernel(&mma, "ink_dec_attn_mma_packed")
                .ok()
                .zip(Cuda::kernel(&mma, "ink_dec_attn_mma_packed_q8").ok()),
            kv_q8: Cuda::kernel(&mma, "ink_kv_q8_rows")?,
            attn_merge_live: Cuda::kernel(&mma, "ink_dec_attn_merge_live")?,
            attn_mode: core::sync::atomic::AtomicU8::new(DecodeAttention::Mma as u8),
            inputs: Cuda::kernel(&m, "ink_dec_inputs")?,
            kv: Cuda::kernel(&m, "ink_dec_kv")?,
            attn: Cuda::kernel(&m, "ink_dec_attn")?,
            attn_merge: Cuda::kernel(&m, "ink_dec_attn_merge")?,
            commit: Cuda::kernel(&m, "ink_dec_commit")?,
            ffn_in: Cuda::kernel(&m, "ink_dec_ffn_in")?,
            ffn_out: Cuda::kernel(&m, "ink_dec_ffn_out")?,
            gate: Cuda::kernel(&m, "ink_dec_gate")?,
            ctrl: Cuda::kernel(&m, "ink_dec_ctrl")?,
            norm: Cuda::kernel(&m, "ink_dec_norm")?,
            router: Cuda::kernel(&m, "ink_dec_router")?,
            route: Cuda::kernel(&m, "ink_dec_route")?,
        })
    }

    /// Attention inputs of every row: depth mixing over `stack` (`states`
    /// planes, `[rows][n]` each) and `cur` when `queries` is given, then
    /// the input norms into `out` (binary16 planes `[3][rows][n]`). With
    /// `msgs` (`[3][rows][n]`) the three inputs are instead left in `work`
    /// with their inverse RMS in `inv`, for [`Self::control`] to finish.
    /// Returns how many distinct planes there are.
    #[allow(clippy::too_many_arguments)]
    pub fn inputs(
        &self,
        stream: &Arc<CudaStream>,
        cur: &CudaSlice<f32>,
        stack: &CudaSlice<f32>,
        queries: Option<(&CudaSlice<f32>, usize)>,
        msgs: Option<&CudaSlice<f32>>,
        norms: &CudaSlice<f32>,
        work: &mut CudaSlice<f32>,
        out: &mut CudaSlice<u16>,
        inv: &mut CudaSlice<f32>,
        n: usize,
        states: usize,
        eps: f32,
        rows: usize,
    ) -> Result<usize, InklingError> {
        let n_queries = queries.map_or(0, |q| q.1);
        if states + 1 > MIX_MAX_STATES || n_queries > 3 {
            return Err(InklingError::Shape(
                "decode inputs: too many states or queries",
            ));
        }
        need("dec inputs cur", cur.len(), rows * n)?;
        need("dec inputs stack", stack.len(), states * rows * n)?;
        need("dec inputs work", work.len(), 3 * rows * n)?;
        need("dec inputs out", out.len(), 3 * rows * n)?;
        need("dec inputs inv", inv.len(), rows * 6)?;
        let n_norms = norms.len() / n;
        if n_norms == 0 {
            return Err(InklingError::Shape("decode inputs: no norm weight"));
        }
        if let Some(m) = msgs {
            need("dec inputs msgs", m.len(), 3 * rows * n)?;
        }
        if let Some((q, count)) = queries {
            need("dec inputs queries", q.len(), count * n)?;
        }
        let q_ptr = opt(queries.map(|q| q.0), stream);
        let m_ptr = opt(msgs, stream);
        let (n_i, s, q, nn) = (n as i32, states as i32, n_queries as i32, n_norms as i32);
        let mut b = Cuda::launch(stream, &self.inputs);
        b.arg(cur)
            .arg(stack)
            .arg(&q_ptr)
            .arg(&m_ptr)
            .arg(norms)
            .arg(&mut *work)
            .arg(&mut *out)
            .arg(&mut *inv)
            .arg(&n_i)
            .arg(&s)
            .arg(&q)
            .arg(&nn)
            .arg(&eps);
        // SAFETY: lengths checked; 256 threads with the reductions' dynamic
        // shared memory.
        unsafe { b.launch(cfg((rows, 1, 1), 256, REDUCE_SHARED)) }?;
        Ok(if msgs.is_some() { 3 } else { n_queries.max(1) })
    }

    /// Loop controllers and norms over `ctrls` planes of `x`
    /// (`[ctrls][rows][n]`, in place): the gate read, the gain/forget
    /// update against `msg`, then the RMS norm into `out` (binary16, in
    /// byte order when `byte_order`). `inv` is what [`Self::inputs`] or
    /// [`Self::ffn_in`] left; `gate` is `[rows][ctrls][rank]` scratch.
    #[allow(clippy::too_many_arguments)]
    pub fn control(
        &self,
        stream: &Arc<CudaStream>,
        x: &mut CudaSlice<f32>,
        msg: &CudaSlice<f32>,
        c: ControlWeights<'_>,
        norms: &CudaSlice<f32>,
        out: &mut CudaSlice<u16>,
        inv: &CudaSlice<f32>,
        gate: &mut CudaSlice<f32>,
        n: usize,
        ctrls: usize,
        eps: f32,
        byte_order: bool,
        rows: usize,
    ) -> Result<(), InklingError> {
        if c.rank == 0 || c.rank > 64 || ctrls == 0 {
            return Err(InklingError::Shape("controller rank must be 1..=64"));
        }
        if !n.is_multiple_of(2) {
            return Err(InklingError::Shape(
                "decode control reads its rows two floats a load",
            ));
        }
        let n_norms = norms.len() / n;
        if n_norms == 0 {
            return Err(InklingError::Shape("decode control: no norm weight"));
        }
        for (what, len, want) in [
            ("dec control x", x.len(), ctrls * rows * n),
            ("dec control msg", msg.len(), ctrls * rows * n),
            ("dec control out", out.len(), ctrls * rows * n),
            ("dec control inv", inv.len(), rows * ctrls * 2),
            ("dec control gate", gate.len(), rows * ctrls * c.rank),
            ("dec control down", c.down.len(), ctrls * c.rank * 2 * n),
            ("dec control gain", c.gain.len(), ctrls * n * c.rank),
            ("dec control forget", c.forget.len(), ctrls * n * c.rank),
        ] {
            need(what, len, want)?;
        }
        let (n_i, r, cc, nn, nv) = (
            n as i32,
            c.rank as i32,
            ctrls as i32,
            n_norms as i32,
            i32::from(byte_order),
        );
        let mut b = Cuda::launch(stream, &self.gate);
        b.arg(&*x)
            .arg(msg)
            .arg(inv)
            .arg(c.down)
            .arg(&mut *gate)
            .arg(&n_i)
            .arg(&r)
            .arg(&cc);
        // SAFETY: lengths checked.
        unsafe { b.launch(cfg((c.rank, rows * ctrls, 1), 256, REDUCE_SHARED)) }?;
        let mut b = Cuda::launch(stream, &self.ctrl);
        b.arg(&mut *x)
            .arg(msg)
            .arg(&*gate)
            .arg(c.gain)
            .arg(c.forget)
            .arg(&n_i)
            .arg(&r)
            .arg(&cc);
        // SAFETY: lengths checked.
        unsafe { b.launch(cfg((n.div_ceil(256), rows * ctrls, 1), 256, 0)) }?;
        let mut b = Cuda::launch(stream, &self.norm);
        b.arg(&mut *x)
            .arg(norms)
            .arg(&mut *out)
            .arg(&n_i)
            .arg(&nn)
            .arg(&eps)
            .arg(&nv);
        // SAFETY: lengths checked.
        unsafe { b.launch(cfg((ctrls, rows, 1), 256, REDUCE_SHARED)) }?;
        Ok(())
    }

    /// Sigmoid top-k routing of rows of `x` (`[rows][n]`, fp32): router
    /// logits into `logits` (`[rows][experts]`), then `ids` and `weights`
    /// (`[rows][topk]`), the weights normalized and times `weight_scale`.
    #[allow(clippy::too_many_arguments)]
    pub fn route(
        &self,
        stream: &Arc<CudaStream>,
        x: &CudaSlice<f32>,
        router: &CudaSlice<f32>,
        bias: &CudaSlice<f32>,
        logits: &mut CudaSlice<f32>,
        ids: &mut CudaSlice<i32>,
        weights: &mut CudaSlice<f32>,
        n: usize,
        experts: usize,
        topk: usize,
        weight_scale: f32,
        rows: usize,
    ) -> Result<(), InklingError> {
        if experts == 0
            || experts > 256
            || !experts.is_multiple_of(8)
            || topk > 32
            || topk > experts
            || n < 32
        {
            return Err(InklingError::Shape(
                "decode routing: experts a multiple of 8 up to 256, top-k <= 32",
            ));
        }
        need("dec route x", x.len(), rows * n)?;
        need("dec route router", router.len(), experts * n)?;
        need("dec route bias", bias.len(), experts)?;
        need("dec route logits", logits.len(), rows * experts)?;
        need("dec route ids", ids.len(), rows * topk)?;
        need("dec route weights", weights.len(), rows * topk)?;
        let (n_i, e, k) = (n as i32, experts as i32, topk as i32);
        let mut b = Cuda::launch(stream, &self.router);
        b.arg(x).arg(router).arg(&mut *logits).arg(&n_i).arg(&e);
        // SAFETY: lengths checked.
        unsafe { b.launch(cfg((experts / 8, rows, 1), 256, 0)) }?;
        let mut b = Cuda::launch(stream, &self.route);
        b.arg(&*logits)
            .arg(bias)
            .arg(&mut *ids)
            .arg(&mut *weights)
            .arg(&e)
            .arg(&k)
            .arg(&weight_scale);
        // SAFETY: lengths checked.
        unsafe { b.launch(cfg((rows, 1, 1), 256, 0)) }?;
        Ok(())
    }

    /// Keys and values of every row: convolution over the row's carry, key
    /// clip or value norm, and the append to the row's cache at `pos`.
    #[allow(clippy::too_many_arguments)]
    pub fn kv(
        &self,
        stream: &Arc<CudaStream>,
        proj: &CudaSlice<f32>,
        ptrs: &CudaSlice<u64>,
        pos: &CudaSlice<i32>,
        k_conv: &CudaSlice<f32>,
        v_conv: &CudaSlice<f32>,
        o: ProjOffsets,
        kv_heads: usize,
        dim: usize,
        taps: usize,
        clip: f32,
        eps: f32,
        ring: Option<usize>,
        window: Option<&DecodeWindow<'_>>,
        rows: usize,
    ) -> Result<(), InklingError> {
        let mask = row_mask(ring)?;
        let (null, save, width) = window_args(window, rows)?;
        if !dim.is_multiple_of(32) || dim > 128 {
            return Err(InklingError::Shape(
                "decode kv: head width must be 32..=128 in warps",
            ));
        }
        need("dec kv proj", proj.len(), rows * o.ldo as usize)?;
        need("dec kv ptrs", ptrs.len(), rows * DEC_ROW_POINTERS)?;
        need("dec kv pos", pos.len(), rows)?;
        need("dec kv k_conv", k_conv.len(), kv_heads * dim * taps)?;
        need("dec kv v_conv", v_conv.len(), kv_heads * dim * taps)?;
        let (kv, t) = (kv_heads as i32, taps as i32);
        let mut b = Cuda::launch(stream, &self.kv);
        b.arg(proj)
            .arg(ptrs)
            .arg(pos)
            .arg(k_conv)
            .arg(v_conv)
            .arg(&o.ldo)
            .arg(&o.k)
            .arg(&o.v)
            .arg(&o.k_taps)
            .arg(&o.v_taps)
            .arg(&kv)
            .arg(&t)
            .arg(&clip)
            .arg(&eps)
            .arg(&mask);
        match window {
            Some(w) => b.arg(w.offsets),
            None => b.arg(&null),
        };
        b.arg(&save).arg(&width);
        // SAFETY: lengths checked; the pointer table is the caller's promise
        // that each row's caches and carries are live and large enough.
        unsafe { b.launch(cfg((2 * kv_heads, rows, 1), dim as u32, 0)) }?;
        Ok(())
    }

    /// Quantize a step's binary16 keys (`which` 0) or values (1), row `r` of
    /// `src` (`[rows][kv_heads * 128]`), into position `pos[r]` of the q8_0
    /// cache the row's pointer table entry names: row `pos[r] % ring` of a
    /// ring cache, as [`Self::kv`] places binary16 rows. See
    /// [`InklingKernels::kv_q8_rows`].
    #[allow(clippy::too_many_arguments)]
    pub fn kv_q8(
        &self,
        stream: &Arc<CudaStream>,
        src: &CudaSlice<u16>,
        ptrs: &CudaSlice<u64>,
        pos: &CudaSlice<i32>,
        which: usize,
        kv_heads: usize,
        ring: Option<usize>,
        rows: usize,
    ) -> Result<(), InklingError> {
        let mask = row_mask(ring)?;
        need("dec kv q8 src", src.len(), rows * kv_heads * 128)?;
        need("dec kv q8 ptrs", ptrs.len(), rows * DEC_ROW_POINTERS)?;
        need("dec kv q8 pos", pos.len(), rows)?;
        if which > 1 {
            return Err(InklingError::Shape("keys are 0 and values 1"));
        }
        let (null, n, kv, which) = (0u64, rows as i32, kv_heads as i32, which as i32);
        let mut b = Cuda::launch(stream, &self.kv_q8);
        b.arg(src)
            .arg(&null)
            .arg(ptrs)
            .arg(pos)
            .arg(&n)
            .arg(&kv)
            .arg(&which)
            .arg(&mask);
        // SAFETY: lengths checked; the pointer table is the caller's promise
        // that each row's cache is live and holds its position.
        unsafe { b.launch(cfg(((rows * kv_heads * 4).div_ceil(128), 1, 1), 128, 0)) }?;
        Ok(())
    }

    /// Choose the decode attention kernel. For A/B measurement and tests.
    pub fn use_decode_attention(&self, which: DecodeAttention) {
        self.attn_mode
            .store(which as u8, core::sync::atomic::Ordering::Relaxed);
    }

    /// How many consecutive rows of one sequence a full-attention layer's
    /// decode attention can walk its cache for once: one, unless this
    /// backend has the packed kernel and the shape is the tensor cores'.
    pub fn rows_a_pack(&self, heads: usize, kv_heads: usize, dim: usize, n_rel: usize) -> usize {
        let mode = self.attn_mode.load(core::sync::atomic::Ordering::Relaxed);
        let group = heads / kv_heads.max(1);
        if self.attn_packed.is_none()
            || dim != 128
            || n_rel != 16
            || group == 0
            || group > 8
            || mode == DecodeAttention::Scalar as u8
        {
            return 1;
        }
        16 / group
    }

    /// The keys a span of a full-attention layer's decode attention holds
    /// for a row at `position`. Rows pack together only where this agrees,
    /// so that a pack's partials are each row's own.
    pub fn full_span_keys(position: usize) -> usize {
        let len = (position + 1).div_ceil(DEC_ATTN_PARTS);
        len.max(DEC_ATTN_FULL_MIN_KEYS as usize).next_multiple_of(8)
    }
}
