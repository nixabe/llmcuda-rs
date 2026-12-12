//! [`InklingKernels`] prefill launchers other than attention.

use super::*;

impl InklingKernels {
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
            attn_mma: Cuda::kernel(&mma, "ink_attn_mma")?,
            attn_mma_q8: Cuda::kernel(&mma, "ink_attn_mma_q8")?,
            kv_q8: Cuda::kernel(&mma, "ink_kv_q8_rows")?,
            linear_tiled: Cuda::kernel(&mma, "ink_linear_tiled")?,
            reference: core::sync::atomic::AtomicBool::new(false),
            embed: Cuda::kernel(&m, "ink_embed")?,
            linear: Cuda::kernel(&m, "ink_linear")?,
            mix: Cuda::kernel(&m, "ink_mix")?,
            mix_groups: Cuda::kernel(&m, "ink_mix_groups").ok(),
            ctrl_pair: Cuda::kernel(&m, "ink_ctrl_pair")?,
            ctrl_apply: Cuda::kernel(&m, "ink_ctrl_apply")?,
            conv: Cuda::kernel(&m, "ink_conv")?,
            clip: Cuda::kernel(&m, "ink_clip")?,
            rms_groups: Cuda::kernel(&m, "ink_rms_groups")?,
            rel_table: Cuda::kernel(&m, "ink_rel_table")?,
            attn: Cuda::kernel(&m, "ink_attn")?,
            gather_half: Cuda::kernel(&m, "ink_gather_half")?,
            situ_half: Cuda::kernel(&m, "ink_situ_half")?,
            moe_combine: Cuda::kernel(&m, "ink_moe_combine")?,
            softcap: Cuda::kernel(&m, "ink_softcap")?,
            dispatch_count: Cuda::kernel(&m, "k2_dispatch_count")?,
            dispatch_prefix: Cuda::kernel(&m, "k2_dispatch_prefix")?,
            dispatch_gather: Cuda::kernel(&m, "k2_dispatch_gather")?,
        })
    }

    /// Embedding rows of a Q8_0 or bf16 table as fp32.
    #[allow(clippy::too_many_arguments)]
    pub fn embed(
        &self,
        stream: &Arc<CudaStream>,
        table: &CudaSlice<u8>,
        ids: &CudaSlice<i32>,
        out: &mut CudaSlice<f32>,
        hidden: usize,
        tokens: usize,
        bf16: bool,
    ) -> Result<(), InklingError> {
        need("embed ids", ids.len(), tokens)?;
        need("embed out", out.len(), tokens * hidden)?;
        let (h, f) = (hidden as i32, i32::from(bf16));
        let mut b = Cuda::launch(stream, &self.embed);
        b.arg(table).arg(ids).arg(&mut *out).arg(&h).arg(&f);
        // SAFETY: lengths checked; the caller's ids name rows of the table.
        unsafe { b.launch(cfg((hidden.div_ceil(256), tokens, 1), 256, 0)) }?;
        Ok(())
    }

    /// `out[t][j] = w[j] . x[t]` in fp32 (`inkling::project`): ascending
    /// fused sums, the same bits from the tiled kernel as the reference.
    #[allow(clippy::too_many_arguments)]
    pub fn linear(
        &self,
        stream: &Arc<CudaStream>,
        w: &CudaSlice<f32>,
        x: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        rows: usize,
        k: usize,
        ldx: usize,
        tokens: usize,
    ) -> Result<(), InklingError> {
        need("linear w", w.len(), rows * k)?;
        need("linear x", x.len(), tokens.saturating_sub(1) * ldx + k)?;
        need("linear out", out.len(), tokens * rows)?;
        let (r, k_i, l) = (rows as i32, k as i32, ldx as i32);
        if !self.reference.load(core::sync::atomic::Ordering::Relaxed) {
            let n = tokens as i32;
            let mut b = Cuda::launch(stream, &self.linear_tiled);
            b.arg(w)
                .arg(x)
                .arg(&mut *out)
                .arg(&r)
                .arg(&k_i)
                .arg(&l)
                .arg(&n);
            // SAFETY: lengths checked against the grid.
            unsafe { b.launch(cfg((rows.div_ceil(128), tokens.div_ceil(8), 1), 128, 0)) }?;
            return Ok(());
        }
        let mut b = Cuda::launch(stream, &self.linear);
        b.arg(w).arg(x).arg(&mut *out).arg(&r).arg(&k_i).arg(&l);
        // SAFETY: lengths checked against the grid.
        unsafe { b.launch(cfg((rows.div_ceil(128), tokens, 1), 128, 0)) }?;
        Ok(())
    }

    /// Depth mixing (`inkling::mix`): `stack` is `[states][tokens][n]`,
    /// `queries` `[n_queries][n]`, `out` `[n_queries][tokens][n]`.
    #[allow(clippy::too_many_arguments)]
    pub fn mix(
        &self,
        stream: &Arc<CudaStream>,
        stack: &CudaSlice<f32>,
        queries: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        n: usize,
        states: usize,
        n_queries: usize,
        tokens: usize,
    ) -> Result<(), InklingError> {
        if states == 0 || states > MIX_MAX_STATES || n_queries == 0 || n_queries > MIX_MAX_QUERIES {
            return Err(InklingError::Shape(
                "mix takes 1..=8 states and 1..=4 queries",
            ));
        }
        need("mix stack", stack.len(), states * tokens * n)?;
        need("mix queries", queries.len(), n_queries * n)?;
        need("mix out", out.len(), n_queries * tokens * n)?;
        let (n_i, s, q, t) = (n as i32, states as i32, n_queries as i32, tokens as i32);
        let mut b = Cuda::launch(stream, &self.mix);
        b.arg(stack)
            .arg(queries)
            .arg(&mut *out)
            .arg(&n_i)
            .arg(&s)
            .arg(&q)
            .arg(&t);
        // SAFETY: lengths checked; 256 threads and one f32 of dynamic shared
        // memory per warp, as the reductions require.
        unsafe { b.launch(cfg((tokens, 1, 1), 256, REDUCE_SHARED)) }?;
        Ok(())
    }

    /// [`Self::mix`] for `groups` sets of queries over one stack: `queries`
    /// is `[groups][n_queries][n]` and `out` `[groups][n_queries][tokens][n]`,
    /// each group what `mix` makes of its own queries.
    #[allow(clippy::too_many_arguments)]
    pub fn mix_groups(
        &self,
        stream: &Arc<CudaStream>,
        stack: &CudaSlice<f32>,
        queries: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        n: usize,
        states: usize,
        n_queries: usize,
        tokens: usize,
        groups: usize,
    ) -> Result<(), InklingError> {
        if states == 0 || states > MIX_MAX_STATES || n_queries == 0 || n_queries > MIX_MAX_QUERIES {
            return Err(InklingError::Shape(
                "mix takes 1..=8 states and 1..=4 queries",
            ));
        }
        need("mix stack", stack.len(), states * tokens * n)?;
        need("mix queries", queries.len(), groups * n_queries * n)?;
        need("mix out", out.len(), groups * n_queries * tokens * n)?;
        let Some(kernel) = &self.mix_groups else {
            let (q_len, o_len) = (n_queries * n, n_queries * tokens * n);
            for g in 0..groups {
                let q_at = Cuda::address(queries, stream).element::<f32>(g * q_len);
                let o_at = Cuda::address(out, stream).element::<f32>(g * o_len);
                // SAFETY: both ranges are inside their buffers (checked
                // above); the views are never dropped, so never freed, and
                // do not outlive this call.
                let (q, mut o) = unsafe {
                    (
                        core::mem::ManuallyDrop::new(Cuda::borrow_address::<f32>(
                            stream, q_at, q_len,
                        )),
                        core::mem::ManuallyDrop::new(Cuda::borrow_address::<f32>(
                            stream, o_at, o_len,
                        )),
                    )
                };
                self.mix(stream, stack, &q, &mut o, n, states, n_queries, tokens)?;
            }
            return Ok(());
        };
        let (n_i, s, q, t) = (n as i32, states as i32, n_queries as i32, tokens as i32);
        let mut b = Cuda::launch(stream, kernel);
        b.arg(stack)
            .arg(queries)
            .arg(&mut *out)
            .arg(&n_i)
            .arg(&s)
            .arg(&q)
            .arg(&t);
        // SAFETY: lengths checked; as `mix`, a block row a group.
        unsafe { b.launch(cfg((tokens, groups, 1), 256, REDUCE_SHARED)) }?;
        Ok(())
    }

    /// A controller's gate input: normalized `cur` and `msg` side by side,
    /// binary16, `[tokens][2 * n]`.
    pub fn ctrl_pair(
        &self,
        stream: &Arc<CudaStream>,
        cur: &CudaSlice<f32>,
        msg: &CudaSlice<f32>,
        out: &mut CudaSlice<u16>,
        n: usize,
        tokens: usize,
    ) -> Result<(), InklingError> {
        need("ctrl_pair cur", cur.len(), tokens * n)?;
        need("ctrl_pair msg", msg.len(), tokens * n)?;
        need("ctrl_pair out", out.len(), tokens * 2 * n)?;
        let n_i = n as i32;
        let mut b = Cuda::launch(stream, &self.ctrl_pair);
        b.arg(cur).arg(msg).arg(&mut *out).arg(&n_i);
        // SAFETY: lengths checked; reduction launch contract as in `mix`.
        unsafe { b.launch(cfg((tokens, 1, 1), 256, REDUCE_SHARED)) }?;
        Ok(())
    }

    /// `out = cur - tanh(forget) * cur + tanh(gain) * msg` (`inkling::control`).
    #[allow(clippy::too_many_arguments)]
    pub fn ctrl_apply(
        &self,
        stream: &Arc<CudaStream>,
        cur: &CudaSlice<f32>,
        msg: &CudaSlice<f32>,
        gain: &CudaSlice<f32>,
        forget: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        count: usize,
    ) -> Result<(), InklingError> {
        for (what, len) in [
            ("ctrl_apply cur", cur.len()),
            ("ctrl_apply msg", msg.len()),
            ("ctrl_apply gain", gain.len()),
            ("ctrl_apply forget", forget.len()),
            ("ctrl_apply out", out.len()),
        ] {
            need(what, len, count)?;
        }
        let c = count as i64;
        let mut b = Cuda::launch(stream, &self.ctrl_apply);
        b.arg(cur)
            .arg(msg)
            .arg(gain)
            .arg(forget)
            .arg(&mut *out)
            .arg(&c);
        // SAFETY: lengths checked.
        unsafe { b.launch(cfg((count.div_ceil(256), 1, 1), 256, 0)) }?;
        Ok(())
    }

    /// One sequence's short convolution over `rows` consecutive positions,
    /// advancing `state` (`[channels][taps - 1]`) past them
    /// (`inkling::convolve`). `dynamic` is `[rows][heads][taps]`.
    #[allow(clippy::too_many_arguments)]
    pub fn conv(
        &self,
        stream: &Arc<CudaStream>,
        x: &CudaSlice<f32>,
        weight: &CudaSlice<f32>,
        dynamic: Option<(&CudaSlice<f32>, usize)>,
        state: &mut CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        channels: usize,
        taps: usize,
        rows: usize,
    ) -> Result<(), InklingError> {
        need("conv x", x.len(), rows * channels)?;
        need("conv out", out.len(), rows * channels)?;
        need("conv weight", weight.len(), channels * taps)?;
        need("conv state", state.len(), channels * (taps - 1))?;
        let heads = dynamic.map_or(1, |d| d.1);
        if let Some((d, heads)) = dynamic {
            need("conv dynamic", d.len(), rows * heads * taps)?;
            if !channels.is_multiple_of(heads) {
                return Err(InklingError::Shape("conv channels must divide into heads"));
            }
        }
        let norm = 1.0 / (((if dynamic.is_some() { 2 } else { 1 }) * taps + 1) as f32).sqrt();
        let (c, t, h, r) = (channels as i32, taps as i32, heads as i32, rows as i32);
        let null = 0u64;
        let mut b = Cuda::launch(stream, &self.conv);
        b.arg(x).arg(weight);
        match dynamic {
            Some((d, _)) => b.arg(d),
            None => b.arg(&null),
        };
        b.arg(&mut *state)
            .arg(&mut *out)
            .arg(&c)
            .arg(&t)
            .arg(&h)
            .arg(&r)
            .arg(&norm);
        // SAFETY: lengths checked; a thread owns one channel of x, out and
        // state, and x is distinct from out by the borrow.
        unsafe { b.launch(cfg((channels.div_ceil(128), 1, 1), 128, 0)) }?;
        Ok(())
    }

    /// Clip each `width`-long group of every row to an L2 norm of
    /// `threshold` after the optional per-channel `scale`
    /// (`inkling::clip`); with `log = Some((alpha, floor))` also apply the
    /// row's logarithmic position scale, positions starting at `pos[0]`.
    #[allow(clippy::too_many_arguments)]
    pub fn clip(
        &self,
        stream: &Arc<CudaStream>,
        x: &mut CudaSlice<f32>,
        scale: Option<&CudaSlice<f32>>,
        pos: &CudaSlice<i32>,
        width: usize,
        groups: usize,
        threshold: f32,
        log: Option<(f32, f32)>,
        tokens: usize,
    ) -> Result<(), InklingError> {
        if groups > 32 {
            return Err(InklingError::Shape("clip takes at most 32 groups a row"));
        }
        need("clip x", x.len(), tokens * groups * width)?;
        need("clip pos", pos.len(), 1)?;
        if let Some(s) = scale {
            need("clip scale", s.len(), groups * width)?;
        }
        let (w, g) = (width as i32, groups as i32);
        let (alpha, floor) = log.unwrap_or((-1.0, 1.0));
        let null = 0u64;
        let mut b = Cuda::launch(stream, &self.clip);
        b.arg(&mut *x);
        match scale {
            Some(s) => b.arg(s),
            None => b.arg(&null),
        };
        b.arg(pos)
            .arg(&w)
            .arg(&g)
            .arg(&threshold)
            .arg(&alpha)
            .arg(&floor);
        // SAFETY: lengths checked; one thread a group.
        unsafe { b.launch(cfg((tokens, 1, 1), 32, 0)) }?;
        Ok(())
    }

    /// RMS-normalize each `width`-long group in place, no weight.
    pub fn rms_groups(
        &self,
        stream: &Arc<CudaStream>,
        x: &mut CudaSlice<f32>,
        width: usize,
        eps: f32,
        groups: usize,
    ) -> Result<(), InklingError> {
        need("rms_groups x", x.len(), groups * width)?;
        let (w, g) = (width as i32, groups as i64);
        let mut b = Cuda::launch(stream, &self.rms_groups);
        b.arg(&mut *x).arg(&w).arg(&eps).arg(&g);
        // SAFETY: lengths checked.
        unsafe { b.launch(cfg((groups.div_ceil(64), 1, 1), 64, 0)) }?;
        Ok(())
    }

    /// The bias of every distance per row and head, sink subtracted:
    /// `table` is `[tokens][heads][extent + 1]`.
    #[allow(clippy::too_many_arguments)]
    pub fn rel_table(
        &self,
        stream: &Arc<CudaStream>,
        bias: &CudaSlice<f32>,
        r: &CudaSlice<f32>,
        sink: &CudaSlice<f32>,
        table: &mut CudaSlice<f32>,
        n_rel: usize,
        extent: usize,
        heads: usize,
        tokens: usize,
    ) -> Result<(), InklingError> {
        need("rel_table bias", bias.len(), extent * n_rel)?;
        need("rel_table r", r.len(), tokens * heads * n_rel)?;
        need("rel_table sink", sink.len(), tokens * heads)?;
        need(
            "rel_table table",
            table.len(),
            tokens * heads * (extent + 1),
        )?;
        let (n, e) = (n_rel as i32, extent as i32);
        let mut b = Cuda::launch(stream, &self.rel_table);
        b.arg(bias)
            .arg(r)
            .arg(sink)
            .arg(&mut *table)
            .arg(&n)
            .arg(&e);
        // SAFETY: lengths checked against the grid.
        unsafe { b.launch(cfg(((extent + 1).div_ceil(256), heads, tokens), 256, 0)) }?;
        Ok(())
    }
}
