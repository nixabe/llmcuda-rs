//! [`InklingDecodeKernels`] feed-forward entry, exit and commit.

use super::*;

impl InklingDecodeKernels {
    /// From the attention output projection to the feed-forward input:
    /// output convolution and residual (or a new residual block when
    /// `opens`, whose input becomes stack plane `states`), depth mixing
    /// into `work`, then the norm (`work` in place and `out`, binary16, in
    /// byte order when `byte_order`). With `msg` the norm is left to
    /// [`Self::control`] and `inv` is written for it.
    #[allow(clippy::too_many_arguments)]
    pub fn ffn_in(
        &self,
        stream: &Arc<CudaStream>,
        o_raw: &CudaSlice<f32>,
        input: &CudaSlice<f32>,
        conv_w: &CudaSlice<f32>,
        ptrs: &CudaSlice<u64>,
        stack: &mut CudaSlice<f32>,
        query: &CudaSlice<f32>,
        msg: Option<&CudaSlice<f32>>,
        norm_w: &CudaSlice<f32>,
        ffn_inp: &mut CudaSlice<f32>,
        work: &mut CudaSlice<f32>,
        out: &mut CudaSlice<u16>,
        inv: &mut CudaSlice<f32>,
        n: usize,
        states: usize,
        opens: bool,
        taps: usize,
        byte_order: bool,
        eps: f32,
        window: Option<&DecodeWindow<'_>>,
        rows: usize,
    ) -> Result<(), InklingError> {
        let (null, save, width) = window_args(window, rows)?;
        let save_off = window.map_or(0, |w| 2 * w.kv as i32);
        if states + usize::from(opens) + 1 > MIX_MAX_STATES {
            return Err(InklingError::Shape("decode ffn: too many residual blocks"));
        }
        for (what, len, want) in [
            ("dec ffn o_raw", o_raw.len(), rows * n),
            ("dec ffn input", input.len(), rows * n),
            ("dec ffn conv", conv_w.len(), n * taps),
            (
                "dec ffn stack",
                stack.len(),
                (states + usize::from(opens)) * rows * n,
            ),
            ("dec ffn query", query.len(), n),
            ("dec ffn norm", norm_w.len(), n),
            ("dec ffn ffn_inp", ffn_inp.len(), rows * n),
            ("dec ffn work", work.len(), rows * n),
            ("dec ffn ptrs", ptrs.len(), rows * DEC_ROW_POINTERS),
            ("dec ffn inv", inv.len(), rows * 2),
        ] {
            need(what, len, want)?;
        }
        need("dec ffn out", out.len(), rows * n)?;
        if let Some(m) = msg {
            need("dec ffn msg", m.len(), rows * n)?;
        }
        let m_ptr = opt(msg, stream);
        let ints = [
            n as i32,
            states as i32,
            i32::from(opens),
            taps as i32,
            i32::from(byte_order),
        ];
        let mut b = Cuda::launch(stream, &self.ffn_in);
        b.arg(o_raw)
            .arg(input)
            .arg(conv_w)
            .arg(ptrs)
            .arg(&mut *stack)
            .arg(query)
            .arg(&m_ptr)
            .arg(norm_w)
            .arg(&mut *ffn_inp)
            .arg(&mut *work)
            .arg(&mut *out)
            .arg(&mut *inv);
        for v in &ints {
            b.arg(v);
        }
        b.arg(&eps);
        match window {
            Some(w) => b.arg(w.offsets),
            None => b.arg(&null),
        };
        b.arg(&save).arg(&width).arg(&save_off);
        // SAFETY: lengths checked; carries reached through the pointer table.
        unsafe { b.launch(cfg((rows, 1, 1), 256, REDUCE_SHARED)) }?;
        Ok(())
    }

    /// The end of a layer: `h = ffn_inp + conv(sum of the row's weighted
    /// expert outputs)`. `partial` is `[rows * topk][n]`.
    #[allow(clippy::too_many_arguments)]
    pub fn ffn_out(
        &self,
        stream: &Arc<CudaStream>,
        partial: &CudaSlice<f32>,
        ffn_inp: &CudaSlice<f32>,
        conv_w: &CudaSlice<f32>,
        ptrs: &CudaSlice<u64>,
        h: &mut CudaSlice<f32>,
        n: usize,
        topk: usize,
        taps: usize,
        window: Option<&DecodeWindow<'_>>,
        rows: usize,
    ) -> Result<(), InklingError> {
        let (null, save, width) = window_args(window, rows)?;
        let save_off = window.map_or(0, |w| (2 * w.kv + n) as i32);
        need("dec out partial", partial.len(), rows * topk * n)?;
        need("dec out ffn_inp", ffn_inp.len(), rows * n)?;
        need("dec out conv", conv_w.len(), n * taps)?;
        need("dec out ptrs", ptrs.len(), rows * DEC_ROW_POINTERS)?;
        need("dec out h", h.len(), rows * n)?;
        let (n_i, k, t) = (n as i32, topk as i32, taps as i32);
        let mut b = Cuda::launch(stream, &self.ffn_out);
        b.arg(partial)
            .arg(ffn_inp)
            .arg(conv_w)
            .arg(ptrs)
            .arg(&mut *h)
            .arg(&n_i)
            .arg(&k)
            .arg(&t);
        match window {
            Some(w) => b.arg(w.offsets),
            None => b.arg(&null),
        };
        b.arg(&save).arg(&width).arg(&save_off);
        // SAFETY: lengths checked; carries reached through the pointer table.
        unsafe { b.launch(cfg((n.div_ceil(256), rows, 1), 256, 0)) }?;
        Ok(())
    }

    /// After a step with windows: advance every slot's carries by the rows
    /// each window keeps. `ptrs` is the step's `[slots][rows][6]` table,
    /// `save` its `[slots][rows][2 * (kv + n)]` saved inputs, and `keep[t]`
    /// the rows kept from row `t` on when `t` opens a window, else zero.
    #[allow(clippy::too_many_arguments)]
    pub fn commit(
        &self,
        stream: &Arc<CudaStream>,
        ptrs: &CudaSlice<u64>,
        save: &CudaSlice<f32>,
        keep: &CudaSlice<i32>,
        kv: usize,
        n: usize,
        taps: usize,
        slots: usize,
        rows: usize,
    ) -> Result<(), InklingError> {
        need(
            "dec commit ptrs",
            ptrs.len(),
            slots * rows * DEC_ROW_POINTERS,
        )?;
        need("dec commit save", save.len(), slots * rows * 2 * (kv + n))?;
        need("dec commit keep", keep.len(), rows)?;
        let (kv_i, n_i, t) = (kv as i32, n as i32, taps as i32);
        let mut b = Cuda::launch(stream, &self.commit);
        b.arg(ptrs).arg(save).arg(keep).arg(&kv_i).arg(&n_i).arg(&t);
        // SAFETY: lengths checked; carries reached through the pointer table.
        unsafe { b.launch(cfg((slots, rows, 1), 256, 0)) }?;
        Ok(())
    }
}
