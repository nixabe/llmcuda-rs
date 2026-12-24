//! [`DecodeGemm`]: the register-staged decode contraction.

use super::*;

/// Where the format-specific operands go: `(format, w bytes?, alpha, wscale,
/// per-matrix byte stride, per-matrix scale stride)`.
fn dg_format(w: &HalfWeight<'_>, rows: usize, k: usize) -> (usize, f32, f32, i64, i64) {
    match w {
        HalfWeight::Q8_0 { .. } | HalfWeight::Q8Records { .. } => {
            (0, 1.0, 1.0, (rows * k) as i64, (rows * k / 32) as i64)
        }
        HalfWeight::Bf16 { exponent, .. } => (
            1,
            2f32.powi(-exponent),
            2f32.powi(*exponent),
            (rows * k * 2) as i64,
            0,
        ),
        HalfWeight::Nvfp4 { scale, .. } => (2, *scale, 1.0, (rows * k / 64 * 36) as i64, 0),
        HalfWeight::Iq2S { scale, .. } => (
            3,
            *scale,
            1.0,
            (rows * k / 256 * super::super::hgemm::IQ2S_BLOCK_BYTES) as i64,
            0,
        ),
        HalfWeight::Q2_0 { scale, .. } => (
            4,
            *scale,
            1.0,
            (rows * k / 64 * super::super::hgemm::Q2_0_BLOCK_BYTES) as i64,
            0,
        ),
        HalfWeight::Q6K { .. }
        | HalfWeight::Q5K { .. }
        | HalfWeight::Q4K { .. }
        | HalfWeight::Iq4Xs { .. }
        | HalfWeight::LowBit { .. } => (usize::MAX, 1.0, 1.0, 0, 0),
    }
}

impl DecodeGemm {
    /// Compile for the context's device.
    pub fn new(ctx: &Arc<CudaContext>) -> Result<Self, InklingError> {
        let ptx = Cuda::compile(
            ctx,
            crate::dev::source("inkling decode gemm", DG_SRC),
            "inkling decode gemm",
        )
        .map_err(|_| InklingError::Shape("the decode GEMM failed to compile"))?;
        let m = Cuda::load(ctx, &ptx)?;
        Ok(Self {
            dense: [
                Cuda::kernel(&m, "dg_q8_dense")?,
                Cuda::kernel(&m, "dg_bf16_dense")?,
            ],
            dense_records: if super::super::hgemm::Q8_RECORDS {
                Some(Cuda::kernel(&m, "dg_q8r_dense")?)
            } else {
                None
            },
            gate_up: [
                Cuda::kernel(&m, "dg_q8_gate_up")?,
                Cuda::kernel(&m, "dg_bf16_gate_up")?,
                Cuda::kernel(&m, "dg_nv_gate_up")?,
                Cuda::kernel(&m, "dg_iq2s_gate_up")?,
                Cuda::kernel(&m, "dg_q2_gate_up")?,
            ],
            down: [
                Cuda::kernel(&m, "dg_q8_down")?,
                Cuda::kernel(&m, "dg_bf16_down")?,
                Cuda::kernel(&m, "dg_nv_down")?,
                Cuda::kernel(&m, "dg_iq2s_down")?,
                Cuda::kernel(&m, "dg_q2_down")?,
            ],
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn launch(
        &self,
        stream: &Arc<CudaStream>,
        func: &CudaFunction,
        w: HalfWeight<'_>,
        x: &CudaSlice<u16>,
        out: u64,
        ids: Option<&CudaSlice<i32>>,
        escale: Option<&CudaSlice<f32>>,
        pair_w: Option<&CudaSlice<f32>>,
        ints: [i32; 8],
        plane: i64,
        strides: (i64, i64),
        floats: [f32; 4],
        grid: (usize, usize),
    ) -> Result<(), InklingError> {
        let null = 0u64;
        let [rows, k, ntok, ldo, b1, b2, topk, nv_out] = ints;
        let [alpha, wscale, beta, lb] = floats;
        let mut b = Cuda::launch(stream, func);
        match w {
            HalfWeight::Q8_0 { q, scales } | HalfWeight::Q8Records { q, scales } => {
                b.arg(q).arg(scales)
            }
            // The IQ2_S entry points read the codebook there.
            HalfWeight::Iq2S { bytes, grid, .. } => b.arg(bytes).arg(grid),
            // No other entry point reads `ws`.
            HalfWeight::Bf16 { bytes, .. }
            | HalfWeight::Nvfp4 { bytes, .. }
            | HalfWeight::Q2_0 { bytes, .. }
            | HalfWeight::Q6K { bytes }
            | HalfWeight::Q5K { bytes }
            | HalfWeight::Q4K { bytes }
            | HalfWeight::Iq4Xs { bytes }
            | HalfWeight::LowBit { bytes, .. } => b.arg(bytes).arg(x),
        };
        b.arg(x).arg(&out);
        match ids {
            Some(s) => b.arg(s),
            None => b.arg(&null),
        };
        match escale {
            Some(s) => b.arg(s),
            None => b.arg(&null),
        };
        match pair_w {
            Some(s) => b.arg(s),
            None => b.arg(&null),
        };
        b.arg(&rows)
            .arg(&k)
            .arg(&ntok)
            .arg(&ldo)
            .arg(&plane)
            .arg(&b1)
            .arg(&b2)
            .arg(&strides.0)
            .arg(&strides.1)
            .arg(&topk)
            .arg(&nv_out)
            .arg(&alpha)
            .arg(&wscale)
            .arg(&beta)
            .arg(&lb);
        // How many warps share a block's contraction is the backend's to
        // say: what it trades is a property of the device.
        let warps = crate::dev::decode_gemm_warps(k as u32);
        // SAFETY: every caller length-checks its operands against the grid.
        unsafe { b.launch(cfg((grid.0, grid.1, 1), 32 * warps, 0)) }?;
        Ok(())
    }

    /// `out[t][n] = x_p[t] . w[n]` for `t < tokens`, where weight rows
    /// `[0, b1)`, `[b1, b2)` and `[b2, rows)` read activation planes 0, 1
    /// and 2 of `x` (`[planes][plane_rows][k]`). `b1` and `b2` must be
    /// multiples of [`DG_BLOCK_ROWS`]. Output rows are `ldo` apart.
    #[allow(clippy::too_many_arguments)]
    pub fn dense(
        &self,
        stream: &Arc<CudaStream>,
        w: HalfWeight<'_>,
        x: &CudaSlice<u16>,
        out: &mut CudaSlice<f32>,
        rows: usize,
        k: usize,
        tokens: usize,
        ldo: usize,
        plane_rows: usize,
        b1: usize,
        b2: usize,
    ) -> Result<(), InklingError> {
        if tokens == 0 || tokens > DG_MAX_ROWS || !k.is_multiple_of(64) {
            return Err(InklingError::Shape(
                "decode GEMM takes 1..=8 rows, K a multiple of 64",
            ));
        }
        if !b1.is_multiple_of(DG_BLOCK_ROWS) || !b2.is_multiple_of(DG_BLOCK_ROWS) || b1 > b2 {
            return Err(InklingError::Shape("plane boundaries must be whole blocks"));
        }
        let planes = 1 + usize::from(b1 < rows) + usize::from(b2 < rows);
        need("dg x", x.len(), (planes - 1) * plane_rows * k + tokens * k)?;
        need("dg out", out.len(), (tokens - 1) * ldo + rows)?;
        match w {
            HalfWeight::Q8_0 { .. } | HalfWeight::Q8Records { .. } | HalfWeight::Bf16 { .. } => {}
            HalfWeight::Nvfp4 { .. }
            | HalfWeight::Iq2S { .. }
            | HalfWeight::Q2_0 { .. }
            | HalfWeight::Q6K { .. }
            | HalfWeight::Q5K { .. }
            | HalfWeight::Q4K { .. }
            | HalfWeight::Iq4Xs { .. }
            | HalfWeight::LowBit { .. } => {
                return Err(InklingError::Shape(
                    "no dense decode GEMM for this weight format",
                ));
            }
        }
        let (format, alpha, wscale, _, _) = dg_format(&w, rows, k);
        let mut func = &self.dense[format];
        match w {
            HalfWeight::Q8_0 { q, scales } => {
                need("dg q8 weights", q.len(), rows * k)?;
                need("dg q8 scales", scales.len(), rows * k / 32)?;
            }
            HalfWeight::Q8Records { q, scales } => {
                func = self.dense_records.as_ref().ok_or(InklingError::Shape(
                    "Q8_0 in records is not contracted on this backend",
                ))?;
                // A block's sixteen rows are a tile.
                let padded = rows.next_multiple_of(DG_BLOCK_ROWS);
                need("dg q8 records", q.len(), padded * k)?;
                need("dg q8 record scales", scales.len(), padded * k / 32)?;
            }
            HalfWeight::Bf16 { bytes, .. } => need("dg bf16 weights", bytes.len(), rows * k * 2)?,
            HalfWeight::Nvfp4 { .. }
            | HalfWeight::Iq2S { .. }
            | HalfWeight::Q2_0 { .. }
            | HalfWeight::Q6K { .. }
            | HalfWeight::Q5K { .. }
            | HalfWeight::Q4K { .. }
            | HalfWeight::Iq4Xs { .. }
            | HalfWeight::LowBit { .. } => unreachable!("rejected above"),
        }
        let ptr = Cuda::address(out, stream).raw();
        self.launch(
            stream,
            func,
            w,
            x,
            ptr,
            None,
            None,
            None,
            [
                rows as i32,
                k as i32,
                tokens as i32,
                ldo as i32,
                b1 as i32,
                b2 as i32,
                1,
                0,
            ],
            (plane_rows * k) as i64,
            (0, 0),
            [alpha, wscale, 0.0, 0.0],
            (rows.div_ceil(DG_BLOCK_ROWS), 1),
        )
    }

    /// The merged gate/up projection of every `(token, expert)` pair with
    /// SiTU applied: `out[pair][i]`, binary16, `i < rows / 2`. `w` is the
    /// stack of `stack` experts (`rows` = gate then up rows each), `ids`
    /// the expert of each pair, `x` the token rows (`pairs / topk` of
    /// them). `nv_out` writes the result in byte order, for an NVFP4 down
    /// projection.
    #[allow(clippy::too_many_arguments)]
    pub fn gate_up(
        &self,
        stream: &Arc<CudaStream>,
        w: HalfWeight<'_>,
        stack: usize,
        ids: &CudaSlice<i32>,
        escale: Option<&CudaSlice<f32>>,
        x: &CudaSlice<u16>,
        out: &mut CudaSlice<u16>,
        rows: usize,
        k: usize,
        pairs: usize,
        topk: usize,
        nv_out: bool,
        beta: f32,
        linear_beta: f32,
    ) -> Result<(), InklingError> {
        need("dg gate_up ids", ids.len(), pairs)?;
        need("dg gate_up x", x.len(), pairs.div_ceil(topk) * k)?;
        need("dg gate_up out", out.len(), pairs * rows / 2)?;
        self.check_stack(&w, stack, rows, k, rows / 2)?;
        let (format, alpha, wscale, wstride, wsstride) = dg_format(&w, rows, k);
        let ptr = Cuda::address(out, stream).raw();
        self.launch(
            stream,
            &self.gate_up[format],
            w,
            x,
            ptr,
            Some(ids),
            escale,
            None,
            [
                rows as i32,
                k as i32,
                1,
                0,
                0,
                0,
                topk as i32,
                i32::from(nv_out),
            ],
            0,
            (wstride, wsstride),
            [alpha, wscale, beta, linear_beta],
            ((rows / 2).div_ceil(8), pairs),
        )
    }

    /// The down projection of every pair, scaled by its router weight:
    /// `out[pair][n]`, fp32. `x` is `[pairs][k]`, in byte order when `w` is
    /// NVFP4.
    #[allow(clippy::too_many_arguments)]
    pub fn down(
        &self,
        stream: &Arc<CudaStream>,
        w: HalfWeight<'_>,
        stack: usize,
        ids: &CudaSlice<i32>,
        escale: Option<&CudaSlice<f32>>,
        x: &CudaSlice<u16>,
        pair_w: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        rows: usize,
        k: usize,
        pairs: usize,
    ) -> Result<(), InklingError> {
        need("dg down ids", ids.len(), pairs)?;
        need("dg down weights", pair_w.len(), pairs)?;
        need("dg down x", x.len(), pairs * k)?;
        need("dg down out", out.len(), pairs * rows)?;
        self.check_stack(&w, stack, rows, k, 8)?;
        let (format, alpha, wscale, wstride, wsstride) = dg_format(&w, rows, k);
        let ptr = Cuda::address(out, stream).raw();
        self.launch(
            stream,
            &self.down[format],
            w,
            x,
            ptr,
            Some(ids),
            escale,
            Some(pair_w),
            [rows as i32, k as i32, 1, 0, 0, 0, 1, 0],
            0,
            (wstride, wsstride),
            [alpha, wscale, 0.0, 0.0],
            (rows.div_ceil(DG_BLOCK_ROWS), pairs),
        )
    }

    fn check_stack(
        &self,
        w: &HalfWeight<'_>,
        stack: usize,
        rows: usize,
        k: usize,
        partner: usize,
    ) -> Result<(), InklingError> {
        match w {
            HalfWeight::Q8Records { .. } => Err(InklingError::Shape(
                "no expert decode GEMM for Q8_0 in records",
            )),
            HalfWeight::Q8_0 { q, scales } => {
                need("dg expert q8 weights", q.len(), stack * rows * k)?;
                need("dg expert q8 scales", scales.len(), stack * rows * k / 32)
            }
            HalfWeight::Bf16 { bytes, .. } => {
                need("dg expert bf16 weights", bytes.len(), stack * rows * k * 2)
            }
            HalfWeight::Nvfp4 {
                bytes,
                partner: packed,
                ..
            } => {
                if !k.is_multiple_of(64) {
                    return Err(InklingError::Shape(
                        "NVFP4 rows are whole 64-element blocks",
                    ));
                }
                // The kernel reads tiles, and its tiles are this launch's.
                if *packed != partner || !super::super::hgemm::nv4_tiles_fit(rows, partner) {
                    return Err(InklingError::Shape(
                        "the decode GEMM reads NVFP4 tile-major, in whole tiles of its own pairing",
                    ));
                }
                need(
                    "dg expert nvfp4 weights",
                    bytes.len(),
                    stack * rows * k / 64 * 36,
                )
            }
            HalfWeight::Iq2S {
                bytes,
                grid,
                partner: packed,
                ..
            } => {
                if !k.is_multiple_of(256)
                    || *packed != partner
                    || !super::super::hgemm::nv4_tiles_fit(rows, partner)
                {
                    return Err(InklingError::Shape(
                        "the decode GEMM reads IQ2_S tile-major, in whole tiles of its own pairing",
                    ));
                }
                need("iq2_s codebook", grid.len(), 1024)?;
                need(
                    "dg expert iq2_s weights",
                    bytes.len(),
                    stack * rows * k / 256 * super::super::hgemm::IQ2S_BLOCK_BYTES,
                )
            }
            HalfWeight::Q2_0 {
                bytes,
                partner: packed,
                ..
            } => {
                if !k.is_multiple_of(64)
                    || *packed != partner
                    || !super::super::hgemm::nv4_tiles_fit(rows, partner)
                {
                    return Err(InklingError::Shape(
                        "the decode GEMM reads Q2_0 tile-major, in whole tiles of its own pairing",
                    ));
                }
                need(
                    "dg expert q2_0 weights",
                    bytes.len(),
                    stack * rows * k / 64 * super::super::hgemm::Q2_0_BLOCK_BYTES,
                )
            }
            HalfWeight::Q6K { .. }
            | HalfWeight::Q5K { .. }
            | HalfWeight::Q4K { .. }
            | HalfWeight::Iq4Xs { .. }
            | HalfWeight::LowBit { .. } => Err(InklingError::Shape(
                "no expert decode GEMM for K-quant weights",
            )),
        }
    }
}
