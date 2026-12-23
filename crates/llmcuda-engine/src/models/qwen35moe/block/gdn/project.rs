//! The projections over weights as the file has them, and over the int8 copies.

use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream};
use llmcuda_backend::{Backend, KernelLaunch, LaunchDims, PushArg};
use llmcuda_cuda::Cuda;

use super::block::{GdnBlock, check_len};
use super::error::GdnBlockError;
use super::tiles::{
    BLOCK_Q8_0_BYTES, PROJ_ROWS, PROJ_WARPS, ProjQuant, Projection, Q6K_STAGE_BYTES,
    Q6K_STAGE_ELEMENTS, Q6K_STAGED_ROWS, QK8_0, proj_tile_for, quant_tile_for, split_tile_for,
};

impl GdnBlock {
    /// One projection of `x` (`[tokens][k_dim]`) over a repacked Q8_0
    /// matrix in fp32, whatever the row count: the split GEMV and its token
    /// tile, which [`Self::project_repacked`] takes below the tensor-core
    /// width. For rows that are not a pass's positions — the MTP block's
    /// input is a row a stream — and so are not what that width is about.
    /// `k_dim` must be a multiple of 512 and `n_rows` of 4.
    #[allow(clippy::too_many_arguments)]
    pub fn project_split(
        &self,
        stream: &Arc<CudaStream>,
        wq: &CudaSlice<i8>,
        ws: &CudaSlice<u16>,
        x: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        k_dim: usize,
        n_rows: usize,
        tokens: usize,
    ) -> Result<(), GdnBlockError> {
        self.launch_split_proj(stream, wq, ws, x, None, out, k_dim, n_rows, tokens)
    }

    /// Quantize `x` to int8 for the projections that take the tensor-core path.
    ///
    /// Called **twice** per layer, not once. `qkv` and `gate` both read the
    /// normed activations and contract over `hidden`, so they share a single
    /// quantization; `out` reads the gated core output and contracts over
    /// `value_dim`, so it needs its own. Only the first sharing is a saving —
    /// the second call genuinely re-quantizes different data.
    ///
    /// The buffer is allocated once, at the *widest* contraction the block
    /// runs, and the narrower call reuses the front of it. Sizing it to
    /// whichever call happens to come first would make the second call
    /// reallocate mid-pass, which `AGENTS.md` rule 6 forbids.
    /// Make the int8 activation buffers hold at least `tokens * k_dim`.
    pub(super) fn ensure_xq(
        &mut self,
        stream: &Arc<CudaStream>,
        tokens: usize,
        k_dim: usize,
    ) -> Result<(), GdnBlockError> {
        let need = tokens * k_dim;
        // The block's own projections contract over at most `widest`; a
        // caller's ([`Self::project_repacked`]) may be wider.
        let widest = (tokens * self.geometry.hidden.max(self.geometry.value_dim())).max(need);
        let have = self.xq.as_ref().is_some_and(|(q, _)| q.len() >= need);
        if !have {
            self.xq = Some((
                Cuda::alloc_zeros::<i8>(stream, widest)?,
                Cuda::alloc_zeros::<f32>(stream, widest / QK8_0)?,
            ));
        }
        Ok(())
    }

    pub(super) fn quantize_activations(
        &mut self,
        stream: &Arc<CudaStream>,
        x: &CudaSlice<f32>,
        tokens: usize,
        k_dim: usize,
    ) -> Result<(), GdnBlockError> {
        self.ensure_xq(stream, tokens, k_dim)?;
        let (q, sc) = self.xq.as_mut().expect("just allocated");
        // The buffers are sized for the widest projection this block runs and
        // reused by the narrower ones, so they are routinely longer than this
        // call needs; `quantize_rows` checks a lower bound for exactly that.
        self.mma
            .quantize_rows(stream, x, q, sc, tokens, k_dim)
            .map_err(GdnBlockError::Mma)?;
        Ok(())
    }

    /// The output projection with the block's residual folded in, at any
    /// width below the tensor-core floor.
    ///
    /// `out` is `linear_attn_out-N` and `summed` is `attn_residual-N`; both
    /// are written because `out` is a captured waypoint. Fusing the add at
    /// every width saves a `tensor_add` launch per GDN layer in the batched
    /// decode step.
    #[allow(clippy::too_many_arguments)]
    pub fn project_split_add(
        &self,
        stream: &Arc<CudaStream>,
        wq: &CudaSlice<i8>,
        ws: &CudaSlice<u16>,
        x: &CudaSlice<f32>,
        residual: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        summed: &mut CudaSlice<f32>,
        k_dim: usize,
        n_rows: usize,
        tokens: usize,
    ) -> Result<(), GdnBlockError> {
        check_len("split add residual", tokens * n_rows, residual.len())?;
        check_len("split add summed", tokens * n_rows, summed.len())?;
        self.launch_split_proj(
            stream,
            wq,
            ws,
            x,
            Some((residual, summed)),
            out,
            k_dim,
            n_rows,
            tokens,
        )
    }

    /// The one-token output projection with the block's residual folded in.
    ///
    /// [`Self::project_split_add`] at one token, kept as a named entry point
    /// because `run`'s single-stream decode is the path the batch-vs-single
    /// contract is stated against.
    #[allow(clippy::too_many_arguments)]
    pub fn project_split_gemv_add(
        &self,
        stream: &Arc<CudaStream>,
        wq: &CudaSlice<i8>,
        ws: &CudaSlice<u16>,
        x: &CudaSlice<f32>,
        residual: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        summed: &mut CudaSlice<f32>,
        k_dim: usize,
        n_rows: usize,
    ) -> Result<(), GdnBlockError> {
        self.project_split_add(stream, wq, ws, x, residual, out, summed, k_dim, n_rows, 1)
    }

    /// The one-token projection over the repacked split layout.
    ///
    /// The split layout exists because Q8_0's 34-byte block stride makes a
    /// straight per-block read straddle a sector boundary fifteen times in
    /// sixteen; the repacked quants are contiguous and 16-byte aligned, which
    /// is also what legalizes `gdn_proj_split_rows`'s `uint4` weight loads.
    #[allow(clippy::too_many_arguments)]
    pub fn project_split_gemv(
        &self,
        stream: &Arc<CudaStream>,
        wq: &CudaSlice<i8>,
        ws: &CudaSlice<u16>,
        x: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        k_dim: usize,
        n_rows: usize,
    ) -> Result<(), GdnBlockError> {
        self.launch_split_proj(stream, wq, ws, x, None, out, k_dim, n_rows, 1)
    }

    /// The split-layout projection tiled over tokens, for
    /// `1 < tokens < MMA_SPLIT_TOKENS`.
    ///
    /// The same `gdn_proj_split_rows` template as the one-token path, so the
    /// batch and single-stream chains agree bit for bit by construction —
    /// `gdn_proj_differential.rs` asserts it rather than trusting this
    /// sentence.
    #[allow(clippy::too_many_arguments)]
    pub fn project_split_tiled(
        &self,
        stream: &Arc<CudaStream>,
        wq: &CudaSlice<i8>,
        ws: &CudaSlice<u16>,
        x: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        k_dim: usize,
        n_rows: usize,
        tokens: usize,
    ) -> Result<(), GdnBlockError> {
        self.launch_split_proj(stream, wq, ws, x, None, out, k_dim, n_rows, tokens)
    }

    /// The `qkv` and `gate` projections of one activation under one grid.
    ///
    /// `(wq0, ws0) -> out0` over `n_rows0` rows and `(wq1, ws1) -> out1`
    /// over `n_rows1`, both contracting `x[tokens][k_dim]`. Every output is
    /// the chain of additions [`Self::project_split_gemv`] and
    /// [`Self::project_split_tiled`] would have produced for it — one grid,
    /// two matrices, the same body per warp group; `gdn_proj_differential`
    /// asserts the bit-equality. At decode width the two launches were 1.78
    /// and 0.89 waves each paying its own ramp; together they are one grid
    /// of 2.67.
    #[allow(clippy::too_many_arguments)]
    pub fn project_split_pair(
        &self,
        stream: &Arc<CudaStream>,
        first: (&CudaSlice<i8>, &CudaSlice<u16>, &mut CudaSlice<f32>, usize),
        second: (&CudaSlice<i8>, &CudaSlice<u16>, &mut CudaSlice<f32>, usize),
        x: &CudaSlice<f32>,
        k_dim: usize,
        tokens: usize,
    ) -> Result<(), GdnBlockError> {
        let (wq0, ws0, out0, n_rows0) = first;
        let (wq1, ws1, out1, n_rows1) = second;
        check_len("split pair x", tokens * k_dim, x.len())?;
        check_len("split pair out0", tokens * n_rows0, out0.len())?;
        check_len("split pair out1", tokens * n_rows1, out1.len())?;
        check_len("split pair wq0", n_rows0 * k_dim, wq0.len())?;
        check_len("split pair ws0", n_rows0 * k_dim / QK8_0, ws0.len())?;
        check_len("split pair wq1", n_rows1 * k_dim, wq1.len())?;
        check_len("split pair ws1", n_rows1 * k_dim / QK8_0, ws1.len())?;
        if tokens == 0 {
            return Err(GdnBlockError::ShapeMismatch {
                what: "split pair tokens",
                expected: 1,
                got: 0,
            });
        }
        if !k_dim.is_multiple_of(512) {
            return Err(GdnBlockError::ShapeMismatch {
                what: "split pair k_dim (must be a multiple of 512)",
                expected: k_dim.next_multiple_of(512),
                got: k_dim,
            });
        }
        let (slot, tt, rt) = split_tile_for(tokens);
        // The seam between the matrices must fall on a warp-group boundary,
        // or one group would read the end of one matrix and the start of
        // the other as a single row tile.
        for (what, n) in [
            (
                "split pair n_rows0 (must be a multiple of the row tile)",
                n_rows0,
            ),
            (
                "split pair n_rows1 (must be a multiple of the row tile)",
                n_rows1,
            ),
        ] {
            if !n.is_multiple_of(rt as usize) {
                return Err(GdnBlockError::ShapeMismatch {
                    what,
                    expected: n.next_multiple_of(rt as usize),
                    got: n,
                });
            }
        }
        let cfg = LaunchDims {
            grid_dim: (
                ((n_rows0 + n_rows1) as u32 / rt).div_ceil(PROJ_WARPS),
                (tokens as u32).div_ceil(tt),
                1,
            ),
            block_dim: (32, PROJ_WARPS, 1),
            shared_mem_bytes: 0,
        };
        let (k_i32, n0_i32, n1_i32, t_i32) =
            (k_dim as i32, n_rows0 as i32, n_rows1 as i32, tokens as i32);
        let mut builder = Cuda::launch(stream, &self.proj_split_pair[slot]);
        builder
            .arg(wq0)
            .arg(ws0)
            .arg(&mut *out0)
            .arg(&n0_i32)
            .arg(wq1)
            .arg(ws1)
            .arg(&mut *out1)
            .arg(&n1_i32)
            .arg(x)
            .arg(&k_i32)
            .arg(&t_i32);
        // SAFETY: a warp group covers RT whole rows of exactly one matrix
        // (both row counts are multiples of RT, checked above) under a grid
        // returning past `n_rows0 + n_rows1`; the token axis is covered by
        // `ceil(tokens / TT)` slices whose ragged tail takes the guarded
        // zero-padded path; every buffer was length-checked above against
        // exactly the extent the kernel indexes.
        unsafe { builder.launch(cfg) }?;
        Ok(())
    }

    /// Select and launch one `gdn_proj_split_*` entry point.
    ///
    /// Tile selection follows `proj_tile_for`'s rule — the smallest tile that
    /// covers `tokens` in a single grid.y slice, the widest tile in repeated
    /// slices past it — over `SPLIT_TILES`, whose row tile shrinks as the
    /// token tile grows to hold the accumulator array at or below 16 floats
    /// per thread.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_split_proj(
        &self,
        stream: &Arc<CudaStream>,
        wq: &CudaSlice<i8>,
        ws: &CudaSlice<u16>,
        x: &CudaSlice<f32>,
        add: Option<(&CudaSlice<f32>, &mut CudaSlice<f32>)>,
        out: &mut CudaSlice<f32>,
        k_dim: usize,
        n_rows: usize,
        tokens: usize,
    ) -> Result<(), GdnBlockError> {
        // Either may be a wider pass's buffer holding `tokens` rows of it.
        if x.len() < tokens * k_dim {
            check_len("split proj x", tokens * k_dim, x.len())?;
        }
        if out.len() < tokens * n_rows {
            check_len("split proj out", tokens * n_rows, out.len())?;
        }
        check_len("split proj wq", n_rows * k_dim, wq.len())?;
        check_len("split proj ws", n_rows * k_dim / QK8_0, ws.len())?;
        if tokens == 0 {
            return Err(GdnBlockError::ShapeMismatch {
                what: "split proj tokens",
                expected: 1,
                got: 0,
            });
        }
        // A lane owns 16 consecutive quants of a 512-element warp step, and a
        // warp group is RT whole rows; both are geometry facts (every
        // projection is 2,048 or 4,096 wide and 2,048-8,192 tall), checked so
        // a future geometry fails here rather than reading past a row.
        if !k_dim.is_multiple_of(512) {
            return Err(GdnBlockError::ShapeMismatch {
                what: "split proj k_dim (must be a multiple of 512)",
                expected: k_dim.next_multiple_of(512),
                got: k_dim,
            });
        }
        let (slot, tt, rt) = split_tile_for(tokens);
        if !n_rows.is_multiple_of(rt as usize) {
            return Err(GdnBlockError::ShapeMismatch {
                what: "split proj n_rows (must be a multiple of the row tile)",
                expected: n_rows.next_multiple_of(rt as usize),
                got: n_rows,
            });
        }
        let kernel = match add {
            Some(_) => &self.proj_split_add[slot],
            None => &self.proj_split[slot],
        };
        let cfg = LaunchDims {
            grid_dim: (
                (n_rows as u32 / rt).div_ceil(PROJ_WARPS),
                (tokens as u32).div_ceil(tt),
                1,
            ),
            block_dim: (32, PROJ_WARPS, 1),
            shared_mem_bytes: 0,
        };
        let (k_i32, n_i32, t_i32) = (k_dim as i32, n_rows as i32, tokens as i32);
        let mut builder = Cuda::launch(stream, kernel);
        builder.arg(wq).arg(ws).arg(x);
        if let Some((residual, summed)) = add {
            builder.arg(residual);
            builder.arg(&mut *out);
            builder.arg(summed);
        } else {
            builder.arg(&mut *out);
        }
        builder.arg(&k_i32).arg(&n_i32).arg(&t_i32);
        // SAFETY: a warp group covers RT whole rows (`n_rows % RT` checked
        // above) under a grid returning past `n_rows`; the token axis is
        // covered by `ceil(tokens / TT)` slices whose ragged tail takes the
        // guarded zero-padded path; every buffer was length-checked above
        // against exactly the extent the kernel indexes.
        unsafe { builder.launch(cfg) }?;
        Ok(())
    }

    /// `out[t][n] = sum_k weight[n][k] * x[t][k]`.
    ///
    /// `k_dim` is the GGUF tensor's `ne[0]` — the *input* width — and `n_rows`
    /// its `ne[1]`. Getting those the wrong way round is the transposed
    /// comparison `docs/ORACLE.md` section 6.1 exists to prevent, so they are
    /// named for the file's convention rather than for a matrix one.
    #[allow(clippy::too_many_arguments)]
    pub fn project(
        &self,
        stream: &Arc<CudaStream>,
        weight: Projection<'_>,
        x: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        k_dim: usize,
        n_rows: usize,
        tokens: usize,
    ) -> Result<(), GdnBlockError> {
        // Either may be a wider pass's buffer holding `tokens` rows of it.
        if x.len() < tokens * k_dim {
            check_len("project x", tokens * k_dim, x.len())?;
        }
        if out.len() < tokens * n_rows {
            check_len("project out", tokens * n_rows, out.len())?;
        }
        if !k_dim.is_multiple_of(QK8_0) {
            return Err(GdnBlockError::ShapeMismatch {
                what: "project k_dim (must be a whole number of Q8_0 blocks)",
                expected: k_dim.next_multiple_of(QK8_0),
                got: k_dim,
            });
        }
        if tokens == 0 || n_rows == 0 {
            return Ok(());
        }

        let cfg = LaunchDims {
            grid_dim: ((n_rows as u32).div_ceil(PROJ_WARPS), tokens as u32, 1),
            block_dim: (32, PROJ_WARPS, 1),
            shared_mem_bytes: 0,
        };
        let k_i32 = k_dim as i32;
        let n_i32 = n_rows as i32;
        let t_i32 = tokens as i32;

        match weight {
            Projection::Q8_0(bytes) => {
                let expected = n_rows * k_dim / QK8_0 * BLOCK_Q8_0_BYTES;
                if bytes.len() != expected {
                    return Err(GdnBlockError::ShapeMismatch {
                        what: "project Q8_0 weight (bytes)",
                        expected,
                        got: bytes.len(),
                    });
                }
                // One token has nothing to tile: the weight is already read
                // exactly once, and the tiled kernel would carry seven unused
                // accumulators per thread for no benefit. Above one token the
                // untiled kernel re-reads the whole weight matrix per token,
                // which was 59.1% of a 512-token prefill pass.
                if tokens == 1 {
                    let mut builder = Cuda::launch(stream, &self.proj_q8_0);
                    builder
                        .arg(bytes)
                        .arg(x)
                        .arg(&mut *out)
                        .arg(&k_i32)
                        .arg(&n_i32);
                    // SAFETY: one warp per output row over a grid covering
                    // `n_rows` rows and returning above it, so the last byte
                    // any lane reads is `(n_rows - 1) * (k_dim/32) * 34 + 33`,
                    // which is the length checked immediately above. `x` and
                    // `out` were length-checked against `tokens * k_dim` and
                    // `tokens * n_rows`.
                    unsafe { builder.launch(cfg) }?;
                } else {
                    let (slot, tile) = proj_tile_for(tokens);
                    let rows = PROJ_ROWS[slot];
                    let tiled = LaunchDims {
                        grid_dim: (
                            (n_rows as u32).div_ceil(PROJ_WARPS * rows),
                            (tokens as u32).div_ceil(tile),
                            1,
                        ),
                        block_dim: (32, PROJ_WARPS, 1),
                        shared_mem_bytes: 0,
                    };
                    let mut builder = Cuda::launch(stream, &self.proj_tiled[slot]);
                    builder
                        .arg(bytes)
                        .arg(x)
                        .arg(&mut *out)
                        .arg(&k_i32)
                        .arg(&n_i32)
                        .arg(&t_i32);
                    // SAFETY: as above for the weight, which is indexed
                    // identically. The token axis is covered by
                    // `ceil(tokens / PROJ_TILE)` blocks that return above
                    // `n_tokens`, and the ragged final tile takes the guarded
                    // path, so no lane reads `x` or writes `out` past
                    // `tokens - 1`.
                    unsafe { builder.launch(tiled) }?;
                }
            }
            Projection::F32(values) => {
                check_len("project f32 weight", n_rows * k_dim, values.len())?;
                let mut builder = Cuda::launch(stream, &self.proj_f32);
                builder
                    .arg(values)
                    .arg(x)
                    .arg(&mut *out)
                    .arg(&k_i32)
                    .arg(&n_i32);
                // SAFETY: as above, with the weight indexed by
                // `n * k_dim + i` for `i < k_dim`, which is the length checked.
                unsafe { builder.launch(cfg) }?;
            }
            Projection::Quant(bytes, fmt) => {
                // A k-quant's scales are indexed per superblock, so a `k_dim`
                // that is not a whole number of them would read a scale from the
                // wrong group -- finite and wrong, not a fault. Checked here
                // rather than assumed, because the outer check above only knows
                // about Q8_0's 32.
                if !k_dim.is_multiple_of(fmt.k_multiple()) {
                    return Err(GdnBlockError::ShapeMismatch {
                        what: "project k_dim (must be a whole number of blocks \
                           for this format)",
                        expected: k_dim.next_multiple_of(fmt.k_multiple()),
                        got: k_dim,
                    });
                }
                let expected = n_rows * fmt.row_bytes(k_dim);
                if bytes.len() != expected {
                    return Err(GdnBlockError::ShapeMismatch {
                        what: "project quantized weight (bytes)",
                        expected,
                        got: bytes.len(),
                    });
                }
                if fmt == ProjQuant::Q6K && k_dim.is_multiple_of(Q6K_STAGE_ELEMENTS) {
                    let (slot, tile) = quant_tile_for(tokens);
                    let rows = Q6K_STAGED_ROWS[slot];
                    if n_rows.is_multiple_of(rows as usize) {
                        let staged_cfg = LaunchDims {
                            grid_dim: (
                                (n_rows as u32).div_ceil(PROJ_WARPS * rows),
                                (tokens as u32).div_ceil(tile),
                                1,
                            ),
                            block_dim: (32, PROJ_WARPS, 1),
                            shared_mem_bytes: PROJ_WARPS * rows * Q6K_STAGE_BYTES as u32,
                        };
                        let mut builder = Cuda::launch(stream, &self.proj_q6_k_staged[slot]);
                        builder
                            .arg(bytes)
                            .arg(x)
                            .arg(&mut *out)
                            .arg(&k_i32)
                            .arg(&n_i32)
                            .arg(&t_i32);
                        // SAFETY: `bytes.len() == n_rows * row_bytes(k_dim)`
                        // was checked above, `n_rows` is a whole number of
                        // row tiles, and a row of `k_dim / 1024` stages is
                        // read in whole stages, so no load passes the last
                        // row. Token slots past `tokens` read token
                        // `tokens - 1` and store nothing.
                        unsafe { builder.launch(staged_cfg) }?;
                        return Ok(());
                    }
                }
                let tiled_family = match fmt {
                    ProjQuant::Q6K => Some(&self.proj_q6_k_tiled),
                    ProjQuant::Q4K => Some(&self.proj_q4_k_tiled),
                    ProjQuant::Q5K => Some(&self.proj_q5_k_tiled),
                    ProjQuant::Bf16 => Some(&self.proj_bf16_tiled),
                    _ => None,
                };
                if let Some(family) = tiled_family {
                    let (slot, tile) = quant_tile_for(tokens);
                    let tiled_cfg = LaunchDims {
                        grid_dim: (
                            (n_rows as u32).div_ceil(PROJ_WARPS),
                            (tokens as u32).div_ceil(tile),
                            1,
                        ),
                        block_dim: (32, PROJ_WARPS, 1),
                        shared_mem_bytes: 0,
                    };
                    let mut builder = Cuda::launch(stream, &family[slot]);
                    builder
                        .arg(bytes)
                        .arg(x)
                        .arg(&mut *out)
                        .arg(&k_i32)
                        .arg(&n_i32)
                        .arg(&t_i32);
                    // SAFETY: `k_dim` is a whole number of `fmt` blocks and
                    // `bytes.len() == n_rows * fmt.row_bytes(k_dim)` were
                    // checked above; `grid_dim.y` covers `tokens` with out-of-
                    // bounds token slots guarded against `n_tokens`.
                    unsafe { builder.launch(tiled_cfg) }?;
                } else {
                    let mut builder = Cuda::launch(stream, &self.proj_quant[fmt.index()]);
                    builder
                        .arg(bytes)
                        .arg(x)
                        .arg(&mut *out)
                        .arg(&k_i32)
                        .arg(&n_i32);
                    // SAFETY: one warp per output row over a grid covering `n_rows`
                    // and returning above it, so the last byte any lane reads is
                    // inside `n_rows * row_bytes(k_dim)` -- the length checked
                    // immediately above, against the same `row_bytes` the kernel
                    // strides by. There is no token tile, so `x` and `out` are
                    // indexed exactly as the untiled Q8_0 kernel indexes them.
                    unsafe { builder.launch(cfg) }?;
                }
            }
        }
        Ok(())
    }
}
