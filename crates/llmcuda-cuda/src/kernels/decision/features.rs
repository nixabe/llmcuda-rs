//! From hidden states to an option's features and score.

use std::sync::Arc;

use cudarc::driver::CudaStream;
use llmcuda_backend::{Backend, KernelLaunch, LaunchDims, PushArg};

use super::format::{DecisionKernelError, DevicePtr, RowFormat, RowNorm, shape};
use super::kernels::{DecisionKernels, ROW_THREADS, grid_1d, i32_of};
use crate::backend::Cuda;

impl DecisionKernels {
    /// `out[s] = mean over span s of LayerNorm(x[t])`, spans as `(start,
    /// end)` i32 pairs every `stride` ints.
    ///
    /// # Safety
    /// Every pointer must address live device memory covering the shape, and
    /// every span must be non-empty and inside `x` and `stats`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn span_mean(
        &self,
        stream: &Arc<CudaStream>,
        x: DevicePtr,
        ldx: usize,
        cols: usize,
        norm: RowNorm,
        spans: DevicePtr,
        stride: usize,
        nspans: usize,
        out: DevicePtr,
        ldo: usize,
    ) -> Result<(), DecisionKernelError> {
        if nspans == 0 {
            return Ok(());
        }
        let (cols_i, stride_i, n_i) = (
            i32_of(cols, "span cols")?,
            i32_of(stride, "span stride")?,
            i32_of(nspans, "spans")?,
        );
        let (ldx, ldo) = (ldx as i64, ldo as i64);
        // SAFETY: the caller guarantees the operands.
        unsafe {
            Cuda::launch(stream, &self.span_mean)
                .arg(&x)
                .arg(&ldx)
                .arg(&cols_i)
                .arg(&norm.stats)
                .arg(&norm.weight)
                .arg(&norm.bias)
                .arg(&spans)
                .arg(&stride_i)
                .arg(&n_i)
                .arg(&out)
                .arg(&ldo)
                .launch(LaunchDims {
                    grid_dim: (grid_1d(cols, ROW_THREADS), nspans as u32, 1),
                    block_dim: (ROW_THREADS, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// `out[s] = mean over span s of table row tokens[t]`, rows stored in
    /// GGUF format `fmt`.
    ///
    /// # Safety
    /// Every pointer must address live device memory covering the shape, and
    /// every token id inside a span must name a row of `table`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn lexical(
        &self,
        stream: &Arc<CudaStream>,
        table: DevicePtr,
        fmt: RowFormat,
        cols: usize,
        tokens: DevicePtr,
        spans: DevicePtr,
        stride: usize,
        nspans: usize,
        out: DevicePtr,
        ldo: usize,
    ) -> Result<(), DecisionKernelError> {
        if nspans == 0 {
            return Ok(());
        }
        let row_bytes = fmt
            .row_bytes(cols)
            .ok_or_else(|| shape(format!("{cols} columns are not whole {fmt:?} blocks")))?
            as i64;
        let (fmt_i, cols_i, stride_i, n_i) = (
            fmt as i32,
            i32_of(cols, "lexical cols")?,
            i32_of(stride, "span stride")?,
            i32_of(nspans, "spans")?,
        );
        let ldo = ldo as i64;
        // SAFETY: the caller guarantees the operands.
        unsafe {
            Cuda::launch(stream, &self.lexical)
                .arg(&table)
                .arg(&fmt_i)
                .arg(&row_bytes)
                .arg(&cols_i)
                .arg(&tokens)
                .arg(&spans)
                .arg(&stride_i)
                .arg(&n_i)
                .arg(&out)
                .arg(&ldo)
                .launch(LaunchDims {
                    grid_dim: (grid_1d(cols, ROW_THREADS), nspans as u32, 1),
                    block_dim: (ROW_THREADS, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// `y[o] += src[owner(o)]`, the owner index at `spans[o * stride + 2]`.
    ///
    /// # Safety
    /// Every pointer must address live device memory covering the shape, and
    /// every owner must name a row of `src`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn add_owner_rows(
        &self,
        stream: &Arc<CudaStream>,
        y: DevicePtr,
        ldy: usize,
        src: DevicePtr,
        lds: usize,
        spans: DevicePtr,
        stride: usize,
        n: usize,
        cols: usize,
    ) -> Result<(), DecisionKernelError> {
        if n == 0 {
            return Ok(());
        }
        let (stride_i, n_i, cols_i) = (
            i32_of(stride, "span stride")?,
            i32_of(n, "rows")?,
            i32_of(cols, "cols")?,
        );
        let (ldy, lds) = (ldy as i64, lds as i64);
        // SAFETY: the caller guarantees the operands.
        unsafe {
            Cuda::launch(stream, &self.add_owner_rows)
                .arg(&y)
                .arg(&ldy)
                .arg(&src)
                .arg(&lds)
                .arg(&spans)
                .arg(&stride_i)
                .arg(&n_i)
                .arg(&cols_i)
                .launch(LaunchDims {
                    grid_dim: (grid_1d(cols, ROW_THREADS), n as u32, 1),
                    block_dim: (ROW_THREADS, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// Each question's option summary and its field vector (see the kernel).
    ///
    /// # Safety
    /// Every pointer must address live device memory covering the shape;
    /// every option's owner must be `< nq` and every question type `< 3`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn question_fields(
        &self,
        stream: &Arc<CudaStream>,
        opts: DevicePtr,
        ldo: usize,
        n_opts: usize,
        ospans: DevicePtr,
        ostride: usize,
        base: DevicePtr,
        ldb: usize,
        gproj: DevicePtr,
        type_embd: DevicePtr,
        qspans: DevicePtr,
        qstride: usize,
        nq: usize,
        summary_norm: (DevicePtr, DevicePtr),
        eps: f32,
        weights: DevicePtr,
        fields: DevicePtr,
        ldf: usize,
        width: usize,
    ) -> Result<(), DecisionKernelError> {
        if nq == 0 {
            return Ok(());
        }
        let (n_i, os_i, qs_i, w_i) = (
            i32_of(n_opts, "options")?,
            i32_of(ostride, "option stride")?,
            i32_of(qstride, "question stride")?,
            i32_of(width, "width")?,
        );
        let (ldo, ldb, ldf) = (ldo as i64, ldb as i64, ldf as i64);
        let scale = 1.0 / (width as f32).sqrt();
        let smem = u32::try_from(width * 4).map_err(|_| shape("width".into()))?;
        // SAFETY: the caller guarantees the operands.
        unsafe {
            Cuda::launch(stream, &self.question_fields)
                .arg(&opts)
                .arg(&ldo)
                .arg(&n_i)
                .arg(&ospans)
                .arg(&os_i)
                .arg(&base)
                .arg(&ldb)
                .arg(&gproj)
                .arg(&type_embd)
                .arg(&qspans)
                .arg(&qs_i)
                .arg(&summary_norm.0)
                .arg(&summary_norm.1)
                .arg(&eps)
                .arg(&weights)
                .arg(&fields)
                .arg(&ldf)
                .arg(&w_i)
                .arg(&scale)
                .launch(LaunchDims {
                    grid_dim: (nq as u32, 1, 1),
                    block_dim: (ROW_THREADS, 1, 1),
                    shared_mem_bytes: smem,
                })?;
        }
        Ok(())
    }

    /// The scorer's features and each option's (prior, cosine).
    ///
    /// # Safety
    /// Every pointer must address live device memory covering the shape,
    /// and every option's owner must name a row of `fieldn` and `qmean`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn features(
        &self,
        stream: &Arc<CudaStream>,
        fieldn: DevicePtr,
        ldf: usize,
        optn: DevicePtr,
        ldo: usize,
        ospans: DevicePtr,
        ostride: usize,
        n_opts: usize,
        qmean: DevicePtr,
        ldq: usize,
        global: DevicePtr,
        lexical: DevicePtr,
        ldl: usize,
        hidden: usize,
        width: usize,
        feat: DevicePtr,
        ldfeat: usize,
        aux: DevicePtr,
    ) -> Result<(), DecisionKernelError> {
        if n_opts == 0 {
            return Ok(());
        }
        let (os_i, n_i, h_i, w_i) = (
            i32_of(ostride, "option stride")?,
            i32_of(n_opts, "options")?,
            i32_of(hidden, "hidden")?,
            i32_of(width, "width")?,
        );
        let (ldf, ldo, ldq, ldl, ldfeat) = (
            ldf as i64,
            ldo as i64,
            ldq as i64,
            ldl as i64,
            ldfeat as i64,
        );
        // SAFETY: the caller guarantees the operands.
        unsafe {
            Cuda::launch(stream, &self.features)
                .arg(&fieldn)
                .arg(&ldf)
                .arg(&optn)
                .arg(&ldo)
                .arg(&ospans)
                .arg(&os_i)
                .arg(&n_i)
                .arg(&qmean)
                .arg(&ldq)
                .arg(&global)
                .arg(&lexical)
                .arg(&ldl)
                .arg(&h_i)
                .arg(&w_i)
                .arg(&feat)
                .arg(&ldfeat)
                .arg(&aux)
                .launch(LaunchDims {
                    grid_dim: (n_opts as u32, 1, 1),
                    block_dim: (ROW_THREADS, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// `scores[o] = prior_scale * prior + gate * (joint_scale * cosine +
    /// h[o] . w_out + b_out)`, `scales = [prior_scale, joint_scale, gate]`.
    ///
    /// # Safety
    /// Every pointer must address live device memory covering the shape.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn final_scores(
        &self,
        stream: &Arc<CudaStream>,
        h: DevicePtr,
        ldh: usize,
        n_opts: usize,
        width: usize,
        w_out: DevicePtr,
        b_out: f32,
        aux: DevicePtr,
        scales: [f32; 3],
        scores: DevicePtr,
    ) -> Result<(), DecisionKernelError> {
        if n_opts == 0 {
            return Ok(());
        }
        let (n_i, w_i) = (i32_of(n_opts, "options")?, i32_of(width, "width")?);
        let ldh = ldh as i64;
        let [prior, joint, gate] = scales;
        // SAFETY: the caller guarantees the operands.
        unsafe {
            Cuda::launch(stream, &self.final_scores)
                .arg(&h)
                .arg(&ldh)
                .arg(&n_i)
                .arg(&w_i)
                .arg(&w_out)
                .arg(&b_out)
                .arg(&aux)
                .arg(&prior)
                .arg(&joint)
                .arg(&gate)
                .arg(&scores)
                .launch(LaunchDims {
                    grid_dim: (grid_1d(n_opts * 32, ROW_THREADS), 1, 1),
                    block_dim: (ROW_THREADS, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }
}
