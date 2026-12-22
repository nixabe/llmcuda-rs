//! `muse-glimmer`'s vision tower (`muse-glimmer-1.5`) on HIP: what a
//! block launches besides its products, which are this module's (`gq`).
//!
//! The kernels are `native/gq_muse_vision.h`; the reference they are held
//! to is `llmcuda_kernels::muse_vision::raster`. Activations are fp32 token rows;
//! the attention reads binary16 queries, keys and values. The tower runs in
//! llama.cpp's window-grouped token order, so a windowed layer's query reads
//! one interval of keys, which `range` gives it.

use std::sync::Arc;

use llmcuda_backend::{Backend, DeviceAddress, KernelLaunch, PushArg};

use super::{GqError, Span, grid};
use crate::dev::{Cuda, CudaContext, CudaFunction, CudaStream, DriverError};

/// Dims of a head of the tower.
pub const VISION_HEAD: usize = 96;

/// Widest row the LayerNorm takes: two values a thread of 1,024.
const LN_MAX: usize = 2048;

/// The source of [`GqMuseVision`]'s kernels.
pub fn muse_vision_source() -> String {
    let mut src = String::new();
    src.push_str(include_str!("../native/wmma.h"));
    src.push_str(include_str!("../native/gq_muse_vision.h"));
    src
}

/// What `gv_bias` does with its rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bias {
    /// `x += b`.
    Add,
    /// `x = gelu_erf(x + b)`, erf's GELU.
    Gelu,
    /// `res += x + b`: a branch into the residual stream.
    Residual,
}

/// The tower's kernels on one device.
pub struct GqMuseVision {
    ln: CudaFunction,
    bias: CudaFunction,
    qkv: CudaFunction,
    attn: CudaFunction,
    merge: CudaFunction,
}

impl GqMuseVision {
    /// Compile and load the kernels for the device `ctx` is on.
    pub fn new(ctx: &Arc<CudaContext>) -> Result<Self, GqError> {
        let image = Cuda::compile(ctx, &muse_vision_source(), "muse-glimmer vision kernels")
            .map_err(|why| GqError::Driver(DriverError::Kernels(why)))?;
        let module = Cuda::load(ctx, &image)?;
        let k = |name: &str| Cuda::kernel(&module, name);
        Ok(Self {
            ln: k("gv_ln")?,
            bias: k("gv_bias")?,
            qkv: k("gv_qkv")?,
            attn: k("gv_attn")?,
            merge: k("gv_merge")?,
        })
    }

    /// `out = layer_norm(x) * w + b`, `rows` rows of `n`, the variance
    /// biased (ggml_norm). `out` may be `x`.
    #[allow(clippy::too_many_arguments)]
    pub fn layer_norm(
        &self,
        stream: &Arc<CudaStream>,
        x: Span<'_>,
        w: Span<'_>,
        b: Span<'_>,
        out: Span<'_>,
        rows: usize,
        n: usize,
        eps: f32,
    ) -> Result<(), GqError> {
        if n == 0 || n > LN_MAX {
            return Err(GqError::Shape(format!(
                "layer norm: rows of {n}; it takes 1 to {LN_MAX}"
            )));
        }
        if rows == 0 {
            return Ok(());
        }
        let x = x.floats("layer norm: the rows", rows * n)?;
        let w = w.floats("layer norm: the weight", n)?;
        let b = b.floats("layer norm: the bias", n)?;
        let out = out.floats("layer norm: the output", rows * n)?;
        let n32 = n as i32;
        let mut l = Cuda::launch(stream, &self.ln);
        l.arg(&x).arg(&w).arg(&b).arg(&out).arg(&n32).arg(&eps);
        // SAFETY: six arguments in the kernel's order; a block a row,
        // reading and writing that row: the extents checked above.
        unsafe { l.launch(grid(rows, 1, 1, 1024, 0)) }?;
        Ok(())
    }

    /// The bias `b` (none with `None`) over `rows` rows of `n` of `x`, as
    /// `mode` says; `res` is the residual stream [`Bias::Residual`] adds
    /// into, and is not read otherwise.
    #[allow(clippy::too_many_arguments)]
    pub fn bias(
        &self,
        stream: &Arc<CudaStream>,
        x: Span<'_>,
        b: Option<Span<'_>>,
        res: Option<Span<'_>>,
        rows: usize,
        n: usize,
        mode: Bias,
    ) -> Result<(), GqError> {
        let total = rows * n;
        if total == 0 {
            return Ok(());
        }
        let x = x.floats("bias: the rows", total)?;
        let b = match b {
            Some(b) => b.floats("bias: the bias", n)?,
            None => DeviceAddress::from_raw(0),
        };
        let res = match (mode, res) {
            (Bias::Residual, Some(r)) => r.floats("bias: the residual", total)?,
            (Bias::Residual, None) => {
                return Err(GqError::Shape("bias: a residual add with no stream".into()));
            }
            _ => DeviceAddress::from_raw(0),
        };
        let (rows64, n32) = (rows as i64, n as i32);
        let mode32: i32 = match mode {
            Bias::Add => 0,
            Bias::Gelu => 1,
            Bias::Residual => 2,
        };
        let mut l = Cuda::launch(stream, &self.bias);
        l.arg(&x)
            .arg(&b)
            .arg(&res)
            .arg(&rows64)
            .arg(&n32)
            .arg(&mode32);
        // SAFETY: six arguments in the kernel's order; a thread an element
        // of the extents checked above.
        unsafe { l.launch(grid(total.div_ceil(256), 1, 1, 256, 0)) }?;
        Ok(())
    }

    /// The projections' biases, the queries' and keys' two-dimensional
    /// rotation by `pos` (`[rows][2]`, a patch's column and row, from 1),
    /// and all three into binary16, `[rows][heads][96]`.
    #[allow(clippy::too_many_arguments)]
    pub fn qkv(
        &self,
        stream: &Arc<CudaStream>,
        qkv: [Span<'_>; 3],
        biases: [Span<'_>; 3],
        pos: Span<'_>,
        out16: [Span<'_>; 3],
        rows: usize,
        heads: usize,
        theta: f32,
    ) -> Result<(), GqError> {
        if rows == 0 {
            return Ok(());
        }
        let width = heads * VISION_HEAD;
        let [q, k, v] = qkv;
        let q = q.floats("qkv: the queries", rows * width)?;
        let k = k.floats("qkv: the keys", rows * width)?;
        let v = v.floats("qkv: the values", rows * width)?;
        let [bq, bk, bv] = biases;
        let bq = bq.floats("qkv: the query bias", width)?;
        let bk = bk.floats("qkv: the key bias", width)?;
        let bv = bv.floats("qkv: the value bias", width)?;
        let pos = pos.ints("qkv: the positions", 2 * rows)?;
        let [q16, k16, v16] = out16;
        let q16 = q16.hold::<u16>("qkv: the binary16 queries", rows * width)?;
        let k16 = k16.hold::<u16>("qkv: the binary16 keys", rows * width)?;
        let v16 = v16.hold::<u16>("qkv: the binary16 values", rows * width)?;
        let heads32 = heads as i32;
        let mut l = Cuda::launch(stream, &self.qkv);
        l.arg(&q)
            .arg(&k)
            .arg(&v)
            .arg(&bq)
            .arg(&bk)
            .arg(&bv)
            .arg(&pos)
            .arg(&q16)
            .arg(&k16)
            .arg(&v16)
            .arg(&heads32)
            .arg(&theta);
        // SAFETY: twelve arguments in the kernel's order; a block a (row,
        // head), a thread a pair of its dims: the extents checked above.
        unsafe { l.launch(grid(rows, heads, 1, VISION_HEAD / 2, 0)) }?;
        Ok(())
    }

    /// `out[row][h] = softmax(q k^T * scale) v` over `rows` token rows of
    /// `heads` heads, binary16 inputs `[rows][heads][96]`, fp32 out; a row
    /// reads the keys `range` gives it (`[rows][2]`, `[lo, hi)`), or all of
    /// them with `None`.
    #[allow(clippy::too_many_arguments)]
    pub fn attention(
        &self,
        stream: &Arc<CudaStream>,
        qkv16: [Span<'_>; 3],
        range: Option<Span<'_>>,
        out: Span<'_>,
        rows: usize,
        heads: usize,
        scale: f32,
    ) -> Result<(), GqError> {
        if rows == 0 {
            return Ok(());
        }
        let width = heads * VISION_HEAD;
        let [q, k, v] = qkv16;
        let q = q.hold::<u16>("attention: the queries", rows * width)?;
        let k = k.hold::<u16>("attention: the keys", rows * width)?;
        let v = v.hold::<u16>("attention: the values", rows * width)?;
        let range = match range {
            Some(r) => r.ints("attention: the key ranges", 2 * rows)?,
            None => DeviceAddress::from_raw(0),
        };
        let out = out.floats("attention: the output", rows * width)?;
        let (rows32, heads32) = (rows as i32, heads as i32);
        let mut l = Cuda::launch(stream, &self.attn);
        l.arg(&q)
            .arg(&k)
            .arg(&v)
            .arg(&range)
            .arg(&out)
            .arg(&rows32)
            .arg(&heads32)
            .arg(&scale);
        // SAFETY: eight arguments in the kernel's order; a wave a (head,
        // tile of sixteen rows), reading the rows and the key ranges each
        // row names, which the caller makes intervals of `[0, rows)`.
        unsafe { l.launch(grid(heads, rows.div_ceil(16), 1, 32, 0)) }?;
        Ok(())
    }

    /// The 2 x 2 merge into `outs` rows of `4 width`: `out[o][c * 4 + s] =
    /// x[src[o * 4 + s]][c]`; `x` holds `rows` rows of `width`.
    #[allow(clippy::too_many_arguments)]
    pub fn merge(
        &self,
        stream: &Arc<CudaStream>,
        x: Span<'_>,
        src: Span<'_>,
        out: Span<'_>,
        rows: usize,
        outs: usize,
        width: usize,
    ) -> Result<(), GqError> {
        if outs == 0 {
            return Ok(());
        }
        if outs * 4 > rows {
            return Err(GqError::Shape(format!(
                "merge: {outs} rows of four from {rows}"
            )));
        }
        let x = x.floats("merge: the rows", rows * width)?;
        let src = src.ints("merge: the sources", 4 * outs)?;
        let out = out.floats("merge: the output", outs * 4 * width)?;
        let width32 = width as i32;
        let mut l = Cuda::launch(stream, &self.merge);
        l.arg(&x).arg(&src).arg(&out).arg(&width32);
        // SAFETY: four arguments in the kernel's order; a block an output
        // row, reading the rows `src` names, which the caller keeps below
        // `rows`.
        unsafe { l.launch(grid(outs, 1, 1, 256, 0)) }?;
        Ok(())
    }
}
