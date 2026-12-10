//! The glue kernels of the DFlash2 drafter for Qwen4-35B-A3B.
//!
//! The drafter's products, norms, rope and attention are existing kernels.
//! What it adds is small: the dynamic convolution wrapped around each
//! sublayer, and the head's largest candidates a position, which the
//! selector's walk reads on the host. CPU references are in
//! `llmcuda_kernels::dflash2`; the algorithm is llama.cpp's
//! `src/models/dflash2.cpp` (`build_dflash2_conv`, and the `ggml_top_k` of
//! `build_dflash2_selector`).

use crate::dev::{Cuda, CudaContext, CudaFunction, CudaSlice, CudaStream};
use llmcuda_backend::{Backend, KernelLaunch, PushArg};
use std::sync::Arc;

use super::inkling::{InklingError, cfg, need};

/// Threads of the block that picks a row's candidates.
const TOP_THREADS: u32 = 1024;

/// Most candidates a row [`Dflash2Kernels::top_k`] picks.
pub const MAX_TOP_K: usize = 64;

const SRC: &str = r#"
extern "C" {

// A two-tap dynamic convolution along a block's rows, a channel at a time:
//   out[i][c] = (dyn[i][s][0][c / group] + base[s][0][c]) * x[i][c]
//             + (dyn[i][s][1][c / group] + base[s][1][c]) * x[i - 1][c]
// with x[-1] zero. `dyn` is `[rows][2 sides][2 taps][n / group]`, `base`
// `[2 sides][2 taps][n]`, `s` the side. `out` is not `x`.
__global__ void df2_conv(const float* x, const float* dyn, const float* base, float* out,
                         int rows, int n, int group, int side) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long)rows * n) return;
    int r = (int)(i / n);
    int c = (int)(i - (long long)r * n);
    int groups = n / group;
    const float* d = dyn + (long long)r * 4 * groups + (long long)side * 2 * groups;
    const float* b = base + (long long)side * 2 * n;
    int g = c / group;
    float acc = (d[g] + b[c]) * x[i];
    if (r > 0) acc += (d[groups + g] + b[n + c]) * x[i - n];
    out[i] = acc;
}

// The `k` largest of each row's `vocab` values, largest first, the lowest
// index first among equals: `ids[row][k]` and `values[row][k]`. A block a
// row; pick `j` is the largest of what orders after pick `j - 1`.
__global__ void df2_top_k(const float* logits, int vocab, int k, int* ids, float* values) {
    __shared__ float best[1024];
    __shared__ int at[1024];
    const float* row = logits + (long long)blockIdx.x * vocab;
    int t = threadIdx.x;
    // NVRTC has no include path, so no INFINITY macro.
    const float ninf = __int_as_float(0xff800000);
    float pv = __int_as_float(0x7f800000);
    int pid = -1;
    for (int j = 0; j < k; ++j) {
        float v = ninf;
        int id = 0x7fffffff;
        for (int i = t; i < vocab; i += blockDim.x) {
            float x = row[i];
            bool after = x < pv || (x == pv && i > pid);
            if (after && (x > v || (x == v && i < id))) { v = x; id = i; }
        }
        best[t] = v;
        at[t] = id;
        __syncthreads();
        for (int half = blockDim.x / 2; half > 0; half >>= 1) {
            if (t < half) {
                float o = best[t + half];
                int oi = at[t + half];
                if (o > best[t] || (o == best[t] && oi < at[t])) { best[t] = o; at[t] = oi; }
            }
            __syncthreads();
        }
        pv = best[0];
        pid = at[0];
        if (t == 0) {
            ids[(long long)blockIdx.x * k + j] = pid;
            values[(long long)blockIdx.x * k + j] = pv;
        }
        __syncthreads();
    }
}

}
"#;

/// The drafter's own entry points.
pub struct Dflash2Kernels {
    conv: CudaFunction,
    top_k: CudaFunction,
}

impl Dflash2Kernels {
    /// Compile and load.
    pub fn new(ctx: &Arc<CudaContext>) -> Result<Self, InklingError> {
        let m = Cuda::load(
            ctx,
            &Cuda::compile(ctx, crate::dev::source("dflash2", SRC), "dflash2")
                .map_err(|_| InklingError::Shape("the DFlash2 kernels failed to compile"))?,
        )?;
        Ok(Self {
            conv: Cuda::kernel(&m, "df2_conv")?,
            top_k: Cuda::kernel(&m, "df2_top_k")?,
        })
    }

    /// One side of a dynamic convolution over `rows` rows of width `n`:
    /// each row weighted, a channel, with the row before it (the first
    /// with nothing). `dynamic` is `[rows][2][2][n / group]` — side, tap,
    /// channel group — and `base` `[2][2][n]`; `side` 0 is a sublayer's
    /// input and 1 its output. `out` must not be `x`.
    #[allow(clippy::too_many_arguments)]
    pub fn conv(
        &self,
        stream: &Arc<CudaStream>,
        x: &CudaSlice<f32>,
        dynamic: &CudaSlice<f32>,
        base: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        rows: usize,
        n: usize,
        group: usize,
        side: usize,
    ) -> Result<(), InklingError> {
        if group == 0 || !n.is_multiple_of(group) || side > 1 {
            return Err(InklingError::Shape(
                "a convolution over whole channel groups, side 0 or 1",
            ));
        }
        need("conv x", x.len(), rows * n)?;
        need("conv dynamic", dynamic.len(), rows * 4 * (n / group))?;
        need("conv base", base.len(), 4 * n)?;
        need("conv out", out.len(), rows * n)?;
        if rows == 0 {
            return Ok(());
        }
        let (rows_i, n_i, group_i, side_i) = (rows as i32, n as i32, group as i32, side as i32);
        let mut b = Cuda::launch(stream, &self.conv);
        b.arg(x)
            .arg(dynamic)
            .arg(base)
            .arg(&mut *out)
            .arg(&rows_i)
            .arg(&n_i)
            .arg(&group_i)
            .arg(&side_i);
        // SAFETY: a thread an element below `rows * n`; it reads its own
        // element of `x` and the one a row before, its row's weights and
        // its channel's base, all inside the lengths checked above.
        unsafe { b.launch(cfg(((rows * n).div_ceil(256), 1, 1), 256, 0)) }?;
        Ok(())
    }

    /// The `k` largest of each of `rows` rows of `vocab` logits, largest
    /// first and the lowest index first among equals: `ids` and `values`
    /// are `[rows][k]`.
    #[allow(clippy::too_many_arguments)]
    pub fn top_k(
        &self,
        stream: &Arc<CudaStream>,
        logits: &CudaSlice<f32>,
        rows: usize,
        vocab: usize,
        k: usize,
        ids: &mut CudaSlice<i32>,
        values: &mut CudaSlice<f32>,
    ) -> Result<(), InklingError> {
        if k == 0 || k > MAX_TOP_K || k > vocab {
            return Err(InklingError::Shape(
                "between one candidate and the most this kernel picks",
            ));
        }
        need("top_k logits", logits.len(), rows * vocab)?;
        need("top_k ids", ids.len(), rows * k)?;
        need("top_k values", values.len(), rows * k)?;
        if rows == 0 {
            return Ok(());
        }
        let (vocab_i, k_i) = (vocab as i32, k as i32);
        let mut l = Cuda::launch(stream, &self.top_k);
        l.arg(logits)
            .arg(&vocab_i)
            .arg(&k_i)
            .arg(&mut *ids)
            .arg(&mut *values);
        // SAFETY: a block a row below `rows`, reducing in its own shared
        // memory; it reads its row and writes its `k` picks, inside the
        // lengths checked above.
        unsafe { l.launch(cfg((rows, 1, 1), TOP_THREADS, 0)) }?;
        Ok(())
    }
}
