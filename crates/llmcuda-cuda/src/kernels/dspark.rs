//! The glue kernels of the DSpark drafter for Inkling 2.
//!
//! The drafter's GEMMs, norms, rope and attention are existing kernels. What
//! it adds is small: the per-layer mix of the target's hidden-state taps
//! that its context keys and values are projected from, and the three
//! steps of its recurrent Markov head, which biases each drafted
//! position's logits by the token drafted before it. CPU references are in
//! `llmcuda_kernels::dspark`; the algorithm is llama.cpp's
//! `src/models/dflash.cpp::build_inject_ctx_mix` and
//! `src/models/dspark.cpp::build_dspark_markov_head` (PR 32218).

use crate::dev::{Cuda, CudaContext, CudaFunction, CudaSlice, CudaStream};
use llmcuda_backend::{Backend, KernelLaunch, PushArg};
use std::sync::Arc;

use super::inkling::{InklingError, cfg, need};

/// Threads of the block that picks a token.
const PICK_THREADS: u32 = 1024;

const SRC: &str = r#"
extern "C" {

// out[r][j] = sum over taps t of mix[t] * planes[t][row0 + r][j]: `taps`
// planes of `plane` elements each, rows `n` wide.
__global__ void dsp_ctx_mix(const float* planes, const float* mix, float* out,
                            long long plane, int taps, int n, int row0, int rows) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long)rows * n) return;
    long long src = (long long)row0 * n + i;
    float acc = 0.0f;
    for (int t = 0; t < taps; ++t) acc += mix[t] * planes[t * plane + src];
    out[i] = acc;
}

// joint = [state | w1[prev] | hidden | f_rnn]: `rank` state values, the bf16
// row of the previous token, the drafter's hidden row and the context row.
__global__ void dsp_joint(const float* state, const unsigned short* w1, const int* prev,
                          const float* hidden, const float* f_rnn, float* joint,
                          int rank, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2 * rank + 2 * n) return;
    float v;
    if (i < rank) {
        v = state[i];
    } else if (i < 2 * rank) {
        unsigned bits = (unsigned)w1[(long long)prev[0] * rank + (i - rank)] << 16;
        v = __uint_as_float(bits);
    } else if (i < 2 * rank + n) {
        v = hidden[i - 2 * rank];
    } else {
        v = f_rnn[i - 2 * rank - n];
    }
    joint[i] = v;
}

// j = projected + bias, three chunks of `rank`: a gate, a candidate and
// the Markov vector. state = cand + gate * (state - cand).
__global__ void dsp_gate(const float* projected, const float* bias, float* state,
                         float* markov, int rank) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rank) return;
    float g = 1.0f / (1.0f + expf(-(projected[i] + bias[i])));
    float c = tanhf(projected[rank + i] + bias[rank + i]);
    state[i] = c + g * (state[i] - c);
    markov[i] = tanhf(projected[2 * rank + i] + bias[2 * rank + i]);
}

// out[0] = the token with the largest cap * tanh((base + bias + b) / cap),
// the lowest id among equals; cap 0 compares the sums themselves.
__global__ void dsp_pick(const float* base, const float* bias, const float* b,
                         int vocab, float cap, int* out) {
    __shared__ float best[1024];
    __shared__ int at[1024];
    int t = threadIdx.x;
    // NVRTC has no include path, so no INFINITY macro.
    float v = __int_as_float(0xff800000);
    int id = 0x7fffffff;
    for (int i = t; i < vocab; i += blockDim.x) {
        float x = base[i] + bias[i] + b[i];
        if (cap > 0.0f) x = cap * tanhf(x / cap);
        if (x > v) { v = x; id = i; }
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
    if (t == 0) out[0] = at[0];
}

}
"#;

/// The drafter's own entry points.
pub struct DSparkKernels {
    ctx_mix: CudaFunction,
    joint: CudaFunction,
    gate: CudaFunction,
    pick: CudaFunction,
}

impl DSparkKernels {
    /// Compile and load.
    pub fn new(ctx: &Arc<CudaContext>) -> Result<Self, InklingError> {
        let m = Cuda::load(
            ctx,
            &Cuda::compile(ctx, crate::dev::source("dspark", SRC), "dspark")
                .map_err(|_| InklingError::Shape("the DSpark kernels failed to compile"))?,
        )?;
        Ok(Self {
            ctx_mix: Cuda::kernel(&m, "dsp_ctx_mix")?,
            joint: Cuda::kernel(&m, "dsp_joint")?,
            gate: Cuda::kernel(&m, "dsp_gate")?,
            pick: Cuda::kernel(&m, "dsp_pick")?,
        })
    }

    /// `out[r] = sum_t mix[t] * planes[t][row0 + r]` for `rows` rows of
    /// width `n`: `planes` is `[taps][plane_rows][n]`.
    #[allow(clippy::too_many_arguments)]
    pub fn ctx_mix(
        &self,
        stream: &Arc<CudaStream>,
        planes: &CudaSlice<f32>,
        mix: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        plane_rows: usize,
        n: usize,
        row0: usize,
        rows: usize,
    ) -> Result<(), InklingError> {
        let taps = mix.len();
        if row0 + rows > plane_rows || taps == 0 {
            return Err(InklingError::Shape("mixed rows fall outside the planes"));
        }
        need("ctx_mix planes", planes.len(), taps * plane_rows * n)?;
        need("ctx_mix out", out.len(), rows * n)?;
        if rows == 0 {
            return Ok(());
        }
        let plane = (plane_rows * n) as i64;
        let (taps, n_i, row0, rows_i) = (taps as i32, n as i32, row0 as i32, rows as i32);
        let mut b = Cuda::launch(stream, &self.ctx_mix);
        b.arg(planes)
            .arg(mix)
            .arg(&mut *out)
            .arg(&plane)
            .arg(&taps)
            .arg(&n_i)
            .arg(&row0)
            .arg(&rows_i);
        // SAFETY: every index is inside the lengths checked above.
        unsafe { b.launch(cfg(((rows * n).div_ceil(256), 1, 1), 256, 0)) }?;
        Ok(())
    }

    /// `joint = [state | w1[prev[0]] | hidden | f_rnn]`, `2 * rank + 2 * n`
    /// values. `w1` is bf16, `[vocab][rank]`; the caller keeps `prev[0]`
    /// inside the vocabulary.
    #[allow(clippy::too_many_arguments)]
    pub fn joint(
        &self,
        stream: &Arc<CudaStream>,
        state: &CudaSlice<f32>,
        w1: &CudaSlice<u16>,
        prev: &CudaSlice<i32>,
        hidden: &CudaSlice<f32>,
        f_rnn: &CudaSlice<f32>,
        joint: &mut CudaSlice<f32>,
        rank: usize,
        n: usize,
    ) -> Result<(), InklingError> {
        need("joint state", state.len(), rank)?;
        need("joint w1", w1.len(), rank)?;
        need("joint prev", prev.len(), 1)?;
        need("joint hidden", hidden.len(), n)?;
        need("joint f_rnn", f_rnn.len(), n)?;
        let total = 2 * rank + 2 * n;
        need("joint out", joint.len(), total)?;
        let (rank_i, n_i) = (rank as i32, n as i32);
        let mut b = Cuda::launch(stream, &self.joint);
        b.arg(state)
            .arg(w1)
            .arg(prev)
            .arg(hidden)
            .arg(f_rnn)
            .arg(&mut *joint)
            .arg(&rank_i)
            .arg(&n_i);
        // SAFETY: lengths checked; `prev[0]` indexes `w1` by the caller's
        // contract.
        unsafe { b.launch(cfg((total.div_ceil(256), 1, 1), 256, 0)) }?;
        Ok(())
    }

    /// One recurrent step from `projected + bias` (`3 * rank` values):
    /// `state` updated in place, the Markov vector in `markov`.
    pub fn gate(
        &self,
        stream: &Arc<CudaStream>,
        projected: &CudaSlice<f32>,
        bias: &CudaSlice<f32>,
        state: &mut CudaSlice<f32>,
        markov: &mut CudaSlice<f32>,
        rank: usize,
    ) -> Result<(), InklingError> {
        need("gate projected", projected.len(), 3 * rank)?;
        need("gate bias", bias.len(), 3 * rank)?;
        need("gate state", state.len(), rank)?;
        need("gate markov", markov.len(), rank)?;
        let rank_i = rank as i32;
        let mut b = Cuda::launch(stream, &self.gate);
        b.arg(projected)
            .arg(bias)
            .arg(&mut *state)
            .arg(&mut *markov)
            .arg(&rank_i);
        // SAFETY: lengths checked.
        unsafe { b.launch(cfg((rank.div_ceil(256), 1, 1), 256, 0)) }?;
        Ok(())
    }

    /// `out[0]` = the token whose soft-capped `base + bias + b` is largest,
    /// the lowest id among equals.
    #[allow(clippy::too_many_arguments)]
    pub fn pick(
        &self,
        stream: &Arc<CudaStream>,
        base: &CudaSlice<f32>,
        bias: &CudaSlice<f32>,
        b: &CudaSlice<f32>,
        vocab: usize,
        cap: f32,
        out: &mut CudaSlice<i32>,
    ) -> Result<(), InklingError> {
        need("pick base", base.len(), vocab)?;
        need("pick bias", bias.len(), vocab)?;
        need("pick b", b.len(), vocab)?;
        need("pick out", out.len(), 1)?;
        if vocab == 0 {
            return Err(InklingError::Shape("an empty vocabulary"));
        }
        let vocab_i = vocab as i32;
        let mut l = Cuda::launch(stream, &self.pick);
        l.arg(base)
            .arg(bias)
            .arg(b)
            .arg(&vocab_i)
            .arg(&cap)
            .arg(&mut *out);
        // SAFETY: lengths checked; one block reduces in its own shared
        // memory.
        unsafe { l.launch(cfg((1, 1, 1), PICK_THREADS, 0)) }?;
        Ok(())
    }
}
