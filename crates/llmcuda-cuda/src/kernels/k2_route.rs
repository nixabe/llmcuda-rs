//! The expert router `inkling2_loop` and K2-Horizon share: a routing bias
//! chooses the experts, and the unbiased sigmoid scores of the chosen ones,
//! normalized with ggml's 2^-14 floor and scaled, weight them.
//!
//! Apart from [`super::k2`] because it is all of that file a model without
//! K2's projections needs, and because its kernel is plain device C++ that
//! every backend compiles as it stands.

use crate::dev::{Cuda, CudaContext, CudaFunction, CudaModule, CudaSlice, CudaStream, DriverError};
use llmcuda_backend::{Backend, KernelLaunch, LaunchDims, PushArg};
use std::sync::Arc;

/// The router kernel, to be compiled inside an `extern "C"` block.
pub(crate) const ROUTE_SRC: &str = r#"
// Parallel score evaluation and stable argmax. Equal scores select the lowest
// expert index, as in the scalar scan. Lane zero retains the scalar top-k sum
// order, so changing the reduction does not change the combine weights.
__global__ void k2_route(const float* logits, const float* bias, int* ids, float* weights,
                         int experts, int topk, float scale) {
    int token = blockIdx.x;
    __shared__ float p[512], selection[512], best_scores[4], sum;
    __shared__ int best_ids[4], chosen;
    for (int e = threadIdx.x; e < experts; e += blockDim.x) {
        p[e] = 1.0f / (1.0f + expf(-logits[(long long)token*experts+e]));
        selection[e] = p[e] + bias[e];
    }
    if (threadIdx.x == 0) sum = 0.0f;
    __syncthreads();
    for (int k = 0; k < topk; ++k) {
        int best = 512;
        float score = -__int_as_float(0x7f800000);
        for (int e = threadIdx.x; e < experts; e += blockDim.x) {
            float s = selection[e];
            if (s > score || (s == score && e < best)) { score = s; best = e; }
        }
        for (int d = 16; d > 0; d >>= 1) {
            float s = __shfl_down_sync(0xffffffff, score, d);
            int e = __shfl_down_sync(0xffffffff, best, d);
            if (s > score || (s == score && e < best)) { score = s; best = e; }
        }
        if ((threadIdx.x & 31) == 0) {
            best_scores[threadIdx.x >> 5] = score;
            best_ids[threadIdx.x >> 5] = best;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            chosen = best_ids[0]; score = best_scores[0];
            for (int w = 1; w < 4; ++w) {
                float s = best_scores[w]; int e = best_ids[w];
                if (s > score || (s == score && e < chosen)) { score = s; chosen = e; }
            }
            ids[token*topk+k] = chosen;
            weights[token*topk+k] = p[chosen]; sum += p[chosen];
            selection[chosen] = -__int_as_float(0x7f800000);
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        sum = fmaxf(sum, 6.103515625e-5f);
        for (int k = 0; k < topk; ++k) weights[token*topk+k] = (weights[token*topk+k] / sum) * scale;
    }
}
"#;

/// Something went wrong compiling or launching the router.
#[derive(Debug)]
pub enum K2RouteError {
    /// The source was rejected.
    Compile(String),
    /// The driver failed.
    Driver(DriverError),
    /// A buffer or the expert geometry is not what the launch needs.
    WrongElementCount {
        which: &'static str,
        expected: usize,
        found: usize,
    },
}

impl std::fmt::Display for K2RouteError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Compile(m) => write!(f, "router kernel compilation failed: {m}"),
            Self::Driver(e) => write!(f, "driver: {e}"),
            Self::WrongElementCount {
                which,
                expected,
                found,
            } => write!(f, "{which}: expected {expected} elements, found {found}"),
        }
    }
}

impl std::error::Error for K2RouteError {}

impl From<DriverError> for K2RouteError {
    fn from(e: DriverError) -> Self {
        Self::Driver(e)
    }
}

fn check(which: &'static str, expected: usize, found: usize) -> Result<(), K2RouteError> {
    if expected == found {
        Ok(())
    } else {
        Err(K2RouteError::WrongElementCount {
            which,
            expected,
            found,
        })
    }
}

/// The compiled router.
pub struct K2Route {
    route: CudaFunction,
}

impl K2Route {
    /// Compile the router alone for the context's device.
    pub fn new(ctx: &Arc<CudaContext>) -> Result<Self, K2RouteError> {
        let source = format!("extern \"C\" {{\n{ROUTE_SRC}}}\n");
        let module = Cuda::load(
            ctx,
            &Cuda::compile(ctx, &source, "k2_route").map_err(K2RouteError::Compile)?,
        )?;
        Self::from_module(&module)
    }

    /// The router of a module whose source included [`ROUTE_SRC`].
    pub(crate) fn from_module(module: &Arc<CudaModule>) -> Result<Self, K2RouteError> {
        Ok(Self {
            route: Cuda::kernel(module, "k2_route")?,
        })
    }

    /// Bias selects routes; unbiased sigmoid probabilities supply their weights.
    #[allow(clippy::too_many_arguments)]
    pub fn route(
        &self,
        stream: &Arc<CudaStream>,
        logits: &CudaSlice<f32>,
        bias: &CudaSlice<f32>,
        ids: &mut CudaSlice<i32>,
        weights: &mut CudaSlice<f32>,
        topk: usize,
        scale: f32,
    ) -> Result<(), K2RouteError> {
        let experts = bias.len();
        if experts == 0
            || experts > 512
            || topk == 0
            || topk > experts
            || !logits.len().is_multiple_of(experts)
        {
            return Err(K2RouteError::WrongElementCount {
                which: "K2 route geometry",
                expected: 512,
                found: experts,
            });
        }
        let tokens = logits.len() / experts;
        check("K2 route ids", tokens * topk, ids.len())?;
        check("K2 route weights", tokens * topk, weights.len())?;
        let cfg = LaunchDims {
            grid_dim: (tokens as u32, 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        let (experts, topk) = (experts as i32, topk as i32);
        unsafe {
            Cuda::launch(stream, &self.route)
                .arg(logits)
                .arg(bias)
                .arg(ids)
                .arg(weights)
                .arg(&experts)
                .arg(&topk)
                .arg(&scale)
                .launch(cfg)
        }?;
        Ok(())
    }
}
