//! The formats and shapes a launch is told.

use cudarc::driver::DriverError;

/// Storage format of the embedding table the lexical gather reads, as the
/// kernel's `fmt` argument. Matches `lm_head::HeadFormat` one to one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum RowFormat {
    /// 34-byte blocks of 32 int8 codes and an fp16 delta.
    Q8_0 = 0,
    /// Dense bf16.
    Bf16 = 1,
    /// 210-byte k-quant superblocks of 256 6-bit codes.
    Q6K = 2,
    /// Dense IEEE half.
    F16 = 3,
    /// 18-byte blocks of 32 4-bit codes and an fp16 delta.
    Q4_0 = 4,
    /// 144-byte affine k-quant superblocks of 256 4-bit codes.
    Q4K = 5,
    /// 176-byte affine k-quant superblocks of 256 5-bit codes.
    Q5K = 6,
}

impl RowFormat {
    /// `(elements, bytes)` of one storage block.
    pub const fn block(self) -> (usize, usize) {
        match self {
            Self::Q8_0 => (32, 34),
            Self::Bf16 | Self::F16 => (1, 2),
            Self::Q6K => (256, 210),
            Self::Q4_0 => (32, 18),
            Self::Q4K => (256, 144),
            Self::Q5K => (256, 176),
        }
    }

    /// Bytes of one row of `cols` elements, or `None` if `cols` is not a
    /// whole number of blocks.
    pub const fn row_bytes(self, cols: usize) -> Option<usize> {
        let (elements, bytes) = self.block();
        if cols.is_multiple_of(elements) {
            Some(cols / elements * bytes)
        } else {
            None
        }
    }

    /// The format of an LM-head tensor.
    pub const fn from_head(format: super::super::lm_head::HeadFormat) -> Self {
        use super::super::lm_head::HeadFormat as H;
        match format {
            H::Q8_0 => Self::Q8_0,
            H::Bf16 => Self::Bf16,
            H::Q6K => Self::Q6K,
            H::F16 => Self::F16,
            H::Q4_0 => Self::Q4_0,
            H::Q4K => Self::Q4K,
            H::Q5K => Self::Q5K,
        }
    }
}

/// Loading or launching a decision-head kernel failed.
#[derive(Debug)]
pub enum DecisionKernelError {
    /// NVRTC rejected the source, or the module failed to load.
    Compile(String),
    /// The driver failed.
    Driver(DriverError),
    /// A launch's geometry is outside what the kernels support.
    Shape(String),
}

impl std::fmt::Display for DecisionKernelError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Compile(e) => write!(f, "decision kernel compilation failed: {e}"),
            Self::Driver(e) => write!(f, "CUDA driver error: {e}"),
            Self::Shape(e) => write!(f, "decision kernel geometry: {e}"),
        }
    }
}

impl std::error::Error for DecisionKernelError {}

impl From<DriverError> for DecisionKernelError {
    fn from(e: DriverError) -> Self {
        Self::Driver(e)
    }
}

pub(super) fn shape(msg: String) -> DecisionKernelError {
    DecisionKernelError::Shape(msg)
}

/// A device pointer, as the raw `CUdeviceptr` the launchers take.
pub type DevicePtr = u64;

/// Per-row LayerNorm folded into a GEMM's X load: `stats` is `[M]` `(mean,
/// rstd)` pairs from [`DecisionKernels::layer_norm`](super::kernels::DecisionKernels::layer_norm), `weight` and `bias` are
/// `[K]`.
#[derive(Debug, Clone, Copy)]
pub struct RowNorm {
    /// `[M]` float2.
    pub stats: DevicePtr,
    /// `[K]` scale.
    pub weight: DevicePtr,
    /// `[K]` shift.
    pub bias: DevicePtr,
}

/// `Y[m][n] (+)= act(sum_k xin(m, k) * W[n][k] + bias[n])`: both operands
/// K-contiguous, `W` row-major `[N][K]` like a `torch.nn.Linear` weight.
#[derive(Debug, Clone, Copy)]
pub struct Gemm {
    /// `[M][ldx]`, 16-byte aligned.
    pub x: DevicePtr,
    /// Row stride of `x` in elements, a multiple of 4.
    pub ldx: usize,
    /// `[N][ldw]`, 16-byte aligned.
    pub w: DevicePtr,
    /// Row stride of `w` in elements, a multiple of 4.
    pub ldw: usize,
    /// `[N]`, or 0 for none.
    pub bias: DevicePtr,
    /// `[M][ldy]`.
    pub y: DevicePtr,
    /// Row stride of `y` in elements.
    pub ldy: usize,
    /// Rows of X and Y.
    pub m: usize,
    /// Rows of W, columns of Y.
    pub n: usize,
    /// Reduction length, a multiple of 4.
    pub k: usize,
    /// LayerNorm applied to X rows on load.
    pub norm: Option<RowNorm>,
    /// Apply exact GELU after the bias.
    pub gelu: bool,
    /// Add into `y` instead of overwriting it (a residual connection).
    pub accumulate: bool,
}

/// Unmasked multi-head attention: `o[q] = softmax(Q[q] K^T / sqrt(dh)) V`
/// per head, heads laid out contiguously across each row.
#[derive(Debug, Clone, Copy)]
pub struct Attention {
    /// `[nq][ldq]`.
    pub q: DevicePtr,
    /// Row stride of `q`.
    pub ldq: usize,
    /// `[nk][ldk]`.
    pub k: DevicePtr,
    /// Row stride of `k`.
    pub ldk: usize,
    /// `[nk][ldv]`.
    pub v: DevicePtr,
    /// Row stride of `v`.
    pub ldv: usize,
    /// `[nq][ldo]`, written.
    pub o: DevicePtr,
    /// Row stride of `o`.
    pub ldo: usize,
    /// Query rows.
    pub nq: usize,
    /// Key/value rows.
    pub nk: usize,
    /// Heads; the head dim is `width / heads`.
    pub heads: usize,
    /// Per-head width: 32, 64 or 128.
    pub head_dim: usize,
}

/// Device scratch a launch may use, `[capacity]` f32.
#[derive(Debug, Clone, Copy)]
pub struct Scratch {
    /// Base pointer.
    pub ptr: DevicePtr,
    /// Elements available.
    pub capacity: usize,
}
