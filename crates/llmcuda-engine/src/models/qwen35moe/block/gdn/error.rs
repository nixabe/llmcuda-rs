//! What building or running the block can fail with.

use cudarc::driver::DriverError;
use llmcuda_cuda::kernels::gdn::GdnError;
use llmcuda_cuda::kernels::gdn_chunked::GdnChunkedError;
use llmcuda_cuda::kernels::layer_ops::LayerOpsError;
use llmcuda_cuda::kernels::mma::MmaError;
use llmcuda_gguf::GgmlType;
use llmcuda_model::weights::Role;

/// Something went wrong building or running a Gated DeltaNet block.
#[derive(Debug)]
pub enum GdnBlockError {
    /// The integer tensor-core kernels failed to build or launch.
    Mma(MmaError),
    /// The fp16 tensor-core GEMM failed to build or launch.
    Half(llmcuda_cuda::kernels::hgemm::HgemmError),
    /// NVRTC rejected this module's source, or the module failed to load.
    Compile(String),
    /// The driver failed.
    Driver(DriverError),
    /// One of the kernel families this block composes rejected a launch.
    LayerOps(LayerOpsError),
    /// The recurrent Gated DeltaNet kernel rejected a launch.
    Recurrent(GdnError),
    /// The chunked Gated DeltaNet kernel rejected a launch.
    Chunked(GdnChunkedError),
    /// The `qwen4exp` output-gate kernel rejected a launch.
    Qwen4(llmcuda_cuda::kernels::qwen4::Qwen4Error),
    /// The weight directory does not carry a tensor this layer needs.
    ///
    /// Reached when a layer index that is not a Gated DeltaNet layer is asked
    /// for, which is the mistake worth naming: the roles simply do not exist on
    /// an attention block.
    MissingWeight { role: Role, layer: u32 },
    /// A weight is stored in a format this block does not unpack.
    UnsupportedQuant {
        role: Role,
        found: GgmlType,
        expected: GgmlType,
    },
    /// A projection has no resident copy in its stored format.
    ///
    /// A Q8_0 `attn_qkv`, `attn_gate` or `ssm_out` is held only as its split
    /// int8 repack ([`GdnLayerInt8`](super::weights::GdnLayerInt8)) once the arena stops carrying it; the
    /// path that asked for the file's own layout has nothing to read. Every
    /// shipped width reads the repack, so this names a construction with the
    /// int8 handles missing — the fp32 twin `Forward::disable_tensor_cores`
    /// builds — against a load that dropped the fallback bytes.
    ProjectionNotResident { role: Role },
    /// A buffer length disagrees with the declared geometry.
    ShapeMismatch {
        what: &'static str,
        expected: usize,
        got: usize,
    },
}

impl std::fmt::Display for GdnBlockError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Compile(m) => write!(f, "kernel compilation failed: {m}"),
            Self::Mma(e) => write!(f, "integer tensor cores: {e}"),
            Self::Half(e) => write!(f, "fp16 tensor cores: {e}"),
            Self::Driver(e) => write!(f, "CUDA driver error: {e}"),
            Self::LayerOps(e) => write!(f, "{e}"),
            Self::Recurrent(e) => write!(f, "{e}"),
            Self::Chunked(e) => write!(f, "{e}"),
            Self::Qwen4(e) => write!(f, "qwen4 output gate: {e}"),
            Self::MissingWeight { role, layer } => write!(
                f,
                "block {layer} has no `{role}`; is it a Gated DeltaNet layer?",
            ),
            Self::ProjectionNotResident { role } => write!(
                f,
                "`{role}` is resident only as its split int8 repack; the stored-format path has nothing to read",
            ),
            Self::UnsupportedQuant {
                role,
                found,
                expected,
            } => write!(
                f,
                "`{role}` is {}, this block unpacks {}",
                found.name(),
                expected.name(),
            ),
            Self::ShapeMismatch {
                what,
                expected,
                got,
            } => write!(f, "{what} must hold {expected} floats, holds {got}"),
        }
    }
}

impl std::error::Error for GdnBlockError {}

impl From<DriverError> for GdnBlockError {
    fn from(e: DriverError) -> Self {
        Self::Driver(e)
    }
}

impl From<LayerOpsError> for GdnBlockError {
    fn from(e: LayerOpsError) -> Self {
        Self::LayerOps(e)
    }
}

impl From<GdnError> for GdnBlockError {
    fn from(e: GdnError) -> Self {
        Self::Recurrent(e)
    }
}

impl From<GdnChunkedError> for GdnBlockError {
    fn from(e: GdnChunkedError) -> Self {
        Self::Chunked(e)
    }
}
