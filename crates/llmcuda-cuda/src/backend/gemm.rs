//! The vendor BLAS.

use cudarc::cublaslt::result::CublasError;
use cudarc::cublaslt::{result as lt, sys as lt_sys};
use cudarc::driver::{CudaSlice, DevicePtrMut, DriverError};
use llmcuda_backend::{Backend, DType, DeviceAddress, Gemm, GemmSpec, GemmSpecError};

use super::driver::Cuda;

/// What a library GEMM can refuse.
#[derive(Debug)]
pub enum CudaGemmError {
    /// The driver refused a call.
    Driver(DriverError),
    /// cuBLASLt refused a call.
    Blas(CublasError),
    /// A spec whose dimensions disagree.
    Spec(GemmSpecError),
    /// A combination cuBLASLt is not asked for here.
    Unsupported(String),
}

impl core::fmt::Display for CudaGemmError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Driver(e) => write!(f, "CUDA driver error: {e}"),
            Self::Blas(e) => write!(f, "cuBLASLt: {e:?}"),
            Self::Spec(e) => write!(f, "GEMM spec: {e}"),
            Self::Unsupported(what) => write!(f, "unsupported: {what}"),
        }
    }
}

impl core::error::Error for CudaGemmError {
    fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
        match self {
            Self::Driver(e) => Some(e),
            Self::Blas(e) => Some(e),
            Self::Spec(e) => Some(e),
            Self::Unsupported(_) => None,
        }
    }
}

impl From<DriverError> for CudaGemmError {
    fn from(e: DriverError) -> Self {
        Self::Driver(e)
    }
}

impl From<CublasError> for CudaGemmError {
    fn from(e: CublasError) -> Self {
        Self::Blas(e)
    }
}

/// cuBLASLt opened on one device: its handle, the preference that carries
/// the workspace limit to the heuristic, and the workspace.
pub struct CudaGemmLibrary {
    handle: lt_sys::cublasLtHandle_t,
    pref: lt_sys::cublasLtMatmulPreference_t,
    workspace: CudaSlice<u8>,
    workspace_bytes: usize,
}

// SAFETY: the handles are opaque pointers into cuBLASLt objects that are not
// bound to a thread, and a run takes the library by `&mut`.
unsafe impl Send for CudaGemmLibrary {}

impl Drop for CudaGemmLibrary {
    fn drop(&mut self) {
        // SAFETY: both were created for this library and are destroyed
        // once, here; a failure at teardown has nowhere to go.
        unsafe {
            let _ = lt::destroy_matmul_pref(self.pref);
            let _ = lt::destroy_handle(self.handle);
        }
    }
}

/// One planned cuBLASLt multiplication: its descriptor, the three layouts,
/// and the algorithm the heuristic chose for them.
pub struct CudaGemmPlan {
    desc: lt_sys::cublasLtMatmulDesc_t,
    a: lt_sys::cublasLtMatrixLayout_t,
    pub(super) b: lt_sys::cublasLtMatrixLayout_t,
    pub(super) c: lt_sys::cublasLtMatrixLayout_t,
    algo: lt_sys::cublasLtMatmulAlgo_t,
    alpha: f32,
    beta: f32,
}

// SAFETY: as `CudaGemmLibrary`; a plan is never mutated after it is made.
unsafe impl Send for CudaGemmPlan {}

impl Drop for CudaGemmPlan {
    fn drop(&mut self) {
        // SAFETY: each handle was created for this plan and is destroyed
        // once, here.
        unsafe {
            let _ = lt::destroy_matrix_layout(self.a);
            let _ = lt::destroy_matrix_layout(self.b);
            let _ = lt::destroy_matrix_layout(self.c);
            let _ = lt::destroy_matmul_desc(self.desc);
        }
    }
}

/// The cuBLASLt type of a GEMM operand, for the combinations planned here:
/// fp32 throughout, or fp16 inputs into an fp32 or fp16 output — each with
/// fp32 accumulation.
fn gemm_types(spec: &GemmSpec) -> Option<(lt_sys::cudaDataType_t, lt_sys::cudaDataType_t)> {
    use lt_sys::cudaDataType_t::{CUDA_R_16F, CUDA_R_32F};
    if spec.a.dtype != spec.b.dtype {
        return None;
    }
    match (spec.a.dtype, spec.c_dtype) {
        (DType::F32, DType::F32) => Some((CUDA_R_32F, CUDA_R_32F)),
        (DType::F16, DType::F32) => Some((CUDA_R_16F, CUDA_R_32F)),
        (DType::F16, DType::F16) => Some((CUDA_R_16F, CUDA_R_16F)),
        _ => None,
    }
}

/// Destroys what a half-built plan has created so far if planning fails.
struct PlanParts {
    desc: lt_sys::cublasLtMatmulDesc_t,
    layouts: Vec<lt_sys::cublasLtMatrixLayout_t>,
    armed: bool,
}

impl Drop for PlanParts {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        // SAFETY: every handle here was created by `gemm_plan`, which did
        // not finish, so nothing else owns them.
        unsafe {
            for &layout in &self.layouts {
                let _ = lt::destroy_matrix_layout(layout);
            }
            let _ = lt::destroy_matmul_desc(self.desc);
        }
    }
}

impl Gemm for Cuda {
    type GemmLibrary = CudaGemmLibrary;
    type GemmPlan = CudaGemmPlan;
    type GemmError = CudaGemmError;

    fn gemm_supported(spec: &GemmSpec) -> bool {
        gemm_types(spec).is_some()
    }

    fn gemm_library(
        stream: &Self::Stream,
        workspace_bytes: usize,
    ) -> Result<CudaGemmLibrary, CudaGemmError> {
        stream.context().bind_to_thread()?;
        // Zero bytes cannot be allocated; a workspace of size zero is what
        // the library takes for "none", whatever the pointer.
        let workspace = Self::alloc_zeros::<u8>(stream, workspace_bytes.max(1))?;
        let handle = lt::create_handle()?;
        let pref = match lt::create_matmul_pref() {
            Ok(pref) => pref,
            Err(e) => {
                // SAFETY: just created, owned by nothing else.
                let _ = unsafe { lt::destroy_handle(handle) };
                return Err(e.into());
            }
        };
        // From here the library's own drop destroys both.
        let library = CudaGemmLibrary {
            handle,
            pref,
            workspace,
            workspace_bytes,
        };
        // SAFETY: the preference was just created; the attribute buffer is
        // the size passed with it and outlives the call.
        unsafe {
            lt::set_matmul_pref_attribute(
                pref,
                lt_sys::cublasLtMatmulPreferenceAttributes_t::CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                (&workspace_bytes) as *const usize as *const core::ffi::c_void,
                size_of::<usize>(),
            )?;
        }
        Ok(library)
    }

    fn gemm_plan(
        library: &CudaGemmLibrary,
        spec: &GemmSpec,
    ) -> Result<CudaGemmPlan, CudaGemmError> {
        spec.validate().map_err(CudaGemmError::Spec)?;
        let (in_type, out_type) = gemm_types(spec).ok_or_else(|| {
            CudaGemmError::Unsupported(format!(
                "GEMM of {:?} x {:?} into {:?}",
                spec.a.dtype, spec.b.dtype, spec.c_dtype
            ))
        })?;
        let desc = lt::create_matmul_desc(
            lt_sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
            lt_sys::cudaDataType_t::CUDA_R_32F,
        )?;
        let mut parts = PlanParts {
            desc,
            layouts: Vec::with_capacity(3),
            armed: true,
        };

        // `cublasOperation_t`: 0 is as stored, 1 is transposed. The library
        // default is as stored, so only a transpose is set.
        let transposed: i32 = 1;
        for (on, attribute) in [
            (
                spec.a.transpose,
                lt_sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_TRANSA,
            ),
            (
                spec.b.transpose,
                lt_sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_TRANSB,
            ),
        ] {
            if on {
                // SAFETY: the descriptor was just created; the attribute
                // buffer is the size passed with it and outlives the call.
                unsafe {
                    lt::set_matmul_desc_attribute(
                        desc,
                        attribute,
                        (&transposed) as *const i32 as *const core::ffi::c_void,
                        size_of::<i32>(),
                    )?;
                }
            }
        }

        let mut layout = |dtype, (rows, cols): (usize, usize), leading_dim: usize| {
            let l = lt::create_matrix_layout(dtype, rows as u64, cols as u64, leading_dim as i64)?;
            parts.layouts.push(l);
            Ok::<_, CudaGemmError>(l)
        };
        let a = layout(in_type, spec.a_stored(), spec.a.leading_dim)?;
        let b = layout(in_type, spec.b_stored(), spec.b.leading_dim)?;
        let c = layout(out_type, (spec.m, spec.n), spec.c_leading_dim)?;

        // SAFETY: every handle is live.
        let heuristic = unsafe {
            lt::get_matmul_algo_heuristic(library.handle, desc, a, b, c, c, library.pref)
        }?;

        parts.armed = false;
        Ok(CudaGemmPlan {
            desc,
            a,
            b,
            c,
            algo: heuristic.algo,
            alpha: spec.alpha,
            beta: spec.beta,
        })
    }

    #[inline(always)]
    unsafe fn gemm(
        library: &mut CudaGemmLibrary,
        plan: &CudaGemmPlan,
        stream: &Self::Stream,
        a: DeviceAddress,
        b: DeviceAddress,
        c: DeviceAddress,
    ) -> Result<(), CudaGemmError> {
        let workspace_bytes = library.workspace_bytes;
        let (workspace, _record) = library.workspace.device_ptr_mut(stream);
        // SAFETY: the library's and the plan's handles are live, the
        // workspace is the size the heuristic was offered, and the operands
        // are the caller's contract.
        unsafe {
            lt::matmul(
                library.handle,
                plan.desc,
                (&plan.alpha) as *const f32 as *const core::ffi::c_void,
                (&plan.beta) as *const f32 as *const core::ffi::c_void,
                a.raw() as *const core::ffi::c_void,
                plan.a,
                b.raw() as *const core::ffi::c_void,
                plan.b,
                c.raw() as *const core::ffi::c_void,
                plan.c,
                c.raw() as *mut core::ffi::c_void,
                plan.c,
                (&plan.algo) as *const lt_sys::cublasLtMatmulAlgo_t,
                workspace as *mut core::ffi::c_void,
                workspace_bytes,
                stream.cu_stream() as *mut _,
            )?;
        }
        Ok(())
    }
}
