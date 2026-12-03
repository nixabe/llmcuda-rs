//! The cuBLASLt path of the fp16 GEMM ([`HgemmKernels::enable_library`]).
//!
//! Apart from [`super::hgemm`] because it is the one part of that launcher
//! that is about a vendor library rather than about a kernel: a backend
//! with no library GEMM compiles the launcher against a module of this name
//! that has nothing in it to open.

use std::sync::Arc;

use llmcuda_backend::{
    Backend, DType, Gemm, GemmOperand, GemmSpec, KernelLaunch, LaunchDims, PushArg,
};

#[allow(unused_imports)]
use super::hgemm::HgemmKernels;
use super::hgemm::{HgemmError, need};
use crate::backend::{Cuda, CudaGemmError, CudaGemmLibrary, CudaGemmPlan};
use crate::dev::{CudaFunction, CudaSlice, CudaStream};

/// What the library refuses.
pub(super) type LibraryError = cudarc::cublaslt::result::CublasError;

impl From<CudaGemmError> for HgemmError {
    fn from(value: CudaGemmError) -> Self {
        match value {
            CudaGemmError::Driver(e) => Self::Driver(e),
            CudaGemmError::Blas(e) => Self::Library(e),
            // The one shape this file plans is one the library has; a
            // refusal here is a degenerate dimension.
            CudaGemmError::Spec(_) | CudaGemmError::Unsupported(_) => {
                Self::Unsupported("the library GEMM does not take this shape")
            }
        }
    }
}

/// Bytes of scratch cuBLASLt is offered, per kernels object; an engine holds
/// one such object per block per prebuilt pass width, so this is multiplied
/// by a few dozen. An algorithm that wants more is not chosen by the
/// heuristic, rather than run short.
const LIBRARY_WORKSPACE_BYTES: usize = 4 << 20;

/// What [`HgemmKernels::enable_library`] holds: the cuBLASLt handle and
/// descriptors, its workspace, and the fp16 copy of every Q8_0 weight it has
/// been asked to contract.
pub(super) struct Library {
    lt: CudaGemmLibrary,
    /// fp16 `[N][K]` by the device address of the int8 weight it was made
    /// from. The owner of the kernels owns those weights for as long, so an
    /// address names one tensor; see [`HgemmKernels::enable_library`].
    weights: std::collections::HashMap<u64, Arc<CudaSlice<u16>>>,
    /// The plan by `(n_rows, k, tokens)`.
    shapes: std::collections::HashMap<(usize, usize, usize), CudaGemmPlan>,
    /// Most tokens one call contracts; a wider launch is cut into equal
    /// calls. Zero is no limit.
    chunk: usize,
    resident_bytes: usize,
}

/// Every live fp16 copy, by the device address of its int8 weight.
///
/// An engine builds one kernels object per block per prebuilt pass width and
/// hands them all the same layer weights, so a copy per object would hold
/// each tensor several times over (measured: 27.7 GiB for a 9.1B model whose
/// fp16 weights are 17). Objects share a copy through this table and it is
/// freed when the last of them drops.
static LIBRARY_COPIES: std::sync::Mutex<
    Option<std::collections::HashMap<u64, std::sync::Weak<CudaSlice<u16>>>>,
> = std::sync::Mutex::new(None);

impl Library {
    /// Open cuBLASLt on the stream's device. `chunk` caps the tokens of one
    /// library call (zero for no cap).
    pub(super) fn open(stream: &Arc<CudaStream>, chunk: usize) -> Result<Self, HgemmError> {
        Ok(Self {
            lt: Cuda::gemm_library(stream, LIBRARY_WORKSPACE_BYTES)?,
            weights: std::collections::HashMap::new(),
            shapes: std::collections::HashMap::new(),
            chunk,
            resident_bytes: 0,
        })
    }

    /// Bytes of fp16 weight copies this library reads so far.
    pub(super) fn resident_bytes(&self) -> usize {
        self.resident_bytes
    }

    /// One Q8_0 contraction through cuBLASLt. `q8_to_half_w` is the kernel
    /// that makes a weight's fp16 copy. See [`HgemmKernels::enable_library`].
    #[allow(clippy::too_many_arguments)]
    pub(super) fn gemm(
        &mut self,
        q8_to_half_w: &CudaFunction,
        stream: &Arc<CudaStream>,
        q: &CudaSlice<i8>,
        scales: &CudaSlice<u16>,
        x: &CudaSlice<u16>,
        out: &mut CudaSlice<f32>,
        tokens: usize,
        n_rows: usize,
        k: usize,
    ) -> Result<(), HgemmError> {
        let lib = self;
        let key = Cuda::address(q, stream).raw();
        if !lib.weights.contains_key(&key) {
            let elements = n_rows * k;
            let mut table = LIBRARY_COPIES.lock().expect("copy table lock");
            let table = table.get_or_insert_with(Default::default);
            table.retain(|_, copy| copy.strong_count() > 0);
            if let Some(shared) = table.get(&key).and_then(std::sync::Weak::upgrade) {
                need("shared fp16 weight", shared.len(), elements)?;
                lib.resident_bytes += elements * 2;
                lib.weights.insert(key, shared);
            }
        }
        if !lib.weights.contains_key(&key) {
            let elements = n_rows * k;
            let mut w16 = Cuda::alloc_zeros::<u16>(stream, elements)?;
            let cfg = LaunchDims {
                grid_dim: ((elements / 4).div_ceil(256) as u32, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let n_i = elements as i64;
            let mut b = Cuda::launch(stream, q8_to_half_w);
            b.arg(q).arg(scales).arg(&mut w16).arg(&n_i);
            // SAFETY: `q` holds `n_rows * k` codes and `scales` one per 32
            // (checked by the caller); `w16` was allocated at that length and
            // the grid masks every index past it.
            unsafe { b.launch(cfg) }?;
            lib.resident_bytes += elements * 2;
            let w16 = Arc::new(w16);
            LIBRARY_COPIES
                .lock()
                .expect("copy table lock")
                .get_or_insert_with(Default::default)
                .insert(key, Arc::downgrade(&w16));
            lib.weights.insert(key, w16);
        }
        let calls = if lib.chunk == 0 {
            1
        } else {
            tokens.div_ceil(lib.chunk)
        };
        let per_call = tokens.div_ceil(calls);
        let mut done = 0;
        let a = Cuda::address(lib.weights[&key].as_ref(), stream);
        let (b, c) = (Cuda::address(x, stream), Cuda::address(out, stream));
        while done < tokens {
            let t = per_call.min(tokens - done);
            let shape_key = (n_rows, k, t);
            if !lib.shapes.contains_key(&shape_key) {
                // `w16` is `[N][K]` row-major, which is a column-major K x N
                // matrix; transposed it is the N x K left operand. The staged
                // activations are K x T the same way, and the N x T product
                // in column-major order is `out[t][n]`.
                let spec = GemmSpec {
                    m: n_rows,
                    n: t,
                    k,
                    a: GemmOperand::dense(DType::F16, true, k),
                    b: GemmOperand::dense(DType::F16, false, k),
                    c_dtype: DType::F32,
                    c_leading_dim: n_rows,
                    alpha: 1.0,
                    beta: 0.0,
                };
                lib.shapes
                    .insert(shape_key, Cuda::gemm_plan(&lib.lt, &spec)?);
            }
            // SAFETY: `w16` is `n_rows * k` fp16, and the caller checked
            // `x` for `tokens * k` fp16 and `out` for `tokens * n_rows`
            // fp32, so the `t` tokens from `done` are inside both, matching
            // the plan's three layouts. All three are borrowed until this
            // returns and free themselves only after their stream drains.
            unsafe {
                Cuda::gemm(
                    &mut lib.lt,
                    &lib.shapes[&shape_key],
                    stream,
                    a,
                    b.element::<u16>(done * k),
                    c.element::<f32>(done * n_rows),
                )?;
            }
            done += t;
        }
        Ok(())
    }
}
