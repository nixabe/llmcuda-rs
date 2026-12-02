//! [`llmcuda_backend`]'s contract, answered by the CUDA driver.
//!
//! [`Cuda`]'s handles are the types the rest of this crate already uses — a
//! buffer is a [`CudaSlice`], a stream an `Arc<CudaStream>`, a kernel a
//! [`CudaFunction`] — so code written against the contract and code written
//! against the driver wrapper can hold the same objects, and moving a call
//! site from one to the other changes no type it stores.
//!
//! Launches go through the wrapper's own builder rather than around it, so a
//! context that still has the wrapper's event tracking on is ordered exactly
//! as it was. [`Backend::open`] turns that tracking off, which is the
//! contract's ordering rule and what graph capture needs; a context made
//! elsewhere keeps whatever its maker chose.

use std::sync::Arc;

use cudarc::cublaslt::result::{self as lt, CublasError};
use cudarc::cublaslt::sys as lt_sys;
use cudarc::driver::{
    CudaContext, CudaEvent, CudaFunction, CudaGraph, CudaModule, CudaSlice, CudaStream, DevicePtr,
    DevicePtrMut, DriverError, LaunchArgs, LaunchConfig, PushKernelArg, result, sys,
};
use cudarc::nvrtc::Ptx;
use llmcuda_backend::{
    Backend, CaptureScope, DType, DeviceAddress, DeviceDescription, Element, EventKind, Gemm,
    GemmSpec, GemmSpecError, GraphCapture, KernelLaunch, LaunchDims, MemoryInfo, Scalar, ScalarRef,
};

use crate::device::DeviceInfo;

/// The CUDA backend. A marker: every operation is an associated function of
/// [`Backend`], [`GraphCapture`] or [`Gemm`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Cuda;

/// Anything the CUDA backend refuses or its libraries report.
#[derive(Debug)]
pub enum CudaError {
    /// The driver refused a call.
    Driver(DriverError),
    /// cuBLASLt refused a call.
    Blas(CublasError),
    /// NVRTC rejected a source, or a precompiled image is not PTX text.
    Compile(String),
    /// A copy would run past the end of a buffer.
    OutOfRange {
        what: &'static str,
        offset: usize,
        len: usize,
        buffer: usize,
    },
    /// A GEMM spec whose dimensions disagree.
    Spec(GemmSpecError),
    /// A combination cuBLASLt is not asked for here.
    Unsupported(String),
}

impl core::fmt::Display for CudaError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Driver(e) => write!(f, "CUDA driver error: {e}"),
            Self::Blas(e) => write!(f, "cuBLASLt: {e:?}"),
            Self::Compile(e) => write!(f, "kernel compile: {e}"),
            Self::OutOfRange {
                what,
                offset,
                len,
                buffer,
            } => write!(
                f,
                "{what}: {len} elements at offset {offset} of a {buffer}-element buffer"
            ),
            Self::Spec(e) => write!(f, "GEMM spec: {e}"),
            Self::Unsupported(what) => write!(f, "unsupported: {what}"),
        }
    }
}

impl core::error::Error for CudaError {
    fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
        match self {
            Self::Driver(e) => Some(e),
            Self::Blas(e) => Some(e),
            Self::Spec(e) => Some(e),
            _ => None,
        }
    }
}

impl From<DriverError> for CudaError {
    fn from(e: DriverError) -> Self {
        Self::Driver(e)
    }
}

impl From<CublasError> for CudaError {
    fn from(e: CublasError) -> Self {
        Self::Blas(e)
    }
}

fn in_range(what: &'static str, offset: usize, len: usize, buffer: usize) -> Result<(), CudaError> {
    match offset.checked_add(len) {
        Some(end) if end <= buffer => Ok(()),
        _ => Err(CudaError::OutOfRange {
            what,
            offset,
            len,
            buffer,
        }),
    }
}

impl Backend for Cuda {
    const NAME: &'static str = "cuda";
    const PRECOMPILED_FORMAT: &'static str = "PTX text";

    type Error = CudaError;
    type Device = Arc<CudaContext>;
    type Stream = Arc<CudaStream>;
    type Buffer<T: Element> = CudaSlice<T>;
    type Image = Ptx;
    type Module = Arc<CudaModule>;
    type Kernel = CudaFunction;
    type Event = CudaEvent;
    type Launch<'a> = CudaLaunch<'a>;

    fn available() -> bool {
        crate::device::driver_available()
    }

    fn device_count() -> Result<usize, CudaError> {
        Ok(CudaContext::device_count()? as usize)
    }

    fn open(ordinal: usize) -> Result<Self::Device, CudaError> {
        let ctx = CudaContext::new(ordinal)?;
        // SAFETY: the wrapper's per-allocation events exist to order streams
        // against each other on the caller's behalf. The contract gives that
        // job to the caller, and nothing has been allocated on this context
        // yet, so no event is outstanding to be orphaned.
        unsafe { ctx.disable_event_tracking() };
        Ok(ctx)
    }

    fn describe(device: &Self::Device) -> Result<DeviceDescription, CudaError> {
        let info = DeviceInfo::from_context(device.ordinal(), device)?;
        Ok(DeviceDescription {
            ordinal: info.ordinal,
            arch: info.compute_capability.sm_arch(),
            total_memory: info.total_memory,
            compute_units: info.sm_count as u32,
            warp_size: info.warp_size as u32,
            max_shared_memory_per_block: info.max_shared_memory_per_block as u32,
            l2_cache_bytes: Some(info.l2_cache_bytes as u64),
            peak_bandwidth_gb_s: Some(info.peak_bandwidth_gb_s()),
            name: info.name,
        })
    }

    fn memory_info(device: &Self::Device) -> Result<MemoryInfo, CudaError> {
        let (free, total) = crate::arena::memory_info(device)?;
        Ok(MemoryInfo { free, total })
    }

    fn synchronize_device(device: &Self::Device) -> Result<(), CudaError> {
        Ok(device.synchronize()?)
    }

    fn new_stream(device: &Self::Device) -> Result<Self::Stream, CudaError> {
        Ok(device.new_stream()?)
    }

    fn stream_device(stream: &Self::Stream) -> Self::Device {
        Arc::clone(stream.context())
    }

    fn synchronize(stream: &Self::Stream) -> Result<(), CudaError> {
        Ok(stream.synchronize()?)
    }

    unsafe fn alloc_uninit<T: Element>(
        stream: &Self::Stream,
        len: usize,
    ) -> Result<CudaSlice<T>, CudaError> {
        let bytes = len
            .checked_mul(size_of::<T>())
            .ok_or(CudaError::OutOfRange {
                what: "allocation size",
                offset: 0,
                len,
                buffer: usize::MAX / size_of::<T>(),
            })?;
        // The wrapper allocates only types it has blessed itself, and an
        // `Element` is not one it can be told about. Bytes are; the
        // allocation is taken as bytes and re-typed, which keeps the
        // wrapper's choice of allocator and its matching free.
        //
        // SAFETY: uninitialized `u8` is sound to hold, and the caller has
        // accepted uninitialized contents.
        let raw = unsafe { stream.alloc::<u8>(bytes) }?.leak();
        // SAFETY: `raw` is a live allocation of `len * size_of::<T>()` bytes
        // made on this stream, now owned by nothing else; device allocations
        // are aligned for every `Element`.
        Ok(unsafe { stream.upgrade_device_ptr::<T>(raw, len) })
    }

    fn alloc_zeros<T: Element>(
        stream: &Self::Stream,
        len: usize,
    ) -> Result<CudaSlice<T>, CudaError> {
        // SAFETY: zeroed below before it is returned.
        let mut buffer = unsafe { Self::alloc_uninit::<T>(stream, len) }?;
        stream.context().bind_to_thread()?;
        let bytes = buffer.num_bytes();
        {
            let (ptr, _record) = buffer.device_ptr_mut(stream);
            // SAFETY: `ptr` is the allocation just made, `bytes` its size,
            // and all-zero is a valid `Element`.
            unsafe { result::memset_d8_async(ptr, 0, bytes, stream.cu_stream()) }?;
        }
        Ok(buffer)
    }

    fn buffer_len<T: Element>(buffer: &CudaSlice<T>) -> usize {
        buffer.len()
    }

    fn address<T: Element>(buffer: &CudaSlice<T>, stream: &Self::Stream) -> DeviceAddress {
        let (ptr, _record) = buffer.device_ptr(stream);
        DeviceAddress::from_raw(ptr)
    }

    fn copy_from_host<T: Element>(
        stream: &Self::Stream,
        src: &[T],
        dst: &mut CudaSlice<T>,
        dst_offset: usize,
    ) -> Result<(), CudaError> {
        in_range("copy_from_host", dst_offset, src.len(), dst.len())?;
        if src.is_empty() {
            return Ok(());
        }
        stream.context().bind_to_thread()?;
        let (ptr, _record) = dst.device_ptr_mut(stream);
        let ptr = ptr + (dst_offset * size_of::<T>()) as u64;
        // SAFETY: the range was checked against the buffer above. `src` is
        // pageable as far as the driver knows, so it is staged before the
        // call returns and need not outlive it.
        unsafe { result::memcpy_htod_async(ptr, src, stream.cu_stream()) }?;
        Ok(())
    }

    fn copy_to_host<T: Element>(
        stream: &Self::Stream,
        src: &CudaSlice<T>,
        src_offset: usize,
        dst: &mut [T],
    ) -> Result<(), CudaError> {
        in_range("copy_to_host", src_offset, dst.len(), src.len())?;
        if dst.is_empty() {
            return Ok(());
        }
        stream.context().bind_to_thread()?;
        let (ptr, _record) = src.device_ptr(stream);
        let ptr = ptr + (src_offset * size_of::<T>()) as u64;
        // SAFETY: the range was checked against the buffer above, and `dst`
        // is exclusively borrowed until the synchronize below has seen the
        // copy finish.
        unsafe { result::memcpy_dtoh_async(dst, ptr, stream.cu_stream()) }?;
        // A pageable destination is filled before the copy returns, a pinned
        // one is not, and a slice does not say which it is.
        stream.synchronize()?;
        Ok(())
    }

    fn copy<T: Element>(
        stream: &Self::Stream,
        src: &CudaSlice<T>,
        src_offset: usize,
        dst: &mut CudaSlice<T>,
        dst_offset: usize,
        len: usize,
    ) -> Result<(), CudaError> {
        in_range("copy source", src_offset, len, src.len())?;
        in_range("copy destination", dst_offset, len, dst.len())?;
        if len == 0 {
            return Ok(());
        }
        let src = src.slice(src_offset..src_offset + len);
        let mut dst = dst.slice_mut(dst_offset..dst_offset + len);
        Ok(stream.memcpy_dtod(&src, &mut dst)?)
    }

    fn compile(_device: &Self::Device, source: &str, name: &str) -> Result<Ptx, CudaError> {
        // One architecture is targeted (`kernels::TARGET_ARCH`), so the
        // device does not enter into it and the PTX cache is shared by all.
        crate::kernels::compile(source, name).map_err(CudaError::Compile)
    }

    fn precompiled(image: &[u8]) -> Result<Ptx, CudaError> {
        let text = core::str::from_utf8(image)
            .map_err(|e| CudaError::Compile(format!("precompiled image is not PTX text: {e}")))?;
        Ok(Ptx::from_src(text))
    }

    fn load(device: &Self::Device, image: &Ptx) -> Result<Arc<CudaModule>, CudaError> {
        Ok(device.load_module(image.clone())?)
    }

    fn kernel(module: &Arc<CudaModule>, entry: &str) -> Result<CudaFunction, CudaError> {
        Ok(module.load_function(entry)?)
    }

    fn launch<'a>(stream: &'a Self::Stream, kernel: &'a CudaFunction) -> CudaLaunch<'a> {
        CudaLaunch {
            args: stream.launch_builder(kernel),
        }
    }

    fn new_event(device: &Self::Device, kind: EventKind) -> Result<CudaEvent, CudaError> {
        let flags = match kind {
            EventKind::Timing => sys::CUevent_flags::CU_EVENT_DEFAULT,
            EventKind::Marker => sys::CUevent_flags::CU_EVENT_DISABLE_TIMING,
        };
        Ok(device.new_event(Some(flags))?)
    }

    fn record_event(event: &CudaEvent, stream: &Self::Stream) -> Result<(), CudaError> {
        Ok(event.record(stream)?)
    }

    fn elapsed_ms(start: &CudaEvent, end: &CudaEvent) -> Result<f32, CudaError> {
        Ok(start.elapsed_ms(end)?)
    }
}

/// A CUDA kernel launch being assembled: the driver wrapper's own builder,
/// fed through the contract.
pub struct CudaLaunch<'a> {
    args: LaunchArgs<'a>,
}

impl<'a> KernelLaunch<'a, Cuda> for CudaLaunch<'a> {
    #[inline(always)]
    fn scalar<T: Scalar>(&mut self, value: &'a T) -> &mut Self {
        match value.scalar_ref() {
            ScalarRef::I8(v) => self.args.arg(v),
            ScalarRef::U8(v) => self.args.arg(v),
            ScalarRef::I16(v) => self.args.arg(v),
            ScalarRef::U16(v) => self.args.arg(v),
            ScalarRef::I32(v) => self.args.arg(v),
            ScalarRef::U32(v) => self.args.arg(v),
            ScalarRef::I64(v) => self.args.arg(v),
            ScalarRef::U64(v) => self.args.arg(v),
            ScalarRef::F32(v) => self.args.arg(v),
            ScalarRef::F64(v) => self.args.arg(v),
        };
        self
    }

    #[inline(always)]
    fn buffer<T: Element>(&mut self, buffer: &'a CudaSlice<T>) -> &mut Self {
        self.args.arg(buffer);
        self
    }

    #[inline(always)]
    fn buffer_mut<T: Element>(&mut self, buffer: &'a mut CudaSlice<T>) -> &mut Self {
        self.args.arg(buffer);
        self
    }

    #[inline(always)]
    fn address(&mut self, address: &'a DeviceAddress) -> &mut Self {
        // A device pointer parameter is its 64-bit address, by value.
        self.args.arg(address.as_raw());
        self
    }

    #[inline(always)]
    unsafe fn launch(&mut self, dims: LaunchDims) -> Result<(), CudaError> {
        let cfg = LaunchConfig {
            grid_dim: dims.grid,
            block_dim: dims.block,
            shared_mem_bytes: dims.shared_mem_bytes,
        };
        // SAFETY: the caller's contract is this call's.
        unsafe { self.args.launch(cfg) }?;
        Ok(())
    }
}

impl GraphCapture for Cuda {
    type Graph = CudaGraph;

    fn begin_capture(stream: &Self::Stream, scope: CaptureScope) -> Result<(), CudaError> {
        use sys::CUstreamCaptureMode as M;
        let mode = match scope {
            CaptureScope::Global => M::CU_STREAM_CAPTURE_MODE_GLOBAL,
            CaptureScope::ThreadLocal => M::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
            CaptureScope::Relaxed => M::CU_STREAM_CAPTURE_MODE_RELAXED,
        };
        Ok(stream.begin_capture(mode)?)
    }

    fn end_capture(stream: &Self::Stream) -> Result<Option<CudaGraph>, CudaError> {
        // The one instantiate flag the driver accepts without a stream
        // parameter. It concerns memory nodes a graph owns; a captured
        // stream of launches owns none, so it is inert.
        Ok(stream.end_capture(
            sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH,
        )?)
    }

    fn prepare_graph(graph: &CudaGraph) -> Result<(), CudaError> {
        Ok(graph.upload()?)
    }

    fn launch_graph(graph: &CudaGraph) -> Result<(), CudaError> {
        Ok(graph.launch()?)
    }
}

/// One planned cuBLASLt multiplication: handle, descriptor, the three
/// layouts, the algorithm the heuristic chose for them, and its workspace.
pub struct CudaGemmPlan {
    handle: lt_sys::cublasLtHandle_t,
    desc: lt_sys::cublasLtMatmulDesc_t,
    a: lt_sys::cublasLtMatrixLayout_t,
    b: lt_sys::cublasLtMatrixLayout_t,
    c: lt_sys::cublasLtMatrixLayout_t,
    algo: lt_sys::cublasLtMatmulAlgo_t,
    workspace: CudaSlice<u8>,
    alpha: f32,
    beta: f32,
}

// SAFETY: the handles are opaque pointers into cuBLASLt objects that are not
// bound to a thread, and every use takes the plan by `&mut`.
unsafe impl Send for CudaGemmPlan {}

impl Drop for CudaGemmPlan {
    fn drop(&mut self) {
        // SAFETY: each handle was created for this plan and is destroyed
        // once, here; a failure at teardown has nowhere to go.
        unsafe {
            let _ = lt::destroy_matrix_layout(self.a);
            let _ = lt::destroy_matrix_layout(self.b);
            let _ = lt::destroy_matrix_layout(self.c);
            let _ = lt::destroy_matmul_desc(self.desc);
            let _ = lt::destroy_handle(self.handle);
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
    handle: lt_sys::cublasLtHandle_t,
    desc: Option<lt_sys::cublasLtMatmulDesc_t>,
    pref: Option<lt_sys::cublasLtMatmulPreference_t>,
    layouts: Vec<lt_sys::cublasLtMatrixLayout_t>,
    armed: bool,
}

impl Drop for PlanParts {
    fn drop(&mut self) {
        // SAFETY: every handle here was created by `gemm_plan` and is owned
        // by nothing else; the preference is always destroyed, the rest only
        // if the plan was not completed.
        unsafe {
            if let Some(pref) = self.pref {
                let _ = lt::destroy_matmul_pref(pref);
            }
            if self.armed {
                for &layout in &self.layouts {
                    let _ = lt::destroy_matrix_layout(layout);
                }
                if let Some(desc) = self.desc {
                    let _ = lt::destroy_matmul_desc(desc);
                }
                let _ = lt::destroy_handle(self.handle);
            }
        }
    }
}

impl Gemm for Cuda {
    type GemmPlan = CudaGemmPlan;

    fn gemm_supported(spec: &GemmSpec) -> bool {
        gemm_types(spec).is_some()
    }

    fn gemm_plan(
        stream: &Self::Stream,
        spec: &GemmSpec,
        workspace_bytes: usize,
    ) -> Result<CudaGemmPlan, CudaError> {
        spec.validate().map_err(CudaError::Spec)?;
        let (in_type, out_type) = gemm_types(spec).ok_or_else(|| {
            CudaError::Unsupported(format!(
                "GEMM of {:?} x {:?} into {:?}",
                spec.a.dtype, spec.b.dtype, spec.c_dtype
            ))
        })?;
        stream.context().bind_to_thread()?;

        let mut parts = PlanParts {
            handle: lt::create_handle()?,
            desc: None,
            pref: None,
            layouts: Vec::with_capacity(3),
            armed: true,
        };
        let desc = lt::create_matmul_desc(
            lt_sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
            lt_sys::cudaDataType_t::CUDA_R_32F,
        )?;
        parts.desc = Some(desc);
        let pref = lt::create_matmul_pref()?;
        parts.pref = Some(pref);

        // `cublasOperation_t`: 0 is as stored, 1 is transposed.
        let (trans_a, trans_b) = (i32::from(spec.a.transpose), i32::from(spec.b.transpose));
        // SAFETY: both objects were just created; each attribute buffer is
        // the size passed with it and outlives the call.
        unsafe {
            lt::set_matmul_desc_attribute(
                desc,
                lt_sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_TRANSA,
                (&trans_a) as *const i32 as *const core::ffi::c_void,
                size_of::<i32>(),
            )?;
            lt::set_matmul_desc_attribute(
                desc,
                lt_sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_TRANSB,
                (&trans_b) as *const i32 as *const core::ffi::c_void,
                size_of::<i32>(),
            )?;
            lt::set_matmul_pref_attribute(
                pref,
                lt_sys::cublasLtMatmulPreferenceAttributes_t::CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                (&workspace_bytes) as *const usize as *const core::ffi::c_void,
                size_of::<usize>(),
            )?;
        }

        let mut layout = |dtype, (rows, cols): (usize, usize), leading_dim: usize| {
            let l = lt::create_matrix_layout(dtype, rows as u64, cols as u64, leading_dim as i64)?;
            parts.layouts.push(l);
            Ok::<_, CudaError>(l)
        };
        let a = layout(in_type, spec.a_stored(), spec.a.leading_dim)?;
        let b = layout(in_type, spec.b_stored(), spec.b.leading_dim)?;
        let c = layout(out_type, (spec.m, spec.n), spec.c_leading_dim)?;

        // SAFETY: every handle is live.
        let heuristic =
            unsafe { lt::get_matmul_algo_heuristic(parts.handle, desc, a, b, c, c, pref) }?;
        // Zero bytes cannot be allocated, and a null workspace of size zero
        // is what the library takes for "none".
        let workspace = stream.alloc_zeros::<u8>(workspace_bytes.max(1))?;

        parts.armed = false;
        Ok(CudaGemmPlan {
            handle: parts.handle,
            desc,
            a,
            b,
            c,
            algo: heuristic.algo,
            workspace,
            alpha: spec.alpha,
            beta: spec.beta,
        })
    }

    unsafe fn gemm(
        plan: &mut CudaGemmPlan,
        stream: &Self::Stream,
        a: DeviceAddress,
        b: DeviceAddress,
        c: DeviceAddress,
    ) -> Result<(), CudaError> {
        stream.context().bind_to_thread()?;
        let workspace_bytes = plan.workspace.len();
        let (workspace, _record) = plan.workspace.device_ptr_mut(stream);
        // SAFETY: the plan's handles are live and its workspace is the size
        // the heuristic was offered, or larger; the operands are the
        // caller's contract.
        unsafe {
            lt::matmul(
                plan.handle,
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
