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
    CudaContext, CudaEvent, CudaFunction, CudaGraph, CudaModule, CudaSlice, CudaStream, CudaView,
    CudaViewMut, DevicePtr, DevicePtrMut, DriverError, LaunchArgs, LaunchConfig, PinnedHostSlice,
    PushKernelArg, result, sys,
};
use cudarc::nvrtc::Ptx;
use llmcuda_backend::{
    Backend, CaptureScope, DType, DeviceAddress, DeviceDescription, Element, EventKind, Gemm,
    GemmSpec, GemmSpecError, GraphCapture, KernelLaunch, LaunchDims, MemoryInfo, PushArg, Scalar,
    ScalarRef,
};

use crate::device::DeviceInfo;

/// The CUDA backend. A marker: every operation is an associated function of
/// [`Backend`], [`GraphCapture`] or [`Gemm`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Cuda;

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

/// A copy's range against the buffer it is into or out of. Past the end is
/// the caller's arithmetic gone wrong, as it is for a slice.
#[inline(always)]
#[track_caller]
fn in_range(what: &str, offset: usize, len: usize, buffer: usize) {
    assert!(
        offset.checked_add(len).is_some_and(|end| end <= buffer),
        "{what}: {len} elements at offset {offset} of a {buffer}-element buffer",
    );
}

impl Backend for Cuda {
    const NAME: &'static str = "cuda";
    const PRECOMPILED_FORMAT: &'static str = "PTX text";

    type Error = DriverError;
    type CompileError = String;
    type Device = Arc<CudaContext>;
    type Stream = Arc<CudaStream>;
    type Buffer<T: Element> = CudaSlice<T>;
    type HostBuffer<T: Element> = CudaHostBuffer<T>;
    type Image = Ptx;
    type Module = Arc<CudaModule>;
    type Kernel = CudaFunction;
    type Event = CudaEvent;
    type Launch<'a> = CudaLaunch<'a>;

    fn available() -> bool {
        crate::device::driver_available()
    }

    fn device_count() -> Result<usize, DriverError> {
        Ok(CudaContext::device_count()? as usize)
    }

    fn open(ordinal: usize) -> Result<Self::Device, DriverError> {
        let ctx = CudaContext::new(ordinal)?;
        // SAFETY: the wrapper's per-allocation events exist to order streams
        // against each other on the caller's behalf. The contract gives that
        // job to the caller, and nothing has been allocated on this context
        // yet, so no event is outstanding to be orphaned.
        unsafe { ctx.disable_event_tracking() };
        Ok(ctx)
    }

    fn describe(device: &Self::Device) -> Result<DeviceDescription, DriverError> {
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

    fn memory_info(device: &Self::Device) -> Result<MemoryInfo, DriverError> {
        let (free, total) = crate::arena::memory_info(device)?;
        Ok(MemoryInfo { free, total })
    }

    fn synchronize_device(device: &Self::Device) -> Result<(), DriverError> {
        device.synchronize()
    }

    fn default_stream(device: &Self::Device) -> Self::Stream {
        device.default_stream()
    }

    fn new_stream(device: &Self::Device) -> Result<Self::Stream, DriverError> {
        device.new_stream()
    }

    #[inline(always)]
    fn stream_device(stream: &Self::Stream) -> &Self::Device {
        stream.context()
    }

    #[inline(always)]
    fn synchronize(stream: &Self::Stream) -> Result<(), DriverError> {
        stream.synchronize()
    }

    unsafe fn alloc_uninit<T: Element>(
        stream: &Self::Stream,
        len: usize,
    ) -> Result<CudaSlice<T>, DriverError> {
        let bytes = len
            .checked_mul(size_of::<T>())
            .expect("an allocation's byte count fits a usize");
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
    ) -> Result<CudaSlice<T>, DriverError> {
        // SAFETY: zeroed below before it is returned.
        let mut buffer = unsafe { Self::alloc_uninit::<T>(stream, len) }?;
        Self::zero(stream, &mut buffer)?;
        Ok(buffer)
    }

    #[inline(always)]
    unsafe fn borrow_address<T: Element>(
        stream: &Self::Stream,
        address: DeviceAddress,
        len: usize,
    ) -> core::mem::ManuallyDrop<CudaSlice<T>> {
        // SAFETY: the caller's contract is this call's. The wrapper's slice
        // frees on drop, which `ManuallyDrop` never lets happen.
        core::mem::ManuallyDrop::new(unsafe { stream.upgrade_device_ptr::<T>(address.raw(), len) })
    }

    fn zero<T: Element>(
        stream: &Self::Stream,
        buffer: &mut CudaSlice<T>,
    ) -> Result<(), DriverError> {
        stream.context().bind_to_thread()?;
        let bytes = buffer.num_bytes();
        let (ptr, _record) = buffer.device_ptr_mut(stream);
        // SAFETY: `ptr` is the buffer's own allocation and `bytes` its
        // size; all-zero is a valid `Element`.
        unsafe { result::memset_d8_async(ptr, 0, bytes, stream.cu_stream()) }
    }

    #[inline(always)]
    fn buffer_len<T: Element>(buffer: &CudaSlice<T>) -> usize {
        buffer.len()
    }

    #[inline(always)]
    fn address<T: Element>(buffer: &CudaSlice<T>, stream: &Self::Stream) -> DeviceAddress {
        let (ptr, _record) = buffer.device_ptr(stream);
        DeviceAddress::from_raw(ptr)
    }

    #[inline(always)]
    fn copy_from_host<T: Element>(
        stream: &Self::Stream,
        src: &[T],
        dst: &mut CudaSlice<T>,
        dst_offset: usize,
    ) -> Result<(), DriverError> {
        in_range("copy_from_host", dst_offset, src.len(), dst.len());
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

    #[inline(always)]
    fn copy_to_host<T: Element>(
        stream: &Self::Stream,
        src: &CudaSlice<T>,
        src_offset: usize,
        dst: &mut [T],
    ) -> Result<(), DriverError> {
        in_range("copy_to_host", src_offset, dst.len(), src.len());
        if dst.is_empty() {
            return Ok(());
        }
        stream.context().bind_to_thread()?;
        let (ptr, _record) = src.device_ptr(stream);
        let ptr = ptr + (src_offset * size_of::<T>()) as u64;
        // SAFETY: the range was checked against the buffer above. `dst` is
        // ordinary host memory by the contract, and the driver does not
        // return from a copy into that until it is filled.
        unsafe { result::memcpy_dtoh_async(dst, ptr, stream.cu_stream()) }?;
        Ok(())
    }

    #[inline(always)]
    fn copy<T: Element>(
        stream: &Self::Stream,
        src: &CudaSlice<T>,
        src_offset: usize,
        dst: &mut CudaSlice<T>,
        dst_offset: usize,
        len: usize,
    ) -> Result<(), DriverError> {
        in_range("copy source", src_offset, len, src.len());
        in_range("copy destination", dst_offset, len, dst.len());
        if len == 0 {
            return Ok(());
        }
        let src = src.slice(src_offset..src_offset + len);
        let mut dst = dst.slice_mut(dst_offset..dst_offset + len);
        stream.memcpy_dtod(&src, &mut dst)
    }

    unsafe fn alloc_host<T: Element>(
        device: &Self::Device,
        len: usize,
    ) -> Result<CudaHostBuffer<T>, DriverError> {
        let bytes = len
            .checked_mul(size_of::<T>())
            .expect("an allocation's byte count fits a usize");
        // SAFETY: uninitialized `u8` is sound to hold, and the caller has
        // accepted uninitialized contents.
        let mut pinned = unsafe { device.alloc_pinned::<u8>(bytes) }?;
        let ptr = pinned.as_mut_ptr()?;
        // Blocking, so a host thread waiting on a copy sleeps rather than
        // spins.
        let event = device.new_event(Some(sys::CUevent_flags::CU_EVENT_BLOCKING_SYNC))?;
        Ok(CudaHostBuffer {
            _pinned: pinned,
            ptr,
            bytes,
            len,
            event,
            marker: core::marker::PhantomData,
        })
    }

    #[inline(always)]
    fn host_len<T: Element>(buffer: &CudaHostBuffer<T>) -> usize {
        buffer.len
    }

    fn host_slice<T: Element>(buffer: &CudaHostBuffer<T>) -> Result<&[T], DriverError> {
        buffer.event.synchronize()?;
        // SAFETY: the allocation is `len * size_of::<T>()` bytes, page
        // aligned, live as long as `buffer`, and every bit pattern is a
        // valid `Element`. Every copy recorded against the buffer has run.
        Ok(unsafe { core::slice::from_raw_parts(buffer.ptr.cast::<T>(), buffer.len) })
    }

    fn host_slice_mut<T: Element>(buffer: &mut CudaHostBuffer<T>) -> Result<&mut [T], DriverError> {
        buffer.event.synchronize()?;
        // SAFETY: as `host_slice`, through the exclusive borrow.
        Ok(unsafe { core::slice::from_raw_parts_mut(buffer.ptr.cast::<T>(), buffer.len) })
    }

    #[inline(always)]
    fn copy_from_pinned<T: Element>(
        stream: &Self::Stream,
        src: &CudaHostBuffer<T>,
        src_offset: usize,
        dst: &mut CudaSlice<T>,
        dst_offset: usize,
        len: usize,
    ) -> Result<(), DriverError> {
        in_range("copy_from_pinned source", src_offset, len, src.len);
        in_range("copy_from_pinned destination", dst_offset, len, dst.len());
        let (ptr, _record_dst) = dst.device_ptr_mut(stream);
        let dst = DeviceAddress::from_raw(ptr).element::<T>(dst_offset);
        // SAFETY: the destination range was checked against its buffer,
        // which is borrowed here and frees itself only after its stream has
        // drained.
        unsafe {
            Self::copy_from_pinned_raw(
                stream,
                src,
                src_offset * size_of::<T>(),
                dst,
                len * size_of::<T>(),
            )
        }
    }

    #[inline(always)]
    fn copy_to_pinned<T: Element>(
        stream: &Self::Stream,
        src: &CudaSlice<T>,
        src_offset: usize,
        dst: &mut CudaHostBuffer<T>,
        dst_offset: usize,
        len: usize,
    ) -> Result<(), DriverError> {
        in_range("copy_to_pinned source", src_offset, len, src.len());
        in_range("copy_to_pinned destination", dst_offset, len, dst.len);
        let (ptr, _record_src) = src.device_ptr(stream);
        let src = DeviceAddress::from_raw(ptr).element::<T>(src_offset);
        // SAFETY: as `copy_from_pinned`, for the source.
        unsafe {
            Self::copy_to_pinned_raw(
                stream,
                src,
                dst,
                dst_offset * size_of::<T>(),
                len * size_of::<T>(),
            )
        }
    }

    #[inline(always)]
    unsafe fn copy_from_pinned_raw<T: Element>(
        stream: &Self::Stream,
        src: &CudaHostBuffer<T>,
        src_byte_offset: usize,
        dst: DeviceAddress,
        bytes: usize,
    ) -> Result<(), DriverError> {
        in_range(
            "copy_from_pinned source bytes",
            src_byte_offset,
            bytes,
            src.bytes,
        );
        if bytes == 0 {
            return Ok(());
        }
        stream.context().bind_to_thread()?;
        src.order_before(stream)?;
        // SAFETY: the source range was checked above and stays allocated
        // until the buffer drops, which waits for this copy; the
        // destination is the caller's contract.
        unsafe {
            let host = core::slice::from_raw_parts(src.ptr.add(src_byte_offset), bytes);
            result::memcpy_htod_async(dst.raw(), host, stream.cu_stream())?;
        }
        src.order_after(stream)
    }

    #[inline(always)]
    unsafe fn copy_to_pinned_raw<T: Element>(
        stream: &Self::Stream,
        src: DeviceAddress,
        dst: &mut CudaHostBuffer<T>,
        dst_byte_offset: usize,
        bytes: usize,
    ) -> Result<(), DriverError> {
        in_range(
            "copy_to_pinned destination bytes",
            dst_byte_offset,
            bytes,
            dst.bytes,
        );
        if bytes == 0 {
            return Ok(());
        }
        stream.context().bind_to_thread()?;
        dst.order_before(stream)?;
        // SAFETY: as `copy_from_pinned_raw`, with the roles exchanged; the
        // buffer is borrowed exclusively, so nothing reads the range
        // through it until `host_slice` has waited for this copy.
        unsafe {
            let host = core::slice::from_raw_parts_mut(dst.ptr.add(dst_byte_offset), bytes);
            result::memcpy_dtoh_async(host, src.raw(), stream.cu_stream())?;
        }
        dst.order_after(stream)
    }

    fn compile(_device: &Self::Device, source: &str, name: &str) -> Result<Ptx, String> {
        // One architecture is targeted (`kernels::TARGET_ARCH`), so the
        // device does not enter into it and the PTX cache is shared by all.
        crate::kernels::compile(source, name)
    }

    fn precompiled(image: &[u8]) -> Result<Ptx, String> {
        let text = core::str::from_utf8(image)
            .map_err(|e| format!("precompiled image is not PTX text: {e}"))?;
        Ok(Ptx::from_src(text))
    }

    fn load(device: &Self::Device, image: &Ptx) -> Result<Arc<CudaModule>, DriverError> {
        device.load_module(image.clone())
    }

    fn kernel(module: &Arc<CudaModule>, entry: &str) -> Result<CudaFunction, DriverError> {
        module.load_function(entry)
    }

    fn reserve_dynamic_shared_memory(kernel: &CudaFunction, bytes: u32) -> Result<(), DriverError> {
        kernel.set_attribute(
            sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
            bytes as i32,
        )
    }

    #[inline(always)]
    fn launch<'a>(stream: &'a Self::Stream, kernel: &'a CudaFunction) -> CudaLaunch<'a> {
        CudaLaunch {
            args: stream.launch_builder(kernel),
        }
    }

    fn new_event(device: &Self::Device, kind: EventKind) -> Result<CudaEvent, DriverError> {
        let flags = match kind {
            EventKind::Timing => sys::CUevent_flags::CU_EVENT_DEFAULT,
            EventKind::Marker => sys::CUevent_flags::CU_EVENT_DISABLE_TIMING,
        };
        device.new_event(Some(flags))
    }

    #[inline(always)]
    fn record_event(event: &CudaEvent, stream: &Self::Stream) -> Result<(), DriverError> {
        event.record(stream)
    }

    #[inline(always)]
    fn wait_event(stream: &Self::Stream, event: &CudaEvent) -> Result<(), DriverError> {
        stream.wait(event)
    }

    fn synchronize_event(event: &CudaEvent) -> Result<(), DriverError> {
        event.synchronize()
    }

    fn elapsed_ms(start: &CudaEvent, end: &CudaEvent) -> Result<f32, DriverError> {
        start.elapsed_ms(end)
    }
}

/// Page-locked host memory holding `T`.
///
/// The driver wrapper's pinned slice, allocated as bytes — the wrapper
/// allocates only types it has blessed itself — and read as `T`.
///
/// The buffer carries one event: every copy into or out of it waits on that
/// event before it is submitted and records it after, so copies touching the
/// buffer run in the order they were submitted whichever streams they were
/// submitted on, and a host read waits for the last of them. The wrapper
/// keeps an event of its own for the same purpose, but records it only
/// while its event tracking is on, which [`Backend::open`] turns off.
pub struct CudaHostBuffer<T> {
    /// Owns the allocation; never read through.
    _pinned: PinnedHostSlice<u8>,
    ptr: *mut u8,
    bytes: usize,
    len: usize,
    event: CudaEvent,
    marker: core::marker::PhantomData<T>,
}

// SAFETY: the pointer is to memory the buffer owns, and it is read and
// written only through `&self`/`&mut self` borrows of the buffer or by the
// driver between a copy's submission and the event that marks it done.
unsafe impl<T: Send> Send for CudaHostBuffer<T> {}
// SAFETY: as above; a shared borrow gives only reads.
unsafe impl<T: Sync> Sync for CudaHostBuffer<T> {}

impl<T> CudaHostBuffer<T> {
    /// Make `stream` wait for whatever last touched the buffer. An event
    /// may be waited on from any device's stream.
    #[inline(always)]
    fn order_before(&self, stream: &Arc<CudaStream>) -> Result<(), DriverError> {
        stream.wait(&self.event)
    }

    /// Mark the copy just submitted to `stream` as the last thing to touch
    /// the buffer.
    ///
    /// An event can be recorded only on a stream of its own device. A copy
    /// submitted from another device's stream is therefore not something
    /// the buffer can wait for, and whoever submits it synchronizes that
    /// stream before the buffer is next touched.
    #[inline(always)]
    fn order_after(&self, stream: &Arc<CudaStream>) -> Result<(), DriverError> {
        if stream.context() == self.event.context() {
            self.event.record(stream)?;
        }
        Ok(())
    }
}

impl<T> Drop for CudaHostBuffer<T> {
    fn drop(&mut self) {
        // The allocation must outlive every copy recorded against it.
        let _ = self.event.synchronize();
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
    unsafe fn launch(&mut self, dims: LaunchDims) -> Result<(), DriverError> {
        let cfg = LaunchConfig {
            grid_dim: dims.grid_dim,
            block_dim: dims.block_dim,
            shared_mem_bytes: dims.shared_mem_bytes,
        };
        // SAFETY: the caller's contract is this call's.
        unsafe { self.args.launch(cfg) }?;
        Ok(())
    }
}

macro_rules! push_scalar {
    ($($t:ty),*) => {$(
        impl<'a, 'b: 'a> PushArg<&'b $t> for CudaLaunch<'a> {
            #[inline(always)]
            fn arg(&mut self, arg: &'b $t) -> &mut Self {
                self.args.arg(arg);
                self
            }
        }
    )*};
}

push_scalar!(i8, u8, i16, u16, i32, u32, i64, u64, f32, f64);

impl<'a, 'b: 'a> PushArg<&'b DeviceAddress> for CudaLaunch<'a> {
    #[inline(always)]
    fn arg(&mut self, arg: &'b DeviceAddress) -> &mut Self {
        self.args.arg(arg.as_raw());
        self
    }
}

impl<'a, 'b: 'a, T> PushArg<&'b CudaSlice<T>> for CudaLaunch<'a> {
    #[inline(always)]
    fn arg(&mut self, arg: &'b CudaSlice<T>) -> &mut Self {
        self.args.arg(arg);
        self
    }
}

impl<'a, 'b: 'a, T> PushArg<&'b mut CudaSlice<T>> for CudaLaunch<'a> {
    #[inline(always)]
    fn arg(&mut self, arg: &'b mut CudaSlice<T>) -> &mut Self {
        self.args.arg(arg);
        self
    }
}

/// A sub-range of a buffer, as the driver wrapper spells it. Not part of
/// the contract, which hands a kernel the middle of a buffer as a
/// [`DeviceAddress`]; here so a launch that already holds a view can pass
/// it.
impl<'a, 'b: 'a, 'c: 'b, T> PushArg<&'b CudaView<'c, T>> for CudaLaunch<'a> {
    #[inline(always)]
    fn arg(&mut self, arg: &'b CudaView<'c, T>) -> &mut Self {
        self.args.arg(arg);
        self
    }
}

impl<'a, 'b: 'a, 'c: 'b, T> PushArg<&'b mut CudaViewMut<'c, T>> for CudaLaunch<'a> {
    #[inline(always)]
    fn arg(&mut self, arg: &'b mut CudaViewMut<'c, T>) -> &mut Self {
        self.args.arg(arg);
        self
    }
}

impl GraphCapture for Cuda {
    type Graph = CudaGraph;

    fn begin_capture(stream: &Self::Stream, scope: CaptureScope) -> Result<(), DriverError> {
        use sys::CUstreamCaptureMode as M;
        let mode = match scope {
            CaptureScope::Global => M::CU_STREAM_CAPTURE_MODE_GLOBAL,
            CaptureScope::ThreadLocal => M::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
            CaptureScope::Relaxed => M::CU_STREAM_CAPTURE_MODE_RELAXED,
        };
        stream.begin_capture(mode)
    }

    fn end_capture(stream: &Self::Stream) -> Result<Option<CudaGraph>, DriverError> {
        // The one instantiate flag the driver accepts without a stream
        // parameter. It concerns memory nodes a graph owns; a captured
        // stream of launches owns none, so it is inert. `UPLOAD` and
        // `USE_NODE_PRIORITY` were both tried and both return
        // `CUDA_ERROR_INVALID_VALUE` through `cuGraphInstantiateWithFlags`.
        stream.end_capture(
            sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH,
        )
    }

    fn prepare_graph(graph: &CudaGraph) -> Result<(), DriverError> {
        graph.upload()
    }

    fn launch_graph(graph: &CudaGraph) -> Result<(), DriverError> {
        graph.launch()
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
    b: lt_sys::cublasLtMatrixLayout_t,
    c: lt_sys::cublasLtMatrixLayout_t,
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
