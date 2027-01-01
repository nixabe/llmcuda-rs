//! Devices, streams, memory and kernels.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use cudarc::driver::{
    CudaContext, CudaEvent, CudaFunction, CudaModule, CudaSlice, CudaStream, DevicePtr,
    DevicePtrMut, DriverError, result, sys,
};
use cudarc::nvrtc::Ptx;
use llmcuda_backend::{
    Backend, DeviceAddress, DeviceDescription, Element, EventKind, HostContents, MemoryInfo,
};

use super::launch::CudaLaunch;
use crate::device::DeviceInfo;

/// The CUDA backend. A marker: every operation is an associated function of
/// [`Backend`], [`GraphCapture`](llmcuda_backend::GraphCapture) or [`Gemm`](super::super::kernels::decision::Gemm).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Cuda;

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
            .filter(|&bytes| isize::try_from(bytes).is_ok())
            .expect("an allocation's byte count fits an isize");
        // Blocking, so a host thread waiting on a copy sleeps rather than
        // spins. Made first: if the allocation below fails, dropping it is
        // all the cleanup there is.
        let event = device.new_event(Some(sys::CUevent_flags::CU_EVENT_BLOCKING_SYNC))?;
        device.bind_to_thread()?;
        // Not the wrapper's pinned slice, which is write-combined: the
        // processor may then read it past its caches, and a sampler goes
        // over a row of logits several times. Portable, for any device's
        // stream may copy to or from it.
        let flags = sys::CU_MEMHOSTALLOC_PORTABLE;
        // SAFETY: the context is current, and the caller has accepted
        // uninitialized contents. The driver has no allocation of nothing,
        // so a buffer without elements has a byte.
        let ptr = unsafe { result::malloc_host(bytes.max(1), flags) }?;
        Ok(CudaHostBuffer {
            ptr: ptr.cast(),
            bytes,
            len,
            contents: HostContents::unwritten(),
            event,
            untracked: AtomicBool::new(false),
            marker: core::marker::PhantomData,
        })
    }

    fn alloc_host_zeros<T: Element>(
        device: &Self::Device,
        len: usize,
    ) -> Result<CudaHostBuffer<T>, DriverError> {
        // SAFETY: written in full below, before anyone is given it.
        let buffer = unsafe { Self::alloc_host::<T>(device, len) }?;
        // SAFETY: the allocation is `bytes` long and this buffer's alone. By
        // its address, for there is no slice of what is not initialized.
        unsafe { buffer.ptr.write_bytes(0, buffer.bytes) };
        buffer.contents.written();
        Ok(buffer)
    }

    #[inline(always)]
    fn host_len<T: Element>(buffer: &CudaHostBuffer<T>) -> usize {
        buffer.len
    }

    fn host_slice<T: Element>(buffer: &CudaHostBuffer<T>) -> Result<&[T], DriverError> {
        if buffer.untracked.load(Ordering::Acquire) {
            return Err(DriverError(sys::cudaError_enum::CUDA_ERROR_UNKNOWN));
        }
        buffer.event.synchronize()?;
        buffer.clear_if_unwritten();
        // SAFETY: the allocation is `len * size_of::<T>()` bytes, page
        // aligned, live as long as `buffer`, all of them written, and every
        // bit pattern is a valid `Element`. Every copy recorded against the
        // buffer has run.
        Ok(unsafe { core::slice::from_raw_parts(buffer.ptr.cast::<T>(), buffer.len) })
    }

    fn host_slice_mut<T: Element>(buffer: &mut CudaHostBuffer<T>) -> Result<&mut [T], DriverError> {
        if buffer.untracked.load(Ordering::Acquire) {
            return Err(DriverError(sys::cudaError_enum::CUDA_ERROR_UNKNOWN));
        }
        buffer.event.synchronize()?;
        buffer.clear_if_unwritten();
        // SAFETY: as `host_slice`, through the exclusive borrow.
        Ok(unsafe { core::slice::from_raw_parts_mut(buffer.ptr.cast::<T>(), buffer.len) })
    }

    fn host_fill<T: Element>(
        buffer: &mut CudaHostBuffer<T>,
        values: &[T],
    ) -> Result<(), DriverError> {
        assert_eq!(values.len(), buffer.len, "host_fill: the whole buffer");
        if buffer.untracked.load(Ordering::Acquire) {
            return Err(DriverError(sys::cudaError_enum::CUDA_ERROR_UNKNOWN));
        }
        buffer.event.synchronize()?;
        // SAFETY: both are `len` elements, and the buffer's are its own:
        // every copy recorded against it has run.
        unsafe { (buffer.ptr.cast::<T>()).copy_from_nonoverlapping(values.as_ptr(), values.len()) };
        buffer.contents.written();
        Ok(())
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
        src.clear_if_unwritten();
        // The driver's own call, which takes a pointer: the wrapper's takes
        // a slice, and this memory may still be being written.
        // SAFETY: the source range was checked above and stays allocated
        // until the buffer drops, which waits for this copy; the
        // destination is the caller's contract.
        unsafe {
            let host = src.ptr.add(src_byte_offset).cast_const().cast();
            sys::cuMemcpyHtoDAsync_v2(dst.raw(), host, bytes, stream.cu_stream())
        }
        .result()?;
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
        let whole = bytes == dst.bytes;
        if !whole {
            dst.clear_if_unwritten();
        }
        // By pointer, as there: a slice of memory nobody has written yet, or
        // that this copy writes after the slice is gone, may not be made.
        // SAFETY: as `copy_from_pinned_raw`, with the roles exchanged; the
        // buffer is borrowed exclusively, so nothing reads the range
        // through it until `host_slice` has waited for this copy.
        unsafe {
            let host = dst.ptr.add(dst_byte_offset).cast();
            sys::cuMemcpyDtoHAsync_v2(host, src.raw(), bytes, stream.cu_stream())
        }
        .result()?;
        dst.order_after(stream)?;
        if whole {
            dst.contents.written();
        }
        Ok(())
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
/// The driver's own allocation, which the processor caches as it does any
/// other memory, freed when the buffer drops.
///
/// The buffer carries one event: every copy into or out of it waits on that
/// event before it is submitted and records it after, so copies touching the
/// buffer run in the order they were submitted whichever streams they were
/// submitted on, and a host read waits for the last of them.
pub struct CudaHostBuffer<T> {
    /// Of `cuMemHostAlloc`, and this buffer's alone.
    ptr: *mut u8,
    bytes: usize,
    len: usize,
    contents: HostContents,
    event: CudaEvent,
    /// Set if an async copy was queued and neither recording `event` nor
    /// synchronizing that stream succeeded: we cannot prove the copy finished,
    /// so we refuse host access and leak rather than free live DMA memory.
    untracked: AtomicBool,
    marker: core::marker::PhantomData<T>,
}

// SAFETY: the pointer is to memory the buffer owns, and it is read and
// written only through `&self`/`&mut self` borrows of the buffer or by the
// driver between a copy's submission and the event that marks it done.
unsafe impl<T: Send> Send for CudaHostBuffer<T> {}

// SAFETY: as above; a shared borrow gives only reads.
unsafe impl<T: Sync> Sync for CudaHostBuffer<T> {}

impl<T> CudaHostBuffer<T> {
    /// Zero the memory, if nothing was ever written to it.
    #[inline(always)]
    fn clear_if_unwritten(&self) {
        // SAFETY: the buffer's own allocation, whole. A copy into it calls
        // this before it is submitted, or covers it all and says so once the
        // buffer waits for it; one that could do neither was waited for, or
        // left the buffer `untracked`, which no one gets past to here.
        unsafe { self.contents.clear_if_unwritten(self.ptr, self.bytes) };
    }

    /// Make `stream` wait for whatever last touched the buffer. An event
    /// may be waited on from any device's stream.
    #[inline(always)]
    fn order_before(&self, stream: &Arc<CudaStream>) -> Result<(), DriverError> {
        if self.untracked.load(Ordering::Acquire) {
            return Err(DriverError(sys::cudaError_enum::CUDA_ERROR_UNKNOWN));
        }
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
        if stream.context() == self.event.context()
            && let Err(e) = self.event.record(stream)
        {
            // The async copy is already queued on `stream`: establish
            // completion now without disturbing any pending error on the
            // context; if that also fails, mark the buffer untracked so it
            // is never freed or read while DMA may still be live.
            let waited = unsafe {
                result::ctx::set_current(stream.context().cu_ctx())
                    .and_then(|()| result::stream::synchronize(stream.cu_stream()))
            };
            if waited.is_err() {
                self.untracked.store(true, Ordering::Release);
            }
            return Err(e);
        }
        Ok(())
    }
}

impl<T> Drop for CudaHostBuffer<T> {
    fn drop(&mut self) {
        if self.untracked.load(Ordering::Acquire) {
            return;
        }
        let ctx = self.event.context();
        // Bind and wait via the raw driver API so a pending error stored on
        // `ctx` is preserved and cannot skip waiting for an in-flight copy.
        let waited = unsafe {
            result::ctx::set_current(ctx.cu_ctx())
                .and_then(|()| result::event::synchronize(self.event.cu_event()))
        };
        match waited {
            Ok(()) => {
                // SAFETY: allocated by `malloc_host` in `alloc_host` and freed
                // only here, after `event::synchronize` established completion.
                let freed = unsafe { result::free_host(self.ptr.cast()) };
                ctx.record_err(freed);
            }
            Err(e) => {
                // Completion could not be established: preserve the error and
                // leak rather than free memory a live copy may still touch.
                ctx.record_err::<()>(Err(e));
            }
        }
    }
}
