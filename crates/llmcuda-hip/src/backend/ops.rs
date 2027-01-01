//! The backend contract on HIP: every operation of [`Backend`].

use super::upload::{INLINE_UPLOAD_MAX, inline_upload};
use super::*;

impl Backend for Hip {
    const NAME: &'static str = "hip";
    const PRECOMPILED_FORMAT: &'static str = "AMD GPU code object (ELF)";

    type Error = HipError;
    type CompileError = String;
    type Device = Arc<HipDevice>;
    type Stream = Arc<HipStream>;
    type Buffer<T: Element> = HipBuffer<T>;
    type HostBuffer<T: Element> = HipHostBuffer<T>;
    type Image = HipImage;
    type Module = Arc<HipModule>;
    type Kernel = HipKernel;
    type Event = HipEvent;
    type Launch<'a> = HipLaunch<'a>;

    fn available() -> bool {
        crate::device::runtime_available()
    }

    fn device_count() -> Result<usize, HipError> {
        let api = runtime()?;
        let mut count: c_int = 0;
        // SAFETY: the out-pointer is to a live `int`.
        check("hipGetDeviceCount", unsafe {
            (api.hipGetDeviceCount)(&mut count)
        })?;
        Ok(usize::try_from(count).unwrap_or(0))
    }

    fn open(ordinal: usize) -> Result<Arc<HipDevice>, HipError> {
        let api = runtime()?;
        if ordinal >= Self::device_count()? {
            return Err(HipError::Call {
                call: "hipSetDevice",
                status: sys::HIP_ERROR_INVALID_DEVICE,
            });
        }
        let device = HipDevice {
            api,
            ordinal: ordinal as c_int,
        };
        // Brings the device's context up now rather than at first use.
        device.make_current()?;
        Ok(Arc::new(device))
    }

    fn describe(device: &Arc<HipDevice>) -> Result<DeviceDescription, HipError> {
        let info = DeviceInfo::probe(device)?;
        Ok(DeviceDescription {
            ordinal: info.ordinal,
            name: info.name,
            arch: info.arch,
            total_memory: info.total_memory,
            compute_units: info.compute_units,
            warp_size: info.warp_size,
            max_shared_memory_per_block: info.max_shared_memory_per_block,
            l2_cache_bytes: (info.l2_cache_bytes > 0).then_some(info.l2_cache_bytes),
            // The runtime's memory clock figure does not derive this — see
            // `DeviceInfo::memory_clock_khz` — and a plausible constant is
            // what the contract says not to return.
            peak_bandwidth_gb_s: None,
        })
    }

    fn memory_info(device: &Arc<HipDevice>) -> Result<MemoryInfo, HipError> {
        device.make_current()?;
        let (mut free, mut total) = (0usize, 0usize);
        // SAFETY: both out-pointers are to live `size_t`s.
        check("hipMemGetInfo", unsafe {
            (device.api.hipMemGetInfo)(&mut free, &mut total)
        })?;
        Ok(MemoryInfo {
            free: free as u64,
            total: total as u64,
        })
    }

    fn synchronize_device(device: &Arc<HipDevice>) -> Result<(), HipError> {
        device.make_current()?;
        // SAFETY: takes nothing; waits on the current device.
        check("hipDeviceSynchronize", unsafe {
            (device.api.hipDeviceSynchronize)()
        })
    }

    fn default_stream(device: &Arc<HipDevice>) -> Arc<HipStream> {
        Arc::new(HipStream {
            context: device.clone(),
            device: **device,
            raw: core::ptr::null_mut(),
            capturing: AtomicBool::new(false),
        })
    }

    fn new_stream(device: &Arc<HipDevice>) -> Result<Arc<HipStream>, HipError> {
        device.make_current()?;
        let mut raw: sys::RawStream = core::ptr::null_mut();
        // SAFETY: the out-pointer is to a live handle.
        check("hipStreamCreate", unsafe {
            (device.api.hipStreamCreate)(&mut raw)
        })?;
        Ok(Arc::new(HipStream {
            context: device.clone(),
            device: **device,
            raw,
            capturing: AtomicBool::new(false),
        }))
    }

    #[inline(always)]
    fn stream_device(stream: &Arc<HipStream>) -> &Arc<HipDevice> {
        &stream.context
    }

    #[inline(always)]
    fn synchronize(stream: &Arc<HipStream>) -> Result<(), HipError> {
        let raw = stream.submit()?;
        // SAFETY: the handle is live, or null for the default stream.
        check("hipStreamSynchronize", unsafe {
            (stream.api().hipStreamSynchronize)(raw)
        })
    }

    unsafe fn alloc_uninit<T: Element>(
        stream: &Arc<HipStream>,
        len: usize,
    ) -> Result<HipBuffer<T>, HipError> {
        let bytes = byte_count::<T>(len);
        let device = stream.device;
        device.make_current()?;
        let malloc = |bytes: usize| -> Result<u64, HipError> {
            let mut ptr: *mut c_void = core::ptr::null_mut();
            // SAFETY: the out-pointer is to a live pointer. A request for
            // no bytes succeeds and leaves it null, which `Drop` does not
            // free.
            check("hipMalloc", unsafe {
                (device.api.hipMalloc)(&mut ptr, bytes)
            })?;
            Ok(ptr as u64)
        };
        // A size the runtime would round well up is carved from a slab
        // instead (`crate::slab`).
        let (address, carved) = match slabs(device.ordinal) {
            Some(table) if crate::slab::carves(bytes) => {
                let carved = crate::slab::carved_bytes(bytes);
                let address = table
                    .lock()
                    .expect("the slab table is never held across a panic")
                    .alloc(carved, malloc)?;
                (address, carved)
            }
            _ => (malloc(bytes)?, 0),
        };
        Ok(HipBuffer {
            address,
            len,
            device,
            home: Some(stream.clone()),
            carved,
            marker: PhantomData,
        })
    }

    fn upload_host_resident<T: Element>(
        stream: &Arc<HipStream>,
        src: &[T],
    ) -> Result<HipBuffer<T>, HipError> {
        let device = stream.device;
        device.make_current()?;
        let bytes = byte_count::<T>(src.len());
        if bytes == 0 {
            return Self::upload(stream, src);
        }
        let api = device.api;
        let mut host: *mut c_void = core::ptr::null_mut();
        // Non-coherent: written here once, before any kernel reads it, and
        // never again, so nothing needs the device to see a later host
        // write. A kernel reads coherent host memory around the device's
        // cache; non-coherent through it. Whole, in place over the bus,
        // that is 28.3 GB/s against 26.1 (`hip_host_read`); qwen4exp's
        // decode with 11 expert layers in host memory, whose waves read the
        // same rows' bytes more than once, 12.7-12.9 ms a step against
        // 14.6-14.8.
        // SAFETY: the out-pointer is to a live pointer.
        check("hipHostMalloc", unsafe {
            (api.hipHostMalloc)(
                &mut host,
                bytes,
                sys::HOST_MALLOC_MAPPED | sys::HOST_MALLOC_NON_COHERENT,
            )
        })?;
        let mut address: *mut c_void = core::ptr::null_mut();
        // SAFETY: `host` is a live mapped allocation.
        let mapped = check("hipHostGetDevicePointer", unsafe {
            (api.hipHostGetDevicePointer)(&mut address, host, 0)
        });
        // The buffer frees its address as the host's: a device address of
        // its own is served from the device instead.
        if mapped.is_err() || address != host {
            // SAFETY: allocated above, freed once, never shared.
            unsafe { (api.hipHostFree)(host) };
            return Self::upload(stream, src);
        }
        // SAFETY: `host` is `bytes` long, new, and nothing else refers to
        // it; `src` is `bytes` long.
        unsafe {
            core::ptr::copy_nonoverlapping(src.as_ptr().cast::<u8>(), host.cast::<u8>(), bytes)
        };
        Ok(HipBuffer {
            address: host as u64,
            len: src.len(),
            device,
            home: Some(stream.clone()),
            carved: HOST_RESIDENT,
            marker: PhantomData,
        })
    }

    fn alloc_zeros<T: Element>(
        stream: &Arc<HipStream>,
        len: usize,
    ) -> Result<HipBuffer<T>, HipError> {
        // SAFETY: zeroed below before it is returned.
        let mut buffer = unsafe { Self::alloc_uninit::<T>(stream, len) }?;
        Self::zero(stream, &mut buffer)?;
        Ok(buffer)
    }

    #[inline(always)]
    unsafe fn borrow_address<T: Element>(
        stream: &Arc<HipStream>,
        address: DeviceAddress,
        len: usize,
    ) -> core::mem::ManuallyDrop<HipBuffer<T>> {
        // Freed on drop like any buffer, which `ManuallyDrop` never lets
        // happen.
        core::mem::ManuallyDrop::new(HipBuffer {
            address: address.raw(),
            len,
            device: stream.device,
            home: None,
            carved: 0,
            marker: PhantomData,
        })
    }

    fn zero<T: Element>(
        stream: &Arc<HipStream>,
        buffer: &mut HipBuffer<T>,
    ) -> Result<(), HipError> {
        if buffer.len == 0 {
            return Ok(());
        }
        let raw = stream.submit()?;
        // SAFETY: the buffer's own allocation and its size in bytes;
        // all-zero is a valid `Element`.
        check("hipMemsetAsync", unsafe {
            (stream.api().hipMemsetAsync)(buffer.at(0), 0, byte_count::<T>(buffer.len), raw)
        })
    }

    #[inline(always)]
    fn buffer_len<T: Element>(buffer: &HipBuffer<T>) -> usize {
        buffer.len
    }

    #[inline(always)]
    fn address<T: Element>(buffer: &HipBuffer<T>, _stream: &Arc<HipStream>) -> DeviceAddress {
        DeviceAddress::from_raw(buffer.address)
    }

    #[inline(always)]
    fn copy_from_host<T: Element>(
        stream: &Arc<HipStream>,
        src: &[T],
        dst: &mut HipBuffer<T>,
        dst_offset: usize,
    ) -> Result<(), HipError> {
        in_range("copy_from_host", dst_offset, src.len(), dst.len);
        if src.is_empty() {
            return Ok(());
        }
        if size_of_val(src) <= INLINE_UPLOAD_MAX
            && let Some(done) = inline_upload(stream, src, dst.at(dst_offset))
        {
            return done;
        }
        let raw = stream.submit()?;
        // SAFETY: the range was checked against the buffer above. `src` is
        // pageable as far as the runtime knows, and it has read pageable
        // memory in full by the time the call returns — measured, and held
        // to by `tests/backend_conformance.rs` — so `src` need not outlive
        // it.
        check("hipMemcpyAsync", unsafe {
            (stream.api().hipMemcpyAsync)(
                dst.at(dst_offset),
                src.as_ptr().cast::<c_void>(),
                size_of_val(src),
                sys::MEMCPY_HOST_TO_DEVICE,
                raw,
            )
        })
    }

    #[inline(always)]
    fn copy_to_host<T: Element>(
        stream: &Arc<HipStream>,
        src: &HipBuffer<T>,
        src_offset: usize,
        dst: &mut [T],
    ) -> Result<(), HipError> {
        in_range("copy_to_host", src_offset, dst.len(), src.len);
        if dst.is_empty() {
            return Ok(());
        }
        let raw = stream.submit()?;
        // SAFETY: the range was checked against the buffer above, and `dst`
        // is exclusively borrowed for the call.
        check("hipMemcpyAsync", unsafe {
            (stream.api().hipMemcpyAsync)(
                dst.as_mut_ptr().cast::<c_void>(),
                src.at(src_offset),
                size_of_val(dst),
                sys::MEMCPY_DEVICE_TO_HOST,
                raw,
            )
        })?;
        // The contract has `dst` filled on return. The runtime was measured
        // to fill pageable memory before it returns, and nothing it
        // documents promises that; waiting for the stream does, and a
        // stream that has already run the copy is not waited on for long.
        // SAFETY: the handle is live, or null for the default stream.
        check("hipStreamSynchronize", unsafe {
            (stream.api().hipStreamSynchronize)(raw)
        })
    }

    #[inline(always)]
    fn copy<T: Element>(
        stream: &Arc<HipStream>,
        src: &HipBuffer<T>,
        src_offset: usize,
        dst: &mut HipBuffer<T>,
        dst_offset: usize,
        len: usize,
    ) -> Result<(), HipError> {
        in_range("copy source", src_offset, len, src.len);
        in_range("copy destination", dst_offset, len, dst.len);
        if len == 0 {
            return Ok(());
        }
        let raw = stream.submit()?;
        // SAFETY: both ranges were checked against their buffers above.
        check("hipMemcpyAsync", unsafe {
            (stream.api().hipMemcpyAsync)(
                dst.at(dst_offset),
                src.at(src_offset),
                byte_count::<T>(len),
                sys::MEMCPY_DEVICE_TO_DEVICE,
                raw,
            )
        })
    }

    unsafe fn alloc_host<T: Element>(
        device: &Arc<HipDevice>,
        len: usize,
    ) -> Result<HipHostBuffer<T>, HipError> {
        let bytes = byte_count::<T>(len);
        // Blocking, so a host thread waiting on a copy sleeps rather than
        // spins. Made first: if the allocation below fails, dropping it is
        // all the cleanup there is.
        let event = HipEvent::new(device, sys::EVENT_BLOCKING_SYNC)?;
        let mut ptr: *mut c_void = core::ptr::null_mut();
        if bytes > 0 {
            // SAFETY: the out-pointer is to a live pointer.
            check("hipHostMalloc", unsafe {
                (device.api.hipHostMalloc)(&mut ptr, bytes, sys::HOST_MALLOC_DEFAULT)
            })?;
        }
        Ok(HipHostBuffer {
            ptr: ptr.cast::<u8>(),
            bytes,
            len,
            contents: HostContents::unwritten(),
            event,
            untracked: AtomicBool::new(false),
            marker: PhantomData,
        })
    }

    fn alloc_host_zeros<T: Element>(
        device: &Arc<HipDevice>,
        len: usize,
    ) -> Result<HipHostBuffer<T>, HipError> {
        // SAFETY: written in full below, before anyone is given it.
        let buffer = unsafe { Self::alloc_host::<T>(device, len) }?;
        // A buffer of nothing has no allocation.
        if buffer.bytes > 0 {
            // SAFETY: the allocation is `bytes` long and this buffer's alone.
            // By its address, for there is no slice of what is not
            // initialized.
            unsafe { buffer.ptr.write_bytes(0, buffer.bytes) };
        }
        buffer.contents.written();
        Ok(buffer)
    }

    #[inline(always)]
    fn host_len<T: Element>(buffer: &HipHostBuffer<T>) -> usize {
        buffer.len
    }

    fn host_slice<T: Element>(buffer: &HipHostBuffer<T>) -> Result<&[T], HipError> {
        buffer.settle()?;
        buffer.clear_if_unwritten();
        // SAFETY: the allocation is `len * size_of::<T>()` bytes, page
        // aligned, live as long as `buffer`, all of them written, and every
        // bit pattern is a valid `Element`. Every copy recorded against the
        // buffer has run.
        Ok(unsafe { core::slice::from_raw_parts(buffer.base(), buffer.len) })
    }

    fn host_slice_mut<T: Element>(buffer: &mut HipHostBuffer<T>) -> Result<&mut [T], HipError> {
        buffer.settle()?;
        buffer.clear_if_unwritten();
        // SAFETY: as `host_slice`, through the exclusive borrow.
        Ok(unsafe { core::slice::from_raw_parts_mut(buffer.base(), buffer.len) })
    }

    fn host_fill<T: Element>(buffer: &mut HipHostBuffer<T>, values: &[T]) -> Result<(), HipError> {
        assert_eq!(values.len(), buffer.len, "host_fill: the whole buffer");
        buffer.settle()?;
        // SAFETY: both are `len` elements, and the buffer's are its own:
        // every copy recorded against it has run.
        unsafe { (buffer.base()).copy_from_nonoverlapping(values.as_ptr(), values.len()) };
        buffer.contents.written();
        Ok(())
    }

    #[inline(always)]
    fn copy_from_pinned<T: Element>(
        stream: &Arc<HipStream>,
        src: &HipHostBuffer<T>,
        src_offset: usize,
        dst: &mut HipBuffer<T>,
        dst_offset: usize,
        len: usize,
    ) -> Result<(), HipError> {
        in_range("copy_from_pinned source", src_offset, len, src.len);
        in_range("copy_from_pinned destination", dst_offset, len, dst.len);
        let dst = DeviceAddress::from_raw(dst.address).element::<T>(dst_offset);
        // SAFETY: the destination range was checked against its buffer,
        // which is borrowed here and is not freed while work uses it.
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
        stream: &Arc<HipStream>,
        src: &HipBuffer<T>,
        src_offset: usize,
        dst: &mut HipHostBuffer<T>,
        dst_offset: usize,
        len: usize,
    ) -> Result<(), HipError> {
        in_range("copy_to_pinned source", src_offset, len, src.len);
        in_range("copy_to_pinned destination", dst_offset, len, dst.len);
        let src = DeviceAddress::from_raw(src.address).element::<T>(src_offset);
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
        stream: &Arc<HipStream>,
        src: &HipHostBuffer<T>,
        src_byte_offset: usize,
        dst: DeviceAddress,
        bytes: usize,
    ) -> Result<(), HipError> {
        in_range(
            "copy_from_pinned source bytes",
            src_byte_offset,
            bytes,
            src.bytes,
        );
        if bytes == 0 {
            return Ok(());
        }
        let raw = stream.submit()?;
        src.order_before(stream, raw)?;
        src.clear_if_unwritten();
        // SAFETY: the source range was checked above and stays allocated
        // until the buffer drops, which waits for this copy; the
        // destination is the caller's contract.
        check("hipMemcpyAsync", unsafe {
            (stream.api().hipMemcpyAsync)(
                dst.raw() as *mut c_void,
                src.ptr.add(src_byte_offset).cast::<c_void>(),
                bytes,
                sys::MEMCPY_HOST_TO_DEVICE,
                raw,
            )
        })?;
        src.order_after(stream, raw)
    }

    #[inline(always)]
    unsafe fn copy_to_pinned_raw<T: Element>(
        stream: &Arc<HipStream>,
        src: DeviceAddress,
        dst: &mut HipHostBuffer<T>,
        dst_byte_offset: usize,
        bytes: usize,
    ) -> Result<(), HipError> {
        in_range(
            "copy_to_pinned destination bytes",
            dst_byte_offset,
            bytes,
            dst.bytes,
        );
        if bytes == 0 {
            return Ok(());
        }
        let raw = stream.submit()?;
        dst.order_before(stream, raw)?;
        let whole = bytes == dst.bytes;
        if !whole {
            dst.clear_if_unwritten();
        }
        // SAFETY: as `copy_from_pinned_raw`, with the roles exchanged; the
        // buffer is borrowed exclusively, so nothing reads the range
        // through it until `host_slice` has waited for this copy.
        check("hipMemcpyAsync", unsafe {
            (stream.api().hipMemcpyAsync)(
                dst.ptr.add(dst_byte_offset).cast::<c_void>(),
                src.raw() as *const c_void,
                bytes,
                sys::MEMCPY_DEVICE_TO_HOST,
                raw,
            )
        })?;
        dst.order_after(stream, raw)?;
        if whole {
            dst.contents.written();
        }
        Ok(())
    }

    fn compile(device: &Arc<HipDevice>, source: &str, name: &str) -> Result<HipImage, String> {
        // A code object is for one architecture, so the device's own enters
        // into both the compile and the cache key.
        let arch = DeviceInfo::probe(device)
            .map_err(|e| format!("{name}: the device's architecture is unknown: {e}"))?
            .arch;
        Ok(HipImage {
            bytes: crate::comgr::compile(&arch, source, name)?,
        })
    }

    fn precompiled(image: &[u8]) -> Result<HipImage, String> {
        crate::comgr::validate_code_object(image)
            .map_err(|e| format!("precompiled image is not an AMD GPU code object: {e}"))?;
        Ok(HipImage {
            bytes: image.into(),
        })
    }

    fn load(device: &Arc<HipDevice>, image: &HipImage) -> Result<Arc<HipModule>, HipError> {
        device.make_current()?;
        let mut raw: sys::RawModule = core::ptr::null_mut();
        // SAFETY: the image was produced by the compiler or checked by
        // `precompiled` to be a whole code object, and the module keeps the
        // bytes alive for as long as it is loaded.
        check("hipModuleLoadData", unsafe {
            (device.api.hipModuleLoadData)(&mut raw, image.bytes.as_ptr().cast::<c_void>())
        })?;
        Ok(Arc::new(HipModule {
            device: **device,
            raw,
            _image: image.clone(),
        }))
    }

    fn kernel(module: &Arc<HipModule>, entry: &str) -> Result<HipKernel, HipError> {
        // The runtime's status says a lookup failed and not which; a module
        // of a hundred entry points needs the name.
        let not_found = |status| HipError::NoEntryPoint {
            entry: entry.to_owned(),
            status,
        };
        let name = CString::new(entry).map_err(|_| not_found(sys::HIP_ERROR_INVALID_VALUE))?;
        let mut raw: sys::RawFunction = core::ptr::null_mut();
        // SAFETY: the module is loaded and the name NUL-terminated.
        let status = unsafe {
            (module.device.api.hipModuleGetFunction)(&mut raw, module.raw, name.as_ptr())
        };
        if status != sys::HIP_SUCCESS {
            return Err(not_found(status));
        }
        Ok(HipKernel {
            raw,
            _module: module.clone(),
            unported: None,
        })
    }

    fn reserve_dynamic_shared_memory(kernel: &HipKernel, bytes: u32) -> Result<(), HipError> {
        // A block's shared memory is bounded by the device here, not opted
        // into kernel by kernel; the runtime takes the attribute and, on AMD
        // devices, does nothing with it. Passed through so that a runtime
        // that starts to care is told.
        if !kernel.is_ported() {
            return Ok(());
        }
        // SAFETY: the function handle is live.
        check("hipFuncSetAttribute", unsafe {
            (kernel._module.device.api.hipFuncSetAttribute)(
                kernel.raw.cast_const(),
                sys::FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_MEMORY_SIZE,
                c_int::try_from(bytes).unwrap_or(c_int::MAX),
            )
        })
    }

    #[inline(always)]
    fn launch<'a>(stream: &'a Arc<HipStream>, kernel: &'a HipKernel) -> HipLaunch<'a> {
        HipLaunch::new(stream, kernel)
    }

    fn new_event(device: &Arc<HipDevice>, kind: EventKind) -> Result<HipEvent, HipError> {
        HipEvent::new(
            device,
            match kind {
                EventKind::Timing => sys::EVENT_DEFAULT,
                EventKind::Marker => sys::EVENT_DISABLE_TIMING,
            },
        )
    }

    #[inline(always)]
    fn record_event(event: &HipEvent, stream: &Arc<HipStream>) -> Result<(), HipError> {
        let raw = stream.submit()?;
        // SAFETY: both handles are live.
        check("hipEventRecord", unsafe {
            (stream.api().hipEventRecord)(event.raw, raw)
        })
    }

    #[inline(always)]
    fn wait_event(stream: &Arc<HipStream>, event: &HipEvent) -> Result<(), HipError> {
        let raw = stream.submit()?;
        // SAFETY: both handles are live.
        check("hipStreamWaitEvent", unsafe {
            (stream.api().hipStreamWaitEvent)(raw, event.raw, 0)
        })
    }

    fn synchronize_event(event: &HipEvent) -> Result<(), HipError> {
        // SAFETY: the handle is live. An event that was never recorded is
        // already reached.
        check("hipEventSynchronize", unsafe {
            (event.device.api.hipEventSynchronize)(event.raw)
        })
    }

    fn elapsed_ms(start: &HipEvent, end: &HipEvent) -> Result<f32, HipError> {
        // The runtime answers "not ready" rather than wait, and the
        // contract waits.
        Self::synchronize_event(start)?;
        Self::synchronize_event(end)?;
        let mut ms = 0.0f32;
        // SAFETY: the out-pointer is to a live `float` and both handles are
        // live.
        check("hipEventElapsedTime", unsafe {
            (start.device.api.hipEventElapsedTime)(&mut ms, start.raw, end.raw)
        })?;
        Ok(ms)
    }
}
