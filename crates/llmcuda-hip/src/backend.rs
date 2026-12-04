//! [`llmcuda_backend`]'s contract, answered by the HIP runtime.
//!
//! HIP keeps a current device per thread, as CUDA keeps a current context,
//! and its calls divide the same way: those that take a stream run on the
//! stream's device whatever is current, and those that take none — an
//! allocation, a new stream, a new event, loading a module — act on the
//! current device. The second kind make their device current first. The
//! first kind do not, so nothing sits between a launch and the runtime but
//! the call; the one exception is the default stream, which is a null handle
//! and means "the current device's".
//!
//! The runtime orders nothing between streams on its own, which is the
//! contract's ordering rule as it stands; there is no tracking to turn off.

use core::ffi::{c_int, c_uint, c_void};
use core::marker::PhantomData;
use std::ffi::CString;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use llmcuda_backend::{
    Backend, CaptureScope, DeviceAddress, DeviceDescription, Element, EventKind, GraphCapture,
    KernelLaunch, LaunchDims, MemoryInfo, PushArg, Scalar, ScalarRef,
};
use smallvec::SmallVec;

use crate::device::DeviceInfo;
use crate::slab::Slabs;
use crate::sys::{self, HipStatus};

/// The HIP backend. A marker: every operation is an associated function of
/// [`Backend`] or [`GraphCapture`].
///
/// There is no [`Gemm`](llmcuda_backend::Gemm) implementation. A library
/// GEMM here would be rocBLAS or hipBLASLt, neither of which ships with the
/// display driver; the contract makes a capability a backend lacks a missing
/// `impl`, and that is what this is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Hip;

/// What the HIP runtime refuses.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HipError {
    /// The runtime could not be loaded or initialized; the text is why.
    Unavailable(&'static str),
    /// The kernels this crate carries could not be built for the device;
    /// the text is the compiler's, or why they were not compiled at all.
    Kernels(String),
    /// A loaded module has no kernel of the name asked for.
    NoEntryPoint { entry: String, status: i32 },
    /// A runtime call returned a status other than success.
    Call {
        /// The call, by its HIP name.
        call: &'static str,
        /// The `hipError_t` it returned.
        status: i32,
    },
}

impl HipError {
    /// The runtime's own name for a status, e.g. `hipErrorOutOfMemory`.
    fn status_name(status: i32) -> Option<String> {
        let api = sys::hip().ok()?;
        // SAFETY: takes any status and returns a static string or null.
        let name = unsafe { (api.hipGetErrorName)(status) };
        if name.is_null() {
            return None;
        }
        // SAFETY: a NUL-terminated static string owned by the runtime.
        Some(
            unsafe { core::ffi::CStr::from_ptr(name) }
                .to_string_lossy()
                .into_owned(),
        )
    }
}

impl core::fmt::Display for HipError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Unavailable(why) => write!(f, "the HIP runtime is not available: {why}"),
            Self::Kernels(why) => write!(f, "the HIP kernels did not build: {why}"),
            Self::NoEntryPoint { entry, status } => write!(
                f,
                "the module has no kernel `{entry}` (hipModuleGetFunction returned {status})"
            ),
            Self::Call { call, status } => match Self::status_name(*status) {
                Some(name) => write!(f, "{call}: {name} ({status})"),
                None => write!(f, "{call}: status {status}"),
            },
        }
    }
}

impl core::error::Error for HipError {}

/// A runtime call's status as a result.
#[inline(always)]
pub(crate) fn check(call: &'static str, status: HipStatus) -> Result<(), HipError> {
    if status == sys::HIP_SUCCESS {
        Ok(())
    } else {
        Err(HipError::Call { call, status })
    }
}

fn runtime() -> Result<&'static sys::Hip, HipError> {
    sys::hip().map_err(HipError::Unavailable)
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

fn byte_count<T>(len: usize) -> usize {
    len.checked_mul(size_of::<T>())
        .expect("an allocation's byte count fits a usize")
}

/// An opened HIP device.
///
/// The runtime owns the device's context for the life of the process, so
/// this is the runtime and an ordinal, and there is nothing to release. The
/// backend hands it out behind an `Arc` all the same: code written against
/// one backend's device handle is compiled against the other's, and both
/// are shared pointers to a context.
#[derive(Clone, Copy)]
pub struct HipDevice {
    api: &'static sys::Hip,
    ordinal: c_int,
}

impl HipDevice {
    /// The ordinal the device was opened by.
    pub fn ordinal(&self) -> usize {
        self.ordinal as usize
    }

    pub(crate) fn raw_ordinal(&self) -> c_int {
        self.ordinal
    }

    pub(crate) fn api(&self) -> &'static sys::Hip {
        self.api
    }

    /// Make this the calling thread's current device, for the calls that
    /// take no stream to say which they mean.
    #[inline(always)]
    fn make_current(&self) -> Result<(), HipError> {
        // SAFETY: the ordinal was checked against the device count when the
        // device was opened.
        check("hipSetDevice", unsafe {
            (self.api.hipSetDevice)(self.ordinal)
        })
    }
}

impl PartialEq for HipDevice {
    fn eq(&self, other: &Self) -> bool {
        self.ordinal == other.ordinal
    }
}

impl Eq for HipDevice {}

impl core::fmt::Debug for HipDevice {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "HipDevice({})", self.ordinal)
    }
}

/// An ordered queue of work on one device.
pub struct HipStream {
    /// The handle [`Backend::stream_device`] lends out.
    context: Arc<HipDevice>,
    /// The same device by value, for the paths that only need to name it.
    device: HipDevice,
    /// Null for the device's default stream, which the runtime owns.
    raw: sys::RawStream,
    /// Whether a capture is open on this stream, during which a small
    /// upload must stay a copy the graph records (see `inline_upload`).
    capturing: AtomicBool,
}

// SAFETY: a stream handle may be used from any thread; the runtime
// serializes submissions to it.
unsafe impl Send for HipStream {}
// SAFETY: as above.
unsafe impl Sync for HipStream {}

impl HipStream {
    /// The handle to submit to. The default stream is whichever device is
    /// current, so that device is made current first; a stream of its own
    /// names its device and needs nothing.
    #[inline(always)]
    fn submit(&self) -> Result<sys::RawStream, HipError> {
        if self.raw.is_null() {
            self.device.make_current()?;
        }
        Ok(self.raw)
    }

    #[inline(always)]
    fn api(&self) -> &'static sys::Hip {
        self.device.api
    }
}

impl Drop for HipStream {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: created by `hipStreamCreate`, destroyed once. The
            // runtime finishes what the stream still holds before it goes.
            unsafe { (self.device.api.hipStreamDestroy)(self.raw) };
        }
    }
}

/// An owned device allocation of `T`.
pub struct HipBuffer<T> {
    /// The device address. A field rather than a computed value because a
    /// launch passes a pointer argument as a pointer to it.
    address: u64,
    len: usize,
    device: HipDevice,
    /// The stream the buffer was allocated on, which is where a clone of it
    /// is ordered. `None` for a handle that borrows an address: it is made
    /// on hot paths and never dropped, so it must not hold a reference.
    home: Option<Arc<HipStream>>,
    /// The bytes of a slab the buffer is carved from ([`crate::slab`]), or
    /// zero for an allocation of the runtime's own, or [`HOST_RESIDENT`].
    carved: usize,
    marker: PhantomData<T>,
}

/// [`HipBuffer::carved`] of a buffer in mapped host memory
/// ([`Backend::upload_host_resident`]), whose address is the host's own.
const HOST_RESIDENT: usize = usize::MAX;

impl<T> core::fmt::Debug for HipBuffer<T> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("HipBuffer")
            .field("address", &format_args!("{:#x}", self.address))
            .field("len", &self.len)
            .field("device", &self.device.ordinal)
            .finish()
    }
}

/// A new allocation holding a copy of the buffer, complete on return.
///
/// The copy is ordered on the stream the buffer was allocated on, after
/// whatever that stream has still to write to it, and that stream is waited
/// for. A borrowed handle has no such stream: the whole device is waited
/// for instead, which the contract forbids while a stream is capturing.
///
/// Here because the driver wrapper the launchers and their tests were
/// written against clones a slice this way.
///
/// # Panics
/// If the runtime refuses the allocation or the copy.
impl<T> Clone for HipBuffer<T> {
    fn clone(&self) -> Self {
        let api = self.device.api;
        let bytes = self.len * size_of::<T>();
        let run = || -> Result<Self, HipError> {
            self.device.make_current()?;
            let raw = match &self.home {
                Some(stream) => stream.raw,
                None => {
                    // SAFETY: takes nothing; waits on the current device.
                    check("hipDeviceSynchronize", unsafe {
                        (api.hipDeviceSynchronize)()
                    })?;
                    core::ptr::null_mut()
                }
            };
            let mut ptr: *mut c_void = core::ptr::null_mut();
            // SAFETY: the out-pointer is to a live pointer.
            check("hipMalloc", unsafe { (api.hipMalloc)(&mut ptr, bytes) })?;
            let copy = Self {
                address: ptr as u64,
                len: self.len,
                device: self.device,
                home: self.home.clone(),
                carved: 0,
                marker: PhantomData,
            };
            if bytes > 0 {
                // SAFETY: both allocations are `bytes` long and live.
                check("hipMemcpyAsync", unsafe {
                    (api.hipMemcpyAsync)(
                        ptr,
                        self.address as *const c_void,
                        bytes,
                        sys::MEMCPY_DEVICE_TO_DEVICE,
                        raw,
                    )
                })?;
                // SAFETY: the handle is live, or null for the default
                // stream of the device made current above.
                check("hipStreamSynchronize", unsafe {
                    (api.hipStreamSynchronize)(raw)
                })?;
            }
            Ok(copy)
        };
        run().unwrap_or_else(|e| panic!("cloning a {}-element device buffer: {e}", self.len))
    }
}

// SAFETY: a device address and a length; the memory behind it is touched
// only by the runtime. `T` is only ever an `Element`, which is `Send + Sync`.
unsafe impl<T: Send> Send for HipBuffer<T> {}
// SAFETY: as above.
unsafe impl<T: Sync> Sync for HipBuffer<T> {}

impl<T> HipBuffer<T> {
    /// Elements in the buffer.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether the buffer holds no elements.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline(always)]
    fn at(&self, element: usize) -> *mut c_void {
        (self.address + (element * size_of::<T>()) as u64) as *mut c_void
    }
}

impl<T> Drop for HipBuffer<T> {
    fn drop(&mut self) {
        if self.address == 0 {
            return;
        }
        let api = self.device.api;
        let _ = self.device.make_current();
        if self.carved == HOST_RESIDENT {
            // SAFETY: allocated by `hipHostMalloc` at this address, freed
            // once; the runtime waits for work still reading it.
            unsafe { (api.hipHostFree)(self.address as *mut c_void) };
            return;
        }
        if self.carved == 0 {
            // SAFETY: allocated by `hipMalloc`, freed once. The runtime
            // waits for work still using the memory before releasing it.
            unsafe { (api.hipFree)(self.address as *mut c_void) };
            return;
        }
        // A carved range may be handed out again the moment it is back in
        // its slab, so the wait the runtime's free would have done is done
        // here first.
        // SAFETY: takes nothing; waits on the device made current above.
        unsafe { (api.hipDeviceSynchronize)() };
        let emptied = slabs(self.device.ordinal)
            .expect("a carved buffer's device has slabs")
            .lock()
            .expect("the slab table is never held across a panic")
            .free(self.address, self.carved);
        if let Some(base) = emptied {
            // SAFETY: a slab allocated by `hipMalloc` that holds nothing
            // any more, freed once.
            unsafe { (api.hipFree)(base as *mut c_void) };
        }
    }
}

/// The slabs mid-sized buffers are carved from, a table a device; `None`
/// past the devices there are tables for, where nothing is carved.
static SLABS: [Mutex<Slabs>; 16] = [const { Mutex::new(Slabs::new()) }; 16];

fn slabs(ordinal: c_int) -> Option<&'static Mutex<Slabs>> {
    SLABS.get(usize::try_from(ordinal).ok()?)
}

/// Page-locked host memory holding `T`.
///
/// The buffer carries one event: every copy into or out of it waits on that
/// event before it is submitted and records it after, so copies touching the
/// buffer run in the order they were submitted whichever streams they were
/// submitted on, and a host read waits for the last of them.
pub struct HipHostBuffer<T> {
    /// Null when the buffer is empty; nothing was allocated.
    ptr: *mut u8,
    bytes: usize,
    len: usize,
    event: HipEvent,
    marker: PhantomData<T>,
}

// SAFETY: the pointer is to memory the buffer owns, and it is read and
// written only through `&self`/`&mut self` borrows of the buffer or by the
// runtime between a copy's submission and the event that marks it done.
unsafe impl<T: Send> Send for HipHostBuffer<T> {}
// SAFETY: as above; a shared borrow gives only reads.
unsafe impl<T: Sync> Sync for HipHostBuffer<T> {}

impl<T> HipHostBuffer<T> {
    /// The start of the buffer as a slice may be made from it: the
    /// allocation, or a well-aligned dangling pointer for an empty one.
    fn base(&self) -> *mut T {
        if self.ptr.is_null() {
            core::ptr::NonNull::<T>::dangling().as_ptr()
        } else {
            self.ptr.cast::<T>()
        }
    }

    /// Make `stream` wait for whatever last touched the buffer.
    #[inline(always)]
    fn order_before(&self, stream: &HipStream, raw: sys::RawStream) -> Result<(), HipError> {
        // SAFETY: both handles are live. Waiting on an event that was never
        // recorded returns at once.
        check("hipStreamWaitEvent", unsafe {
            (stream.api().hipStreamWaitEvent)(raw, self.event.raw, 0)
        })
    }

    /// Mark the copy just submitted to `stream` as the last thing to touch
    /// the buffer.
    ///
    /// An event belongs to one device. A copy submitted from another
    /// device's stream is therefore not something the buffer can wait for,
    /// and whoever submits it synchronizes that stream before the buffer is
    /// next touched.
    #[inline(always)]
    fn order_after(&self, stream: &HipStream, raw: sys::RawStream) -> Result<(), HipError> {
        if stream.device == self.event.device {
            // SAFETY: both handles are live and on one device.
            check("hipEventRecord", unsafe {
                (stream.api().hipEventRecord)(self.event.raw, raw)
            })?;
        }
        Ok(())
    }
}

impl<T> Drop for HipHostBuffer<T> {
    fn drop(&mut self) {
        let api = self.event.device.api;
        // The allocation must outlive every copy recorded against it.
        // SAFETY: the event is live until this struct's fields drop.
        unsafe { (api.hipEventSynchronize)(self.event.raw) };
        if !self.ptr.is_null() {
            // SAFETY: allocated by `hipHostMalloc`, freed once.
            unsafe { (api.hipHostFree)(self.ptr.cast::<c_void>()) };
        }
    }
}

/// Compiled kernel code: an AMD GPU code object, for one architecture.
#[derive(Clone)]
pub struct HipImage {
    bytes: Arc<[u8]>,
}

impl HipImage {
    /// The code object's bytes — what [`Backend::precompiled`] takes back.
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }
}

/// A code object loaded on one device.
pub struct HipModule {
    device: HipDevice,
    raw: sys::RawModule,
    /// The runtime is handed a pointer into these bytes and is not known to
    /// copy them, so they live as long as the module does.
    _image: HipImage,
}

// SAFETY: a module handle may be used from any thread.
unsafe impl Send for HipModule {}
// SAFETY: as above.
unsafe impl Sync for HipModule {}

impl Drop for HipModule {
    fn drop(&mut self) {
        let _ = self.device.make_current();
        // SAFETY: loaded by `hipModuleLoadData`, unloaded once; every
        // kernel handle into it holds the `Arc` this is dropping from.
        unsafe { (self.device.api.hipModuleUnload)(self.raw) };
    }
}

/// One entry point of a loaded module.
#[derive(Clone)]
pub struct HipKernel {
    /// Null for an entry the module does not have ([`HipKernel::unported`]).
    raw: sys::RawFunction,
    /// Keeps the module loaded.
    _module: Arc<HipModule>,
    /// The entry's name, kept only for one the module does not have.
    unported: Option<Arc<str>>,
}

impl HipKernel {
    /// A handle for an entry point `module` does not have, whose launch
    /// fails with [`HipError::NoEntryPoint`].
    ///
    /// For a kernel set this backend has in part: the shared launcher of
    /// such a set loads every entry it may ever launch when it is built,
    /// and the ones this backend has no kernel for must not stop it from
    /// serving the ones it has. They fail when launched instead, by name.
    /// [`crate::dev::kernel`] is what hands these out.
    pub fn unported(module: &Arc<HipModule>, entry: &str) -> Self {
        Self {
            raw: core::ptr::null_mut(),
            _module: module.clone(),
            unported: Some(Arc::from(entry)),
        }
    }

    /// Whether the module has this entry point.
    pub fn is_ported(&self) -> bool {
        self.unported.is_none()
    }
}

// SAFETY: a function handle may be launched from any thread.
unsafe impl Send for HipKernel {}
// SAFETY: as above.
unsafe impl Sync for HipKernel {}

/// A position in a stream, optionally timestamped.
pub struct HipEvent {
    device: HipDevice,
    raw: sys::RawEvent,
}

// SAFETY: an event handle may be used from any thread.
unsafe impl Send for HipEvent {}
// SAFETY: as above.
unsafe impl Sync for HipEvent {}

impl HipEvent {
    fn new(device: &HipDevice, flags: c_uint) -> Result<Self, HipError> {
        device.make_current()?;
        let mut raw: sys::RawEvent = core::ptr::null_mut();
        // SAFETY: the out-pointer is to a live handle.
        check("hipEventCreateWithFlags", unsafe {
            (device.api.hipEventCreateWithFlags)(&mut raw, flags)
        })?;
        Ok(Self {
            device: *device,
            raw,
        })
    }
}

impl Drop for HipEvent {
    fn drop(&mut self) {
        // SAFETY: created by `hipEventCreateWithFlags`, destroyed once.
        unsafe { (self.device.api.hipEventDestroy)(self.raw) };
    }
}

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
            event,
            marker: PhantomData,
        })
    }

    #[inline(always)]
    fn host_len<T: Element>(buffer: &HipHostBuffer<T>) -> usize {
        buffer.len
    }

    fn host_slice<T: Element>(buffer: &HipHostBuffer<T>) -> Result<&[T], HipError> {
        Self::synchronize_event(&buffer.event)?;
        // SAFETY: the allocation is `len * size_of::<T>()` bytes, page
        // aligned, live as long as `buffer`, and every bit pattern is a
        // valid `Element`. Every copy recorded against the buffer has run.
        Ok(unsafe { core::slice::from_raw_parts(buffer.base(), buffer.len) })
    }

    fn host_slice_mut<T: Element>(buffer: &mut HipHostBuffer<T>) -> Result<&mut [T], HipError> {
        Self::synchronize_event(&buffer.event)?;
        // SAFETY: as `host_slice`, through the exclusive borrow.
        Ok(unsafe { core::slice::from_raw_parts_mut(buffer.base(), buffer.len) })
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
        dst.order_after(stream, raw)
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
        HipLaunch {
            stream,
            kernel,
            args: SmallVec::new(),
            borrows: PhantomData,
        }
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

/// The most bytes an upload may be to travel as the arguments of kernels.
/// A decode step's pointer tables and a host embedding row (9 KiB) are
/// under it.
const INLINE_UPLOAD_MAX: usize = 16 << 10;

/// The most bytes that travel as sixteen scalar arguments.
const INLINE_UPLOAD_BYTES: usize = 128;

/// The most bytes one launch of the wide kernel carries, in one aggregate
/// argument; a larger upload is several launches. The kernel argument
/// segment holds 4 KiB.
const INLINE_UPLOAD_WIDE: usize = 3 << 10;

/// Writes the first `n` bytes of sixteen words to `dst`, a thread a byte;
/// and the wide form, the first `n` bytes of an aggregate argument.
const INLINE_UPLOAD_SRC: &str = r#"
struct llmcuda_payload {
  unsigned long long w[384];
};
extern "C" __global__ void llmcuda_inline_upload_wide(unsigned char* dst, int n,
                                                      llmcuda_payload p) {
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    dst[i] = (unsigned char)(p.w[i >> 3] >> (8 * (i & 7)));
  }
}
extern "C" __global__ void llmcuda_inline_upload(
    unsigned char* dst, int n,
    unsigned long long w0, unsigned long long w1, unsigned long long w2, unsigned long long w3,
    unsigned long long w4, unsigned long long w5, unsigned long long w6, unsigned long long w7,
    unsigned long long w8, unsigned long long w9, unsigned long long w10, unsigned long long w11,
    unsigned long long w12, unsigned long long w13, unsigned long long w14,
    unsigned long long w15) {
  const unsigned long long w[16] = {w0, w1, w2,  w3,  w4,  w5,  w6,  w7,
                                    w8, w9, w10, w11, w12, w13, w14, w15};
  const int i = threadIdx.x;
  if (i < n) dst[i] = (unsigned char)(w[i >> 3] >> (8 * (i & 7)));
}
"#;

/// The upload kernels of each device, by ordinal, scalar and wide; `None`
/// where they could not be built, and uploads there stay copies.
static INLINE_UPLOAD: [OnceLock<Option<(HipKernel, HipKernel)>>; 16] =
    [const { OnceLock::new() }; 16];

/// On unless `LLMCUDA_HIP_INLINE_UPLOAD=0`, which keeps every upload a
/// copy, for A/B.
static INLINE_UPLOAD_ON: OnceLock<bool> = OnceLock::new();

/// A small upload as a kernel launch whose arguments are the bytes.
///
/// A copy from the host costs this runtime a wait for the stream however
/// few bytes it moves: about 50 us from an ordinary slice and 20 from
/// page-locked memory, measured on a Radeon RX 9070 (`hip_launch`), where a
/// queued kernel launch costs 1.5. A decode step uploads a handful of
/// pointers, positions and token ids, and each of those was such a wait.
/// Kernel arguments are read when the launch is submitted, so the slice has
/// been read by the time this returns, as the contract asks, and the write
/// takes its place in the stream's order.
///
/// `None` when the upload has to be a copy after all: a capture is open on
/// the stream (a graph would replay the bytes recorded, where a recorded
/// copy reads its source again), or the device has no upload kernel.
fn inline_upload<T: Element>(
    stream: &Arc<HipStream>,
    src: &[T],
    dst: *mut c_void,
) -> Option<Result<(), HipError>> {
    if stream.capturing.load(Ordering::Relaxed)
        || !*INLINE_UPLOAD_ON
            .get_or_init(|| std::env::var("LLMCUDA_HIP_INLINE_UPLOAD").as_deref() != Ok("0"))
    {
        return None;
    }
    let (kernel, wide) = INLINE_UPLOAD
        .get(usize::try_from(stream.device.ordinal).ok()?)?
        .get_or_init(|| {
            let image = Hip::compile(&stream.context, INLINE_UPLOAD_SRC, "inline_upload").ok()?;
            let module = Hip::load(&stream.context, &image).ok()?;
            Some((
                Hip::kernel(&module, "llmcuda_inline_upload").ok()?,
                Hip::kernel(&module, "llmcuda_inline_upload_wide").ok()?,
            ))
        })
        .as_ref()?;
    let bytes = size_of_val(src);
    if bytes > INLINE_UPLOAD_BYTES {
        // SAFETY: an `Element` is plain data with no padding, so its bytes
        // are readable as bytes.
        let all = unsafe { core::slice::from_raw_parts(src.as_ptr().cast::<u8>(), bytes) };
        return Some(inline_upload_wide(stream, wide, all, dst));
    }
    let mut words = [0u64; INLINE_UPLOAD_BYTES / 8];
    // SAFETY: an `Element` is plain data with no padding, `bytes` of it are
    // readable at `src`, and `words` holds at least that many bytes.
    unsafe {
        core::ptr::copy_nonoverlapping(
            src.as_ptr().cast::<u8>(),
            words.as_mut_ptr().cast::<u8>(),
            bytes,
        );
    }
    let address = dst as u64;
    let count = bytes as c_int;
    let mut args: [*mut c_void; 2 + INLINE_UPLOAD_BYTES / 8] = [core::ptr::null_mut(); 18];
    args[0] = core::ptr::from_ref(&address).cast_mut().cast();
    args[1] = core::ptr::from_ref(&count).cast_mut().cast();
    for (arg, word) in args[2..].iter_mut().zip(&words) {
        *arg = core::ptr::from_ref(word).cast_mut().cast();
    }
    let raw = match stream.submit() {
        Ok(raw) => raw,
        Err(e) => return Some(Err(e)),
    };
    // SAFETY: eighteen pointers to live values of the kernel's parameter
    // types, read before the call returns; the kernel writes `bytes` bytes
    // at `dst`, which the caller checked are inside the buffer.
    Some(check("hipModuleLaunchKernel", unsafe {
        (stream.api().hipModuleLaunchKernel)(
            kernel.raw,
            1,
            1,
            1,
            INLINE_UPLOAD_BYTES as c_uint,
            1,
            1,
            0,
            raw,
            args.as_mut_ptr(),
            core::ptr::null_mut(),
        )
    }))
}

/// `inline_upload` for more than sixteen words: launches of the wide kernel,
/// each carrying up to `INLINE_UPLOAD_WIDE` bytes in its one aggregate
/// argument, in order on the stream.
fn inline_upload_wide(
    stream: &Arc<HipStream>,
    kernel: &HipKernel,
    src: &[u8],
    dst: *mut c_void,
) -> Result<(), HipError> {
    let raw = stream.submit()?;
    let mut payload = [0u64; INLINE_UPLOAD_WIDE / 8];
    for (index, piece) in src.chunks(INLINE_UPLOAD_WIDE).enumerate() {
        // SAFETY: `payload` holds `INLINE_UPLOAD_WIDE` bytes and a piece is
        // at most that many.
        unsafe {
            core::ptr::copy_nonoverlapping(
                piece.as_ptr(),
                payload.as_mut_ptr().cast::<u8>(),
                piece.len(),
            );
        }
        let address = dst as u64 + (index * INLINE_UPLOAD_WIDE) as u64;
        let count = piece.len() as c_int;
        let mut args: [*mut c_void; 3] = [
            core::ptr::from_ref(&address).cast_mut().cast(),
            core::ptr::from_ref(&count).cast_mut().cast(),
            payload.as_mut_ptr().cast(),
        ];
        // SAFETY: three pointers to live values of the kernel's parameter
        // types — the aggregate is `INLINE_UPLOAD_WIDE` bytes, as `payload`
        // is — read before the call returns; the kernel writes `count`
        // bytes at `address`, inside the range the caller checked.
        check("hipModuleLaunchKernel", unsafe {
            (stream.api().hipModuleLaunchKernel)(
                kernel.raw,
                1,
                1,
                1,
                256,
                1,
                1,
                0,
                raw,
                args.as_mut_ptr(),
                core::ptr::null_mut(),
            )
        })?;
    }
    Ok(())
}

/// Arguments held without allocating, for any kernel this engine has.
const INLINE_ARGS: usize = 32;

/// A HIP kernel launch being assembled.
///
/// The runtime takes a kernel's arguments as an array of pointers, one to
/// each value, and reads each at the size the code object records for that
/// parameter. The array lives in the builder; the values are the caller's,
/// borrowed for `'a`.
pub struct HipLaunch<'a> {
    stream: &'a HipStream,
    kernel: &'a HipKernel,
    args: SmallVec<[*mut c_void; INLINE_ARGS]>,
    borrows: PhantomData<&'a ()>,
}

impl HipLaunch<'_> {
    /// Push a pointer to an argument's value. The runtime does not write
    /// through it; the parameter array is merely typed `void**`.
    #[inline(always)]
    fn push<V>(&mut self, value: &V) -> &mut Self {
        self.args
            .push(core::ptr::from_ref(value).cast_mut().cast::<c_void>());
        self
    }
}

impl<'a> KernelLaunch<'a, Hip> for HipLaunch<'a> {
    #[inline(always)]
    fn scalar<T: Scalar>(&mut self, value: &'a T) -> &mut Self {
        match value.scalar_ref() {
            ScalarRef::I8(v) => self.push(v),
            ScalarRef::U8(v) => self.push(v),
            ScalarRef::I16(v) => self.push(v),
            ScalarRef::U16(v) => self.push(v),
            ScalarRef::I32(v) => self.push(v),
            ScalarRef::U32(v) => self.push(v),
            ScalarRef::I64(v) => self.push(v),
            ScalarRef::U64(v) => self.push(v),
            ScalarRef::F32(v) => self.push(v),
            ScalarRef::F64(v) => self.push(v),
        }
    }

    #[inline(always)]
    fn buffer<T: Element>(&mut self, buffer: &'a HipBuffer<T>) -> &mut Self {
        self.push(&buffer.address)
    }

    #[inline(always)]
    fn buffer_mut<T: Element>(&mut self, buffer: &'a mut HipBuffer<T>) -> &mut Self {
        self.push(&buffer.address)
    }

    #[inline(always)]
    fn address(&mut self, address: &'a DeviceAddress) -> &mut Self {
        // A device pointer parameter is its 64-bit address, by value.
        self.push(address.as_raw())
    }

    #[inline(always)]
    unsafe fn launch(&mut self, dims: LaunchDims) -> Result<(), HipError> {
        if let Some(entry) = &self.kernel.unported {
            return Err(HipError::NoEntryPoint {
                entry: entry.to_string(),
                status: sys::HIP_ERROR_NOT_FOUND,
            });
        }
        let raw = self.stream.submit()?;
        let (grid, block) = (dims.grid_dim, dims.block_dim);
        // SAFETY: the caller's contract is this call's: one pointer for each
        // of the kernel's parameters, each to a live value of the
        // parameter's type.
        check("hipModuleLaunchKernel", unsafe {
            (self.stream.api().hipModuleLaunchKernel)(
                self.kernel.raw,
                grid.0,
                grid.1,
                grid.2,
                block.0,
                block.1,
                block.2,
                dims.shared_mem_bytes,
                raw,
                self.args.as_mut_ptr(),
                core::ptr::null_mut(),
            )
        })
    }
}

macro_rules! push_scalar {
    ($($t:ty),*) => {$(
        impl<'a, 'b: 'a> PushArg<&'b $t> for HipLaunch<'a> {
            #[inline(always)]
            fn arg(&mut self, arg: &'b $t) -> &mut Self {
                self.push(arg)
            }
        }
    )*};
}

push_scalar!(i8, u8, i16, u16, i32, u32, i64, u64, f32, f64);

impl<'a, 'b: 'a> PushArg<&'b DeviceAddress> for HipLaunch<'a> {
    #[inline(always)]
    fn arg(&mut self, arg: &'b DeviceAddress) -> &mut Self {
        self.push(arg.as_raw())
    }
}

impl<'a, 'b: 'a, T> PushArg<&'b HipBuffer<T>> for HipLaunch<'a> {
    #[inline(always)]
    fn arg(&mut self, arg: &'b HipBuffer<T>) -> &mut Self {
        self.push(&arg.address)
    }
}

impl<'a, 'b: 'a, T> PushArg<&'b mut HipBuffer<T>> for HipLaunch<'a> {
    #[inline(always)]
    fn arg(&mut self, arg: &'b mut HipBuffer<T>) -> &mut Self {
        self.push(&arg.address)
    }
}

/// A captured stream, instantiated for replay on the stream it was captured
/// from.
pub struct HipGraph {
    stream: Arc<HipStream>,
    graph: sys::RawGraph,
    exec: sys::RawGraphExec,
}

impl Drop for HipGraph {
    fn drop(&mut self) {
        let api = self.stream.api();
        // A replay still queued must not outlive what it replays.
        // SAFETY: the stream is live for as long as this holds its `Arc`;
        // both graph handles were created in `end_capture` and are
        // destroyed once.
        unsafe {
            (api.hipStreamSynchronize)(self.stream.raw);
            (api.hipGraphExecDestroy)(self.exec);
            (api.hipGraphDestroy)(self.graph);
        }
    }
}

impl GraphCapture for Hip {
    type Graph = HipGraph;

    fn begin_capture(stream: &Arc<HipStream>, scope: CaptureScope) -> Result<(), HipError> {
        let mode = match scope {
            CaptureScope::Global => sys::CAPTURE_MODE_GLOBAL,
            CaptureScope::ThreadLocal => sys::CAPTURE_MODE_THREAD_LOCAL,
            CaptureScope::Relaxed => sys::CAPTURE_MODE_RELAXED,
        };
        // The default stream is not capturable here; the runtime says so
        // itself (`hipErrorStreamCaptureUnsupported`).
        let raw = stream.submit()?;
        // SAFETY: the handle is live, or null for the default stream.
        check("hipStreamBeginCapture", unsafe {
            (stream.api().hipStreamBeginCapture)(raw, mode)
        })?;
        stream.capturing.store(true, Ordering::Relaxed);
        Ok(())
    }

    fn end_capture(stream: &Arc<HipStream>) -> Result<Option<HipGraph>, HipError> {
        let api = stream.api();
        let raw = stream.submit()?;
        stream.capturing.store(false, Ordering::Relaxed);
        let mut graph: sys::RawGraph = core::ptr::null_mut();
        // SAFETY: the handle is live and the out-pointer is to a live
        // handle.
        check("hipStreamEndCapture", unsafe {
            (api.hipStreamEndCapture)(raw, &mut graph)
        })?;
        if graph.is_null() {
            return Ok(None);
        }
        // From here the graph is destroyed on every path that does not
        // hand it to a `HipGraph`.
        let destroy = |status: Result<(), HipError>| {
            // SAFETY: created by the capture above, destroyed once.
            unsafe { (api.hipGraphDestroy)(graph) };
            status
        };

        // A capture that recorded nothing still yields a graph, with no
        // nodes in it.
        let mut nodes = 0usize;
        // SAFETY: a null array asks for the count alone.
        let counted = check("hipGraphGetNodes", unsafe {
            (api.hipGraphGetNodes)(graph, core::ptr::null_mut(), &mut nodes)
        });
        if let Err(e) = counted {
            return destroy(Err(e)).map(|()| None);
        }
        if nodes == 0 {
            return destroy(Ok(())).map(|()| None);
        }

        let mut exec: sys::RawGraphExec = core::ptr::null_mut();
        // SAFETY: the graph is live and the out-pointer is to a live
        // handle. No instantiate flag is asked for: the one a capture of
        // launches could use, automatic upload, is `prepare_graph`.
        let instantiated = check("hipGraphInstantiateWithFlags", unsafe {
            (api.hipGraphInstantiateWithFlags)(&mut exec, graph, 0)
        });
        if let Err(e) = instantiated {
            return destroy(Err(e)).map(|()| None);
        }
        Ok(Some(HipGraph {
            stream: stream.clone(),
            graph,
            exec,
        }))
    }

    fn prepare_graph(graph: &HipGraph) -> Result<(), HipError> {
        let raw = graph.stream.submit()?;
        // SAFETY: both handles are live.
        check("hipGraphUpload", unsafe {
            (graph.stream.api().hipGraphUpload)(graph.exec, raw)
        })
    }

    #[inline(always)]
    fn launch_graph(graph: &HipGraph) -> Result<(), HipError> {
        let raw = graph.stream.submit()?;
        // SAFETY: both handles are live.
        check("hipGraphLaunch", unsafe {
            (graph.stream.api().hipGraphLaunch)(graph.exec, raw)
        })
    }
}
