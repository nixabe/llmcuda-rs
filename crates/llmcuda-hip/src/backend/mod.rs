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
    HostContents, KernelLaunch, LaunchDims, MemoryInfo, PushArg, Scalar, ScalarRef,
};
use smallvec::SmallVec;

use crate::device::DeviceInfo;
use crate::slab::Slabs;
use crate::sys::{self, HipStatus};

mod graph;
#[cfg(all(test, unix))]
mod host_tests;
mod launch;
mod ops;
mod upload;

pub use graph::HipGraph;
pub use launch::HipLaunch;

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
    /// A page-locked buffer whose last copy could be neither recorded nor
    /// waited for, and so may still be under way.
    HostBufferInFlight,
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
            Self::HostBufferInFlight => write!(
                f,
                "a page-locked buffer may still be being copied: its last copy could be \
                 neither recorded nor waited for"
            ),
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

pub(crate) fn runtime() -> Result<&'static sys::Hip, HipError> {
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
    contents: HostContents,
    event: HipEvent,
    /// Set if a copy was submitted and neither recording `event` nor waiting
    /// for its stream succeeded: nothing says the copy is over, so the memory
    /// is neither given to anyone nor freed.
    untracked: AtomicBool,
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

    /// Zero the memory, if nothing was ever written to it.
    #[inline(always)]
    fn clear_if_unwritten(&self) {
        // SAFETY: the buffer's own allocation, whole. A copy into it calls
        // this before it is submitted, or covers it all and says so once the
        // buffer waits for it; one that could do neither was waited for, or
        // left the buffer `untracked`, which no one gets past to here.
        unsafe { self.contents.clear_if_unwritten(self.ptr, self.bytes) };
    }

    /// That every copy of the buffer can be waited for.
    #[inline(always)]
    fn tracked(&self) -> Result<(), HipError> {
        match self.untracked.load(Ordering::Acquire) {
            true => Err(HipError::HostBufferInFlight),
            false => Ok(()),
        }
    }

    /// Wait on the host for whatever last touched the buffer.
    fn settle(&self) -> Result<(), HipError> {
        self.tracked()?;
        Hip::synchronize_event(&self.event)
    }

    /// Make `stream` wait for whatever last touched the buffer.
    #[inline(always)]
    fn order_before(&self, stream: &HipStream, raw: sys::RawStream) -> Result<(), HipError> {
        self.tracked()?;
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
        if stream.device != self.event.device {
            return Ok(());
        }
        // SAFETY: both handles are live and on one device.
        let recorded = check("hipEventRecord", unsafe {
            (stream.api().hipEventRecord)(self.event.raw, raw)
        });
        if recorded.is_err() {
            // The copy is on its way all the same, and the event is still an
            // earlier one's: wait for the stream here instead. The device is
            // made current for the default stream's sake, as in `submit`.
            let waited = stream.submit().and_then(|raw| {
                // SAFETY: the handle is live, or null for the default stream.
                check("hipStreamSynchronize", unsafe {
                    (stream.api().hipStreamSynchronize)(raw)
                })
            });
            if waited.is_err() {
                self.untracked.store(true, Ordering::Release);
            }
        }
        recorded
    }
}

impl<T> Drop for HipHostBuffer<T> {
    fn drop(&mut self) {
        // The allocation must outlive every copy into or out of it. Where
        // nothing says they are over it is left to leak, not freed under one.
        if self.ptr.is_null() || self.settle().is_err() {
            return;
        }
        // SAFETY: allocated by `hipHostMalloc`, freed once, after its last
        // copy.
        unsafe { (self.event.device.api.hipHostFree)(self.ptr.cast::<c_void>()) };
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
