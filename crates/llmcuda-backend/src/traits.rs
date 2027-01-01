//! The contract itself.

use crate::{
    CaptureScope, DeviceAddress, DeviceDescription, Element, EventKind, GemmSpec, LaunchDims,
    MemoryInfo, Scalar,
};

/// A device backend: device, stream, allocation, kernel launch, events.
///
/// Implemented by a zero-sized marker type; every operation is an associated
/// function over the backend's own handle types, so generic code names a
/// backend once (`B: Backend`) and pays nothing for having done so.
///
/// See the [crate documentation](crate) for what the contract fixes beyond
/// the signatures.
pub trait Backend: Sized + 'static {
    /// Short lowercase name, for logs and skip messages.
    const NAME: &'static str;

    /// What [`Self::precompiled`] accepts, for diagnostics — the name of the
    /// backend's native kernel image format.
    const PRECOMPILED_FORMAT: &'static str;

    /// What the driver reports when it refuses a call.
    type Error: core::error::Error + Send + Sync + 'static;

    /// Why a kernel source did not compile, or an image is not one: the
    /// compiler's diagnostics, which are the whole value of the failure.
    type CompileError: core::fmt::Debug + core::fmt::Display + Send + Sync + 'static;

    /// An opened device. Cheap to clone; clones are the same device.
    type Device: Clone + Send + Sync + 'static;

    /// An ordered queue of work on one device. Cheap to clone.
    type Stream: Clone + Send + Sync + 'static;

    /// An owned device allocation of `T`, freed when dropped.
    type Buffer<T: Element>: Send + Sync + 'static;

    /// An owned page-locked host allocation of `T`, which the device copies
    /// to and from without staging — so those copies are deferred, where a
    /// copy involving an ordinary slice is not. It knows what is in flight
    /// into and out of it — see [`Self::host_slice`] — for copies submitted
    /// on streams of the device it was allocated on. A copy submitted on
    /// another device's stream is ordered after those, but the buffer cannot
    /// wait for it: its submitter synchronizes that stream before the buffer
    /// is touched again.
    type HostBuffer<T: Element>: Send + Sync + 'static;

    /// Compiled kernel code, not yet loaded on any device.
    type Image: Clone + Send + Sync + 'static;

    /// An image loaded on one device.
    type Module: Clone + Send + Sync + 'static;

    /// One entry point of a module. Keeps its module alive.
    type Kernel: Clone + Send + Sync + 'static;

    /// A position in a stream, optionally timestamped.
    type Event: Send + Sync + 'static;

    /// A kernel launch being assembled. See [`KernelLaunch`].
    type Launch<'a>: KernelLaunch<'a, Self>;

    // ---- device -----------------------------------------------------------

    /// Whether the backend's driver can be reached at all.
    ///
    /// `false` is not an error and must not panic: it is how a test decides
    /// to report a skip, and a skip is not a pass.
    fn available() -> bool;

    /// How many devices are visible.
    fn device_count() -> Result<usize, Self::Error>;

    /// Open the device at `ordinal`.
    ///
    /// The device comes back holding the contract's ordering rule: the
    /// backend inserts no synchronization of its own between streams.
    fn open(ordinal: usize) -> Result<Self::Device, Self::Error>;

    /// What the device reports about itself.
    fn describe(device: &Self::Device) -> Result<DeviceDescription, Self::Error>;

    /// Free and total device memory by the driver's own accounting — the
    /// only honest measure of what an allocation cost.
    fn memory_info(device: &Self::Device) -> Result<MemoryInfo, Self::Error>;

    /// Block until everything submitted to the device, on any stream, is
    /// done.
    ///
    /// Must not be called while any stream of the device is capturing
    /// ([`GraphCapture::begin_capture`]), from any thread and whatever the
    /// capture's scope: a capturing stream has work that is recorded and
    /// will never be done, and a driver asked to wait for it may crash
    /// rather than refuse. Measured on the CUDA driver, where it is a
    /// segmentation fault inside the driver.
    fn synchronize_device(device: &Self::Device) -> Result<(), Self::Error>;

    // ---- stream -----------------------------------------------------------

    /// The device's default stream: always there, shared by everyone who
    /// asks. Not capturable on every backend; work that will be captured
    /// wants [`Self::new_stream`].
    fn default_stream(device: &Self::Device) -> Self::Stream;

    /// A new stream on `device`, independent of every other.
    fn new_stream(device: &Self::Device) -> Result<Self::Stream, Self::Error>;

    /// The device a stream runs on.
    fn stream_device(stream: &Self::Stream) -> &Self::Device;

    /// Block until everything submitted to `stream` is done.
    fn synchronize(stream: &Self::Stream) -> Result<(), Self::Error>;

    // ---- allocation -------------------------------------------------------

    /// Allocate `len` elements without initializing them.
    ///
    /// # Safety
    /// The contents are arbitrary until written. Every [`Element`] is valid
    /// for any bit pattern, so reading them is not undefined — but a kernel
    /// that does has a bug this would otherwise have hidden.
    unsafe fn alloc_uninit<T: Element>(
        stream: &Self::Stream,
        len: usize,
    ) -> Result<Self::Buffer<T>, Self::Error>;

    /// Allocate `len` zeroed elements.
    fn alloc_zeros<T: Element>(
        stream: &Self::Stream,
        len: usize,
    ) -> Result<Self::Buffer<T>, Self::Error>;

    /// A buffer handle over `len` elements at `address` that owns nothing:
    /// for passing part of an allocation where a whole buffer is expected.
    ///
    /// Returned in [`ManuallyDrop`](core::mem::ManuallyDrop) because
    /// dropping it as a buffer would free memory it does not own.
    ///
    /// # Safety
    /// `address` must be good for `len` elements of `T` on the stream's
    /// device for as long as the handle is used, and whoever owns that
    /// memory must outlive every use. Nothing ties the two together.
    unsafe fn borrow_address<T: Element>(
        stream: &Self::Stream,
        address: DeviceAddress,
        len: usize,
    ) -> core::mem::ManuallyDrop<Self::Buffer<T>>;

    /// Zero a whole buffer, ordered on `stream`.
    fn zero<T: Element>(
        stream: &Self::Stream,
        buffer: &mut Self::Buffer<T>,
    ) -> Result<(), Self::Error>;

    /// Elements in a buffer.
    fn buffer_len<T: Element>(buffer: &Self::Buffer<T>) -> usize;

    /// Where a buffer starts.
    ///
    /// The address is good for as long as the buffer is and says nothing
    /// about what is in flight: work reading it through `stream` is ordered
    /// after earlier work on `stream` and nothing else.
    fn address<T: Element>(buffer: &Self::Buffer<T>, stream: &Self::Stream) -> DeviceAddress;

    /// Copy `src` to `dst[dst_offset..]`, ordered on `stream`.
    ///
    /// `src` has been read by the time this returns; the device copy has
    /// only been submitted. That is true of ordinary host memory, which is
    /// what a slice is taken to be: page-locked memory goes through
    /// [`Self::copy_from_pinned`], which knows the read is deferred.
    ///
    /// # Panics
    /// If `dst_offset + src.len()` runs past the end of `dst`.
    fn copy_from_host<T: Element>(
        stream: &Self::Stream,
        src: &[T],
        dst: &mut Self::Buffer<T>,
        dst_offset: usize,
    ) -> Result<(), Self::Error>;

    /// Fill `dst` from `src[src_offset..]`, ordered on `stream`.
    ///
    /// Blocks: `dst` is filled when this returns. As with
    /// [`Self::copy_from_host`], `dst` is ordinary host memory; a copy into
    /// page-locked memory is [`Self::copy_to_pinned`] and does not block.
    ///
    /// # Panics
    /// If `src_offset + dst.len()` runs past the end of `src`.
    fn copy_to_host<T: Element>(
        stream: &Self::Stream,
        src: &Self::Buffer<T>,
        src_offset: usize,
        dst: &mut [T],
    ) -> Result<(), Self::Error>;

    /// Copy `len` elements between two buffers of one device, ordered on
    /// `stream`.
    ///
    /// # Panics
    /// If either range runs past the end of its buffer.
    fn copy<T: Element>(
        stream: &Self::Stream,
        src: &Self::Buffer<T>,
        src_offset: usize,
        dst: &mut Self::Buffer<T>,
        dst_offset: usize,
        len: usize,
    ) -> Result<(), Self::Error>;

    /// Copy all of `src` to the start of `dst`, ordered on `stream`.
    ///
    /// # Panics
    /// If `dst` is shorter than `src`.
    #[inline(always)]
    fn copy_all<T: Element>(
        stream: &Self::Stream,
        src: &Self::Buffer<T>,
        dst: &mut Self::Buffer<T>,
    ) -> Result<(), Self::Error> {
        Self::copy(stream, src, 0, dst, 0, Self::buffer_len(src))
    }

    /// Allocate `len` page-locked host elements without initializing them.
    /// The processor caches them: a host may go over what it is given as
    /// often as over memory of its own.
    ///
    /// # Safety
    /// As [`Self::alloc_uninit`]: nothing is to be made of the contents until
    /// they are written. Nor is anyone given a slice of memory that was not:
    /// a buffer that anything but a copy over all of it, or
    /// [`Self::host_fill`], touches first is cleared then
    /// ([`HostContents`](crate::HostContents)).
    unsafe fn alloc_host<T: Element>(
        device: &Self::Device,
        len: usize,
    ) -> Result<Self::HostBuffer<T>, Self::Error>;

    /// Allocate `len` zeroed page-locked host elements: for a buffer that is
    /// read before all of it was copied into.
    fn alloc_host_zeros<T: Element>(
        device: &Self::Device,
        len: usize,
    ) -> Result<Self::HostBuffer<T>, Self::Error>;

    /// Elements in a host buffer.
    fn host_len<T: Element>(buffer: &Self::HostBuffer<T>) -> usize;

    /// The buffer's contents. Blocks until every copy submitted into or out
    /// of it has run, so what is read is what was copied.
    fn host_slice<T: Element>(buffer: &Self::HostBuffer<T>) -> Result<&[T], Self::Error>;

    /// The buffer's contents, to write. Blocks as [`Self::host_slice`] does,
    /// so a copy still reading the buffer is not overtaken.
    fn host_slice_mut<T: Element>(
        buffer: &mut Self::HostBuffer<T>,
    ) -> Result<&mut [T], Self::Error>;

    /// Write `values` over all of the buffer. Blocks as [`Self::host_slice`]
    /// does. What a slice of an unwritten buffer would clear first, this
    /// writes once.
    ///
    /// # Panics
    /// If `values` is not as long as the buffer.
    fn host_fill<T: Element>(
        buffer: &mut Self::HostBuffer<T>,
        values: &[T],
    ) -> Result<(), Self::Error>;

    /// Submit a copy of `len` elements from page-locked host memory to a
    /// device buffer, ordered on `stream`. Returns without waiting: the
    /// host memory is read when the stream gets there.
    ///
    /// # Panics
    /// If either range runs past the end of its buffer.
    fn copy_from_pinned<T: Element>(
        stream: &Self::Stream,
        src: &Self::HostBuffer<T>,
        src_offset: usize,
        dst: &mut Self::Buffer<T>,
        dst_offset: usize,
        len: usize,
    ) -> Result<(), Self::Error>;

    /// Submit a copy of `len` elements from a device buffer to page-locked
    /// host memory, ordered on `stream`. Returns without waiting;
    /// [`Self::host_slice`] is what waits.
    ///
    /// # Panics
    /// If either range runs past the end of its buffer.
    fn copy_to_pinned<T: Element>(
        stream: &Self::Stream,
        src: &Self::Buffer<T>,
        src_offset: usize,
        dst: &mut Self::HostBuffer<T>,
        dst_offset: usize,
        len: usize,
    ) -> Result<(), Self::Error>;

    /// [`Self::copy_from_pinned`] by bytes, to an address: for a host buffer
    /// that holds something other than its element type says, or a
    /// destination the caller tracks itself.
    ///
    /// # Safety
    /// `dst` must be good for `bytes` bytes on the stream's device until the
    /// stream has run the copy.
    ///
    /// # Panics
    /// If `src_byte_offset + bytes` runs past the end of `src`.
    unsafe fn copy_from_pinned_raw<T: Element>(
        stream: &Self::Stream,
        src: &Self::HostBuffer<T>,
        src_byte_offset: usize,
        dst: DeviceAddress,
        bytes: usize,
    ) -> Result<(), Self::Error>;

    /// [`Self::copy_to_pinned`] by bytes, from an address.
    ///
    /// # Safety
    /// `src` must be good for `bytes` bytes on the stream's device until the
    /// stream has run the copy.
    ///
    /// # Panics
    /// If `dst_byte_offset + bytes` runs past the end of `dst`.
    unsafe fn copy_to_pinned_raw<T: Element>(
        stream: &Self::Stream,
        src: DeviceAddress,
        dst: &mut Self::HostBuffer<T>,
        dst_byte_offset: usize,
        bytes: usize,
    ) -> Result<(), Self::Error>;

    /// Allocate a buffer holding a copy of `src`.
    fn upload<T: Element>(
        stream: &Self::Stream,
        src: &[T],
    ) -> Result<Self::Buffer<T>, Self::Error> {
        // SAFETY: every element is overwritten by the copy below before the
        // buffer is returned.
        let mut buffer = unsafe { Self::alloc_uninit::<T>(stream, src.len()) }?;
        Self::copy_from_host(stream, src, &mut buffer, 0)?;
        Ok(buffer)
    }

    /// Allocate a buffer holding a copy of `src`, in host memory that kernels
    /// read in place where the backend has such memory: for a table read a
    /// few rows at a time, whose rows then cross the bus only when read and
    /// whose bytes stay off the device. Everywhere else, and by default,
    /// [`Self::upload`].
    fn upload_host_resident<T: Element>(
        stream: &Self::Stream,
        src: &[T],
    ) -> Result<Self::Buffer<T>, Self::Error> {
        Self::upload(stream, src)
    }

    /// Read a whole buffer back. A verification path: it blocks and
    /// allocates on the host.
    fn download<T: Element>(
        stream: &Self::Stream,
        src: &Self::Buffer<T>,
    ) -> Result<Vec<T>, Self::Error> {
        let len = Self::buffer_len(src);
        let mut out = Vec::<T>::with_capacity(len);
        // SAFETY: the capacity was just reserved, and zero is a value of any
        // `Element`. Written before the copy is given a slice of it: one of
        // memory nothing was written to is undefined behaviour, whatever the
        // type and however soon it is overwritten.
        unsafe {
            out.as_mut_ptr().write_bytes(0, len);
            out.set_len(len);
        }
        Self::copy_to_host(stream, src, 0, &mut out)?;
        Ok(out)
    }

    // ---- kernels ----------------------------------------------------------

    /// Compile device C++ for `device`.
    ///
    /// `name` appears in the compiler's diagnostics and should identify the
    /// kernel, not the caller. A backend may serve a repeat of the same
    /// source from a cache.
    fn compile(
        device: &Self::Device,
        source: &str,
        name: &str,
    ) -> Result<Self::Image, Self::CompileError>;

    /// Wrap an image built ahead of time, in [`Self::PRECOMPILED_FORMAT`].
    fn precompiled(image: &[u8]) -> Result<Self::Image, Self::CompileError>;

    /// Load an image on `device`.
    fn load(device: &Self::Device, image: &Self::Image) -> Result<Self::Module, Self::Error>;

    /// Look up the entry point `entry` in a loaded module.
    fn kernel(module: &Self::Module, entry: &str) -> Result<Self::Kernel, Self::Error>;

    /// Declare the most dynamic shared memory `kernel` will be launched
    /// with. Needed before the first launch that asks for more than the
    /// device grants a block by default; a no-op where there is no such
    /// default.
    fn reserve_dynamic_shared_memory(kernel: &Self::Kernel, bytes: u32) -> Result<(), Self::Error>;

    /// Begin a launch of `kernel` on `stream`. Push its arguments in
    /// parameter order, then [`KernelLaunch::launch`].
    fn launch<'a>(stream: &'a Self::Stream, kernel: &'a Self::Kernel) -> Self::Launch<'a>;

    // ---- events -----------------------------------------------------------

    /// Create an event on `device`.
    fn new_event(device: &Self::Device, kind: EventKind) -> Result<Self::Event, Self::Error>;

    /// Place `event` at the stream's current position.
    fn record_event(event: &Self::Event, stream: &Self::Stream) -> Result<(), Self::Error>;

    /// Make `stream` wait, on the device, until `event` has been reached —
    /// by whichever stream recorded it. This is how two streams are
    /// ordered against each other; the host does not block.
    fn wait_event(stream: &Self::Stream, event: &Self::Event) -> Result<(), Self::Error>;

    /// Block the host until `event` has been reached.
    fn synchronize_event(event: &Self::Event) -> Result<(), Self::Error>;

    /// Milliseconds of device time between two recorded
    /// [`EventKind::Timing`] events. Blocks until both have been reached.
    ///
    /// This is the clock for anything inside a pass: a host clock around a
    /// submission measures how long it took to enqueue.
    fn elapsed_ms(start: &Self::Event, end: &Self::Event) -> Result<f32, Self::Error>;
}

/// Push one kernel argument, its kind taken from its type.
///
/// The named methods of [`KernelLaunch`] say what each argument is; this is
/// the same thing for code that names its backend, where the argument's
/// type already says it. A launch type implements it for a reference to
/// each [`Scalar`], to a [`DeviceAddress`], and — which a trait bound cannot
/// spell — for `&Buffer<T>` and `&mut Buffer<T>` of every element type.
pub trait PushArg<A> {
    /// Push `arg` as the next parameter.
    fn arg(&mut self, arg: A) -> &mut Self;
}

/// A kernel launch being assembled: arguments in parameter order, then the
/// launch.
///
/// Arguments are borrowed, not copied — the driver reads them at
/// [`Self::launch`] — so each must outlive the builder, which the lifetime
/// enforces.
pub trait KernelLaunch<'a, B: Backend>:
    PushArg<&'a i8>
    + PushArg<&'a u8>
    + PushArg<&'a i16>
    + PushArg<&'a u16>
    + PushArg<&'a i32>
    + PushArg<&'a u32>
    + PushArg<&'a i64>
    + PushArg<&'a u64>
    + PushArg<&'a f32>
    + PushArg<&'a f64>
    + PushArg<&'a DeviceAddress>
{
    /// A by-value parameter.
    fn scalar<T: Scalar>(&mut self, value: &'a T) -> &mut Self;

    /// A pointer parameter the kernel reads through.
    fn buffer<T: Element>(&mut self, buffer: &'a B::Buffer<T>) -> &mut Self;

    /// A pointer parameter the kernel writes through.
    fn buffer_mut<T: Element>(&mut self, buffer: &'a mut B::Buffer<T>) -> &mut Self;

    /// A pointer parameter given as an address: the middle of a buffer, or
    /// memory the caller tracks itself.
    fn address(&mut self, address: &'a DeviceAddress) -> &mut Self;

    /// Submit the launch to the stream.
    ///
    /// # Safety
    /// The arguments must match the kernel's parameter list in number, order
    /// and type, and every pointer must be good for whatever the kernel does
    /// with it over `dims`. Nothing checks either. The kernel may write
    /// through any pointer it is given, [`Self::buffer`] included.
    unsafe fn launch(&mut self, dims: LaunchDims) -> Result<(), B::Error>;
}

/// Record a stream's submissions into a graph and replay them.
///
/// Replay submits the recorded work with the pointers and by-value arguments
/// it was recorded with; what the kernels read through those pointers is
/// read at replay. So whatever varies between replays must live in device
/// memory, and anything sized by a host value at capture is frozen at that
/// size.
pub trait GraphCapture: Backend {
    /// A captured, instantiated graph. Not shareable between threads unless
    /// the backend says so.
    type Graph;

    /// Start recording `stream`. Until [`Self::end_capture`], submissions to
    /// it are recorded and do not run.
    ///
    /// Everything the capture will touch must have been submitted and
    /// finished first.
    ///
    /// While the capture is open nothing may synchronize the device as a
    /// whole — see [`Backend::synchronize_device`]. Synchronizing a
    /// different stream is fine.
    fn begin_capture(stream: &Self::Stream, scope: CaptureScope) -> Result<(), Self::Error>;

    /// Stop recording. `None` if nothing was recorded.
    ///
    /// Must be called once for every successful [`Self::begin_capture`],
    /// whatever happened in between: a stream left capturing refuses every
    /// later submission.
    fn end_capture(stream: &Self::Stream) -> Result<Option<Self::Graph>, Self::Error>;

    /// Do ahead of time whatever the first replay would otherwise pay for.
    fn prepare_graph(graph: &Self::Graph) -> Result<(), Self::Error>;

    /// Submit the recorded work to the stream it was captured on.
    fn launch_graph(graph: &Self::Graph) -> Result<(), Self::Error>;
}

/// A vendor library matrix multiply.
///
/// Opened once, planned once a shape, run many times. Whatever the library
/// must choose for a shape is chosen in [`Self::gemm_plan`], and its scratch
/// is taken in [`Self::gemm_library`] and shared by every plan made from
/// it, so a run submits one call and allocates nothing.
pub trait Gemm: Backend {
    /// The library opened on one device: its handle and its workspace.
    type GemmLibrary: Send;

    /// What the library chose for one shape. Usable only with the library
    /// it was planned from.
    type GemmPlan: Send;

    /// What the library, or the driver under it, refuses.
    type GemmError: core::error::Error + From<Self::Error> + Send + Sync + 'static;

    /// Whether the library multiplies this combination of types and
    /// transposes at all. `false` here is the answer; [`Self::gemm_plan`]
    /// failing is an error.
    fn gemm_supported(spec: &GemmSpec) -> bool;

    /// Open the library on the stream's device with `workspace_bytes` of
    /// scratch. An algorithm that wants more is not chosen by a plan,
    /// rather than run short.
    fn gemm_library(
        stream: &Self::Stream,
        workspace_bytes: usize,
    ) -> Result<Self::GemmLibrary, Self::GemmError>;

    /// Plan `spec`.
    fn gemm_plan(
        library: &Self::GemmLibrary,
        spec: &GemmSpec,
    ) -> Result<Self::GemmPlan, Self::GemmError>;

    /// Submit a planned multiplication to `stream`.
    ///
    /// # Safety
    /// `plan` must have been made from `library`. `a`, `b` and `c` must be
    /// on its device and good for [`GemmSpec::a_elements`],
    /// [`GemmSpec::b_elements`] and [`GemmSpec::c_elements`] elements of
    /// the spec's types; `c` must not overlap either input; and all three
    /// must stay allocated until the stream has run the call. The call uses
    /// the library's workspace, which is why the library is borrowed
    /// exclusively: one library must not be running on two streams at once.
    unsafe fn gemm(
        library: &mut Self::GemmLibrary,
        plan: &Self::GemmPlan,
        stream: &Self::Stream,
        a: DeviceAddress,
        b: DeviceAddress,
        c: DeviceAddress,
    ) -> Result<(), Self::GemmError>;
}
