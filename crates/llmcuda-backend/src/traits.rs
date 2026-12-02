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

    /// Anything the backend refuses or the driver reports.
    type Error: core::error::Error + Send + Sync + 'static;

    /// An opened device. Cheap to clone; clones are the same device.
    type Device: Clone + Send + Sync + 'static;

    /// An ordered queue of work on one device. Cheap to clone.
    type Stream: Clone + Send + Sync + 'static;

    /// An owned device allocation of `T`, freed when dropped.
    type Buffer<T: Element>: Send + Sync + 'static;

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

    /// A new stream on `device`, independent of every other.
    fn new_stream(device: &Self::Device) -> Result<Self::Stream, Self::Error>;

    /// The device a stream runs on.
    fn stream_device(stream: &Self::Stream) -> Self::Device;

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
    /// only been submitted.
    fn copy_from_host<T: Element>(
        stream: &Self::Stream,
        src: &[T],
        dst: &mut Self::Buffer<T>,
        dst_offset: usize,
    ) -> Result<(), Self::Error>;

    /// Fill `dst` from `src[src_offset..]`, ordered on `stream`.
    ///
    /// Blocks: `dst` is filled when this returns.
    fn copy_to_host<T: Element>(
        stream: &Self::Stream,
        src: &Self::Buffer<T>,
        src_offset: usize,
        dst: &mut [T],
    ) -> Result<(), Self::Error>;

    /// Copy `len` elements between two buffers of one device, ordered on
    /// `stream`.
    fn copy<T: Element>(
        stream: &Self::Stream,
        src: &Self::Buffer<T>,
        src_offset: usize,
        dst: &mut Self::Buffer<T>,
        dst_offset: usize,
        len: usize,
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

    /// Read a whole buffer back. A verification path: it blocks and
    /// allocates on the host.
    fn download<T: Element>(
        stream: &Self::Stream,
        src: &Self::Buffer<T>,
    ) -> Result<Vec<T>, Self::Error> {
        let len = Self::buffer_len(src);
        let mut out = Vec::<T>::with_capacity(len);
        // SAFETY: the capacity was just reserved, and an `Element` is valid
        // for any bit pattern, so the uninitialized tail is a valid `[T]`
        // for the copy to overwrite.
        #[allow(clippy::uninit_vec)]
        unsafe {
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
    fn compile(device: &Self::Device, source: &str, name: &str)
    -> Result<Self::Image, Self::Error>;

    /// Wrap an image built ahead of time, in [`Self::PRECOMPILED_FORMAT`].
    fn precompiled(image: &[u8]) -> Result<Self::Image, Self::Error>;

    /// Load an image on `device`.
    fn load(device: &Self::Device, image: &Self::Image) -> Result<Self::Module, Self::Error>;

    /// Look up the entry point `entry` in a loaded module.
    fn kernel(module: &Self::Module, entry: &str) -> Result<Self::Kernel, Self::Error>;

    /// Begin a launch of `kernel` on `stream`. Push its arguments in
    /// parameter order, then [`KernelLaunch::launch`].
    fn launch<'a>(stream: &'a Self::Stream, kernel: &'a Self::Kernel) -> Self::Launch<'a>;

    // ---- events -----------------------------------------------------------

    /// Create an event on `device`.
    fn new_event(device: &Self::Device, kind: EventKind) -> Result<Self::Event, Self::Error>;

    /// Place `event` at the stream's current position.
    fn record_event(event: &Self::Event, stream: &Self::Stream) -> Result<(), Self::Error>;

    /// Milliseconds of device time between two recorded
    /// [`EventKind::Timing`] events. Blocks until both have been reached.
    ///
    /// This is the clock for anything inside a pass: a host clock around a
    /// submission measures how long it took to enqueue.
    fn elapsed_ms(start: &Self::Event, end: &Self::Event) -> Result<f32, Self::Error>;
}

/// A kernel launch being assembled: arguments in parameter order, then the
/// launch.
///
/// Arguments are borrowed, not copied — the driver reads them at
/// [`Self::launch`] — so each must outlive the builder, which the lifetime
/// enforces.
pub trait KernelLaunch<'a, B: Backend> {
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
/// Planned once a shape, run many times: whatever the library must choose or
/// allocate for a shape happens in [`Self::gemm_plan`], so a run submits one
/// call and allocates nothing.
pub trait Gemm: Backend {
    /// Everything one shape needs: library handles, the chosen algorithm,
    /// its workspace.
    type GemmPlan: Send;

    /// Whether the library multiplies this combination of types and
    /// transposes at all. `false` here is the answer; [`Self::gemm_plan`]
    /// failing is an error.
    fn gemm_supported(spec: &GemmSpec) -> bool;

    /// Plan `spec` on the stream's device, offering the library at most
    /// `workspace_bytes` of scratch. An algorithm that wants more is not
    /// chosen, rather than run short.
    fn gemm_plan(
        stream: &Self::Stream,
        spec: &GemmSpec,
        workspace_bytes: usize,
    ) -> Result<Self::GemmPlan, Self::Error>;

    /// Submit the planned multiplication to `stream`.
    ///
    /// # Safety
    /// `a`, `b` and `c` must be on the plan's device and good for
    /// [`GemmSpec::a_elements`], [`GemmSpec::b_elements`] and
    /// [`GemmSpec::c_elements`] elements of the spec's types; `c` must not
    /// overlap either input; and all three must stay allocated until the
    /// stream has run the call. The plan's workspace is used by the call, so
    /// one plan must not be running on two streams at once.
    unsafe fn gemm(
        plan: &mut Self::GemmPlan,
        stream: &Self::Stream,
        a: DeviceAddress,
        b: DeviceAddress,
        c: DeviceAddress,
    ) -> Result<(), Self::Error>;
}
