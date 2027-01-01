//! The contract as executable checks.
//!
//! Each function exercises one part of [`Backend`] on a real device and
//! panics, with a message naming what was violated, if the backend does not
//! behave as the contract says. Driver failures come back as `Err` so the
//! caller sees the backend's own error.
//!
//! These are not unit tests of this crate — it has no device. A backend runs
//! them from its own test suite, on its own hardware, and reports a skip
//! where [`Backend::available`] is false.
//!
//! **Run them one at a time on a device.** [`events`] synchronizes the whole
//! device and [`graph_capture`] holds a stream in capture, and the contract
//! forbids the two at once (see [`Backend::synchronize_device`]). A test
//! harness that runs its tests on parallel threads needs a lock around each.
//!
//! Every expected value is exact in the types involved (small integers), so
//! a check does not depend on whether a compiler fused a multiply-add or on
//! a library's summation order.

use crate::{
    Backend, CaptureScope, DType, EventKind, Gemm, GemmOperand, GemmSpec, GraphCapture,
    KernelLaunch, LaunchDims,
};

/// The kernels the checks launch, in the one source dialect every backend
/// compiles.
pub const KERNEL_SOURCE: &str = r#"
extern "C" __global__ void conformance_axpy(const float* x, float* y, float a, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        y[i] = a * x[i] + y[i];
    }
}

extern "C" __global__ void conformance_fill(
    unsigned char* b8, unsigned short* b16, unsigned long long* b64,
    signed char v8, unsigned short v16, long long v64, double scale, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        b8[i] = (unsigned char)(v8 + i);
        b16[i] = (unsigned short)(v16 + i);
        b64[i] = (unsigned long long)((double)(v64 + i) * scale);
    }
}
"#;

const THREADS: u32 = 64;

/// The check kernels, compiled and loaded. A source that every backend must
/// accept failing to compile is a violation, not a driver error.
fn module<B: Backend>(device: &B::Device) -> Result<B::Module, B::Error> {
    let image = B::compile(device, KERNEL_SOURCE, "conformance")
        .unwrap_or_else(|e| panic!("{}: the check kernels do not compile: {e}", B::NAME));
    B::load(device, &image)
}

fn linear(n: usize) -> LaunchDims {
    LaunchDims::linear((n as u32).div_ceil(THREADS), THREADS)
}

/// A device describes itself in figures a launch can be sized from, and its
/// memory accounting is self-consistent.
pub fn device<B: Backend>(device: &B::Device) -> Result<(), B::Error> {
    let d = B::describe(device)?;
    assert!(!d.name.is_empty(), "{}: a device has a name", B::NAME);
    assert!(
        !d.arch.is_empty(),
        "{}: a device has an architecture",
        B::NAME
    );
    assert!(d.compute_units > 0, "{}: no compute units", B::NAME);
    assert!(d.warp_size > 0, "{}: no warp size", B::NAME);
    assert!(d.total_memory > 0, "{}: no memory", B::NAME);

    let m = B::memory_info(device)?;
    assert!(
        m.free <= m.total && m.total > 0,
        "{}: free {} of total {}",
        B::NAME,
        m.free,
        m.total
    );
    // The default stream is a stream like any other for ordinary work.
    let stream = B::default_stream(device);
    let on_default = B::upload(&stream, &[7u32, 8, 9])?;
    assert_eq!(
        B::download(&stream, &on_default)?,
        [7, 8, 9],
        "{}: the default stream",
        B::NAME
    );
    assert!(
        B::device_count()? > d.ordinal,
        "{}: an opened ordinal is below the device count",
        B::NAME
    );
    Ok(())
}

/// Allocation, both host copies, offsets on each side, and a device copy.
pub fn buffers<B: Backend>(stream: &B::Stream) -> Result<(), B::Error> {
    const N: usize = 1000;

    let zeros = B::alloc_zeros::<f32>(stream, N)?;
    assert_eq!(B::buffer_len(&zeros), N, "{}: buffer_len", B::NAME);
    assert!(
        B::download(stream, &zeros)?.iter().all(|&v| v == 0.0),
        "{}: alloc_zeros returned memory that is not zero",
        B::NAME
    );

    let host: Vec<i32> = (0..N as i32).collect();
    let mut a = B::upload(stream, &host)?;
    assert_eq!(
        B::download(stream, &a)?,
        host,
        "{}: upload/download",
        B::NAME
    );

    // Offsets are in elements, on the device side of each copy.
    B::copy_from_host(stream, &[-1i32, -2, -3], &mut a, 10)?;
    let mut window = [0i32; 5];
    B::copy_to_host(stream, &a, 9, &mut window)?;
    assert_eq!(
        window,
        [9, -1, -2, -3, 13],
        "{}: offset host copies",
        B::NAME
    );

    let mut b = B::alloc_zeros::<i32>(stream, N)?;
    B::copy(stream, &a, 9, &mut b, 100, 5)?;
    let back = B::download(stream, &b)?;
    assert_eq!(&back[100..105], &window, "{}: device copy", B::NAME);
    assert!(
        back[..100].iter().chain(&back[105..]).all(|&v| v == 0),
        "{}: a device copy wrote outside its range",
        B::NAME
    );

    // A borrowed handle over the middle of `b` is a buffer like any other,
    // and zeroing through it zeroes exactly that range.
    {
        let at = B::address(&b, stream).element::<i32>(101);
        // SAFETY: elements 101..104 of `b`, which outlives the handle.
        let mut middle = unsafe { B::borrow_address::<i32>(stream, at, 3) };
        assert_eq!(B::buffer_len(&*middle), 3, "{}: borrowed length", B::NAME);
        assert_eq!(
            B::download(stream, &*middle)?,
            window[1..4],
            "{}: borrowed read",
            B::NAME
        );
        B::zero(stream, &mut *middle)?;
    }
    let back = B::download(stream, &b)?;
    assert_eq!(
        &back[100..105],
        &[window[0], 0, 0, 0, window[4]],
        "{}: zero through a borrowed handle",
        B::NAME
    );
    let mut whole = B::alloc_zeros::<i32>(stream, N)?;
    B::copy_all(stream, &a, &mut whole)?;
    assert_eq!(
        B::download(stream, &whole)?,
        B::download(stream, &a)?,
        "{}: copy_all",
        B::NAME
    );

    // A two-byte element, so an offset that was applied in bytes rather
    // than elements lands somewhere visibly wrong.
    let halves: Vec<half::f16> = (0..16).map(|i| half::f16::from_f32(i as f32)).collect();
    let h = B::upload(stream, &halves)?;
    let mut tail = [half::f16::ZERO; 4];
    B::copy_to_host(stream, &h, 12, &mut tail)?;
    assert_eq!(&tail, &halves[12..], "{}: element-sized offsets", B::NAME);

    // Page-locked host memory: both copies are deferred, and reading the
    // buffer is what waits for them.
    let device = B::stream_device(stream).clone();
    // Zeros where nothing was copied, before a copy and after. Memory that
    // was written and given back is what a driver would hand out again.
    for _ in 0..2 {
        let mut zeros = B::alloc_host_zeros::<i32>(&device, 64)?;
        let all = B::host_slice(&zeros)?;
        assert_eq!(all, [0; 64], "{}: page-locked zeros", B::NAME);
        let ones = B::upload(stream, &[1i32; 8])?;
        B::copy_to_pinned(stream, &ones, 0, &mut zeros, 16, 8)?;
        let all = B::host_slice(&zeros)?;
        let want: Vec<i32> = (0..64).map(|i| i32::from((16..24).contains(&i))).collect();
        assert_eq!(all, want, "{}: a copy into page-locked zeros", B::NAME);
        B::host_slice_mut(&mut zeros)?.fill(-1);
    }
    let none = B::alloc_host_zeros::<u16>(&device, 0)?;
    assert_eq!(B::host_len(&none), 0, "{}: no page-locked zeros", B::NAME);
    // SAFETY: written in full below before anything reads it.
    let mut pinned = unsafe { B::alloc_host::<i32>(&device, 64) }?;
    assert_eq!(B::host_len(&pinned), 64, "{}: host_len", B::NAME);
    for (i, v) in B::host_slice_mut(&mut pinned)?.iter_mut().enumerate() {
        *v = 1000 + i as i32;
    }
    let mut from_pinned = B::alloc_zeros::<i32>(stream, 64)?;
    B::copy_from_pinned(stream, &pinned, 8, &mut from_pinned, 4, 16)?;
    let got = B::download(stream, &from_pinned)?;
    assert!(
        got[4..20]
            .iter()
            .enumerate()
            .all(|(i, &v)| v == 1008 + i as i32)
            && got[..4].iter().chain(&got[20..]).all(|&v| v == 0),
        "{}: copy_from_pinned",
        B::NAME
    );
    B::copy_to_pinned(stream, &a, 9, &mut pinned, 60, 4)?;
    let host = B::host_slice(&pinned)?;
    assert_eq!(&host[60..], &[9, -1, -2, -3], "{}: copy_to_pinned", B::NAME);
    assert_eq!(host[59], 1059, "{}: copy_to_pinned wrote early", B::NAME);

    // What a copy did not write of a new buffer reads as zeros, whichever
    // touched it first.
    // SAFETY: what is not written is not relied on but to be cleared.
    let fresh = || unsafe { B::alloc_host::<i32>(&device, 64) };
    let mut part = fresh()?;
    B::copy_to_pinned(stream, &a, 9, &mut part, 60, 4)?;
    B::copy_to_pinned(stream, &a, 9, &mut part, 2, 2)?;
    let mut want = [0; 64];
    want[60..].copy_from_slice(&[9, -1, -2, -3]);
    want[2..4].copy_from_slice(&[9, -1]);
    assert_eq!(B::host_slice(&part)?, want, "{}: a part copied", B::NAME);
    assert_eq!(B::host_slice(&fresh()?)?, [0; 64], "{}: unwritten", B::NAME);
    assert_eq!(
        B::host_slice_mut(&mut fresh()?)?,
        [0; 64],
        "{}: unwritten, to write",
        B::NAME
    );
    B::copy_from_pinned(stream, &fresh()?, 0, &mut from_pinned, 0, 64)?;
    assert_eq!(
        B::download(stream, &from_pinned)?,
        [0; 64],
        "{}: unwritten, to the device",
        B::NAME
    );
    // A copy over all of it is not cleared away, nor is what was filled.
    let mut all = fresh()?;
    B::copy_to_pinned(stream, &a, 0, &mut all, 0, 64)?;
    let whole = B::download(stream, &a)?;
    assert_eq!(B::host_slice(&all)?, &whole[..64], "{}: all", B::NAME);
    let mut filled = fresh()?;
    B::host_fill(&mut filled, &want)?;
    assert_eq!(B::host_slice(&filled)?, want, "{}: host_fill", B::NAME);

    // An address is where the buffer starts, and is stable.
    assert_eq!(
        B::address(&h, stream),
        B::address(&h, stream),
        "{}: a buffer's address moved",
        B::NAME
    );
    assert_ne!(
        B::address(&h, stream),
        B::address(&a, stream),
        "{}: two live buffers share an address",
        B::NAME
    );
    Ok(())
}

/// Compile, load, look up, and launch with every kind of argument.
pub fn kernel_launch<B: Backend>(device: &B::Device, stream: &B::Stream) -> Result<(), B::Error> {
    const N: usize = 300;

    let module = module::<B>(device)?;
    let axpy = B::kernel(&module, "conformance_axpy")?;
    let fill = B::kernel(&module, "conformance_fill")?;
    assert!(
        B::kernel(&module, "conformance_no_such_entry").is_err(),
        "{}: looking up an entry point that does not exist must fail",
        B::NAME
    );
    assert!(
        B::compile(device, "this is not device C++", "conformance_bad").is_err(),
        "{}: compiling nonsense must fail",
        B::NAME
    );

    // Buffers by handle, a float and an int by value.
    let x: Vec<f32> = (0..N).map(|i| i as f32).collect();
    let dx = B::upload(stream, &x)?;
    let mut dy = B::upload(stream, &vec![1.0f32; N])?;
    let (a, n) = (2.0f32, N as i32);
    let mut launch = B::launch(stream, &axpy);
    launch.buffer(&dx).buffer_mut(&mut dy).scalar(&a).scalar(&n);
    // SAFETY: the four arguments are the kernel's four parameters, both
    // buffers hold `N` floats and the kernel masks every index past `n`.
    unsafe { launch.launch(linear(N)) }?;
    drop(launch);
    let y = B::download(stream, &dy)?;
    for (i, &v) in y.iter().enumerate() {
        assert_eq!(v, 2.0 * i as f32 + 1.0, "{}: axpy at {i}", B::NAME);
    }

    // A host-resident buffer reads back, and a kernel reads it, as any
    // other buffer: where it lives is the backend's business.
    let hx = B::upload_host_resident(stream, &x)?;
    assert_eq!(
        B::download(stream, &hx)?,
        x,
        "{}: a host-resident buffer reads back what it was given",
        B::NAME
    );
    let mut dz = B::upload(stream, &vec![1.0f32; N])?;
    let (a, n) = (2.0f32, N as i32);
    let mut launch = B::launch(stream, &axpy);
    launch.buffer(&hx).buffer_mut(&mut dz).scalar(&a).scalar(&n);
    // SAFETY: as the first launch, with `hx` in place of `dx`.
    unsafe { launch.launch(linear(N)) }?;
    drop(launch);
    assert_eq!(
        B::download(stream, &dz)?,
        y,
        "{}: a kernel reads a host-resident buffer",
        B::NAME
    );
    drop(hx);

    // The same kernel through addresses into the middle of both buffers:
    // only the second half is touched, and it reads the second half.
    let half = N / 2;
    let ax = B::address(&dx, stream).element::<f32>(half);
    let ay = B::address(&dy, stream).element::<f32>(half);
    let (a, n) = (1.0f32, half as i32);
    let mut launch = B::launch(stream, &axpy);
    launch.address(&ax).address(&ay).scalar(&a).scalar(&n);
    // SAFETY: each address has `N - half` floats after it, and `n` is that.
    unsafe { launch.launch(linear(half)) }?;
    drop(launch);
    let y = B::download(stream, &dy)?;
    for (i, &v) in y.iter().enumerate() {
        let i_f = i as f32;
        let want = if i < half {
            2.0 * i_f + 1.0
        } else {
            3.0 * i_f + 1.0
        };
        assert_eq!(v, want, "{}: axpy by address at {i}", B::NAME);
    }

    // Every scalar width in one parameter list. A backend that passed one
    // at the wrong width shifts everything after it.
    let mut b8 = B::alloc_zeros::<u8>(stream, N)?;
    let mut b16 = B::alloc_zeros::<u16>(stream, N)?;
    let mut b64 = B::alloc_zeros::<u64>(stream, N)?;
    let (v8, v16, v64, scale, n) = (-3i8, 40_000u16, 1i64 << 40, 2.0f64, N as i32);
    let mut launch = B::launch(stream, &fill);
    launch
        .buffer_mut(&mut b8)
        .buffer_mut(&mut b16)
        .buffer_mut(&mut b64)
        .scalar(&v8)
        .scalar(&v16)
        .scalar(&v64)
        .scalar(&scale)
        .scalar(&n);
    // SAFETY: eight arguments for eight parameters, each buffer `N` long.
    unsafe { launch.launch(linear(N)) }?;
    drop(launch);
    let (h8, h16, h64) = (
        B::download(stream, &b8)?,
        B::download(stream, &b16)?,
        B::download(stream, &b64)?,
    );
    for i in 0..N {
        assert_eq!(h8[i], (-3i32 + i as i32) as u8, "{}: i8 argument", B::NAME);
        assert_eq!(h16[i], (40_000 + i) as u16, "{}: u16 argument", B::NAME);
        assert_eq!(
            h64[i],
            ((1u64 << 40) + i as u64) * 2,
            "{}: i64 and f64 arguments",
            B::NAME
        );
    }
    Ok(())
}

/// Two timing events bound a span of device time.
pub fn events<B: Backend>(device: &B::Device, stream: &B::Stream) -> Result<(), B::Error> {
    const N: usize = 1 << 16;

    let module = module::<B>(device)?;
    let axpy = B::kernel(&module, "conformance_axpy")?;
    let dx = B::upload(stream, &vec![1.0f32; N])?;
    let mut dy = B::upload(stream, &vec![2.0f32; N])?;
    let (a, n) = (1.0f32, N as i32);
    // Asking for no more than the default is always granted.
    B::reserve_dynamic_shared_memory(&axpy, 1024)?;

    let start = B::new_event(device, EventKind::Timing)?;
    let end = B::new_event(device, EventKind::Timing)?;
    let marker = B::new_event(device, EventKind::Marker)?;
    B::record_event(&start, stream)?;
    let mut launch = B::launch(stream, &axpy);
    launch.buffer(&dx).buffer_mut(&mut dy).scalar(&a).scalar(&n);
    // SAFETY: as in `kernel_launch`; both buffers hold `N` floats.
    unsafe { launch.launch(linear(N)) }?;
    drop(launch);
    B::record_event(&marker, stream)?;
    B::record_event(&end, stream)?;

    // A second stream ordered after the first by the marker: what it reads
    // is what the launch wrote.
    let side = B::new_stream(device)?;
    B::wait_event(&side, &marker)?;
    let mut copy = B::alloc_zeros::<f32>(&side, N)?;
    B::copy_all(&side, &dy, &mut copy)?;
    B::synchronize_event(&marker)?;
    assert!(
        B::download(&side, &copy)?.iter().all(|&v| v == 3.0),
        "{}: a stream that waited on an event ran before it",
        B::NAME
    );

    let ms = B::elapsed_ms(&start, &end)?;
    assert!(
        ms.is_finite() && ms >= 0.0,
        "{}: a span of {ms} ms",
        B::NAME
    );
    B::synchronize(stream)?;
    B::synchronize_device(device)?;
    Ok(())
}

/// A captured stream does not run while recording, replays as many times as
/// it is launched, and reads device memory at replay rather than at capture.
pub fn graph_capture<B: GraphCapture>(
    device: &B::Device,
    stream: &B::Stream,
) -> Result<(), B::Error> {
    const N: usize = 256;
    const REPLAYS: usize = 5;

    let module = module::<B>(device)?;
    let axpy = B::kernel(&module, "conformance_axpy")?;
    let mut dx = B::upload(stream, &vec![1.0f32; N])?;
    let mut acc = B::alloc_zeros::<f32>(stream, N)?;
    let (a, n) = (1.0f32, N as i32);
    // Everything the capture touches is finished before it starts.
    B::synchronize(stream)?;

    B::begin_capture(stream, CaptureScope::ThreadLocal)?;
    let recorded = {
        let mut launch = B::launch(stream, &axpy);
        launch
            .buffer(&dx)
            .buffer_mut(&mut acc)
            .scalar(&a)
            .scalar(&n);
        // SAFETY: as in `kernel_launch`; both buffers hold `N` floats.
        unsafe { launch.launch(linear(N)) }
    };
    // Closed whatever the launch returned, or the stream stays capturing.
    let graph = B::end_capture(stream);
    recorded?;
    let graph = graph?.unwrap_or_else(|| panic!("{}: a capture of one launch is empty", B::NAME));

    assert!(
        B::download(stream, &acc)?.iter().all(|&v| v == 0.0),
        "{}: a launch ran while it was being recorded",
        B::NAME
    );

    B::prepare_graph(&graph)?;
    for _ in 0..REPLAYS {
        B::launch_graph(&graph)?;
    }
    assert!(
        B::download(stream, &acc)?
            .iter()
            .all(|&v| v == REPLAYS as f32),
        "{}: {REPLAYS} replays did not each add once",
        B::NAME
    );

    // The graph holds the pointer, not the contents: new values in the same
    // buffer are what the next replay reads.
    B::copy_from_host(stream, &vec![10.0f32; N], &mut dx, 0)?;
    B::launch_graph(&graph)?;
    assert!(
        B::download(stream, &acc)?
            .iter()
            .all(|&v| v == REPLAYS as f32 + 10.0),
        "{}: a replay read what the buffer held at capture",
        B::NAME
    );
    Ok(())
}

/// The shapes [`gemm`] checks, each against a host reference: the plain
/// case, each transpose, a strided output with `alpha` and `beta`, and the
/// half-precision operand types.
pub fn gemm_specs() -> Vec<GemmSpec> {
    let (m, n, k) = (5, 3, 4);
    let base = |dtype, c_dtype| GemmSpec {
        m,
        n,
        k,
        a: GemmOperand::dense(dtype, false, m),
        b: GemmOperand::dense(dtype, false, k),
        c_dtype,
        c_leading_dim: m,
        alpha: 1.0,
        beta: 0.0,
    };
    let mut specs = Vec::new();
    for (dtype, c_dtype) in [
        (DType::F32, DType::F32),
        (DType::F16, DType::F32),
        (DType::F16, DType::F16),
    ] {
        specs.push(base(dtype, c_dtype));
        // A row-major `[m][k]` weight as the left operand.
        let mut s = base(dtype, c_dtype);
        s.a = GemmOperand::dense(dtype, true, k);
        specs.push(s);
        let mut s = base(dtype, c_dtype);
        s.b = GemmOperand::dense(dtype, true, n);
        specs.push(s);
        let mut s = base(dtype, c_dtype);
        s.a = GemmOperand::dense(dtype, true, k);
        s.c_leading_dim = m + 3;
        s.alpha = 2.0;
        s.beta = 1.0;
        specs.push(s);
    }
    specs
}

/// Upload small-integer values as `dtype`, returning the buffer type-erased
/// behind its address.
enum Staged<B: Backend> {
    F32(B::Buffer<f32>),
    F16(B::Buffer<half::f16>),
}

impl<B: Backend> Staged<B> {
    fn upload(stream: &B::Stream, dtype: DType, values: &[f32]) -> Result<Self, B::Error> {
        Ok(match dtype {
            DType::F32 => Self::F32(B::upload(stream, values)?),
            DType::F16 => {
                let h: Vec<_> = values.iter().map(|&v| half::f16::from_f32(v)).collect();
                Self::F16(B::upload(stream, &h)?)
            }
            other => panic!("the GEMM check stages F32 and F16, not {other:?}"),
        })
    }

    fn address(&self, stream: &B::Stream) -> crate::DeviceAddress {
        match self {
            Self::F32(b) => B::address(b, stream),
            Self::F16(b) => B::address(b, stream),
        }
    }

    fn download(&self, stream: &B::Stream) -> Result<Vec<f32>, B::Error> {
        Ok(match self {
            Self::F32(b) => B::download(stream, b)?,
            Self::F16(b) => B::download(stream, b)?
                .into_iter()
                .map(half::f16::to_f32)
                .collect(),
        })
    }
}

/// One planned multiplication against a host reference, run twice so a plan
/// is shown to be reusable. Returns `false`, having checked nothing, if the
/// backend does not support the spec.
pub fn gemm<B: Gemm>(stream: &B::Stream, spec: &GemmSpec) -> Result<bool, B::GemmError> {
    spec.validate().expect("the spec under test is well formed");
    if !B::gemm_supported(spec) {
        return Ok(false);
    }

    // Small integers: every product and sum is exact in fp16 and fp32, so
    // the comparison is equality whatever order the library sums in.
    let fill = |len: usize, seed: usize| -> Vec<f32> {
        (0..len)
            .map(|i| ((i * 7 + seed) % 5) as f32 - 2.0)
            .collect()
    };
    let (a_host, b_host) = (fill(spec.a_elements(), 1), fill(spec.b_elements(), 3));
    let c_host = fill(spec.c_elements(), 2);

    let at = |host: &[f32], op: &GemmOperand, row: usize, col: usize| {
        let (r, c) = if op.transpose { (col, row) } else { (row, col) };
        host[c * op.leading_dim + r]
    };
    let mut want = c_host.clone();
    for col in 0..spec.n {
        for row in 0..spec.m {
            let dot: f32 = (0..spec.k)
                .map(|l| at(&a_host, &spec.a, row, l) * at(&b_host, &spec.b, l, col))
                .sum();
            let slot = &mut want[col * spec.c_leading_dim + row];
            *slot = spec.alpha * dot + spec.beta * *slot;
        }
    }

    let a = Staged::<B>::upload(stream, spec.a.dtype, &a_host)?;
    let b = Staged::<B>::upload(stream, spec.b.dtype, &b_host)?;
    let c = Staged::<B>::upload(stream, spec.c_dtype, &c_host)?;
    let mut library = B::gemm_library(stream, 4 << 20)?;
    let plan = B::gemm_plan(&library, spec)?;

    for run in 0..2 {
        // SAFETY: the three buffers were uploaded at exactly the element
        // counts the spec asks for, in its types, are distinct allocations,
        // and are downloaded — which blocks on the stream — before they
        // drop.
        unsafe {
            B::gemm(
                &mut library,
                &plan,
                stream,
                a.address(stream),
                b.address(stream),
                c.address(stream),
            )
        }?;
        let got = c.download(stream)?;
        if run == 0 {
            // Elements between a column's last row and the next stride are
            // not part of `C` and must be left alone.
            assert_eq!(got, want, "{}: {spec:?}", B::NAME);
        }
        if spec.beta == 0.0 {
            assert_eq!(got, want, "{}: run {run} of one plan, {spec:?}", B::NAME);
        }
    }
    Ok(true)
}
