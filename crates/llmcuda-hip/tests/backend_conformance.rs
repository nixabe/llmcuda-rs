//! The HIP backend against `llmcuda-backend`'s conformance checks, on device
//! 0, and against the parts of the contract's prose those checks do not
//! reach.
//!
//! With no HIP runtime, or no device, every test here reports a skip and
//! checks nothing.

use llmcuda_backend::{Backend, CaptureScope, GraphCapture, KernelLaunch, LaunchDims, conformance};
use llmcuda_hip::Hip;

type Device = <Hip as Backend>::Device;
type Stream = <Hip as Backend>::Stream;

/// Every test here opens the same device, and the harness runs them on
/// parallel threads. The contract forbids synchronizing a device while one
/// of its streams is capturing, which two of them would otherwise do to each
/// other.
static DEVICE: std::sync::Mutex<()> = std::sync::Mutex::new(());

type Exclusive = std::sync::MutexGuard<'static, ()>;

/// Device 0 and a stream on it, held exclusively until the guard drops. The
/// guard is last in the tuple so it outlives the handles.
fn open() -> Option<(Device, Stream, Exclusive)> {
    if let Some(why) = llmcuda_hip::runtime_unavailable_reason() {
        println!("SKIPPED: no HIP runtime in this environment ({why})");
        return None;
    }
    if Hip::device_count().expect("the runtime counts its devices") == 0 {
        println!("SKIPPED: the HIP runtime sees no device");
        return None;
    }
    // A test that failed while holding the lock has already been reported;
    // the device is still usable by the rest.
    let exclusive = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let device = Hip::open(0).expect("device 0 opens");
    let stream = Hip::new_stream(&device).expect("a stream on device 0");
    Some((device, stream, exclusive))
}

#[test]
fn the_device_describes_itself() {
    let Some((device, stream, _exclusive)) = open() else {
        return;
    };
    conformance::device::<Hip>(&device).expect("runtime calls succeed");
    let d = Hip::describe(&device).expect("describe");
    assert!(d.arch.starts_with("gfx"), "arch is spelled {}", d.arch);
    assert_eq!(
        d.peak_bandwidth_gb_s, None,
        "the runtime reports nothing a bandwidth can be derived from",
    );
    assert_eq!(
        Hip::describe(Hip::stream_device(&stream)).expect("describe"),
        d,
        "a stream's device is the device it was made on",
    );
    assert!(
        Hip::open(Hip::device_count().expect("count")).is_err(),
        "an ordinal past the last device does not open",
    );
}

#[test]
fn buffers_allocate_and_copy() {
    let Some((_device, stream, _exclusive)) = open() else {
        return;
    };
    conformance::buffers::<Hip>(&stream).expect("runtime calls succeed");
}

#[test]
#[should_panic(expected = "copy_from_host: 4 elements at offset 5 of a 8-element buffer")]
fn a_copy_past_the_end_of_a_buffer_panics() {
    let Some((_device, stream, _exclusive)) = open() else {
        // Nothing was checked; the expected panic is what reports the skip
        // as a skip rather than a failure.
        panic!("copy_from_host: 4 elements at offset 5 of a 8-element buffer (SKIPPED: no driver)");
    };
    let mut buffer = Hip::alloc_zeros::<f32>(&stream, 8).expect("alloc");
    let _ = Hip::copy_from_host(&stream, &[0.0f32; 4], &mut buffer, 5);
}

/// The contract says a slice handed to `copy_from_host` has been read by the
/// time the call returns, so the caller may reuse or free it at once. HIP's
/// copy is nominally asynchronous; this is what holds the runtime to the
/// contract.
#[test]
fn a_host_slice_is_read_before_the_copy_returns() {
    let Some((_device, stream, _exclusive)) = open() else {
        return;
    };
    // Large enough that a copy deferred to the stream would not have
    // finished by the next line.
    const N: usize = 64 << 20;
    let mut host = vec![0x11u8; N];
    let mut on_device = Hip::alloc_zeros::<u8>(&stream, N).expect("alloc");
    Hip::copy_from_host(&stream, &host, &mut on_device, 0).expect("copy");
    host.fill(0xff);
    let back = Hip::download(&stream, &on_device).expect("download");
    assert!(
        back.iter().all(|&b| b == 0x11),
        "the device holds what the slice held after the copy returned, not at the call",
    );
}

/// An upload of at most 16 KiB travels as the arguments of kernel launches
/// rather than as a copy (`inline_upload` in the backend): up to 128 bytes
/// as sixteen scalars, past that in pieces of 3 KiB. Whatever
/// its size, element type and offset, it has to land where a copy would
/// have put it, leave its neighbours alone, take its place in the stream's
/// order, and have read the slice by the time it returns.
#[test]
fn a_small_upload_lands_where_a_copy_would_at_every_size_on_either_side_of_the_switch() {
    let Some((_device, stream, _exclusive)) = open() else {
        return;
    };
    const LEN: usize = 17 << 10;
    for size in [
        1usize, 2, 3, 7, 8, 9, 63, 64, 65, 127, 128, 129, 200, 3071, 3072, 3073, 6145, 9216, 16383,
        16384, 16385,
    ] {
        for offset in [0usize, 1, 5, LEN - size] {
            let mut on_device = Hip::upload(&stream, &[0xEEu8; LEN]).expect("upload");
            let mut host: Vec<u8> = (0..size).map(|i| (i * 7 + size) as u8).collect();
            let want = host.clone();
            Hip::copy_from_host(&stream, &host, &mut on_device, offset).expect("copy");
            host.fill(0);
            let back = Hip::download(&stream, &on_device).expect("download");
            assert_eq!(
                &back[offset..offset + size],
                &want[..],
                "{size} bytes at {offset}"
            );
            assert!(
                back[..offset]
                    .iter()
                    .chain(&back[offset + size..])
                    .all(|&b| b == 0xEE),
                "{size} bytes at {offset} wrote outside their range"
            );
        }
    }

    // Wider elements, and the stream's order: the second write of the same
    // elements is the one that stays, and a device copy queued after an
    // upload reads what was uploaded.
    let mut words = Hip::alloc_zeros::<u64>(&stream, 16).expect("alloc");
    Hip::copy_from_host(&stream, &[u64::MAX; 16], &mut words, 0).expect("copy");
    let fresh: Vec<u64> = (0..16).map(|i| 0x0102_0304_0506_0708 * (i + 1)).collect();
    Hip::copy_from_host(&stream, &fresh, &mut words, 0).expect("copy");
    let mut copy = Hip::alloc_zeros::<u64>(&stream, 16).expect("alloc");
    Hip::copy_all(&stream, &words, &mut copy).expect("device copy");
    assert_eq!(Hip::download(&stream, &copy).expect("download"), fresh);

    let mut floats = Hip::alloc_zeros::<f32>(&stream, 8).expect("alloc");
    Hip::copy_from_host(&stream, &[1.5f32, -2.25, 3.0], &mut floats, 4).expect("copy");
    assert_eq!(
        Hip::download(&stream, &floats).expect("download"),
        [0.0, 0.0, 0.0, 0.0, 1.5, -2.25, 3.0, 0.0]
    );
}

/// A buffer whose size the runtime would round well up is carved from a
/// slab (`slab.rs`). It has to be a buffer like any other: its own bytes,
/// no neighbour's, the device's memory back when the last of a slab goes,
/// and about what was asked for while it lives.
#[test]
fn carved_buffers_are_their_own_bytes_and_cost_what_they_hold() {
    let Some((device, stream, _exclusive)) = open() else {
        return;
    };
    let free = || llmcuda_hip::memory_info(&device).expect("memory info").0 as i64;
    // A 256-row pass's row buffer: 2.25 MiB, which the runtime rounds to 4.
    const LEN: usize = 256 * 2304;
    const COUNT: usize = 40;
    let before = free();
    let mut buffers: Vec<_> = (0..COUNT)
        .map(|i| Hip::upload(&stream, &vec![i as f32; LEN]).expect("upload"))
        .collect();
    Hip::synchronize(&stream).expect("sync");
    let held = before - free();
    let asked = (COUNT * LEN * 4) as i64;
    // Whole slabs: at most one slab's tail over what was asked.
    assert!(
        (asked..asked + (17 << 20)).contains(&held),
        "{COUNT} buffers of {} bytes hold {held} bytes of the device",
        LEN * 4
    );

    // Each holds what was written to it, after its neighbours were written,
    // dropped and written again.
    for round in 0..3 {
        for i in (round..COUNT).step_by(3) {
            buffers[i] =
                Hip::upload(&stream, &vec![(1000 * (round + 1) + i) as f32; LEN]).expect("upload");
        }
    }
    for (i, buffer) in buffers.iter().enumerate() {
        let want = (1000 * (i % 3 + 1) + i) as f32;
        let back = Hip::download(&stream, buffer).expect("download");
        assert!(back.iter().all(|&v| v == want), "buffer {i}");
    }
    // A write through one offset leaves the next buffer alone.
    Hip::copy_from_host(&stream, &[7.0f32; 64], &mut buffers[5], LEN - 64).expect("copy");
    let next = Hip::download(&stream, &buffers[6]).expect("download");
    assert!(next.iter().all(|&v| v == 1006.0));

    drop(buffers);
    Hip::synchronize(&stream).expect("sync");
    assert!(
        before - free() < (1 << 20),
        "the device has its memory back"
    );
}

#[test]
fn empty_buffers_are_buffers() {
    let Some((device, stream, _exclusive)) = open() else {
        return;
    };
    let mut empty = Hip::alloc_zeros::<f32>(&stream, 0).expect("an empty allocation");
    assert_eq!(Hip::buffer_len(&empty), 0);
    Hip::zero(&stream, &mut empty).expect("zeroing nothing");
    Hip::copy_from_host(&stream, &[], &mut empty, 0).expect("copying nothing");
    assert_eq!(Hip::download(&stream, &empty).expect("download"), []);

    // SAFETY: nothing to initialize.
    let mut pinned = unsafe { Hip::alloc_host::<u16>(&device, 0) }.expect("an empty host buffer");
    assert_eq!(Hip::host_len(&pinned), 0);
    assert!(Hip::host_slice(&pinned).expect("slice").is_empty());
    assert!(Hip::host_slice_mut(&mut pinned).expect("slice").is_empty());
}

#[test]
fn kernels_compile_load_and_launch() {
    let Some((device, stream, _exclusive)) = open() else {
        return;
    };
    conformance::kernel_launch::<Hip>(&device, &stream).expect("runtime calls succeed");
}

/// A compile failure is the compiler's diagnostics, named for the kernel.
#[test]
fn a_compile_failure_carries_the_compilers_diagnostics() {
    let Some((device, _stream, _exclusive)) = open() else {
        return;
    };
    let error = Hip::compile(
        &device,
        "extern \"C\" __global__ void broken(int* p) { p[0] = undeclared; }",
        "broken_kernel",
    )
    .err()
    .expect("an undeclared identifier does not compile");
    assert!(
        error.contains("broken_kernel") && error.contains("undeclared"),
        "the diagnostics name the kernel and the fault:\n{error}",
    );
}

#[test]
fn events_time_a_span() {
    let Some((device, stream, _exclusive)) = open() else {
        return;
    };
    conformance::events::<Hip>(&device, &stream).expect("runtime calls succeed");
}

#[test]
fn a_captured_stream_replays() {
    let Some((device, stream, _exclusive)) = open() else {
        return;
    };
    conformance::graph_capture::<Hip>(&device, &stream).expect("runtime calls succeed");
}

/// `end_capture` returns `None` if nothing was recorded, and the stream is
/// an ordinary stream again afterwards.
#[test]
fn an_empty_capture_is_no_graph() {
    let Some((_device, stream, _exclusive)) = open() else {
        return;
    };
    Hip::synchronize(&stream).expect("synchronize");
    Hip::begin_capture(&stream, CaptureScope::ThreadLocal).expect("begin");
    let graph = Hip::end_capture(&stream).expect("end");
    assert!(graph.is_none(), "a capture of nothing is not a graph");

    let buffer = Hip::upload(&stream, &[1u32, 2, 3]).expect("upload after a capture");
    assert_eq!(
        Hip::download(&stream, &buffer).expect("download"),
        [1, 2, 3]
    );
}

/// The contract allows a default stream that cannot be captured; this one
/// cannot, and says so as an error rather than by recording nothing.
#[test]
fn the_default_stream_refuses_capture() {
    let Some((device, _stream, _exclusive)) = open() else {
        return;
    };
    let default = Hip::default_stream(&device);
    assert!(Hip::begin_capture(&default, CaptureScope::ThreadLocal).is_err());
    let buffer = Hip::upload(&default, &[4u32, 5]).expect("the default stream still works");
    assert_eq!(Hip::download(&default, &buffer).expect("download"), [4, 5]);
}

/// A code object is this backend's precompiled format: what `compile`
/// produced goes back in through `precompiled`, loads, and launches.
#[test]
fn a_code_object_round_trips_through_precompiled() {
    let Some((device, stream, _exclusive)) = open() else {
        return;
    };
    let compiled =
        Hip::compile(&device, conformance::KERNEL_SOURCE, "conformance").expect("compiles");
    let image = Hip::precompiled(compiled.as_bytes()).expect("a code object is the format");
    let module = Hip::load(&device, &image).expect("the code object loads");
    let axpy = Hip::kernel(&module, "conformance_axpy").expect("an entry point");

    const N: usize = 1000;
    let host: Vec<f32> = (0..N).map(|i| i as f32).collect();
    let x = Hip::upload(&stream, &host).expect("upload");
    let mut y = Hip::alloc_zeros::<f32>(&stream, N).expect("alloc");
    let (a, n) = (3.0f32, N as i32);
    let mut launch = Hip::launch(&stream, &axpy);
    launch.buffer(&x).buffer_mut(&mut y).scalar(&a).scalar(&n);
    // SAFETY: `conformance_axpy(x, y, a, n)` over two buffers of `N` floats.
    unsafe { launch.launch(LaunchDims::linear((N as u32).div_ceil(256), 256)) }.expect("launch");
    drop(launch);
    let got = Hip::download(&stream, &y).expect("download");
    for (i, &v) in got.iter().enumerate() {
        assert_eq!(v, 3.0 * i as f32, "element {i}");
    }

    assert!(
        Hip::precompiled(b"extern \"C\" __global__ void k() {}").is_err(),
        "source text is not a code object",
    );
    assert!(
        Hip::precompiled(&compiled.as_bytes()[..compiled.as_bytes().len() / 2]).is_err(),
        "half a code object is not a code object",
    );
}

/// A repeat of the same source is served from the cache, and the cache does
/// not confuse two sources.
#[test]
fn a_repeated_source_is_not_compiled_twice() {
    let Some((device, _stream, _exclusive)) = open() else {
        return;
    };
    let source = "extern \"C\" __global__ void cache_probe(int* p) { p[0] = 41; }";
    let first = Hip::compile(&device, source, "cache_probe").expect("compiles");
    let before = llmcuda_hip::comgr::invocations();
    let again = Hip::compile(&device, source, "cache_probe").expect("compiles");
    assert_eq!(
        llmcuda_hip::comgr::invocations(),
        before,
        "the repeat reached the compiler",
    );
    assert_eq!(first.as_bytes(), again.as_bytes());

    let other = Hip::compile(
        &device,
        "extern \"C\" __global__ void cache_probe(int* p) { p[0] = 42; }",
        "cache_probe",
    )
    .expect("compiles");
    assert_ne!(first.as_bytes(), other.as_bytes());
}
