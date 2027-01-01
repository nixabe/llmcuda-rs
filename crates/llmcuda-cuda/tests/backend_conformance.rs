//! The CUDA backend against `llmcuda-backend`'s conformance checks, on
//! whatever device `CUDA_VISIBLE_DEVICES` leaves at ordinal 0.
//!
//! With no driver every test here reports a skip and checks nothing.

use cudarc::driver::sys;
use llmcuda_backend::{Backend, Gemm, KernelLaunch, LaunchDims, conformance};
use llmcuda_cuda::Cuda;

type Device = <Cuda as Backend>::Device;
type Stream = <Cuda as Backend>::Stream;

/// Every test here opens the same device, and the harness runs them on
/// parallel threads. The contract forbids synchronizing a device while one
/// of its streams is capturing, which two of them would otherwise do to each
/// other — on this driver that is a segmentation fault, not an error.
static DEVICE: std::sync::Mutex<()> = std::sync::Mutex::new(());

type Exclusive = std::sync::MutexGuard<'static, ()>;

/// Device 0 and a stream on it, held exclusively until the guard drops. The
/// guard is last in the tuple so it outlives the handles.
fn open() -> Option<(Device, Stream, Exclusive)> {
    if !Cuda::available() {
        println!("SKIPPED: no CUDA driver in this environment");
        return None;
    }
    // A test that failed while holding the lock has already been reported;
    // the device is still usable by the rest.
    let exclusive = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let device = Cuda::open(0).expect("device 0 opens");
    let stream = Cuda::new_stream(&device).expect("a stream on device 0");
    Some((device, stream, exclusive))
}

#[test]
fn the_device_describes_itself() {
    let Some((device, stream, _exclusive)) = open() else {
        return;
    };
    conformance::device::<Cuda>(&device).expect("driver calls succeed");
    let d = Cuda::describe(&device).expect("describe");
    assert!(d.arch.starts_with("sm_"), "arch is spelled {}", d.arch);
    assert_eq!(
        Cuda::describe(Cuda::stream_device(&stream)).expect("describe"),
        d,
        "a stream's device is the device it was made on",
    );
}

#[test]
fn buffers_allocate_and_copy() {
    let Some((_device, stream, _exclusive)) = open() else {
        return;
    };
    conformance::buffers::<Cuda>(&stream).expect("driver calls succeed");
}

#[test]
#[should_panic(expected = "copy_from_host: 4 elements at offset 5 of a 8-element buffer")]
fn a_copy_past_the_end_of_a_buffer_panics() {
    let Some((_device, stream, _exclusive)) = open() else {
        // Nothing was checked; the expected panic is what reports the skip
        // as a skip rather than a failure.
        panic!("copy_from_host: 4 elements at offset 5 of a 8-element buffer (SKIPPED: no driver)");
    };
    let mut buffer = Cuda::alloc_zeros::<f32>(&stream, 8).expect("alloc");
    let _ = Cuda::copy_from_host(&stream, &[0.0f32; 4], &mut buffer, 5);
}

/// The host reads what comes back as often as it likes: a sampler goes over a
/// row of logits several times. Write-combined memory is not for that.
#[test]
fn page_locked_memory_is_cached_and_any_devices() {
    let Some((device, stream, _exclusive)) = open() else {
        return;
    };
    let logits: Vec<f32> = (0..1 << 18).map(|i| i as f32).collect();
    let there = Cuda::upload(&stream, &logits).expect("upload");
    // SAFETY: filled by the copy below before anything reads it.
    let mut row = unsafe { Cuda::alloc_host::<f32>(&device, logits.len()) }.expect("alloc");
    let mut flags = 0;
    let at = (Cuda::host_slice_mut(&mut row).expect("slice")).as_mut_ptr();
    // SAFETY: the start of an allocation of the driver's, with its context
    // current since that.
    let asked = unsafe { sys::cuMemHostGetFlags(&mut flags, at.cast()) };
    asked.result().expect("the driver knows its own memory");
    assert_eq!(flags & sys::CU_MEMHOSTALLOC_WRITECOMBINED, 0, "{flags:#x}");
    assert_ne!(flags & sys::CU_MEMHOSTALLOC_PORTABLE, 0, "{flags:#x}");

    // Read, written over, and filled again.
    for _ in 0..3 {
        Cuda::copy_to_pinned(&stream, &there, 0, &mut row, 0, logits.len()).expect("copy");
        let host = Cuda::host_slice_mut(&mut row).expect("slice");
        assert!(host == logits);
        host.fill(f32::NEG_INFINITY);
    }
    // Dropped where no context is current, with a copy still on its way.
    Cuda::copy_to_pinned(&stream, &there, 0, &mut row, 0, logits.len()).expect("copy");
    (std::thread::spawn(move || drop(row)).join()).expect("dropped on another thread");
    Cuda::synchronize(&stream).expect("nothing went wrong on the way");
    device.check_err().expect("the driver took its memory back");

    // SAFETY: nothing to initialize.
    let none = unsafe { Cuda::alloc_host::<u16>(&device, 0) }.expect("an empty host buffer");
    assert_eq!(Cuda::host_len(&none), 0);
    assert!(Cuda::host_slice(&none).expect("slice").is_empty());
}

#[test]
fn kernels_compile_load_and_launch() {
    let Some((device, stream, _exclusive)) = open() else {
        return;
    };
    conformance::kernel_launch::<Cuda>(&device, &stream).expect("driver calls succeed");
}

#[test]
fn events_time_a_span() {
    let Some((device, stream, _exclusive)) = open() else {
        return;
    };
    conformance::events::<Cuda>(&device, &stream).expect("driver calls succeed");
}

#[test]
fn a_captured_stream_replays() {
    let Some((device, stream, _exclusive)) = open() else {
        return;
    };
    conformance::graph_capture::<Cuda>(&device, &stream).expect("driver calls succeed");
}

#[test]
fn the_library_gemm_matches_a_host_reference() {
    let Some((_device, stream, _exclusive)) = open() else {
        return;
    };
    let specs = conformance::gemm_specs();
    for spec in &specs {
        assert!(
            conformance::gemm::<Cuda>(&stream, spec).expect("cuBLASLt calls succeed"),
            "every shape the suite carries is one this backend plans: {spec:?}",
        );
    }

    // A combination that is not planned says so up front, and planning it
    // anyway is an error rather than a wrong answer.
    let mut odd = specs[0];
    odd.c_dtype = llmcuda_backend::DType::I32;
    assert!(!Cuda::gemm_supported(&odd));
    let library = Cuda::gemm_library(&stream, 1 << 20).expect("cuBLASLt opens");
    assert!(Cuda::gemm_plan(&library, &odd).is_err());
    let mut ragged = specs[0];
    ragged.c_leading_dim = ragged.m - 1;
    assert!(Cuda::gemm_plan(&library, &ragged).is_err());
}

/// The Rust kernels ship as PTX text, which is this backend's precompiled
/// format: the contract's `precompiled` must load them and launch one.
#[test]
fn the_precompiled_rust_kernels_load_through_the_contract() {
    let Some((device, stream, _exclusive)) = open() else {
        return;
    };
    let image = Cuda::precompiled(llmcuda_cuda::kernels::RUST_KERNELS_PTX.as_bytes())
        .expect("PTX text is the precompiled format");
    let module = Cuda::load(&device, &image).expect("the PTX loads");
    let to_half = Cuda::kernel(&module, "hg_to_half").expect("hg_to_half is an entry point");

    const N: usize = 1000;
    let host: Vec<f32> = (0..N).map(|i| i as f32 * 0.25 - 100.0).collect();
    let x = Cuda::upload(&stream, &host).expect("upload");
    let mut y = Cuda::alloc_zeros::<u16>(&stream, N).expect("alloc");
    let n = N as i64;
    let mut launch = Cuda::launch(&stream, &to_half);
    launch.buffer(&x).buffer_mut(&mut y).scalar(&n);
    // SAFETY: `hg_to_half(x, y, n: i64)` reads `n` floats and writes `n` halves;
    // both buffers hold `N`.
    unsafe { launch.launch(LaunchDims::linear((N as u32).div_ceil(256), 256)) }.expect("launch");
    drop(launch);
    let bits = Cuda::download(&stream, &y).expect("download");
    for (i, (&b, &v)) in bits.iter().zip(&host).enumerate() {
        // Quarter steps below 2048 are exact in fp16.
        assert_eq!(half::f16::from_bits(b).to_f32(), v, "element {i}");
    }

    assert!(
        Cuda::precompiled(&[0xff, 0xfe]).is_err(),
        "bytes that are not text are not PTX",
    );
}
