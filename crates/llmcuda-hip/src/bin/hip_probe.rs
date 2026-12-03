//! HIP device inventory, and what device 0 actually streams.
//!
//! ```sh
//! cargo run --release -p llmcuda-hip --bin hip_probe
//! ```
//!
//! Prints what the runtime reports for each device, then measures a
//! coalesced read stream on device 0. That measurement is the figure every
//! bandwidth-bound kernel on the card is read against: the runtime reports
//! nothing a peak bandwidth can honestly be derived from (see
//! `DeviceInfo::memory_clock_khz`), so here the ceiling is measured or it is
//! unknown.
//!
//! `LLMCUDA_PROBE_MIB` sets the size of the buffer read (default 4096, or a
//! quarter of free memory if that is less); `LLMCUDA_PROBE_REPS` the timed
//! repetitions per grid (default 20).

use std::process::ExitCode;

use llmcuda_backend::{Backend, EventKind, KernelLaunch, LaunchDims, PushArg};
use llmcuda_hip::{DeviceInfo, Hip, HipError};
use tracing::{error, info};

/// Wall-clock spent launching before the clock starts. A card leaves its
/// idle clock within a fraction of a second of sustained work, and a
/// repetition count cannot be trusted to last that long.
const WARMUP_MS: u128 = 400;

/// A pure streaming read: fully coalesced 16-byte loads and no arithmetic
/// beyond the reduction that keeps the compiler from deleting them. The same
/// kernel `bench_dense_ffn` calibrates a CUDA card with, with the vector
/// type spelled out.
const STREAM_SRC: &str = r#"
struct __attribute__((aligned(16))) u32x4 { unsigned int x, y, z, w; };

extern "C" __global__ void stream_read_u4(
    const u32x4* __restrict__ src,
    long long n_vec,
    float* __restrict__ sink
) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    unsigned int acc = 0u;
    for (; i < n_vec; i += stride) {
        u32x4 v = src[i];
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    // Never true, and the compiler cannot prove it.
    if (acc == 0xdeadbeefu && blockIdx.x == 0xffffffu) sink[0] = (float)acc;
}
"#;

#[derive(Debug)]
enum ProbeError {
    Driver(HipError),
    Compile(String),
}

impl core::fmt::Display for ProbeError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Driver(e) => write!(f, "{e}"),
            Self::Compile(e) => write!(f, "kernel compilation failed:\n{e}"),
        }
    }
}

impl From<HipError> for ProbeError {
    fn from(e: HipError) -> Self {
        Self::Driver(e)
    }
}

fn env_usize(key: &str, default: usize) -> usize {
    std::env::var(key)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

/// Mean and sample standard deviation.
fn stats(v: &[f64]) -> (f64, f64) {
    let n = v.len() as f64;
    let mean = v.iter().sum::<f64>() / n;
    let var = v.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0).max(1.0);
    (mean, var.sqrt())
}

fn main() -> ExitCode {
    llmcuda_log::init_from_args();
    info!("llmcuda-rs HIP device probe\n");

    if let Some(why) = llmcuda_hip::runtime_unavailable_reason() {
        error!("No HIP runtime reachable on this host: {why}");
        error!("Host-side crates still build and test; HIP device work cannot be verified here.");
        return ExitCode::FAILURE;
    }
    if let (Some((major, _, _)), Some(number)) = (
        llmcuda_hip::runtime_version(),
        llmcuda_hip::runtime_version_number(),
    ) {
        info!("HIP runtime   {major}.x   (reports version {number})");
    }
    match llmcuda_hip::compiler_version() {
        Some((major, minor)) => info!("comgr         {major}.{minor}\n"),
        None => info!("comgr         not found — kernels cannot be compiled on this host\n"),
    }

    let devices = match llmcuda_hip::probe_all() {
        Ok(d) => d,
        Err(e) => {
            error!("Failed to probe devices: {e}");
            return ExitCode::FAILURE;
        }
    };
    if devices.is_empty() {
        error!("Runtime present, but no HIP devices are visible.");
        return ExitCode::FAILURE;
    }
    for d in &devices {
        describe(d);
    }

    match stream_ceiling(&devices[0]) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            error!("{e}");
            ExitCode::FAILURE
        }
    }
}

fn describe(d: &DeviceInfo) {
    info!("Device {} — {}", d.ordinal, d.name);
    info!("  architecture         {}", d.arch);
    info!(
        "  total memory         {:.1} GiB",
        d.total_memory as f64 / (1024.0 * 1024.0 * 1024.0)
    );
    info!(
        "  compute units        {}   (as the runtime counts them; see DeviceInfo)",
        d.compute_units
    );
    info!("  wavefront            {} lanes", d.warp_size);
    info!("  threads / block      {}", d.max_threads_per_block);
    info!(
        "  shared mem / block   {} KiB",
        d.max_shared_memory_per_block / 1024
    );
    info!(
        "  L2 cache             {:.1} MiB",
        d.l2_cache_bytes as f64 / (1024.0 * 1024.0)
    );
    info!(
        "  memory bus           {}-bit, clock reported {:.0} MHz   (not a bandwidth; measured below)",
        d.memory_bus_width_bits,
        f64::from(d.memory_clock_khz) / 1000.0
    );
    info!("");
}

/// Time a coalesced read of a large buffer over a ladder of grids.
fn stream_ceiling(info: &DeviceInfo) -> Result<(), ProbeError> {
    let device = Hip::open(info.ordinal)?;
    let stream = Hip::new_stream(&device)?;
    let image = Hip::compile(&device, STREAM_SRC, "probe_stream").map_err(ProbeError::Compile)?;
    let module = Hip::load(&device, &image)?;
    let kernel = Hip::kernel(&module, "stream_read_u4")?;

    let free = Hip::memory_info(&device)?.free as usize;
    let bytes = (env_usize("LLMCUDA_PROBE_MIB", 4096) << 20).min(free / 4) / 16 * 16;
    let reps = env_usize("LLMCUDA_PROBE_REPS", 20).max(2);
    let src = Hip::alloc_zeros::<u8>(&stream, bytes)?;
    let mut sink = Hip::alloc_zeros::<f32>(&stream, 1)?;
    let n_vec = (bytes / 16) as i64;
    Hip::synchronize(&stream)?;

    info!(
        "Streaming read on device {}: {:.0} MiB, {reps} timed repetitions a grid\n",
        info.ordinal,
        bytes as f64 / (1024.0 * 1024.0)
    );
    info!("  blocks/unit  threads      GB/s     sd");

    let start = Hip::new_event(&device, EventKind::Timing)?;
    let end = Hip::new_event(&device, EventKind::Timing)?;
    // The best grid's mean and its own spread.
    let mut best = (0.0f64, 0.0f64);
    for threads in [256u32, 1024] {
        for per_unit in [2u32, 4, 8, 16, 32] {
            let dims = LaunchDims::linear(info.compute_units * per_unit, threads);
            let mut launch_once = || -> Result<(), HipError> {
                let mut launch = Hip::launch(&stream, &kernel);
                launch.arg(&src).arg(&n_vec).arg(&mut sink);
                // SAFETY: a grid-stride loop bounded by `n_vec`, over a
                // buffer of exactly `n_vec` 16-byte vectors; `sink` is
                // never written.
                unsafe { launch.launch(dims) }
            };

            let warm = std::time::Instant::now();
            while warm.elapsed().as_millis() < WARMUP_MS {
                launch_once()?;
                Hip::synchronize(&stream)?;
            }
            let mut samples = Vec::with_capacity(reps);
            for _ in 0..reps {
                Hip::record_event(&start, &stream)?;
                launch_once()?;
                Hip::record_event(&end, &stream)?;
                let ms = f64::from(Hip::elapsed_ms(&start, &end)?);
                samples.push(bytes as f64 / 1e9 / (ms / 1e3));
            }
            let (mean, sd) = stats(&samples);
            info!(
                "  {per_unit:>11}  {threads:>7}  {mean:>8.1}  {:>5.2}%",
                100.0 * sd / mean
            );
            if mean > best.0 {
                best = (mean, sd);
            }
        }
    }
    info!(
        "\nMeasured streaming ceiling: {:.0} GB/s (sd {:.0}) at the best grid. Rows within \
         a spread of each other are not told apart by this; a bandwidth-bound kernel on \
         this card is read against the figure, not against a grid.",
        best.0, best.1
    );
    Ok(())
}
