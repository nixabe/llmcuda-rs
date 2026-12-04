//! How fast device 0 reads host memory: in place, from a kernel, as the
//! engine's host-resident expert layers are read at decode; and copied to
//! the device, as a wide pass stages them.
//!
//! ```sh
//! cargo run --release -p llmcuda-hip --bin hip_host_read
//! ```
//!
//! A buffer of `LLMCUDA_HOST_MIB` MiB (default 512) of host-resident memory
//! (`upload_host_resident`) is read whole by a kernel at several grid
//! sizes, then in the pattern of a decode step's experts: `LLMCUDA_CHUNKS`
//! (default 8) runs of `LLMCUDA_CHUNK_KIB` KiB (default 1,104) at scattered
//! offsets, one launch. Then the same whole and scattered reads as copies
//! to a device buffer. Events around each launch, the wall clock around
//! each copy: the runtime makes a copy from host-resident memory on the
//! calling thread before it returns, so an event after it times nothing
//! of it. The median of `LLMCUDA_PROBE_REPS` (default 10).

use std::process::ExitCode;

use llmcuda_backend::{Backend, EventKind, KernelLaunch, LaunchDims, PushArg};
use llmcuda_hip::{Hip, HipError};
use tracing::{error, info};

/// Sums 16-byte loads a thread, grid-stride, over `runs` runs of `run`
/// 16-byte words at the offsets in `starts`; one word a thread out, so the
/// loads are not dead.
const SRC: &str = r#"
extern "C" __global__ void read_runs(const uint4* __restrict__ p,
                                     const unsigned long long* __restrict__ starts, int runs,
                                     unsigned long long run, unsigned* __restrict__ out) {
  const unsigned long long tid = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
  const unsigned long long threads = (unsigned long long)gridDim.x * blockDim.x;
  unsigned acc = 0u;
  for (int r = 0; r < runs; ++r) {
    const uint4* q = p + starts[r];
    for (unsigned long long i = tid; i < run; i += threads) {
      const uint4 v = q[i];
      acc += v.x ^ v.y ^ v.z ^ v.w;
    }
  }
  out[tid] = acc;
}
"#;

fn env_usize(key: &str, default: usize) -> usize {
    std::env::var(key)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn median(mut v: Vec<f32>) -> f32 {
    v.sort_by(f32::total_cmp);
    v[v.len() / 2]
}

fn run() -> Result<(), HipError> {
    let device = Hip::open(0)?;
    let stream = Hip::new_stream(&device)?;
    let image = Hip::compile(&device, SRC, "probe_host_read").map_err(HipError::Kernels)?;
    let module = Hip::load(&device, &image)?;
    let kernel = Hip::kernel(&module, "read_runs")?;
    let bytes = env_usize("LLMCUDA_HOST_MIB", 512) << 20;
    let reps = env_usize("LLMCUDA_PROBE_REPS", 10).max(3);
    let (chunks, chunk) = (
        env_usize("LLMCUDA_CHUNKS", 8),
        env_usize("LLMCUDA_CHUNK_KIB", 1104) << 10,
    );
    let words = bytes / 16;
    let host = Hip::upload_host_resident(&stream, &vec![0x5au8; bytes])?;
    let mut on_device = Hip::alloc_zeros::<u8>(&stream, bytes)?;
    let (start, end) = (
        Hip::new_event(&device, EventKind::Timing)?,
        Hip::new_event(&device, EventKind::Timing)?,
    );
    let max_threads = 4096 * 256;
    let mut out = Hip::alloc_zeros::<u32>(&stream, max_threads)?;
    // Scattered runs: a stride of the buffer over the runs, so that no two
    // share a page or sit in the cache from the last.
    let scattered: Vec<u64> = (0..chunks)
        .map(|c| ((c * (bytes / chunks.max(1))) / 16) as u64)
        .collect();
    let d_scattered = Hip::upload(&stream, &scattered)?;
    let d_whole = Hip::upload(&stream, &[0u64])?;

    let time = |f: &mut dyn FnMut() -> Result<(), HipError>| -> Result<f32, HipError> {
        f()?;
        let mut ms = Vec::new();
        for _ in 0..reps {
            Hip::record_event(&start, &stream)?;
            f()?;
            Hip::record_event(&end, &stream)?;
            ms.push(Hip::elapsed_ms(&start, &end)?);
        }
        Ok(median(ms))
    };
    let gbs = |b: usize, ms: f32| b as f32 / ms / 1e6;

    info!(
        "{} MiB of host-resident memory; {chunks} runs of {} KiB scattered",
        bytes >> 20,
        chunk >> 10
    );
    info!("  in place     blocks x 256   whole GB/s   scattered GB/s ({chunks} runs, ms)");
    for blocks in [56u32, 112, 224, 448, 896, 1792, 4096] {
        let mut read = |starts: &_, runs: i32, run: u64| -> Result<(), HipError> {
            let mut l = Hip::launch(&stream, &kernel);
            l.arg(&host).arg(starts).arg(&runs).arg(&run).arg(&mut out);
            // SAFETY: every run is inside the buffer; `out` holds a word a
            // thread of the largest grid.
            unsafe {
                l.launch(LaunchDims {
                    grid_dim: (blocks, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
        };
        let whole = time(&mut || read(&d_whole, 1, words as u64))?;
        let runs = time(&mut || read(&d_scattered, chunks as i32, (chunk / 16) as u64))?;
        info!(
            "               {blocks:5}         {:7.1}       {:7.1}  ({runs:.3} ms)",
            gbs(bytes, whole),
            gbs(chunks * chunk, runs)
        );
    }
    let walls = |f: &mut dyn FnMut() -> Result<(), HipError>| -> Result<f32, HipError> {
        f()?;
        Hip::synchronize(&stream)?;
        let mut ms = Vec::new();
        for _ in 0..reps {
            let t = std::time::Instant::now();
            f()?;
            Hip::synchronize(&stream)?;
            ms.push(t.elapsed().as_secs_f32() * 1000.0);
        }
        Ok(median(ms))
    };
    let whole_wall = walls(&mut || Hip::copy(&stream, &host, 0, &mut on_device, 0, bytes))?;
    let runs_wall = walls(&mut || {
        for (c, &w) in scattered.iter().enumerate() {
            Hip::copy(
                &stream,
                &host,
                w as usize * 16,
                &mut on_device,
                c * chunk,
                chunk,
            )?;
        }
        Ok(())
    })?;
    info!(
        "  copied                      {:7.1}       {:7.1}  ({runs_wall:.3} ms)",
        gbs(bytes, whole_wall),
        gbs(chunks * chunk, runs_wall)
    );
    Hip::synchronize(&stream)?;
    Ok(())
}

fn main() -> ExitCode {
    llmcuda_log::init_from_args();
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            error!("{e}");
            ExitCode::FAILURE
        }
    }
}
