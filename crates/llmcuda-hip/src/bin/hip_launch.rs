//! What a kernel launch costs on device 0, and what a graph replay costs
//! against the launches it replaces.
//!
//! ```sh
//! cargo run --release -p llmcuda-hip --bin hip_launch
//! ```
//!
//! A decode step of the engine is several hundred small launches, so the
//! time between "submit" and "the next kernel may start" is a term in every
//! step. This measures it three ways for a kernel that does almost nothing:
//! launched one after another and synchronized once, launched and
//! synchronized each time, and recorded into a graph and replayed. Wall
//! clock around whole batches, the stream synchronized; `LLMCUDA_LAUNCHES`
//! sets the batch (default 1000), `LLMCUDA_PROBE_REPS` the repetitions
//! (default 10).

use std::process::ExitCode;
use std::time::Instant;

use llmcuda_backend::{Backend, CaptureScope, GraphCapture, KernelLaunch, LaunchDims, PushArg};
use llmcuda_hip::{Hip, HipError};
use tracing::{error, info};

/// One add per thread: enough that the launch is not empty, little enough
/// that it measures the launch.
const SRC: &str = r#"
extern "C" __global__ void touch(float* __restrict__ x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += 1.0f;
}
"#;

fn env_usize(key: &str, default: usize) -> usize {
    std::env::var(key)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

fn run() -> Result<(), HipError> {
    let device = Hip::open(0)?;
    let stream = Hip::new_stream(&device)?;
    let image = Hip::compile(&device, SRC, "probe_launch").map_err(HipError::Kernels)?;
    let module = Hip::load(&device, &image)?;
    let kernel = Hip::kernel(&module, "touch")?;
    let launches = env_usize("LLMCUDA_LAUNCHES", 1000).max(1);
    let reps = env_usize("LLMCUDA_PROBE_REPS", 10).max(3);

    info!("{launches} launches a batch, median of {reps} batches, microseconds a launch\n");
    info!("  blocks x threads    queued   each synced   graph replay");
    for (blocks, threads) in [(1u32, 32u32), (48, 256), (512, 256)] {
        let n = (blocks * threads) as i32;
        let mut x = Hip::alloc_zeros::<f32>(&stream, n as usize)?;
        let dims = LaunchDims {
            grid_dim: (blocks, 1, 1),
            block_dim: (threads, 1, 1),
            shared_mem_bytes: 0,
        };
        let once = |x: &mut _| -> Result<(), HipError> {
            let mut launch = Hip::launch(&stream, &kernel);
            launch.arg(x).arg(&n);
            // SAFETY: one thread an element of a buffer of `n` elements.
            unsafe { launch.launch(dims) }
        };
        // Warm the clock and the code path.
        for _ in 0..launches {
            once(&mut x)?;
        }
        Hip::synchronize(&stream)?;

        let mut queued = Vec::new();
        let mut synced = Vec::new();
        for _ in 0..reps {
            let t = Instant::now();
            for _ in 0..launches {
                once(&mut x)?;
            }
            Hip::synchronize(&stream)?;
            queued.push(t.elapsed().as_secs_f64() * 1e6 / launches as f64);
            let t = Instant::now();
            for _ in 0..launches {
                once(&mut x)?;
                Hip::synchronize(&stream)?;
            }
            synced.push(t.elapsed().as_secs_f64() * 1e6 / launches as f64);
        }

        Hip::begin_capture(&stream, CaptureScope::ThreadLocal)?;
        let mut recorded = Ok(());
        for _ in 0..launches {
            recorded = once(&mut x);
            if recorded.is_err() {
                break;
            }
        }
        let graph = Hip::end_capture(&stream)?;
        recorded?;
        let replay = match graph {
            Some(graph) => {
                Hip::prepare_graph(&graph)?;
                Hip::launch_graph(&graph)?;
                Hip::synchronize(&stream)?;
                let mut times = Vec::new();
                for _ in 0..reps {
                    let t = Instant::now();
                    Hip::launch_graph(&graph)?;
                    Hip::synchronize(&stream)?;
                    times.push(t.elapsed().as_secs_f64() * 1e6 / launches as f64);
                }
                format!("{:10.2}", median(times))
            }
            None => "   nothing recorded".to_owned(),
        };
        info!(
            "  {blocks:4} x {threads:4}     {:8.2}    {:8.2}     {replay}",
            median(queued),
            median(synced),
        );
    }
    Ok(())
}

fn main() -> ExitCode {
    llmcuda_log::init_from_args();
    if let Some(why) = llmcuda_hip::runtime_unavailable_reason() {
        error!("No HIP runtime reachable on this host: {why}");
        return ExitCode::FAILURE;
    }
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            error!("{e}");
            ExitCode::FAILURE
        }
    }
}
