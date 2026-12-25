//! Hy4.1-flash's matrix products of a decode step alone, a launch at a time.
//!
//! ```sh
//! CUDA_VISIBLE_DEVICES=1 cargo run --release -p llmcuda-cuda --bin bench_hy4_trunk \
//!     [rows=1,2,4,8] [parts=1,2] [shapes=1024+576x3072,...] [rounds=41]
//! ```
//!
//! Device time by timing events, the median of the rounds and of eight
//! launches one after another, over random Q8_0 matrices of the shapes a
//! layer has, for a card with the whole of it and for one of two; or of the
//! shapes given. Every shape has several copies of its matrices, read in
//! turn, so that no launch finds its weights in the cache. `step` is what the
//! products of the model's 42 layers come to; the rate counts stored bytes.
//! The first lines are a kernel that reads and does nothing else, and the
//! last what runs between the products.

use std::sync::Arc;
use std::time::{Duration, Instant};

use cudarc::driver::{CudaSlice, CudaStream};
use llmcuda_backend::{Backend, EventKind, KernelLaunch, LaunchDims, PushArg};
use llmcuda_cuda::Cuda;
use llmcuda_cuda::kernels::hy4_trunk::{
    Activations, Dense, Gate, Input, Output, Read, Run, STREAMS, TrunkKernels, TurnScratch, Write,
};
use tracing::{info, warn};

type Res<T> = Result<T, Box<dyn std::error::Error>>;

const HIDDEN: usize = 3072;
/// Copies of each shape's matrices.
const COPIES: usize = 4;
/// Launches timed together. A card that has waited starts a launch some 5 us
/// later than one that has just ended another, and a step's never wait.
const TOGETHER: usize = 8;
const WARM: Duration = Duration::from_millis(400);
const SLIDING: usize = 30;
const SPARSE: usize = 12;
const ROUTED: usize = 41;
const LAYERS: usize = SLIDING + SPARSE;
const EXPERTS: usize = 512;
const PICKS: usize = 16;

/// Times a launch, given which of a series it is, in microseconds.
type Median<'a> = dyn Fn(&mut dyn FnMut(usize) -> Res<()>) -> Res<f64> + 'a;

/// A read of `n` sixteen-byte words, a warp 512 bytes a step.
const READ: &str = r#"
extern "C" __global__ void read_u4(const uint4* __restrict__ w, int n, unsigned* out) {
    unsigned acc = 0;
    for (long long i = (long long)blockIdx.x * 256 + threadIdx.x; i < n; i += (long long)gridDim.x * 256) {
        uint4 v = w[i];
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0x12345678u) out[0] = acc;
}
"#;

/// One launch of a layer: its name, the rows of each matrix, their width,
/// and how many of them a step has.
struct Launch {
    name: &'static str,
    rows: Vec<usize>,
    k: usize,
    count: usize,
}

/// The launches of a card with one of `parts` parts of every layer.
fn launches(parts: usize) -> Vec<Launch> {
    let of = |name, rows: &[usize], k, count| Launch {
        name,
        rows: rows.to_vec(),
        k,
        count,
    };
    let (many, few) = (64 * 256 / parts, 32 * 256 / parts);
    vec![
        of("inputs, sliding", &[1024, 576, many], HIDDEN, SLIDING),
        of("inputs, sparse", &[1024, 576, few, 128], HIDDEN, SPARSE),
        of("queries, sliding", &[many], 1024, SLIDING),
        of("queries, sparse", &[few, 2048], 1024, SPARSE),
        of("output, sliding", &[HIDDEN], many, SLIDING),
        of("output, sparse", &[HIDDEN], few, SPARSE),
        of(
            "gate, up, latent",
            &[2 * 1536 / parts, 1536],
            HIDDEN,
            ROUTED,
        ),
        of(
            "down",
            &[HIDDEN],
            (1536 / parts + 1536usize).next_multiple_of(512),
            ROUTED,
        ),
    ]
}

fn list(args: &[String], name: &str, default: &str) -> Vec<usize> {
    let given = args
        .iter()
        .find_map(|a| a.strip_prefix(name)?.strip_prefix('='));
    let given = given.unwrap_or(default).split(',');
    given.map(|v| v.parse().expect("a number")).collect()
}

/// A matrix of random quants under a scale of one part in 256.
fn matrix(stream: &Arc<CudaStream>, seed: &mut u64, rows: usize, k: usize) -> Res<Dense> {
    let quants: Vec<i8> = (0..rows * k)
        .map(|_| {
            *seed = seed.wrapping_mul(0x5851_F42D_4C95_7F2D).wrapping_add(1);
            (*seed >> 56) as i8
        })
        .collect();
    let scales = vec![0x1C00u16; rows * k / 32];
    Ok(Dense::upload(stream, &quants, &scales, rows, k)?)
}

fn main() -> Res<()> {
    let args = llmcuda_log::init_from_args();
    if !Cuda::available() {
        warn!("SKIPPED: no CUDA driver present");
        return Ok(());
    }
    let rounds = list(&args, "rounds", "41")[0];
    let device = Cuda::open(0)?;
    let stream = Cuda::default_stream(&device);
    let kernels = TrunkKernels::new(&device)?;
    let (from, to) = (
        Cuda::new_event(&device, EventKind::Timing)?,
        Cuda::new_event(&device, EventKind::Timing)?,
    );
    let median = |run: &mut dyn FnMut(usize) -> Res<()>| -> Res<f64> {
        // A card that has waited runs at a lower clock for some tenths of a
        // second, and a launch then takes up to a fifth longer.
        let warm = Instant::now();
        while warm.elapsed() < WARM {
            for launch in 0..TOGETHER {
                run(launch)?;
            }
            Cuda::synchronize(&stream)?;
        }
        let mut times = Vec::with_capacity(rounds);
        for round in 0..rounds {
            Cuda::record_event(&from, &stream)?;
            for launch in 0..TOGETHER {
                run(round + launch)?;
            }
            Cuda::record_event(&to, &stream)?;
            Cuda::synchronize(&stream)?;
            times.push(f64::from(Cuda::elapsed_ms(&from, &to)?) * 1e3 / TOGETHER as f64);
        }
        times.sort_by(f64::total_cmp);
        Ok(times[times.len() / 2])
    };

    {
        let image = Cuda::compile(&device, READ, "read")?;
        let module = Cuda::load(&device, &image)?;
        let read = Cuda::kernel(&module, "read_u4")?;
        let held: Vec<CudaSlice<u8>> = (0..COPIES)
            .map(|_| Cuda::alloc_zeros(&stream, 60 << 20))
            .collect::<Result<_, _>>()?;
        let mut out: CudaSlice<u32> = Cuda::alloc_zeros(&stream, 1)?;
        for bytes in [10_000_000, 15_000_000, 27_000_000, 60_000_000] {
            let words: i32 = bytes / 16;
            let us = median(&mut |round| {
                let mut l = Cuda::launch(&stream, &read);
                l.arg(&held[round % COPIES]).arg(&words).arg(&mut out);
                let grid = LaunchDims {
                    grid_dim: (72 * 4, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                };
                // SAFETY: every index is below the words of the buffer.
                unsafe { l.launch(grid) }?;
                Ok(())
            })?;
            info!(
                "reading {:.0} MB alone: {us:.1} us, {:.0} GB/s",
                bytes as f64 / 1e6,
                bytes as f64 / us / 1e3
            );
        }
    }

    let mut seed = 1;
    for parts in list(&args, "parts", "1,2") {
        for rows in list(&args, "rows", "1") {
            info!("one of {parts} parts, {rows} positions");
            let (mut step, mut read) = (0.0, 0.0);
            let own = args.iter().find_map(|a| a.strip_prefix("shapes="));
            let own: Vec<Launch> = own.map_or(vec![], |list| {
                list.split(',')
                    .map(|s| {
                        let (rows, k) = s.split_once('x').expect("rows+rows x k");
                        Launch {
                            name: "given",
                            rows: rows.split('+').map(|r| r.parse().unwrap()).collect(),
                            k: k.parse().unwrap(),
                            count: 1,
                        }
                    })
                    .collect()
            });
            let own = if own.is_empty() { launches(parts) } else { own };
            for launch in own {
                let held: Vec<Vec<Dense>> = (0..COPIES)
                    .map(|_| {
                        let each = launch.rows.iter();
                        each.map(|&n| matrix(&stream, &mut seed, n, launch.k))
                            .collect()
                    })
                    .collect::<Res<_>>()?;
                let x = Cuda::upload(&stream, &vec![0.5f32; rows * launch.k])?;
                let mut outs: Vec<CudaSlice<f32>> = launch
                    .rows
                    .iter()
                    .map(|n| Cuda::alloc_zeros(&stream, rows * n))
                    .collect::<Result<_, _>>()?;
                let us = median(&mut |round| {
                    let held = held[round % COPIES].iter();
                    let mut runs: Vec<Run<'_>> =
                        held.zip(&mut outs).map(|(w, to)| Run::new(w, to)).collect();
                    Ok(kernels.gemv(&stream, Input::Rows(&x), &mut runs, rows)?)
                })?;
                let elements = launch.rows.iter().sum::<usize>() * launch.k;
                let bytes = elements as f64 * 34.0 / 32.0;
                step += us * launch.count as f64;
                read += bytes * launch.count as f64;
                info!(
                    "  {:<18} {:?}x{} {:>6.1} MB {us:>7.1} us {:>5.0} GB/s, {} a step",
                    launch.name,
                    launch.rows,
                    launch.k,
                    bytes / 1e6,
                    bytes / us / 1e3,
                    launch.count
                );
            }
            info!(
                "  step: {:.2} ms for {:.2} GB, {:.0} GB/s",
                step / 1e3,
                read / 1e9,
                read / step / 1e3
            );
        }
    }
    for rows in list(&args, "rows", "1") {
        between(&stream, &kernels, rows, &median)?;
    }
    Ok(())
}

/// The launches between a step's products: the streams' turns and routing.
fn between(
    stream: &Arc<CudaStream>,
    kernels: &TrunkKernels,
    rows: usize,
    median: &Median,
) -> Res<()> {
    let up = |n: usize| Cuda::upload(stream, &vec![0.01f32; n]);
    // A gate a turn, as a step has: together they do not fit the cache.
    let gates = (0..2 * LAYERS).map(|_| {
        Ok(Gate {
            mix: up(2 * STREAMS * STREAMS * HIDDEN)?,
            base: up(2 * STREAMS)?,
            scale: up(2)?,
        })
    });
    let gates = gates.collect::<Res<Vec<Gate>>>()?;
    let (norm, output) = (up(HIDDEN)?, up(rows * HIDDEN)?);
    let (mut streams, mut x) = (up(rows * STREAMS * HIDDEN)?, up(rows * HIDDEN)?);
    let mut weights = [up(rows * STREAMS)?, up(rows * STREAMS)?];
    let mut scratch = TurnScratch::new(stream, HIDDEN)?;
    let mut at = 0;
    let turn = median(&mut |_| {
        at = (at + 1) % gates.len();
        let [from, to] = &mut weights;
        let write = Write {
            output: Output::Whole(&output),
            norm: &norm,
            weights: from,
        };
        let read = Read {
            gate: &gates[at],
            norm: &norm,
            input: Activations {
                full: Some(&mut x),
                half: None,
            },
            weights: Some(to),
            gate_eps: 1e-6,
            magnitude: 2.0,
        };
        let (streams, scratch) = (&mut streams, &mut scratch);
        Ok(kernels.turn(
            stream,
            streams,
            Some(write),
            Some(read),
            HIDDEN,
            rows,
            1e-6,
            scratch,
        )?)
    })?;
    let logits: Vec<f32> = (0..rows * EXPERTS)
        .map(|i| (i * 37 % 509) as f32 * 0.01)
        .collect();
    let (logits, bias) = (Cuda::upload(stream, &logits)?, up(EXPERTS)?);
    let mut ids: CudaSlice<i32> = Cuda::alloc_zeros(stream, rows * PICKS)?;
    let mut shares = up(rows * PICKS)?;
    let route = median(&mut |_| {
        let (ids, shares) = (&mut ids, &mut shares);
        Ok(kernels.route(
            stream, &logits, &bias, ids, shares, EXPERTS, PICKS, 1.0, rows,
        )?)
    })?;
    info!(
        "{rows} positions: a turn {turn:.1} us, {} a step; routing {route:.1} us, {ROUTED} a step",
        2 * LAYERS
    );
    Ok(())
}
