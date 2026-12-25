//! Hy4.1-flash attention alone, a layer at a time and a launch at a time.
//!
//! ```sh
//! CUDA_VISIBLE_DEVICES=1 cargo run --release -p llmcuda-cuda --bin bench_hy4_attn \
//!     [layers=window,sparse] [rows=1,3,512,2048] [context=2048,32768,262144,1048576] \
//!     [cache=half,q8] [heads=0] [alike=0.8] [equal=1] [rounds=9] [whole=1] [gated=1] [real=<path>]
//! ```
//!
//! Device time of every launch group by timing events, the median of the
//! rounds, over synthetic caches of the real shapes: `append` the cache rows,
//! `pools` the indexer's update, `select` its scores and picks, `absorb` `k_b`,
//! `attend` the read, `expand` `v_b`. Up to four rows are as many sequences,
//! more are one. `alike` is the share of an indexer query that a pass's
//! rows have in common, and so how much of what they pick is the same pools:
//! at zero no two rows agree on anything, which text does not do. With
//! `equal=1` every pool has the same key and no row tells them apart, which is
//! the worst a selection can be asked for, and what a cache of zeros asks.
//!
//! What a model's rows ask for is neither: with `real=<dir>/{}-<layer>.bin`
//! the indexer's inputs are a captured pass's, little-endian: `queries`
//! `[rows][16][128]`, `weights` `[rows][16]` and `turns` `[rows][64]` in fp32,
//! and `pools`, the sequence's pool keys as they lie on the device. Where the
//! context is longer, the pools past those have their mean and their spread.
//!
//! The rates beside `attend` count each row's own reads: its products
//! (heads x keys x (576 + 512)) and its bytes (keys x a cache row), and
//! beside `select` the indexer's products (rows x pools x 16 x 128).
//!
//! With `whole=1`, what a decode step pays instead: `window_layer` or
//! `sparse_layer` whole, [`TOGETHER`] back to back on a warm card, over
//! layers that each have their own weights and caches. With `gated=1` the
//! output goes through the layer's output gate as well.

mod real;
mod rig;

use std::sync::Arc;
use std::time::{Duration, Instant};

use cudarc::driver::CudaStream;
use llmcuda_backend::{Backend, EventKind};
use llmcuda_cuda::Cuda;
use llmcuda_cuda::kernels::hy4::{
    Hy4Kernels, Hy4Limits, LATENT, PICKS, POOL, ROW, Reads, RowFormat, WINDOW,
};
use tracing::info;

use real::Real;
use rig::{Case, Rig};

type Failure = Box<dyn std::error::Error>;

/// Layers timed together, and how many of them are different ones. A card
/// that has waited starts a launch some 5 us later than one that has just
/// ended another, and a step's never wait.
const TOGETHER: usize = 8;
const LAYERS: usize = 4;
/// A card that has waited runs at a lower clock for some tenths of a second.
const WARM: Duration = Duration::from_millis(400);

/// The bench's arguments, `name=a,b,c`.
struct Args(Vec<String>);

impl Args {
    fn list(&self, name: &str, default: &str) -> Vec<String> {
        let given = self
            .0
            .iter()
            .find_map(|a| a.strip_prefix(name)?.strip_prefix('='));
        given
            .unwrap_or(default)
            .split(',')
            .map(Into::into)
            .collect()
    }

    fn numbers(&self, name: &str, default: &str) -> Result<Vec<usize>, Failure> {
        let list = self.list(name, default);
        Ok(list.iter().map(|v| v.parse()).collect::<Result<_, _>>()?)
    }
}

const STAGES: [&str; 6] = ["append", "pools", "select", "absorb", "attend", "expand"];

/// Median microseconds of each of [`STAGES`].
fn measure(stream: &Arc<CudaStream>, k: &Hy4Kernels, c: &Case) -> Result<[f64; 6], Failure> {
    let rig = Rig::new(stream, k, c)?;
    let mut to = rig.outputs(stream, c)?;
    let (view, caches, w) = (rig.view(), rig.caches(stream, 0), rig.weights(0));
    let (ix, x) = rig.indexer(0);
    let turns = if c.sparse {
        view.sparse_turns
    } else {
        view.window_turns
    };

    let device = Cuda::stream_device(stream).clone();
    let event = || Cuda::new_event(&device, EventKind::Timing);
    let mut times: [Vec<f64>; 6] = Default::default();
    for round in 0..c.rounds + 2 {
        let mut spans = Vec::new();
        let mut span = |stage: usize, run: &mut dyn FnMut() -> Result<(), Failure>| {
            let (from, to) = (event()?, event()?);
            Cuda::record_event(&from, stream)?;
            run()?;
            Cuda::record_event(&to, stream)?;
            spans.push((stage, from, to));
            Ok::<(), Failure>(())
        };
        span(0, &mut || {
            Ok(k.append(stream, &view, turns, &caches, &rig.kv, w.kv_norm, w.eps)?)
        })?;
        if c.sparse {
            span(1, &mut || {
                Ok(k.update_pools(stream, &view, &caches, &ix, x.keys)?)
            })?;
            span(2, &mut || {
                let picks = &mut to.scratch.picks;
                Ok(k.select(stream, &view, &caches, &x, &mut to.scores, picks)?)
            })?;
        }
        let window = if c.sparse { 0 } else { WINDOW };
        let reads = Reads { window, turns };
        let (q, scratch) = (&rig.q, &mut to.scratch);
        for from in (0..c.rows).step_by(Hy4Limits::SLICE) {
            let run = from..c.rows.min(from + Hy4Limits::SLICE);
            span(3, &mut || {
                Ok(k.absorb(stream, &w, q, scratch, run.clone())?)
            })?;
            span(4, &mut || {
                let run = run.clone();
                Ok(k.attend(stream, &view, &reads, &caches, &w, q, scratch, run)?)
            })?;
            span(5, &mut || {
                Ok(k.expand(stream, &w, scratch, &mut to.out.to(), run.clone())?)
            })?;
        }
        Cuda::synchronize(stream)?;
        let mut sums = [0.0f64; 6];
        for (stage, from, to) in &spans {
            sums[*stage] += f64::from(Cuda::elapsed_ms(from, to)?) * 1e3;
        }
        if round >= 2 {
            for (times, sum) in times.iter_mut().zip(sums) {
                times.push(sum);
            }
        }
    }
    Ok(times.map(median))
}

/// Median microseconds of a whole layer among others.
fn whole(stream: &Arc<CudaStream>, k: &Hy4Kernels, c: &Case) -> Result<f64, Failure> {
    let rig = Rig::new(stream, k, c)?;
    let mut to = rig.outputs(stream, c)?;
    let mut layers = || -> Result<(), Failure> {
        for layer in 0..TOGETHER {
            rig.layer(stream, k, layer % LAYERS, &mut to)?;
        }
        Ok(())
    };
    let device = Cuda::stream_device(stream).clone();
    let from = Cuda::new_event(&device, EventKind::Timing)?;
    let until = Cuda::new_event(&device, EventKind::Timing)?;
    let warm = Instant::now();
    while warm.elapsed() < WARM {
        layers()?;
        Cuda::synchronize(stream)?;
    }
    let mut times = Vec::with_capacity(c.rounds);
    for _ in 0..c.rounds {
        // The first of a run waits for the host; it is not in the time.
        layers()?;
        Cuda::record_event(&from, stream)?;
        layers()?;
        Cuda::record_event(&until, stream)?;
        Cuda::synchronize(stream)?;
        times.push(f64::from(Cuda::elapsed_ms(&from, &until)?) * 1e3 / TOGETHER as f64);
    }
    Ok(median(times))
}

fn median(mut t: Vec<f64>) -> f64 {
    t.sort_by(f64::total_cmp);
    t[t.len() / 2]
}

fn main() -> Result<(), Failure> {
    let args = Args(llmcuda_log::init_from_args());
    let ctx = Cuda::open(0)?;
    let stream = Cuda::default_stream(&ctx);
    let kernels = Hy4Kernels::new(&ctx)?;
    let heads = args.numbers("heads", "0")?[0];
    let alike: f32 = args.list("alike", "0.8")[0].parse()?;
    let equal = args.numbers("equal", "0")?[0] > 0;
    let real = args.list("real", "");
    let real = match real[0].as_str() {
        "" => None,
        path => Some(Real::read(path)?),
    };
    let together = args.numbers("whole", "0")?[0] > 0;
    let gated = args.numbers("gated", "0")?[0] > 0;
    let rounds = args.numbers("rounds", if together { "101" } else { "9" })?[0];
    let stages = STAGES.map(|s| format!("{s:>9}")).concat();
    if together {
        info!("layer  cache    rows  context  us a layer");
    } else {
        info!("layer  cache    rows  context{stages}      us  |  attend T/s  GB/s  select T/s");
    }
    for layer in args.list("layers", "window,sparse") {
        for format in args.list("cache", "half") {
            for context in args.numbers("context", "2048,32768,262144,1048576")? {
                for rows in args.numbers("rows", "1,3,512,2048")? {
                    let sparse = layer == "sparse";
                    if !sparse && context > 32_768 {
                        continue;
                    }
                    let case = Case {
                        sparse,
                        rows,
                        context,
                        format: match format.as_str() {
                            "q8" => RowFormat::Q8_0,
                            _ => RowFormat::Half,
                        },
                        heads: match (heads, sparse) {
                            (0, true) => 32,
                            (0, false) => 64,
                            (n, _) => n,
                        },
                        alike,
                        equal,
                        real: real.as_ref(),
                        rounds,
                        layers: if together { LAYERS } else { 1 },
                        gated,
                    };
                    if together {
                        let us = whole(&stream, &kernels, &case)?;
                        info!("{layer:<6} {format:<5} {rows:>7} {context:>8}  {us:>10.2}");
                        continue;
                    }
                    let t = measure(&stream, &kernels, &case)?;
                    let budget = if sparse { (PICKS + 1) * POOL } else { WINDOW };
                    let keys = (rows * context.min(budget)) as f64;
                    let products = keys * case.heads as f64 * (ROW + LATENT) as f64;
                    let bytes = keys * case.format.bytes(POOL) as f64 / POOL as f64;
                    let scored = rows as f64 * (context / POOL) as f64 * 2_048.0;
                    let cells = t.map(|t| format!("{t:>9.1}")).concat();
                    info!(
                        "{layer:<6} {format:<5} {rows:>7} {context:>8}{cells}{:>8.0}  |  {:>10.1} {:>5.0} {:>11.1}",
                        t.iter().sum::<f64>(),
                        products / t[4] * 1e-6,
                        bytes / t[4] * 1e-3,
                        if t[2] > 0.5 {
                            scored / t[2] * 1e-6
                        } else {
                            0.0
                        },
                    );
                }
            }
        }
    }
    Ok(())
}
