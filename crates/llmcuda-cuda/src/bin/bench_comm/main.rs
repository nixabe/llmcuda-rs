//! What it costs cards that share a model to meet.
//!
//! ```sh
//! CUDA_VISIBLE_DEVICES=1,2 cargo run --release -p llmcuda-cuda --bin bench_comm
//! ```
//!
//! For each path between the first two visible cards (their own memory, where
//! they can reach each other's, and the host's):
//!
//! - **alone**: sums back to back, device time each.
//! - **in a step**: what 84 sums add to a chain of 1,000 small kernels, which
//!   is about what a decoded token of a 42-layer model split by tensor is.
//!   This is the figure that matters: it has the gap a kernel leaves before
//!   and after it, and whatever the two hosts are apart by.
//! - **bandwidth**: large sums, and passes to the next card.
//!
//! `--bandwidth` adds the last. `--events` measures instead the two ways that
//! were not taken ([`events`]).
//!
//! Every figure is the median of several rounds, of the slower rank, with the
//! fastest and slowest beside it.

mod events;

use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaFunction, CudaSlice};
use llmcuda_backend::{Backend, Collective, EventKind, KernelLaunch, LaunchDims};
use llmcuda_cuda::{CommConfig, CommError, CommPath, Cuda, Rank, Team};
use tracing::{info, warn};

use events::{ByEvents, Meeting, Way};

/// Floats a layer's sum carries.
const HIDDEN: usize = 3072;
/// Sums a token.
const SUMS: usize = 84;
/// Kernels a token beside them.
const KERNELS: usize = 1000;
const ROUNDS: usize = 9;

/// A kernel of a decode step's smallest kind, in place over a hidden state.
const SMALL: &str = r#"
extern "C" __global__ void small(float* x, int n)
{
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x)
        x[i] = x[i] * 0.5f + 1.0f;
}
"#;

struct State {
    by_events: Option<ByEvents>,
    small: CudaFunction,
    x: CudaSlice<f32>,
    start: <Cuda as Backend>::Event,
    end: <Cuda as Backend>::Event,
}

/// The largest sum measured: a prefill piece's.
const LARGEST: usize = 4096 * HIDDEN;

fn state(rank: &Rank) -> Result<State, CommError> {
    let device: &Arc<CudaContext> = &rank.device;
    let image = Cuda::compile(device, SMALL, "small").map_err(CommError::Compile)?;
    let module = Cuda::load(device, &image)?;
    Ok(State {
        by_events: None,
        small: Cuda::kernel(&module, "small")?,
        x: Cuda::alloc_zeros(&rank.stream, 4 * LARGEST)?,
        start: Cuda::new_event(device, EventKind::Timing)?,
        end: Cuda::new_event(device, EventKind::Timing)?,
    })
}

impl State {
    fn small(&mut self, rank: &Rank) -> Result<(), CommError> {
        let n = HIDDEN as i32;
        let mut launch = Cuda::launch(&rank.stream, &self.small);
        launch.buffer_mut(&mut self.x).scalar(&n);
        // SAFETY: `small(x, n)` over the first `n` of a longer buffer.
        unsafe { launch.launch(LaunchDims::linear(12, 256)) }?;
        Ok(())
    }
}

/// Milliseconds of device time `work` takes, the slower rank's, a round.
fn time(
    team: &mut Team<State>,
    work: impl Fn(&Rank, &mut State) -> Result<(), CommError> + Sync,
) -> Vec<f64> {
    let mut rounds = Vec::with_capacity(ROUNDS);
    // The first round is not counted.
    for round in 0..=ROUNDS {
        let taken = team.run(|rank, state| {
            // Meet first, so that neither is timed waiting for the other to
            // begin.
            rank.comm.all_reduce_sum(&mut state.x, 0, 1)?;
            Cuda::record_event(&state.start, &rank.stream)?;
            work(rank, state)?;
            Cuda::record_event(&state.end, &rank.stream)?;
            Ok::<_, CommError>(Cuda::elapsed_ms(&state.start, &state.end)?)
        });
        let taken = taken.unwrap_or_else(|e| panic!("{e}"));
        if round > 0 {
            rounds.push(f64::from(taken.into_iter().fold(0.0, f32::max)));
        }
    }
    rounds.sort_by(f64::total_cmp);
    rounds
}

/// A median, with the fastest and the slowest, each through `f`.
fn show(rounds: &[f64], f: impl Fn(f64) -> f64) -> String {
    let (low, high) = (f(rounds[0]), f(rounds[rounds.len() - 1]));
    let (low, high) = (low.min(high), low.max(high));
    format!(
        "{:7.2}  ({low:.2} to {high:.2})",
        f(rounds[rounds.len() / 2])
    )
}

/// A way of summing the first `HIDDEN` floats of the state.
type Sum<'a> = &'a (dyn Fn(&Rank, &mut State) -> Result<(), CommError> + Sync);

fn latency(team: &mut Team<State>, what: &str, sum: Sum<'_>) {
    const REPEATS: usize = 2000;
    let alone = time(team, |rank, state| {
        for _ in 0..REPEATS {
            sum(rank, state)?;
        }
        Ok(())
    });
    info!(
        "{what:<22} alone      {} us a sum of {HIDDEN}",
        show(&alone, |ms| ms * 1e3 / REPEATS as f64)
    );
    let chain = |sums: bool| {
        move |rank: &Rank, state: &mut State| {
            for kernel in 0..KERNELS {
                state.small(rank)?;
                if sums && kernel * SUMS / KERNELS != (kernel + 1) * SUMS / KERNELS {
                    sum(rank, state)?;
                }
            }
            Ok(())
        }
    };
    // Interleaved, so that a drift of the clocks is in both.
    let mut added = Vec::new();
    let mut without = Vec::new();
    for _ in 0..3 {
        let (a, b) = (time(team, chain(false)), time(team, chain(true)));
        let median = |v: &[f64]| v[v.len() / 2];
        added.push(median(&b) - median(&a));
        without.push(median(&a));
    }
    added.sort_by(f64::total_cmp);
    info!(
        "{what:<22} in a step  {} us a sum; the {KERNELS} kernels alone {:.3} ms",
        show(&added, |ms| ms * 1e3 / SUMS as f64),
        without[1]
    );
}

fn bandwidth(team: &mut Team<State>, what: &str) {
    for len in [1 << 14, 1 << 16, 1 << 18, 1 << 20, 1 << 22, LARGEST] {
        let repeats = (LARGEST / len).clamp(1, 64);
        let bytes = (4 * len * repeats) as f64;
        let sum = time(team, |rank, state| {
            for _ in 0..repeats {
                rank.comm.all_reduce_sum(&mut state.x, 0, len)?;
            }
            Ok(())
        });
        info!(
            "{what:<22} {len:>9}  {} GB/s summed, {:.1} us each",
            show(&sum, |ms| bytes / ms / 1e6),
            sum[ROUNDS / 2] * 1e3 / repeats as f64
        );
    }
    // A hidden state of four streams, as a layer split hands on: of one
    // token and of a prompt piece.
    for len in [4 * HIDDEN, 4 * LARGEST] {
        let repeats = if len > LARGEST { 2 } else { 200 };
        let bytes = (4 * len * repeats) as f64;
        let pass = time(team, |rank, state| {
            for _ in 0..repeats {
                rank.comm.send_next(&state.x, 0, len)?;
                rank.comm.recv_prev(&mut state.x, 0, len)?;
            }
            Ok(())
        });
        info!(
            "{what:<22} {len:>9}  {} GB/s passed on, {:.1} us each",
            show(&pass, |ms| bytes / ms / 1e6),
            pass[ROUNDS / 2] * 1e3 / repeats as f64
        );
    }
}

/// The ways not taken, on cards that reach each other's memory.
fn by_events() {
    let mut team =
        Team::new(&[0, 1], &CommConfig::tensor(), state).unwrap_or_else(|e| panic!("{e}"));
    let meeting = Meeting::default();
    let ready = team.run(|rank, state| {
        state.by_events = Some(ByEvents::new(rank, &meeting, LARGEST)?);
        Ok::<_, CommError>(rank.comm.is_direct())
    });
    if !ready.unwrap_or_else(|e| panic!("{e}"))[0] {
        return warn!("SKIPPED: the two cards cannot reach each other's memory");
    }
    for way in [Way::Copied, Way::Read] {
        let sum = |rank: &Rank, state: &mut State, n: usize| {
            let x = Cuda::address(&state.x, &rank.stream).raw();
            let by_events = state.by_events.as_mut().expect("made above");
            Ok::<_, CommError>(by_events.sum(rank, &meeting, way, x, n)?)
        };
        let what = format!("{way:?}, by events");
        latency(&mut team, &what, &|rank, state| sum(rank, state, HIDDEN));
        for len in [1 << 18, 1 << 22, LARGEST] {
            let took = time(&mut team, |rank, state| {
                for _ in 0..4 {
                    sum(rank, state, len)?;
                }
                Ok(())
            });
            info!(
                "{what:<22} {len:>9}  {} GB/s summed",
                show(&took, |ms| (16 * len) as f64 / ms / 1e6)
            );
        }
    }
}

fn main() {
    let _ = llmcuda_log::init_from_args();
    if !Cuda::available() || Cuda::device_count().unwrap_or(0) < 2 {
        warn!("SKIPPED: two CUDA devices are needed");
        return;
    }
    let given = |flag: &str| std::env::args().any(|a| a == flag);
    if given("--events") {
        return by_events();
    }
    let wide = given("--bandwidth");
    for path in [CommPath::Auto, CommPath::Host] {
        for word_limit in [1 << 16, 0] {
            let config = CommConfig {
                path,
                word_limit,
                ..CommConfig::layer(4 * HIDDEN * 256, 2)
            };
            let mut team = match Team::new(&[0, 1], &config, state) {
                Ok(team) => team,
                Err(e) => {
                    warn!("{path:?}: {e}");
                    continue;
                }
            };
            let direct = team
                .run(|rank, _| Ok::<_, CommError>(rank.comm.is_direct()))
                .unwrap_or_else(|e| panic!("{e}"));
            let memory = if direct[0] { "card" } else { "host" };
            let how = if word_limit > 0 { "words" } else { "lanes" };
            let what = format!("{memory} memory, {how}");
            latency(&mut team, &what, &|rank, state| {
                rank.comm.all_reduce_sum(&mut state.x, 0, HIDDEN)
            });
            if wide {
                bandwidth(&mut team, &what);
            }
        }
    }
}
