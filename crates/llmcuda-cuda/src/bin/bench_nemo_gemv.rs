//! NemoChonk's narrow matrix products alone, a launch at a time.
//!
//! ```sh
//! CUDA_VISIBLE_DEVICES=1 cargo run --release -p llmcuda-cuda --bin bench_nemo_gemv \
//!     [rows=1,2,3,4] [rounds=21] [shapes=1536+4608x3072,...]
//! ```
//!
//! Device time by timing events, the median of the rounds and of eight
//! launches one after another, over Q8_0 matrices of the shapes that
//! a card with half of every layer has, or of those given; `f` behind a
//! number of rows makes that matrix bf16. Every shape has several copies,
//! read in turn, so that no launch finds its weights in the cache. The
//! kernels of Q8_0 and floats alone ([`NemoKernels::plain`]) are beside those
//! that have every format, or for one matrix what a pass has for it. The rate
//! counts stored bytes, and `step` is what the products of a pass come to on
//! either, for the rows that both have a kernel for.

use std::sync::Arc;
use std::time::{Duration, Instant};

use cudarc::driver::{CudaSlice, CudaStream};
use llmcuda_backend::{Backend, EventKind};
use llmcuda_cuda::Cuda;
use llmcuda_cuda::comm::WireOut;
use llmcuda_cuda::kernels::muse::Act22;
use llmcuda_cuda::kernels::nemo::{NemoKernels, NemoWeight, PLAIN_ROWS, StackWeight, WiredRun};
use tracing::{info, warn};

type Res<T> = Result<T, Box<dyn std::error::Error>>;

/// Bytes of the copies of a shape's matrices, at least.
const HELD: usize = 40 << 20;
const TOGETHER: usize = 8;
const WARM: Duration = Duration::from_millis(200);

/// A launch of a pass: the rows of its matrices, whether each is bf16, their
/// columns, and how many a pass has.
struct Launch {
    rows: Vec<(usize, bool)>,
    k: usize,
    count: usize,
}

enum Matrix {
    Codes(CudaSlice<i8>, CudaSlice<u16>),
    Floats(CudaSlice<u8>),
}

fn parse(shape: &str, count: usize) -> Launch {
    let (rows, k) = shape.split_once('x').expect("rows+rows x k");
    let of = |r: &str| match r.strip_suffix('f') {
        Some(r) => (r.parse().expect("rows"), true),
        None => (r.parse().expect("rows"), false),
    };
    Launch {
        rows: rows.split('+').map(of).collect(),
        k: k.parse().expect("columns"),
        count,
    }
}

/// Those of a card that has half of every layer of the `MXFP4_MOE` file.
fn launches() -> Vec<Launch> {
    vec![
        parse("1536+4608+2304+768+12+36x3072", 32),
        parse("3072x768", 32),
        parse("4096+256+256+128+4fx3072", 8),
        parse("512x3072", 8),
        parse("3072x4096", 8),
        parse("6144x3072", 4),
        parse("3072x6144", 4),
        parse("512f+768x3072", 28),
        parse("2048x3072", 28),
        parse("3072x2048", 28),
        parse("3072x768", 28),
    ]
}

/// A matrix of zeros: how long its product takes is not a matter of values.
fn matrix(stream: &Arc<CudaStream>, rows: usize, k: usize, bf16: bool) -> Res<Matrix> {
    Ok(match bf16 {
        true => Matrix::Floats(Cuda::alloc_zeros(stream, 2 * rows * k)?),
        false => Matrix::Codes(
            Cuda::alloc_zeros(stream, rows * k)?,
            Cuda::alloc_zeros(stream, rows * k / 32)?,
        ),
    })
}

fn main() -> Res<()> {
    let args = llmcuda_log::init_from_args();
    if !Cuda::available() {
        warn!("SKIPPED: no CUDA driver present");
        return Ok(());
    }
    let given = |name: &str| {
        let of = |a: &String| Some(a.strip_prefix(name)?.strip_prefix('=')?.to_owned());
        args.iter().find_map(of)
    };
    let list = |name: &str, default: &str| -> Vec<usize> {
        let given = given(name).unwrap_or(default.to_owned());
        given
            .split(',')
            .map(|v| v.parse().expect("a number"))
            .collect()
    };
    let rounds = list("rounds", "21")[0];
    let device = Cuda::open(0)?;
    let stream = Cuda::default_stream(&device);
    let kernels = NemoKernels::new(&device)?;
    let (from, to) = (
        Cuda::new_event(&device, EventKind::Timing)?,
        Cuda::new_event(&device, EventKind::Timing)?,
    );
    let median = |run: &mut dyn FnMut(usize) -> Res<()>| -> Res<f64> {
        let warm = Instant::now();
        while warm.elapsed() < WARM {
            (0..TOGETHER).try_for_each(&mut *run)?;
            Cuda::synchronize(&stream)?;
        }
        let mut times = Vec::with_capacity(rounds);
        for round in 0..rounds {
            Cuda::record_event(&from, &stream)?;
            (round..round + TOGETHER).try_for_each(&mut *run)?;
            Cuda::record_event(&to, &stream)?;
            Cuda::synchronize(&stream)?;
            times.push(f64::from(Cuda::elapsed_ms(&from, &to)?) * 1e3 / TOGETHER as f64);
        }
        times.sort_by(f64::total_cmp);
        Ok(times[times.len() / 2])
    };
    let most = list("rows", "1,2,3,4");
    let widest = most.iter().copied().max().unwrap_or(1);
    let shapes = given("shapes");
    let shapes = shapes.map(|s| s.split(',').map(|s| parse(s, 1)).collect());
    let mut step = vec![[0.0f64; 2]; most.len()];
    for launch in shapes.unwrap_or_else(launches) {
        let k = launch.k;
        let size = |&(rows, bf16): &(usize, bool)| rows * k * if bf16 { 32 } else { 17 } / 16;
        let bytes: usize = launch.rows.iter().map(size).sum();
        let copies = HELD.div_ceil(bytes).clamp(2, 24);
        let all: Vec<Vec<Matrix>> = (0..copies)
            .map(|_| {
                let of = |&(rows, bf16): &(usize, bool)| matrix(&stream, rows, k, bf16);
                launch.rows.iter().map(of).collect()
            })
            .collect::<Res<_>>()?;
        let sum: usize = launch.rows.iter().map(|r| r.0).sum();
        let x: Vec<f32> = (0..widest * k)
            .map(|i| (i % 37) as f32 / 18.0 - 1.0)
            .collect();
        let x = Cuda::upload(&stream, &x)?;
        let mut planes = Act22::new(&stream, widest * k)?;
        kernels.quantize(&stream, &x, &mut planes, widest, k)?;
        let mut out: CudaSlice<f32> = Cuda::alloc_zeros(&stream, widest * sum)?;
        let mut line = String::new();
        for (&rows, step) in most.iter().zip(&mut step) {
            for plain in [false, true] {
                if plain && !PLAIN_ROWS.contains(&rows) {
                    continue;
                }
                let us = median(&mut |round| {
                    let mut at = Cuda::address(&out, &stream).raw();
                    let mut runs = Vec::new();
                    for (w, &(n, _)) in all[round % copies].iter().zip(&launch.rows) {
                        let w = match w {
                            Matrix::Codes(q, scales) => {
                                StackWeight::Nemo(NemoWeight::Q8_0 { q, scales })
                            }
                            Matrix::Floats(bytes) => StackWeight::Bf16(bytes),
                        };
                        let (rows_, some, to) = (n, n, WireOut::NONE);
                        runs.push(WiredRun {
                            w,
                            rows: rows_,
                            some,
                            out: at,
                            apart: n,
                            to,
                        });
                        at += (rows * n * size_of::<f32>()) as u64;
                    }
                    // SAFETY: `out` has room for the products of every
                    // matrix, one's behind another's.
                    unsafe {
                        match plain {
                            true => kernels.plain(
                                &stream,
                                &planes,
                                Some(&x),
                                runs.iter().copied(),
                                &[],
                                rows,
                                k,
                            )?,
                            false => match (&all[round % copies][..], &launch.rows[..]) {
                                // What a pass does with one matrix.
                                ([Matrix::Codes(q, scales)], &[(n, _)]) => {
                                    let w = NemoWeight::Q8_0 { q, scales };
                                    kernels.gemv(&stream, w, &planes, &mut out, rows, n, k)?
                                }
                                _ => kernels.stack_formats(
                                    &stream,
                                    &planes,
                                    Some(&x),
                                    runs.iter().copied(),
                                    &[],
                                    rows,
                                    k,
                                )?,
                            },
                        }
                    }
                    Ok(())
                })?;
                step[usize::from(plain)] += us * launch.count as f64 / 1e3;
                let what = if plain { "plain" } else { "any" };
                line += &format!(" {what} {rows}: {us:.1} ({:.0})", bytes as f64 / us / 1e3);
            }
        }
        let names: Vec<_> = launch.rows.iter().map(|r| r.0).collect();
        info!(
            "{names:?} x {k}, {} a pass, {:.1} MB, us (GB/s):{line}",
            launch.count,
            bytes as f64 / 1e6
        );
    }
    for (rows, [any, plain]) in most.iter().zip(step) {
        let plain = PLAIN_ROWS
            .contains(rows)
            .then(|| format!(", the plain ones' {plain:.2} ms"));
        let plain = plain.unwrap_or_default();
        info!("step of {rows} rows: any format's {any:.2} ms{plain}");
    }
    Ok(())
}
