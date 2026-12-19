//! Muse Glimmer's prefill attention alone: a piece of rows against a cache
//! already `depth` positions deep, on a full layer (the whole linear cache)
//! and a sliding one (a window of 2,048 over the ring), timed with CUDA
//! events, best of three rounds.
//!
//! `bench_muse_attn [rows] [depth,...]`, defaults 2048 and
//! 0,32768,131072,524288. Random binary16 queries, keys and values: what a
//! tile costs does not depend on what it holds. FLOPs counted are the
//! visible scores and their products with the values, four per head
//! dimension, so a full layer at depth `D` is `4 * 32 * 128 * rows * (D +
//! (rows + 1) / 2)`.

use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaStream};
use llmcuda_backend::{Backend, EventKind};
use llmcuda_cuda::Cuda;
use llmcuda_cuda::kernels::muse::{AttnShape, MuseKernels, prefill_workspace};
use tracing::{error, info};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

const Q_HEADS: usize = 32;
const KV_HEADS: usize = 2;
const D: usize = 128;
const WINDOW: usize = 2048;
const RING: usize = 4096;

fn measure(
    ctx: &Arc<CudaContext>,
    stream: &Arc<CudaStream>,
    reps: usize,
    mut body: impl FnMut() -> Result<()>,
) -> Result<f32> {
    body()?;
    Cuda::synchronize(stream)?;
    let start = Cuda::new_event(ctx, EventKind::Timing)?;
    let stop = Cuda::new_event(ctx, EventKind::Timing)?;
    Cuda::record_event(&start, stream)?;
    for _ in 0..reps {
        body()?;
    }
    Cuda::record_event(&stop, stream)?;
    Cuda::synchronize_event(&stop)?;
    Ok(Cuda::elapsed_ms(&start, &stop)? / reps as f32)
}

fn halves(n: usize, seed: u64) -> Vec<u16> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            // Uniform in about [-1, 1): sign, exponent 14 or 13, mantissa.
            let m = (s >> 20) as u16 & 0x3ff;
            let e = if s & 1 == 0 { 14u16 } else { 13 };
            ((s >> 40) as u16 & 0x8000) | (e << 10) | m
        })
        .collect()
}

fn run() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let rows: usize = args.first().map_or(Ok(2048), |s| s.parse())?;
    let depths: Vec<usize> = args
        .get(1)
        .map_or("0,32768,131072,524288", String::as_str)
        .split(',')
        .map(str::parse)
        .collect::<std::result::Result<_, _>>()?;
    let ctx = Cuda::open(0)?;
    let stream = Cuda::default_stream(&ctx);
    let k = MuseKernels::new(&ctx)?;
    let width = Q_HEADS * D;
    let q = Cuda::upload(&stream, &halves(rows * width, 7))?;
    let mut out = Cuda::alloc_zeros::<u16>(&stream, rows * width)?;
    let mut ws = Cuda::alloc_zeros::<f32>(&stream, prefill_workspace(rows, Q_HEADS))?;
    // `LLMCUDA_ATTN_RUNS` fixes the runs; unset, the launcher's choice.
    let fixed: Option<usize> = std::env::var("LLMCUDA_ATTN_RUNS")
        .ok()
        .and_then(|v| v.parse().ok());
    let runs_for = |rows: usize, depth: usize, shape: AttnShape| {
        fixed.unwrap_or_else(|| k.prefill_runs(rows, depth, shape))
    };
    let deepest = depths.iter().copied().max().unwrap_or(0) + rows;
    let kc = Cuda::upload(&stream, &halves(deepest * KV_HEADS * D, 11))?;
    let vc = Cuda::upload(&stream, &halves(deepest * KV_HEADS * D, 13))?;
    let kr = Cuda::upload(&stream, &halves(RING * KV_HEADS * D, 17))?;
    let vr = Cuda::upload(&stream, &halves(RING * KV_HEADS * D, 19))?;
    let scale = 1.0 / (D as f32).sqrt();
    let full = AttnShape {
        q_heads: Q_HEADS,
        kv_heads: KV_HEADS,
        window: 0,
        mask: -1,
        scale,
    };
    let sliding = AttnShape {
        window: WINDOW,
        mask: (RING - 1) as i32,
        ..full
    };
    for depth in depths {
        let mut best = [f32::INFINITY; 2];
        let picked = [runs_for(rows, depth, full), runs_for(rows, depth, sliding)];
        for _ in 0..3 {
            for (i, (shape, kk, vv)) in [(full, &kc, &vc), (sliding, &kr, &vr)].iter().enumerate() {
                let reps = if i == 0 && depth >= 131_072 { 3 } else { 10 };
                let (ka, va) = (Cuda::address(*kk, &stream), Cuda::address(*vv, &stream));
                let ms = measure(&ctx, &stream, reps, || {
                    // SAFETY: the linear caches hold `deepest >= depth +
                    // rows` positions; the rings are whole rings.
                    unsafe {
                        k.attn_prefill(
                            &stream,
                            &q,
                            ka,
                            va,
                            None,
                            Some(&mut out),
                            None,
                            (picked[i] > 1).then_some((&mut ws, picked[i])),
                            rows,
                            depth,
                            *shape,
                        )?
                    };
                    Ok(())
                })?;
                best[i] = best[i].min(ms);
            }
        }
        let keys = |visible: f64| 4.0 * (Q_HEADS * D) as f64 * rows as f64 * visible;
        let full_flops = keys(depth as f64 + (rows as f64 + 1.0) / 2.0);
        let slide_flops = keys((WINDOW as f64).min(depth as f64 + (rows as f64 + 1.0) / 2.0));
        info!(
            "depth {depth:7}  full {:9.3} ms ({:5.1} TFLOP/s, {} runs)  sliding {:7.3} ms ({:5.1} TFLOP/s, {} runs)",
            best[0],
            full_flops / (f64::from(best[0]) * 1e9),
            picked[0],
            best[1],
            slide_flops / (f64::from(best[1]) * 1e9),
            picked[1],
        );
    }
    Ok(())
}

fn main() {
    llmcuda_log::init_from_args();
    if let Err(e) = run() {
        error!("muse attention benchmark failed: {e}");
        std::process::exit(1);
    }
}
