//! Muse Glimmer's Q4_K products at decode widths: the `dp4a` GEMV (up to
//! eight rows) against the integer tensor-core product (up to sixteen), on
//! each of the model's matrix shapes, timed with CUDA events, best of three
//! rounds of ten.
//!
//! `bench_muse_mma [rows,...]`, default 1,2,3,4,8,16. Random weights with
//! small finite scales and random activations: what a product costs does
//! not depend on what it holds. Bandwidth is the matrix's bytes over the
//! time.

use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaStream};
use llmcuda_backend::{Backend, EventKind};
use llmcuda_cuda::Cuda;
use llmcuda_cuda::kernels::muse::{Act22, GEMV_MAX_ROWS, MMA_MAX_ROWS, MuseKernels};
use tracing::{error, info};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// `(name, output rows, k)` of every product a layer and the head run.
const SHAPES: [(&str, usize, usize); 5] = [
    ("qkvg", 8704, 6656),
    ("o", 6656, 4096),
    ("gate_up", 39936, 6656),
    ("down", 6656, 19968),
    ("head", 202_048, 6656),
];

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

/// Q4_K bytes of `blocks` superblocks: random codes and scales, and `d`
/// and `dmin` small finite halves.
fn q4k(blocks: usize, seed: u64) -> Vec<u8> {
    let mut s = seed | 1;
    let mut out = vec![0u8; blocks * 144];
    for chunk in out.as_chunks_mut::<8>().0 {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        chunk.copy_from_slice(&s.to_le_bytes());
    }
    for b in out.as_chunks_mut::<144>().0 {
        b[..4].copy_from_slice(&[0x00, 0x1c, 0x00, 0x18]);
    }
    out
}

fn run() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let widths: Vec<usize> = args
        .first()
        .map_or("1,2,3,4,8,16", String::as_str)
        .split(',')
        .map(str::parse)
        .collect::<std::result::Result<_, _>>()?;
    let ctx = Cuda::open(0)?;
    let stream = Cuda::default_stream(&ctx);
    let k = MuseKernels::new(&ctx)?;
    let widest = SHAPES.iter().map(|s| s.2).max().unwrap_or(0);
    let x: Vec<f32> = (0..MMA_MAX_ROWS * widest)
        .map(|i| ((i * 2_654_435_761) % 1000) as f32 / 500.0 - 1.0)
        .collect();
    let d_x = Cuda::upload(&stream, &x)?;
    let mut act = Act22::new(&stream, MMA_MAX_ROWS * widest)?;
    for (si, &(name, n_rows, kk)) in SHAPES.iter().enumerate() {
        let w = Cuda::upload(&stream, &q4k(n_rows * kk / 256, 0x9e37 + si as u64))?;
        let bytes = (n_rows * kk / 256 * 144) as f64;
        let mut y = Cuda::alloc_zeros::<f32>(&stream, MMA_MAX_ROWS * n_rows)?;
        for &rows in &widths {
            k.quantize(&stream, &d_x, &mut act, rows, kk)?;
            let mut best = [f32::INFINITY; 2];
            for _ in 0..3 {
                if rows <= GEMV_MAX_ROWS {
                    let ms = measure(&ctx, &stream, 10, || {
                        Ok(k.gemv(&stream, &w, &act, &mut y, rows, n_rows, kk)?)
                    })?;
                    best[0] = best[0].min(ms);
                }
                let ms = measure(&ctx, &stream, 10, || {
                    Ok(k.mma(&stream, &w, &act, &mut y, rows, n_rows, kk)?)
                })?;
                best[1] = best[1].min(ms);
            }
            let cell = |ms: f32| {
                if ms.is_finite() {
                    format!(
                        "{:8.1} us ({:5.0} GB/s)",
                        ms * 1e3,
                        bytes / (f64::from(ms) * 1e6)
                    )
                } else {
                    format!("{:>24}", "-")
                }
            };
            info!(
                "{name:8} {n_rows:6}x{kk:5} rows {rows:2}: gemv {}  mma {}",
                cell(best[0]),
                cell(best[1]),
            );
        }
    }
    Ok(())
}

fn main() {
    llmcuda_log::init_from_args();
    if let Err(e) = run() {
        error!("muse product benchmark failed: {e}");
        std::process::exit(1);
    }
}
