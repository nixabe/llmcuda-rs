//! Muse Glimmer's four prefill projections, both ways the forward can
//! contract them (`muse::library`): the Q4_K tensor-core GEMM (`hgemm`), and
//! the matrix turned into binary16 (`MuseKernels::q4k_half`) then cuBLASLt's
//! fp16 GEMM into fp32 — the feed-forward's gate and up as their two
//! halves, through one scratch, as the forward runs them.
//!
//! Synthetic Q4_K weights at the model's shapes, CUDA events, each shape
//! alternating the arms over three rounds; the best round is reported, with
//! the library arm's conversion apart. Run it on an idle card after a moment
//! of load: this card's sustained clocks sit ~20% under its burst.
//!
//! `LLMCUDA_HGEMM_TOKENS` sets the comma-separated token counts (default
//! 256,512,1024,2048).

use llmcuda_backend::{Backend, DType, EventKind, Gemm, GemmOperand, GemmSpec};
use llmcuda_cuda::Cuda;
use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaStream};
use llmcuda_cuda::kernels::hgemm::{HalfWeight, HgemmKernels};
use llmcuda_cuda::kernels::muse::MuseKernels;
use tracing::{error, info};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// `(name, output rows, contraction, parts)`.
const SHAPES: [(&str, usize, usize, usize); 4] = [
    ("qkvg", 8704, 6656, 1),
    ("o", 6656, 4096, 1),
    ("gate_up", 39936, 6656, 2),
    ("down", 6656, 19968, 1),
];

fn measure(
    ctx: &Arc<CudaContext>,
    stream: &Arc<CudaStream>,
    mut body: impl FnMut() -> Result<()>,
) -> Result<f32> {
    for _ in 0..3 {
        body()?;
    }
    Cuda::synchronize(stream)?;
    let start = Cuda::new_event(ctx, EventKind::Timing)?;
    let stop = Cuda::new_event(ctx, EventKind::Timing)?;
    Cuda::record_event(&start, stream)?;
    for _ in 0..10 {
        body()?;
    }
    Cuda::record_event(&stop, stream)?;
    Cuda::synchronize_event(&stop)?;
    Ok(Cuda::elapsed_ms(&start, &stop)? / 10.0)
}

/// Q4_K bytes with fixed binary16 scales and random codes, scales and
/// minima.
fn q4k_bytes(rows: usize, k: usize) -> Vec<u8> {
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut bytes = Vec::with_capacity(rows * k / 256 * 144);
    for _ in 0..rows * k / 256 {
        bytes.extend_from_slice(&0x2000u16.to_le_bytes());
        bytes.extend_from_slice(&0x1c00u16.to_le_bytes());
        for _ in 0..140 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            bytes.push(state as u8);
        }
    }
    bytes
}

fn best(v: &[f32]) -> f32 {
    v.iter().cloned().fold(f32::INFINITY, f32::min)
}

fn run() -> Result<()> {
    let tokens: Vec<usize> = std::env::var("LLMCUDA_HGEMM_TOKENS")
        .ok()
        .map(|v| v.split(',').filter_map(|t| t.trim().parse().ok()).collect())
        .unwrap_or_else(|| vec![256, 512, 1024, 2048]);
    let ctx = Cuda::open(0)?;
    let stream = Cuda::default_stream(&ctx);
    let hg = HgemmKernels::new(&ctx)?;
    let muse = MuseKernels::new(&ctx)?;
    let mut lt = Cuda::gemm_library(&stream, 4 << 20)?;
    let max_t = *tokens.iter().max().unwrap_or(&2048);
    let scratch = SHAPES
        .iter()
        .map(|&(_, rows, k, parts)| rows / parts * k)
        .max()
        .unwrap_or(0);
    let mut w16 = Cuda::alloc_zeros::<u16>(&stream, scratch)?;
    let mut totals = vec![(0.0f32, 0.0f32); tokens.len()];
    for (name, rows, k, parts) in SHAPES {
        let part = rows / parts;
        let wb = Cuda::upload(&stream, &q4k_bytes(rows, k))?;
        let x: Vec<f32> = (0..max_t * k)
            .map(|i| ((i % 97) as f32 - 48.0) / 37.0)
            .collect();
        let xd = Cuda::upload(&stream, &x)?;
        let mut xh = Cuda::alloc_zeros::<u16>(&stream, max_t * k)?;
        hg.to_half(&stream, &xd, &mut xh, max_t * k)?;
        let mut workspace =
            Cuda::alloc_zeros::<f32>(&stream, hg.workspace_elems(max_t, rows, k).max(1))?;
        for (ti, &t) in tokens.iter().enumerate() {
            let mut out = Cuda::alloc_zeros::<f32>(&stream, t * rows)?;
            let spec = GemmSpec {
                m: part,
                n: t,
                k,
                a: GemmOperand::dense(DType::F16, true, k),
                b: GemmOperand::dense(DType::F16, false, k),
                c_dtype: DType::F32,
                c_leading_dim: rows,
                alpha: 1.0,
                beta: 0.0,
            };
            let plan = Cuda::gemm_plan(&lt, &spec)?;
            let (mut h, mut l, mut d) = (Vec::new(), Vec::new(), Vec::new());
            for _ in 0..3 {
                h.push(measure(&ctx, &stream, || {
                    hg.gemm(
                        &stream,
                        HalfWeight::Q4K { bytes: &wb },
                        &xh,
                        &mut out,
                        Some(&mut workspace),
                        t,
                        rows,
                        k,
                        rows,
                        false,
                    )?;
                    Ok(())
                })?);
                l.push(measure(&ctx, &stream, || {
                    for p in 0..parts {
                        muse.q4k_half(&stream, &wb, p * part, &mut w16, part, k)?;
                        let a = Cuda::address(&w16, &stream);
                        let b = Cuda::address(&xh, &stream);
                        let c = Cuda::address(&out, &stream).element::<f32>(p * part);
                        // SAFETY: `w16` holds `part * k` binary16, `xh`
                        // `max_t * k` and `out` `t * rows` floats, the
                        // layouts the plan was made for; all three outlive
                        // the measurement's synchronization.
                        unsafe { Cuda::gemm(&mut lt, &plan, &stream, a, b, c)? };
                    }
                    Ok(())
                })?);
                d.push(measure(&ctx, &stream, || {
                    for p in 0..parts {
                        muse.q4k_half(&stream, &wb, p * part, &mut w16, part, k)?;
                    }
                    Ok(())
                })?);
            }
            let tflops = |ms: f32| 2.0 * (t * rows * k) as f64 / (f64::from(ms) * 1e9);
            let gbs = |ms: f32| (rows * k) as f64 * (144.0 / 256.0 + 2.0) / (f64::from(ms) * 1e6);
            totals[ti].0 += best(&h);
            totals[ti].1 += best(&l);
            info!(
                "{name:8} t={t:5}  hgemm {:7.3} ms ({:5.1} TFLOP/s)  library {:7.3} ms ({:5.1}), of which binary16 {:6.3} ms ({:4.0} GB/s)  x{:.2}",
                best(&h),
                tflops(best(&h)),
                best(&l),
                tflops(best(&l)),
                best(&d),
                gbs(best(&d)),
                best(&h) / best(&l),
            );
        }
    }
    for (&t, (h, l)) in tokens.iter().zip(&totals) {
        info!(
            "a layer's four at t={t:5}: hgemm {h:7.3} ms, library {l:7.3} ms, x{:.2}",
            h / l
        );
    }
    Ok(())
}

fn main() {
    llmcuda_log::init_from_args();
    if let Err(e) = run() {
        error!("muse GEMM benchmark failed: {e}");
        std::process::exit(1);
    }
}
