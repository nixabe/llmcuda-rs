//! The fp16 GEMM on device 0 at `inkling2_loop`'s dense prefill shapes, by
//! plan, against the wave matrix multiply's ceiling (`hip_wmma`).
//!
//! ```sh
//! cargo run --release -p llmcuda-hip --bin hip_hgemm
//! ```
//!
//! Split Q8_0 weights of arbitrary bytes, row-major and in records, one
//! launch a measurement, the two alternating and cycled over several
//! copies of the weight so that no launch finds the one before it in the
//! cache. Device events; the best of `LLMCUDA_PROBE_REPS` (default 12). `LLMCUDA_HGEMM_TOKENS` sets the
//! comma-separated pass widths (default 256,1024).

use std::process::ExitCode;

use llmcuda_backend::{Backend, EventKind};
use llmcuda_hip::Hip;
use llmcuda_hip::kernels::hgemm::{HalfWeight, HgemmKernels, HgemmPlan, q8_records};
use tracing::{error, info};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// `(name, output rows, contraction)`.
const SHAPES: [(&str, usize, usize); 6] = [
    ("projection pack", 8_608, 2_304),
    ("q, gate", 3_072, 2_304),
    ("k, v", 1_024, 2_304),
    ("rel", 384, 2_304),
    ("sink", 24, 2_304),
    ("output projection", 2_304, 3_072),
];
const COPIES: usize = 4;

fn run() -> Result<()> {
    let device = Hip::open(0)?;
    let stream = Hip::new_stream(&device)?;
    let kernels = HgemmKernels::new(&device)?;
    let reps: usize = std::env::var("LLMCUDA_PROBE_REPS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(12);
    let widths: Vec<usize> = std::env::var("LLMCUDA_HGEMM_TOKENS")
        .ok()
        .map(|v| v.split(',').filter_map(|t| t.parse().ok()).collect())
        .unwrap_or_else(|| vec![256, 1024]);

    info!(
        "  shape               tokens  plan         row-major ms   records ms   T MAC/s (records)"
    );
    for (name, rows, k) in SHAPES {
        let host_q: Vec<i8> = (0..rows * k)
            .map(|i| ((i * 37 + i / k) % 255) as i8)
            .collect();
        // 2^-6 as binary16: any finite scale does.
        let host_s = vec![0x2400u16; rows * k / 32];
        let (rec_q, rec_s) = q8_records(&host_q, &host_s, rows, k);
        let mut weights = Vec::new();
        for _ in 0..COPIES {
            weights.push((
                Hip::upload(&stream, &host_q)?,
                Hip::upload(&stream, &host_s)?,
                Hip::upload(&stream, &rec_q)?,
                Hip::upload(&stream, &rec_s)?,
            ));
        }
        for &tokens in &widths {
            let host_x: Vec<u16> = (0..tokens * k).map(|i| 0x3000 + (i % 977) as u16).collect();
            let x = Hip::upload(&stream, &host_x)?;
            let mut out = Hip::alloc_zeros::<f32>(&stream, tokens * rows)?;
            let auto = kernels.plan(tokens, rows, k);
            let mut ws = Hip::alloc_zeros::<f32>(&stream, (4 * tokens * rows).max(1))?;
            let mut plans = vec![("auto", auto)];
            for wide in [false, true] {
                for splits in [1usize, 2, 3, 4] {
                    let plan = HgemmPlan { wide, splits };
                    if plan != auto && (splits == 1 || (k / 32).is_multiple_of(8)) {
                        plans.push((if wide { "wide" } else { "narrow" }, plan));
                    }
                }
            }
            for (label, plan) in plans {
                let mut best = [f32::MAX; 2];
                for rep in 0..reps + 2 {
                    let (q, s, rq, rs) = &weights[rep % COPIES];
                    for (form, w) in [
                        HalfWeight::Q8_0 { q, scales: s },
                        HalfWeight::Q8Records { q: rq, scales: rs },
                    ]
                    .into_iter()
                    .enumerate()
                    {
                        let start = Hip::new_event(&device, EventKind::Timing)?;
                        let stop = Hip::new_event(&device, EventKind::Timing)?;
                        Hip::record_event(&start, &stream)?;
                        kernels.gemm_with_plan(
                            &stream,
                            w,
                            &x,
                            &mut out,
                            Some(&mut ws),
                            tokens,
                            rows,
                            k,
                            rows,
                            false,
                            plan,
                        )?;
                        Hip::record_event(&stop, &stream)?;
                        Hip::synchronize_event(&stop)?;
                        if rep >= 2 {
                            best[form] = best[form].min(Hip::elapsed_ms(&start, &stop)?);
                        }
                    }
                }
                let macs = (tokens * rows * k) as f64;
                info!(
                    "  {name:<18} {tokens:>6}  {label:<6} {}x{}  {:>11.3}  {:>11.3}  {:>7.1}",
                    if plan.wide { 256 } else { 128 },
                    plan.splits,
                    best[0],
                    best[1],
                    macs / (best[1] as f64 * 1e-3) / 1e12
                );
            }
        }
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
