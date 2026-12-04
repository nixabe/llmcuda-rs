//! The parts of the fp16 weight-only GEMM that are about the CUDA backend
//! rather than about the kernel's contract: the opt-in cuBLASLt path, and the
//! launch planner at the reference card's SM count.
//!
//! The contract itself, which every backend's kernel is held to, is in
//! `hgemm_differential.rs`; the oracle here is that file's.
//!
//! SKIPS — reporting that it skipped — without a driver or a supported device.

use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use std::sync::Arc;

use cudarc::driver::CudaContext;
use llmcuda_cuda::device::{DeviceInfo, driver_available};
use llmcuda_cuda::kernels::hgemm::{HalfWeight, HgemmKernels};
use llmcuda_cuda::kernels::q8_repack::Q8Repack;
use llmcuda_kernels::f16::round_through_f16;
use llmcuda_kernels::quant::quantize_q8_0;
use llmcuda_kernels::rng::Xorshift64Star;

fn device() -> Option<Arc<CudaContext>> {
    if !driver_available() {
        println!("SKIPPED: no CUDA driver present");
        return None;
    }
    let ctx = match Cuda::open(0) {
        Ok(c) => c,
        Err(e) => {
            println!("SKIPPED: could not create a context on device 0: {e}");
            return None;
        }
    };
    let info = DeviceInfo::from_context(0, &ctx).expect("device properties readable");
    if !info.is_supported() {
        println!("SKIPPED: device 0 is below the sm_75 minimum");
        return None;
    }
    Some(ctx)
}

/// Q8_0 bytes for `rows x k` weights, plus the dequantized fp16-rounded copy
/// the oracle multiplies with.
fn q8_0_weights(rows: usize, k: usize, seed: u64) -> (Vec<u8>, Vec<f32>) {
    let mut rng = Xorshift64Star::new(seed);
    let mut bytes = Vec::with_capacity(rows * k / 32 * 34);
    let mut deq = Vec::with_capacity(rows * k);
    for r in 0..rows {
        for _ in 0..k / 32 {
            // Vary block magnitude by row so scales span several binades.
            let scale = 0.01 + (r % 7) as f32 * 0.03;
            let mut block = [0.0f32; 32];
            for v in &mut block {
                *v = rng.next_f32_range(-scale, scale);
            }
            let q = quantize_q8_0(&block);
            bytes.extend_from_slice(&q.d.to_bits().to_le_bytes());
            bytes.extend(q.qs.iter().map(|&v| v as u8));
            let d = q.d.to_f32();
            deq.extend(q.qs.iter().map(|&v| round_through_f16(f32::from(v) * d)));
        }
    }
    (bytes, deq)
}

#[test]
fn the_plan_splits_only_where_the_grid_underfills_the_card() {
    let Some(ctx) = device() else { return };
    let hg = HgemmKernels::new(&ctx).expect("fp16 GEMM kernels compile");
    // The 27B at a 512-token chunk on a 72-SM card: the 17,408-row FFN gate
    // fills the card unsplit; the 5,120-row down projection does not.
    let gate = hg.plan(512, 17_408, 5_120);
    let down = hg.plan(512, 5_120, 17_408);
    println!("gate {gate:?} down {down:?}");
    assert_eq!(gate.splits, 1);
    assert!(down.splits > 1);
    // A workspace sized by `workspace_elems` covers every width below it.
    let need = hg.workspace_elems(512, 5_120, 17_408);
    for t in 1..=512 {
        let p = hg.plan(t, 5_120, 17_408);
        assert!(
            p.splits == 1 || p.splits * t * 5_120 <= need,
            "t {t}: {p:?}"
        );
    }
}

/// The opt-in cuBLASLt path ([`HgemmKernels::enable_library`]) under the
/// same contract as the engine's own kernel: the same fp16 operands, an fp32
/// accumulation, an fp32 result.
///
/// Whole launches and launches cut into token chunks, at shapes ragged
/// against every tile, and two weights through one object so the copy made
/// for the first is not served for the second. An overwrite at the natural
/// stride is the only form the library path takes; the accumulate and
/// wide-stride forms fall back to `hg_q8_*`, and the accumulate fallback is
/// checked to add onto the library's result without making a copy.
#[test]
fn the_library_path_meets_the_same_rounding_contract() {
    let Some(ctx) = device() else { return };
    let stream = Cuda::default_stream(&ctx);
    let mma = Q8Repack::new(&ctx).expect("the Q8_0 repack loads");
    for chunk in [0usize, 100] {
        let mut hg = HgemmKernels::new(&ctx).expect("fp16 GEMM kernels compile");
        hg.enable_library(&stream, chunk).expect("cuBLASLt loads");
        let mut expected_bytes = 0;
        let cases = [
            (1usize, 8usize, 32usize),
            (37, 130, 96),
            (128, 128, 64),
            (300, 514, 1024),
            (513, 384, 320),
        ];
        for (case, &(tokens, rows, k)) in cases.iter().enumerate() {
            let seed = 900 + case as u64;
            let mut rng = Xorshift64Star::new(seed ^ 0x5eed);
            let x = rng.vec_f32(tokens * k, -3.0, 3.0);
            let xd = Cuda::upload(&stream, &x).unwrap();
            let mut xh = Cuda::alloc_zeros::<u16>(&stream, tokens * k).unwrap();
            hg.to_half(&stream, &xd, &mut xh, tokens * k).unwrap();
            let (bytes, deq) = q8_0_weights(rows, k, seed);
            let src = Cuda::upload(&stream, &bytes).unwrap();
            let mut wq = Cuda::alloc_zeros::<i8>(&stream, rows * k).unwrap();
            let mut ws = Cuda::alloc_zeros::<u16>(&stream, rows * k / 32).unwrap();
            mma.repack_q8_0_half(&stream, &src, &mut wq, &mut ws, rows * k)
                .unwrap();
            let w = HalfWeight::Q8_0 {
                q: &wq,
                scales: &ws,
            };
            let mut out = Cuda::alloc_zeros::<f32>(&stream, tokens * rows).unwrap();
            hg.gemm(
                &stream, w, &xh, &mut out, None, tokens, rows, k, rows, false,
            )
            .unwrap();
            let got = Cuda::download(&stream, &out).unwrap();
            expected_bytes += rows * k * 2;
            assert_eq!(
                hg.library_resident_bytes(),
                expected_bytes,
                "one fp16 copy a weight"
            );

            let (mut worst, mut magnitude) = (0.0f64, 0.0f64);
            for t in 0..tokens {
                for r in 0..rows {
                    let (mut s, mut m) = (0.0f64, 0.0f64);
                    for i in 0..k {
                        let p =
                            f64::from(round_through_f16(x[t * k + i])) * f64::from(deq[r * k + i]);
                        s += p;
                        m += p.abs();
                    }
                    magnitude = magnitude.max(m);
                    let g = got[t * rows + r];
                    assert!(g.is_finite());
                    worst = worst.max((f64::from(g) - s).abs());
                }
            }
            let bound = 2.0 * (k as f64) * magnitude * 2f64.powi(-24) + 1e-6;
            println!(
                "library chunk {chunk:3} tokens {tokens:4} rows {rows:5} k {k:5}: max_abs \
                 {worst:.3e} (bound {bound:.3e})"
            );
            assert!(worst <= bound, "max_abs {worst} exceeds {bound}");

            // The accumulate form is not the library's; it must still run,
            // through the engine's kernel, and add to what is there.
            let mut acc = Cuda::upload(&stream, &got).unwrap();
            hg.gemm(&stream, w, &xh, &mut acc, None, tokens, rows, k, rows, true)
                .unwrap();
            let doubled = Cuda::download(&stream, &acc).unwrap();
            for (d, g) in doubled.iter().zip(&got) {
                assert!(
                    (f64::from(*d) - 2.0 * f64::from(*g)).abs() <= 2.0 * bound,
                    "the accumulate fallback did not add onto the library's result"
                );
            }
            assert_eq!(
                hg.library_resident_bytes(),
                expected_bytes,
                "the fallback makes no copy"
            );
            // Keep the weights alive until the next iteration allocates, so
            // a reused address cannot alias an earlier copy within the test.
            std::mem::forget((wq, ws));
        }
    }
}
