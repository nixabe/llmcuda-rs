//! The DFlash2 drafter's glue kernels against their CPU references
//! (`llmcuda_kernels::dflash2`): the dynamic convolution around a
//! sublayer, and the head's largest candidates a row.
//!
//! The convolution is two multiply-adds a channel and is held to rounding
//! of those; the candidates are indices and copied values and must be
//! equal, order and ties included.
//!
//! This covers the kernels only. That the drafter built from them drafts
//! what llama.cpp's does is not something a kernel test can show.
//!
//! SKIPS — reporting that it skipped — without a driver or a supported device.

use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use std::sync::Arc;

use cudarc::driver::CudaContext;
use llmcuda_cuda::device::{DeviceInfo, driver_available};
use llmcuda_cuda::kernels::dflash2::Dflash2Kernels;
use llmcuda_kernels::dflash2;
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

#[test]
fn the_convolution_matches_the_reference_on_both_sides() {
    let Some(ctx) = device() else { return };
    let stream = Cuda::default_stream(&ctx);
    let kernels = Dflash2Kernels::new(&ctx).expect("kernels compile");
    let mut rng = Xorshift64Star::new(0x0df1_a5b2);
    // The shipped drafter's shape, and a block shorter than its buffers.
    let (n, group) = (2048usize, 16usize);
    let base = rng.vec_f32(4 * n, -1.0, 1.0);
    let d_base = Cuda::upload(&stream, &base).unwrap();
    for rows in [8usize, 4, 1] {
        let x = rng.vec_f32(8 * n, -6.0, 6.0);
        let dynamic = rng.vec_f32(8 * 4 * (n / group), -1.0, 1.0);
        let d_x = Cuda::upload(&stream, &x).unwrap();
        let d_dynamic = Cuda::upload(&stream, &dynamic).unwrap();
        for side in 0..2 {
            let mut out = Cuda::alloc_zeros::<f32>(&stream, 8 * n).unwrap();
            kernels
                .conv(
                    &stream, &d_x, &d_dynamic, &d_base, &mut out, rows, n, group, side,
                )
                .expect("the convolution launches");
            let got = Cuda::download(&stream, &out).unwrap();
            let want = dflash2::conv(
                &x[..rows * n],
                &dynamic[..rows * 4 * (n / group)],
                &base,
                rows,
                n,
                group,
                side,
            );
            let err = got[..rows * n]
                .iter()
                .zip(&want)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f32::max);
            // Two products of magnitudes up to 2 x 6, summed.
            assert!(err <= 1e-5, "rows {rows} side {side}: max abs {err}");
            assert!(
                got[rows * n..].iter().all(|v| *v == 0.0),
                "rows {rows} side {side}: wrote past its rows"
            );
        }
    }
}

#[test]
fn the_candidates_are_the_reference_s_in_order_ties_included() {
    let Some(ctx) = device() else { return };
    let stream = Cuda::default_stream(&ctx);
    let kernels = Dflash2Kernels::new(&ctx).expect("kernels compile");
    let mut rng = Xorshift64Star::new(0x0df1_a5b3);
    let (rows, vocab, k) = (7usize, 248_320usize, 16usize);
    let mut logits = rng.vec_f32(rows * vocab, -20.0, 20.0);
    // Ties: the largest value of a row three times over, far apart, and a
    // run of equals below it.
    for (row, at) in [(1usize, [5usize, 100_003, 248_319]), (4, [0, 1, 131_072])] {
        for i in at {
            logits[row * vocab + i] = 25.0;
        }
        for i in 2000..2010 {
            logits[row * vocab + i] = 24.5;
        }
    }
    let d_logits = Cuda::upload(&stream, &logits).unwrap();
    for (rows, k) in [(rows, k), (3, 1), (1, 64)] {
        let mut ids = Cuda::alloc_zeros::<i32>(&stream, rows * k).unwrap();
        let mut values = Cuda::alloc_zeros::<f32>(&stream, rows * k).unwrap();
        kernels
            .top_k(&stream, &d_logits, rows, vocab, k, &mut ids, &mut values)
            .expect("the pick launches");
        let ids = Cuda::download(&stream, &ids).unwrap();
        let values = Cuda::download(&stream, &values).unwrap();
        for row in 0..rows {
            let want = dflash2::top_k(&logits[row * vocab..][..vocab], k);
            let got: Vec<(u32, f32)> = (0..k)
                .map(|a| (ids[row * k + a] as u32, values[row * k + a]))
                .collect();
            assert_eq!(got, want, "row {row} of {rows}, {k} candidates");
        }
    }
}
