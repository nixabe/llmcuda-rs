//! The DSpark drafter's glue kernels against their CPU references
//! (`llmcuda_kernels::dspark`): the mix of the target's hidden-state taps,
//! the assembly of the recurrent head's input, its gate step, and the
//! biased, soft-capped pick of a token.
//!
//! The mix and the gate are a handful of fp32 operations a row, so they
//! are held to rounding of those; the joint assembly copies and must be
//! exact; the pick is an index and must be equal, ties included.
//!
//! This covers the kernels only. That the drafter built from them drafts
//! what llama.cpp's does is not something a kernel test can show.
//!
//! SKIPS — reporting that it skipped — without a driver or a supported device.

// The engine these tests drive is the `cuda` feature.
#![cfg(feature = "cuda")]

use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use std::sync::Arc;

use cudarc::driver::CudaContext;
use llmcuda_cuda::device::{DeviceInfo, driver_available};
use llmcuda_cuda::kernels::dspark::DSparkKernels;
use llmcuda_kernels::dspark;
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

fn floats(rng: &mut Xorshift64Star, n: usize, scale: f32) -> Vec<f32> {
    rng.vec_f32(n, -scale, scale)
}

fn max_abs(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

#[test]
fn the_tap_mix_matches_the_reference_on_any_row_range() {
    let Some(ctx) = device() else { return };
    let stream = Cuda::default_stream(&ctx);
    let kernels = DSparkKernels::new(&ctx).expect("kernels compile");
    let mut rng = Xorshift64Star::new(0x05ba_4c01);
    let (taps, plane_rows, n) = (4usize, 11usize, 2304usize);
    let planes = floats(&mut rng, taps * plane_rows * n, 8.0);
    let mix = floats(&mut rng, taps, 1.5);
    let d_planes = Cuda::upload(&stream, &planes).unwrap();
    let d_mix = Cuda::upload(&stream, &mix).unwrap();
    for (row0, rows) in [(0usize, plane_rows), (3, 5), (10, 1)] {
        let mut out = Cuda::alloc_zeros::<f32>(&stream, rows * n).unwrap();
        kernels
            .ctx_mix(
                &stream, &d_planes, &d_mix, &mut out, plane_rows, n, row0, rows,
            )
            .expect("the mix launches");
        let got = Cuda::download(&stream, &out).unwrap();
        let views: Vec<&[f32]> = (0..taps)
            .map(|t| &planes[(t * plane_rows + row0) * n..][..rows * n])
            .collect();
        let want = dspark::ctx_mix(&views, &mix);
        let err = max_abs(&got, &want);
        println!("mix rows {row0}..{}: max_abs {err:.3e}", row0 + rows);
        // Four products of magnitude <= 12 summed: a few ulps of 48.
        assert!(err <= 2e-5, "tap mix off by {err}");
    }
    // A row range past the planes is refused, not read.
    let mut out = Cuda::alloc_zeros::<f32>(&stream, 2 * n).unwrap();
    assert!(
        kernels
            .ctx_mix(&stream, &d_planes, &d_mix, &mut out, plane_rows, n, 10, 2)
            .is_err()
    );
}

#[test]
fn the_recurrent_step_matches_the_reference() {
    let Some(ctx) = device() else { return };
    let stream = Cuda::default_stream(&ctx);
    let kernels = DSparkKernels::new(&ctx).expect("kernels compile");
    let mut rng = Xorshift64Star::new(0x05ba_4c02);
    let (rank, n, vocab) = (256usize, 2304usize, 37usize);

    // bf16 rows: the high halves of random floats.
    let w1_f: Vec<f32> = floats(&mut rng, vocab * rank, 2.0);
    let w1: Vec<u16> = w1_f.iter().map(|x| (x.to_bits() >> 16) as u16).collect();
    let state = floats(&mut rng, rank, 1.0);
    let hidden = floats(&mut rng, n, 6.0);
    let f_rnn = floats(&mut rng, n, 6.0);
    let d_w1 = Cuda::upload(&stream, &w1).unwrap();
    let d_state = Cuda::upload(&stream, &state).unwrap();
    let d_hidden = Cuda::upload(&stream, &hidden).unwrap();
    let d_f_rnn = Cuda::upload(&stream, &f_rnn).unwrap();
    for prev in [0usize, 17, vocab - 1] {
        let d_prev = Cuda::upload(&stream, &[prev as i32]).unwrap();
        let mut joint = Cuda::alloc_zeros::<f32>(&stream, 2 * rank + 2 * n).unwrap();
        kernels
            .joint(
                &stream, &d_state, &d_w1, &d_prev, &d_hidden, &d_f_rnn, &mut joint, rank, n,
            )
            .expect("the joint launches");
        let got = Cuda::download(&stream, &joint).unwrap();
        let row: Vec<f32> = w1[prev * rank..][..rank]
            .iter()
            .map(|b| f32::from_bits(u32::from(*b) << 16))
            .collect();
        let want = dspark::joint_input(&state, &row, &hidden, &f_rnn);
        assert_eq!(got, want, "the joint input of token {prev} is a copy");
    }

    // The gate step, from logits wide enough to saturate both ways.
    let projected = floats(&mut rng, 3 * rank, 9.0);
    let bias = floats(&mut rng, 3 * rank, 1.0);
    let d_projected = Cuda::upload(&stream, &projected).unwrap();
    let d_bias = Cuda::upload(&stream, &bias).unwrap();
    let mut d_state = Cuda::upload(&stream, &state).unwrap();
    let mut d_markov = Cuda::alloc_zeros::<f32>(&stream, rank).unwrap();
    kernels
        .gate(
            &stream,
            &d_projected,
            &d_bias,
            &mut d_state,
            &mut d_markov,
            rank,
        )
        .expect("the gate launches");
    let summed: Vec<f32> = projected.iter().zip(&bias).map(|(a, b)| a + b).collect();
    let mut want_state = state.clone();
    let want_markov = dspark::gate(&summed, &mut want_state);
    let (state_err, markov_err) = (
        max_abs(&Cuda::download(&stream, &d_state).unwrap(), &want_state),
        max_abs(&Cuda::download(&stream, &d_markov).unwrap(), &want_markov),
    );
    println!("gate: state max_abs {state_err:.3e}, markov max_abs {markov_err:.3e}");
    // Values in [-1, 1] from the device's and the host's expf and tanhf.
    assert!(state_err <= 4e-6, "state off by {state_err}");
    assert!(markov_err <= 4e-6, "markov vector off by {markov_err}");
}

/// Base logits, Markov bias, static bias, cap, and what the case is.
type Case = (Vec<f32>, Vec<f32>, Vec<f32>, f32, &'static str);

#[test]
fn the_pick_is_the_reference_token_ties_and_cap_included() {
    let Some(ctx) = device() else { return };
    let stream = Cuda::default_stream(&ctx);
    let kernels = DSparkKernels::new(&ctx).expect("kernels compile");
    let mut rng = Xorshift64Star::new(0x05ba_4c03);
    // A real vocabulary's width, not a multiple of the block.
    let vocab = 200_058usize;
    let mut cases: Vec<Case> = Vec::new();
    for cap in [30.0f32, 0.0] {
        cases.push((
            floats(&mut rng, vocab, 20.0),
            floats(&mut rng, vocab, 5.0),
            floats(&mut rng, vocab, 1.0),
            cap,
            "random",
        ));
    }
    // The winner in the last element, and in the first.
    for at in [vocab - 1, 0] {
        let mut base = floats(&mut rng, vocab, 1.0);
        base[at] = 50.0;
        cases.push((base, vec![0.0; vocab], vec![0.0; vocab], 30.0, "edge"));
    }
    // Equal sums: the lowest id, wherever the equals sit.
    let mut base = vec![-1.0f32; vocab];
    for at in [150_001usize, 7_777, 199_000] {
        base[at] = 3.0;
    }
    cases.push((base, vec![0.0; vocab], vec![0.0; vocab], 30.0, "ties"));
    // Sums the cap saturates to one value: the lowest id of those.
    let mut base = vec![0.0f32; vocab];
    base[90_000] = 2e4;
    base[4_242] = 1e4;
    cases.push((base, vec![0.0; vocab], vec![0.0; vocab], 30.0, "saturated"));
    // The bias decides.
    let mut bias = vec![0.0f32; vocab];
    bias[123_456] = 4.0;
    let mut b = vec![0.0f32; vocab];
    b[65_432] = 4.5;
    cases.push((vec![0.0; vocab], bias, b, 30.0, "biases"));

    for (base, bias, b, cap, what) in &cases {
        let d_base = Cuda::upload(&stream, base).unwrap();
        let d_bias = Cuda::upload(&stream, bias).unwrap();
        let d_b = Cuda::upload(&stream, b).unwrap();
        let mut out = Cuda::alloc_zeros::<i32>(&stream, 1).unwrap();
        kernels
            .pick(&stream, &d_base, &d_bias, &d_b, vocab, *cap, &mut out)
            .expect("the pick launches");
        let got = Cuda::download(&stream, &out).unwrap()[0] as usize;
        let want = dspark::pick(base, bias, b, *cap);
        println!("pick ({what}, cap {cap}): {got} vs {want}");
        assert_eq!(got, want, "{what} with cap {cap}");
    }
}
