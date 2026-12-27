//! Differential test: `moe_low`, the routed experts in low-bit formats,
//! against the scalar reference (`llmcuda_kernels::moe::low`) over the same
//! file bytes, dequantized.
//!
//! The stacks are random bytes: every bit pattern of these formats is a
//! weight, so random ones reach every codebook entry, sign and scale, where
//! a quantizer would favour some. The real file's are in
//! `moe_low_real.rs`.
//!
//! Two gates, one a path. Up to `NARROW_TOKENS` rows the kernels contract
//! integers of 22 bits and are held as `moe_kq`'s narrow kernels are, to an
//! fp32 bound. Past it they are binary16: weights, input and the activation
//! are each rounded to eleven bits.
//!
//! SKIPS — reporting that it skipped — without a driver or a supported
//! device.

mod moe_low;

use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_cuda::kernels::moe::{
    ExpertQuant, MoeGeometry, MoeKernels, QuantTensor, to_device_layout,
};
use llmcuda_cuda::kernels::moe_low::{
    LowActivation, LowBuffers, LowExperts, LowFormat, LowFormats, LowShape, NARROW_TOKENS,
    PASS_TOKENS,
};
use llmcuda_cuda::kernels::nemo::NemoKernels;
use llmcuda_kernels::compare::{Tolerance, assert_matches, compare};
use llmcuda_kernels::moe::gemm::expert_mlp;
use llmcuda_kernels::rng::Xorshift64Star;
use moe_low::{FileLayer, Route, device, inputs, run};

/// Bounds on the error as a part of the output's largest magnitude, and on
/// the cosine.
///
/// The narrow path's is what fp32 summation leaves
/// (`the_narrow_path_loses_no_more_than_a_scalar_fp32_sum`), the wide one's
/// three roundings to binary16 between input and output.
const NARROW: (f32, f32) = (3e-6, 1.0 - 1e-7);
const WIDE: (f32, f32) = (2e-3, 1.0 - 1e-6);

/// The bound over the scale of `want`. Relative error is not gated: outputs
/// near zero are sums that cancel.
fn gate((max_abs, cosine): (f32, f32), want: &[f32]) -> Tolerance {
    let peak = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    Tolerance {
        max_abs_error: max_abs * peak,
        max_rel_error: f32::INFINITY,
        min_cosine_similarity: cosine,
        allow_non_finite: false,
    }
}

fn path(tokens: usize) -> (&'static str, (f32, f32)) {
    if tokens <= NARROW_TOKENS {
        ("narrow", NARROW)
    } else {
        ("wide", WIDE)
    }
}

/// Prints the comparison, then holds it to the gate.
fn hold(label: &str, got: &[f32], want: &[f32], bound: (f32, f32)) {
    let gate = gate(bound, want);
    println!(
        "{label}: {} of {:.1e}",
        compare(got, want),
        gate.max_abs_error
    );
    assert_matches(got, want, &gate);
}

const CLAMP: LowActivation = LowActivation::SwigluClamp { limit: 10.0 };

fn gated(gate: LowFormat, up: LowFormat, down: LowFormat) -> LowFormats {
    LowFormats {
        gate: Some(gate),
        up,
        down,
    }
}

fn ungated(up: LowFormat, down: LowFormat) -> LowFormats {
    LowFormats {
        gate: None,
        up,
        down,
    }
}

/// Runs `layers` of one shape at each width against the reference.
fn check(shape: LowShape, activation: LowActivation, layers: &[LowFormats], widths: &[usize]) {
    let Some((ctx, stream)) = device() else {
        return;
    };
    let experts = LowExperts::new(&ctx, &stream, shape, activation, layers).expect("kernels");
    let widest = *widths.iter().max().expect("a width");
    let mut buffers = experts.buffers(&stream, widest).expect("buffers");
    for (i, &formats) in layers.iter().enumerate() {
        let layer = FileLayer::random(shape, activation, formats, 0x10 + i as u64);
        let weights = layer.weights();
        let uploaded = layer.upload(&stream, &shape, 0);
        for &tokens in widths {
            let x = inputs(tokens, shape.hidden, 0xAC17 + tokens as u64);
            let route = Route::random(tokens, &shape, 0x0F17 + tokens as u64);
            let want = layer.reference(&weights, &x, &route);
            let got = run(&stream, &experts, &mut buffers, &uploaded, &x, &route);
            let (path, bound) = path(tokens);
            hold(
                &format!("{formats:?} T={tokens} {path}"),
                &got,
                &want,
                bound,
            );
        }
    }
}

const WIDTHS: [usize; 9] = [1, 2, 3, 5, 8, 16, 64, 512, 2048];

const SMALL: LowShape = LowShape {
    hidden: 512,
    intermediate: 768,
    output: 256,
    num_experts: 20,
    top_k: 4,
};

// Every format is in one of these, and a test has few enough for its
// kernels to compile in seconds, which a shared card is held for.
const IQ2: [LowFormat; 2] = [LowFormat::Iq2Xxs, LowFormat::Iq2S];
const IQ3: [LowFormat; 2] = [LowFormat::Iq3Xxs, LowFormat::Iq3S];
const FOUR_BITS: [LowFormat; 2] = [LowFormat::Iq4Xs, LowFormat::Q4K];
const MXFP4: [LowFormat; 1] = [LowFormat::Mxfp4];
const Q6: [LowFormat; 1] = [LowFormat::Q6K];

fn clamped_swiglu<const N: usize>(formats: [LowFormat; N]) {
    check(SMALL, CLAMP, &formats.map(|f| gated(f, f, f)), &WIDTHS);
}

fn squared_relu<const N: usize>(formats: [LowFormat; N]) {
    let shape = LowShape {
        hidden: 768,
        intermediate: 1024,
        output: 768,
        ..SMALL
    };
    let layers = formats.map(|f| ungated(f, f));
    check(shape, LowActivation::ReluSquared, &layers, &WIDTHS);
}

#[test]
fn iq2_under_the_clamped_swiglu() {
    clamped_swiglu(IQ2);
}

#[test]
fn iq3_under_the_clamped_swiglu() {
    clamped_swiglu(IQ3);
}

#[test]
fn four_bits_under_the_clamped_swiglu() {
    clamped_swiglu(FOUR_BITS);
}

#[test]
fn iq2_under_the_squared_relu() {
    squared_relu(IQ2);
}

#[test]
fn iq3_under_the_squared_relu() {
    squared_relu(IQ3);
}

#[test]
fn four_bits_under_the_squared_relu() {
    squared_relu(FOUR_BITS);
}

#[test]
fn mxfp4_under_either_activation() {
    clamped_swiglu(MXFP4);
    squared_relu(MXFP4);
}

#[test]
fn q6_k_under_either_activation() {
    clamped_swiglu(Q6);
    squared_relu(Q6);
}

/// The layers `Hy4.1-flash-IQ3_S.gguf` has.
#[test]
fn a_format_a_matrix_as_the_file_mixes_them() {
    use LowFormat::{Iq2S, Iq2Xxs, Iq3S, Iq3Xxs, Iq4Xs};
    let layers = [
        gated(Iq3S, Iq3S, Iq4Xs),
        gated(Iq2S, Iq2S, Iq3S),
        gated(Iq2Xxs, Iq2Xxs, Iq3Xxs),
        gated(Iq3Xxs, Iq3Xxs, Iq3S),
        gated(Iq2S, Iq2S, Iq3Xxs),
        gated(Iq2S, Iq3Xxs, Iq3S),
        // And two of unlike index widths, either way round.
        gated(Iq4Xs, Iq2Xxs, Iq2S),
        gated(LowFormat::Q4K, Iq3S, Iq2Xxs),
    ];
    check(SMALL, CLAMP, &layers, &[1, 3, 64]);
}

#[test]
fn at_the_first_models_widths() {
    let shape = LowShape {
        hidden: 1536,
        intermediate: 1536,
        output: 1536,
        num_experts: 24,
        top_k: 16,
    };
    use LowFormat::{Iq2S, Iq3S, Iq3Xxs, Iq4Xs};
    let layers = [gated(Iq2S, Iq3Xxs, Iq3S), gated(Iq3S, Iq3S, Iq4Xs)];
    check(shape, CLAMP, &layers, &[1, 3, 17, 128]);
}

#[test]
fn at_the_second_models_widths() {
    let shape = LowShape {
        hidden: 768,
        intermediate: 4096,
        output: 768,
        num_experts: 24,
        top_k: 10,
    };
    use LowFormat::{Iq2Xxs, Iq3S, Q4K, Q6K};
    let layers = [ungated(Iq2Xxs, Iq3S), ungated(Iq3S, Iq3S)];
    // NemoChonk's activation, which saturates.
    let bent = LowActivation::TanhReluSquared { limit: 16.0 };
    check(shape, bent, &layers, &[1, 3, 17, 128]);
    // Those of its Q4_K_M file.
    let layers = [ungated(Q4K, Q4K), ungated(Q4K, Q6K)];
    check(shape, bent, &layers, &[1, 2, 3, 4, 17, 128, 2048]);
}

/// The bend is no rounding: a kernel without it would miss the reference by
/// far more than the bounds here allow.
#[test]
fn the_bent_relu_is_not_the_plain_one() {
    let shape = LowShape {
        hidden: 768,
        intermediate: 1024,
        output: 768,
        ..SMALL
    };
    let formats = ungated(LowFormat::Iq3S, LowFormat::Iq3S);
    let bent = LowActivation::TanhReluSquared { limit: 16.0 };
    let [bent, plain] = [bent, LowActivation::ReluSquared].map(|activation| {
        let layer = FileLayer::random(shape, activation, formats, 0x51);
        let x = inputs(4, shape.hidden, 0xAC17);
        layer.reference(&layer.weights(), &x, &Route::random(4, &shape, 0x0F17))
    });
    let peak = bent.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let apart = bent.iter().zip(&plain).map(|(a, b)| (a - b).abs());
    assert!(apart.fold(0.0, f32::max) > 0.05 * peak);
}

/// The parts of the width on several cards sum to the layer on one.
#[test]
fn the_shares_of_the_width_sum_to_the_whole() {
    let Some((ctx, stream)) = device() else {
        return;
    };
    use LowFormat::{Iq2S, Iq2Xxs, Iq3S, Iq3Xxs};
    let hy = LowShape {
        hidden: 1536,
        intermediate: 1536,
        output: 1536,
        num_experts: 20,
        top_k: 8,
    };
    let nemo = LowShape {
        hidden: 768,
        intermediate: 4096,
        output: 768,
        ..hy
    };
    for (shape, activation, formats, parts) in [
        (hy, CLAMP, gated(Iq2S, Iq3Xxs, Iq3S), 2),
        (hy, CLAMP, gated(Iq2S, Iq3Xxs, Iq3S), 3),
        (nemo, LowActivation::ReluSquared, ungated(Iq2Xxs, Iq3S), 2),
    ] {
        let layer = FileLayer::random(shape, activation, formats, 0x5A);
        let reference = layer.weights();
        let outputs = |parts: usize, x: &[f32], route: &Route| -> Vec<f32> {
            let share = LowShape {
                intermediate: shape.intermediate / parts,
                ..shape
            };
            let experts =
                LowExperts::new(&ctx, &stream, share, activation, &[formats]).expect("kernels");
            let tokens = x.len() / shape.hidden;
            let mut buffers = experts.buffers(&stream, tokens).expect("buffers");
            let mut sum = vec![0.0f32; tokens * shape.output];
            for part in 0..parts {
                let uploaded = layer.upload(&stream, &share, part * share.intermediate);
                let got = run(&stream, &experts, &mut buffers, &uploaded, x, route);
                sum.iter_mut().zip(got).for_each(|(s, v)| *s += v);
            }
            sum
        };
        for tokens in [1, 5, 64] {
            let x = inputs(tokens, shape.hidden, 0x77);
            let route = Route::random(tokens, &shape, 0x78);
            let whole = outputs(1, &x, &route);
            let sum = outputs(parts, &x, &route);
            let (path, bound) = path(tokens);
            let label = format!("{parts} shares, {activation:?} T={tokens} {path}");
            // A row's shares see the same input and weights rounded the same
            // way, so the shares differ from the whole by summation alone,
            // on the binary16 path too.
            let summation = (1e-5, NARROW.1);
            hold(&format!("{label}, to the whole"), &sum, &whole, summation);
            let want = layer.reference(&reference, &x, &route);
            hold(&label, &sum, &want, bound);
        }
    }
}

/// A memory plan made from `bytes_for` is what the card then holds.
#[test]
fn the_planned_bytes_are_the_allocated_ones() {
    let Some((ctx, stream)) = device() else {
        return;
    };
    let formats = ungated(LowFormat::Iq3S, LowFormat::Iq3S);
    let shape = LowShape {
        hidden: 768,
        intermediate: 2048,
        output: 768,
        num_experts: 512,
        top_k: 10,
    };
    let relu = LowActivation::ReluSquared;
    let experts = LowExperts::new(&ctx, &stream, shape, relu, &[formats]).expect("kernels");
    for tokens in [
        1,
        3,
        NARROW_TOKENS,
        NARROW_TOKENS + 1,
        700,
        PASS_TOKENS,
        4096,
    ] {
        let planned = LowBuffers::bytes_for(&shape, tokens).expect("a plan");
        let held = experts.buffers(&stream, tokens).expect("buffers").bytes();
        assert_eq!(planned, held, "at {tokens} tokens");
    }
    assert!(LowBuffers::bytes_for(&shape, 0).is_err());
}

/// A drafted token is verified, and a batched one decoded, in the bits it
/// has alone.
#[test]
fn a_tokens_bits_do_not_depend_on_the_batch() {
    let Some((ctx, stream)) = device() else {
        return;
    };
    let formats = gated(LowFormat::Iq2S, LowFormat::Iq3Xxs, LowFormat::Iq3S);
    let experts = LowExperts::new(&ctx, &stream, SMALL, CLAMP, &[formats]).expect("kernels");
    let mut buffers = experts.buffers(&stream, 300).expect("buffers");
    let layer = FileLayer::random(SMALL, CLAMP, formats, 0x31).upload(&stream, &SMALL, 0);
    let (k, top_k, n) = (SMALL.hidden, SMALL.top_k, SMALL.output);

    let x = inputs(NARROW_TOKENS, k, 1);
    let route = Route::random(NARROW_TOKENS, &SMALL, 2);
    let batch = run(&stream, &experts, &mut buffers, &layer, &x, &route);
    for width in [1usize, 3, 8] {
        for (part, rows) in batch.chunks(width * n).enumerate() {
            let t = part * width;
            let to = (t + width).min(NARROW_TOKENS);
            let alone = Route {
                ids: route.ids[t * top_k..to * top_k].to_vec(),
                weights: route.weights[t * top_k..to * top_k].to_vec(),
            };
            let got = run(
                &stream,
                &experts,
                &mut buffers,
                &layer,
                &x[t * k..to * k],
                &alone,
            );
            assert_eq!(
                got, rows,
                "rows {t}..{to} of {NARROW_TOKENS} at a width of {width}"
            );
        }
    }

    // The wide path deals an expert's pairs to slots in a race; nothing may
    // show it.
    let x = inputs(300, k, 3);
    let route = Route::random(300, &SMALL, 4);
    let first = run(&stream, &experts, &mut buffers, &layer, &x, &route);
    for _ in 0..4 {
        let again = run(&stream, &experts, &mut buffers, &layer, &x, &route);
        assert_eq!(first, again, "the same wide pass twice");
    }
}

/// What the rows of a pass have in common, and the four experts of 64 that
/// row `t` takes.
type Sharing = (&'static str, fn(usize) -> [i32; 4]);

const SHARINGS: [Sharing; 4] = [
    ("no expert", |t| {
        let e = 4 * t as i32;
        [e + 3, e, e + 2, e + 1]
    }),
    // One of every row and one of two neighbours, in places that move.
    ("some experts", |t| {
        let e = t as i32;
        let mut row = [63, 32 + e / 2, e, 16 + e];
        row.rotate_right(t % 4);
        row
    }),
    ("every expert", |t| {
        let mut row = [5, 0, 63, 40];
        row.rotate_left(t % 4);
        row
    }),
    // Twice in a row, and a pair without one.
    ("one expert", |t| [7, if t % 3 == 1 { -1 } else { 7 }, 7, 7]),
];

/// The kernels read an expert once for the rows that share it. A row's
/// output is what it is alone, to the bit, wherever in the pass it is.
///
/// The layers have launches with a codebook and without one: a block's warps
/// wait for one another on account of either that or the activations.
fn rows_in_company(intermediate: usize, activation: LowActivation, layers: &[LowFormats]) {
    let Some((ctx, stream)) = device() else {
        return;
    };
    let shape = LowShape {
        intermediate,
        num_experts: 64,
        ..SMALL
    };
    let (k, n) = (shape.hidden, shape.output);
    let experts = LowExperts::new(&ctx, &stream, shape, activation, layers).expect("kernels");
    let mut buffers = experts.buffers(&stream, NARROW_TOKENS).expect("buffers");
    let x = inputs(NARROW_TOKENS, k, 0x51);
    let weights = Xorshift64Star::new(0x52).vec_f32(NARROW_TOKENS * 4, 0.0, 1.0);
    for (i, &formats) in layers.iter().enumerate() {
        let layer = FileLayer::random(shape, activation, formats, 0x53 + i as u64);
        let reference = layer.weights();
        let uploaded = layer.upload(&stream, &shape, 0);
        for (sharing, experts_of) in SHARINGS {
            // Rows of `x` in the order `rows`.
            let pass = |rows: &[usize]| {
                let x = rows.iter().flat_map(|&t| &x[t * k..][..k]).copied();
                let route = Route {
                    ids: rows.iter().flat_map(|&t| experts_of(t)).collect(),
                    weights: rows
                        .iter()
                        .flat_map(|&t| &weights[4 * t..][..4])
                        .copied()
                        .collect(),
                };
                (x.collect::<Vec<f32>>(), route)
            };
            let mut out = |rows: &[usize]| {
                let (x, route) = pass(rows);
                run(&stream, &experts, &mut buffers, &uploaded, &x, &route)
            };
            let alone: Vec<Vec<f32>> = (0..NARROW_TOKENS).map(|t| out(&[t])).collect();
            // Or a row in another's place would pass.
            assert_ne!(alone[0], alone[1], "two rows of one output");
            for tokens in [2, 3, 4, 5, 6, 8, NARROW_TOKENS] {
                let forward: Vec<usize> = (0..tokens).collect();
                let backward: Vec<usize> = (0..tokens).rev().collect();
                for rows in [forward, backward] {
                    let got = out(&rows);
                    for (&t, got) in rows.iter().zip(got.chunks(n)) {
                        assert_eq!(got, alone[t], "{formats:?}: row {t} of {rows:?}, {sharing}");
                    }
                }
            }
            let (x, route) = pass(&(0..NARROW_TOKENS).collect::<Vec<_>>());
            let want = layer.reference(&reference, &x, &route);
            hold(
                &format!("{formats:?} {sharing}"),
                &alone.concat(),
                &want,
                NARROW,
            );
        }
    }
}

#[test]
fn a_gated_row_is_the_same_bits_whoever_shares_its_experts() {
    use LowFormat::{Iq2S, Iq2Xxs, Iq3S, Iq3Xxs, Iq4Xs, Q4K};
    rows_in_company(
        768,
        CLAMP,
        &[gated(Iq2Xxs, Iq2S, Iq3Xxs), gated(Iq4Xs, Q4K, Iq3S)],
    );
}

#[test]
fn an_ungated_row_is_the_same_bits_whoever_shares_its_experts() {
    use LowFormat::{Iq3S, Iq4Xs};
    rows_in_company(1280, LowActivation::ReluSquared, &[ungated(Iq3S, Iq4Xs)]);
}

/// What the narrow gate rests on: the same sums taken in fp32 by the scalar
/// loop are as far from exact as the kernels' are.
/// `nemochonk`'s router quantizes the experts' rows in its own launch: its
/// picks and the experts' sums are those of the two launches apart.
#[test]
fn rows_quantized_beside_a_router_give_the_same_bits() {
    let Some((ctx, stream)) = device() else {
        return;
    };
    let shape = LowShape {
        hidden: 768,
        intermediate: 512,
        output: 768,
        num_experts: 64,
        top_k: 10,
    };
    let formats = ungated(LowFormat::Iq3S, LowFormat::Iq2S);
    let activation = LowActivation::TanhReluSquared { limit: 16.0 };
    let experts = LowExperts::new(&ctx, &stream, shape, activation, &[formats]).expect("kernels");
    let nemo = NemoKernels::new(&ctx).expect("kernels");
    let layer = FileLayer::random(shape, activation, formats, 91).upload(&stream, &shape, 0);
    let mut rng = Xorshift64Star::new(92);
    for tokens in 1..=4 {
        let x = Cuda::upload(&stream, &inputs(tokens, shape.hidden, 93)).unwrap();
        let logits = rng.vec_f32(tokens * shape.num_experts, -4.0, 4.0);
        let bias = rng.vec_f32(shape.num_experts, -0.1, 0.1);
        let (logits, bias) = (
            Cuda::upload(&stream, &logits).unwrap(),
            Cuda::upload(&stream, &bias).unwrap(),
        );
        let left = [true, false].map(|together| {
            // Buffers of their own, so that neither finds the other's rows.
            let mut buffers = experts.buffers(&stream, 4).unwrap();
            let pairs = tokens * shape.top_k;
            let mut ids = Cuda::alloc_zeros::<i32>(&stream, pairs).unwrap();
            let mut weights = Cuda::alloc_zeros::<f32>(&stream, pairs).unwrap();
            let mut out = Cuda::alloc_zeros::<f32>(&stream, tokens * shape.output).unwrap();
            let beside = together.then(|| buffers.quantized(&stream, &x));
            nemo.route(
                &stream,
                &logits,
                &bias,
                &mut ids,
                &mut weights,
                tokens,
                shape.num_experts,
                shape.top_k,
                3.0,
                false,
                beside,
            )
            .unwrap();
            let (s, b, stacks) = (&stream, &mut buffers, layer.stacks());
            if together {
                experts.forward_quantized(s, b, &ids, &weights, &stacks, &mut out, tokens)
            } else {
                experts.forward(s, b, &x, &ids, &weights, &stacks, &mut out, tokens)
            }
            .unwrap();
            let bits = |v: &[f32]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            (
                Cuda::download(&stream, &ids).unwrap(),
                bits(&Cuda::download(&stream, &weights).unwrap()),
                bits(&Cuda::download(&stream, &out).unwrap()),
            )
        });
        assert!(left[0].2.iter().any(|&b| b != 0));
        assert!(left[0] == left[1], "{tokens} rows");
    }
}

#[test]
fn the_narrow_path_loses_no_more_than_a_scalar_fp32_sum() {
    let Some((ctx, stream)) = device() else {
        return;
    };
    let shape = LowShape {
        hidden: 1536,
        intermediate: 1536,
        output: 1536,
        num_experts: 18,
        top_k: 16,
    };
    let formats = gated(LowFormat::Iq3S, LowFormat::Iq3S, LowFormat::Iq4Xs);
    // No clamp, which `expert_mlp` has none of.
    let open = LowActivation::SwigluClamp { limit: 0.0 };
    let experts = LowExperts::new(&ctx, &stream, shape, open, &[formats]).expect("kernels");
    let layer = FileLayer::random(shape, open, formats, 0x21);
    let weights = layer.weights();
    let mut buffers = experts.buffers(&stream, 1).expect("buffers");
    let uploaded = layer.upload(&stream, &shape, 0);
    let (mut ours, mut scalar) = (0.0f32, 0.0f32);
    for seed in 0..6 {
        let x = inputs(1, shape.hidden, 0x22 + seed);
        let route = Route::random(1, &shape, 0x42 + seed);
        let exact = layer.reference(&weights, &x, &route);
        let mut fp32 = vec![0.0f32; shape.output];
        for (&e, &w) in route.ids.iter().zip(&route.weights) {
            let y = expert_mlp(&weights[e as usize], &x, shape.hidden, shape.intermediate);
            fp32.iter_mut().zip(y).for_each(|(a, v)| *a += w * v);
        }
        let got = run(&stream, &experts, &mut buffers, &uploaded, &x, &route);
        ours = ours.max(compare(&got, &exact).max_abs_error);
        scalar = scalar.max(compare(&fp32, &exact).max_abs_error);
    }
    println!("max_abs from exact: kernels {ours:.2e}, scalar fp32 {scalar:.2e}");
    assert!(ours <= 2.0 * scalar);
}

/// The known-good control. `moe`'s own kernels read IQ4_XS and Q4_K, under
/// their own differential; both here must give what they give.
#[test]
fn agrees_with_the_kernels_the_shared_formats_already_have() {
    let Some((ctx, stream)) = device() else {
        return;
    };
    let shape = LowShape {
        hidden: 512,
        intermediate: 256,
        output: 512,
        num_experts: 16,
        top_k: 4,
    };
    let open = LowActivation::SwigluClamp { limit: 0.0 };
    for (format, quant) in [
        (LowFormat::Iq4Xs, ExpertQuant::Iq4Xs),
        (LowFormat::Q4K, ExpertQuant::Q4K),
    ] {
        let formats = gated(format, format, format);
        let layer = FileLayer::random(shape, open, formats, 0x91);
        let experts = LowExperts::new(&ctx, &stream, shape, open, &[formats]).expect("kernels");
        let uploaded = layer.upload(&stream, &shape, 0);
        for tokens in [1usize, 6] {
            let moe = MoeKernels::new(
                &ctx,
                MoeGeometry {
                    num_experts: shape.num_experts,
                    experts_per_token: shape.top_k,
                    hidden: shape.hidden,
                    intermediate: shape.intermediate,
                    block_size: 32,
                    max_tokens: tokens,
                },
            )
            .expect("moe kernels");
            let mut moe_buffers = moe.buffers(&stream).expect("moe buffers");
            let x = inputs(tokens, shape.hidden, 0x92);
            let logits = Xorshift64Star::new(0x93).vec_f32(tokens * shape.num_experts, -1.0, 1.0);
            let d_x = Cuda::upload(&stream, &x).expect("x");
            let d_logits = Cuda::upload(&stream, &logits).expect("logits");
            let [gate, up, down] = [&layer.gate, &layer.up, &layer.down].map(|file| {
                Cuda::upload(&stream, &to_device_layout(quant, file)).expect("a stack")
            });
            moe.set_valid_tokens(&stream, &mut moe_buffers, tokens)
                .expect("valid tokens");
            moe.route_and_dispatch(&stream, &mut moe_buffers, &d_logits, [quant; 3])
                .expect("route");
            let mut out = Cuda::alloc_zeros::<f32>(&stream, tokens * shape.output).expect("out");
            let tensor = |bytes| QuantTensor { bytes, quant };
            moe.grouped_forward(
                &stream,
                &mut moe_buffers,
                tensor(&gate),
                tensor(&up),
                tensor(&down),
                &d_x,
                &mut out,
            )
            .expect("moe forward");
            let want = Cuda::download(&stream, &out).expect("out");
            let route = Route {
                ids: Cuda::download(&stream, moe_buffers.topk_ids()).expect("ids"),
                weights: Cuda::download(&stream, moe_buffers.topk_weights()).expect("weights"),
            };
            let mut buffers = experts.buffers(&stream, tokens).expect("buffers");
            let got = run(&stream, &experts, &mut buffers, &uploaded, &x, &route);
            let label = format!("{format:?} against `moe` T={tokens}");
            hold(&label, &got, &want, NARROW);
        }
    }
}

/// The known-bad control: each gate refuses the smallest faults it is there
/// for — one sub-block's scale or one sign byte misread, in one expert of
/// many, and at the wide gate one expert taken for its neighbour.
#[test]
fn the_gates_refuse_a_misread_weight() {
    let Some((ctx, stream)) = device() else {
        return;
    };
    let formats = gated(LowFormat::Iq3S, LowFormat::Iq2S, LowFormat::Iq3S);
    let mut layer = FileLayer::random(SMALL, CLAMP, formats, 0x44);
    let experts = LowExperts::new(&ctx, &stream, SMALL, CLAMP, &[formats]).expect("kernels");
    let mut buffers = experts.buffers(&stream, 64).expect("buffers");
    let uploaded = layer.upload(&stream, &SMALL, 0);
    let good = layer.weights();
    let run_at = |tokens: usize, buffers: &mut _| {
        let x = inputs(tokens, SMALL.hidden, 5);
        let route = Route::random(tokens, &SMALL, 6);
        let got = run(&stream, &experts, buffers, &uploaded, &x, &route);
        (x, route, got)
    };
    let refuses = |got: &[f32], want: &[f32], bound: (f32, f32), what: &str| {
        let (r, gate) = (compare(got, want), gate(bound, want));
        println!("{what}: {r} of {:.1e}", gate.max_abs_error);
        assert!(
            r.max_abs_error > gate.max_abs_error
                || r.cosine_similarity < gate.min_cosine_similarity,
            "{what} passes the gate: {r}"
        );
    };

    let (x, route, got) = run_at(1, &mut buffers);
    hold("sound", &got, &layer.reference(&good, &x, &route), NARROW);
    // Expert 0 is every token's. Its down stack's first superblock: the
    // scale nibble of sub-block 0, then the signs of its first eight.
    for (byte, flip, what) in [(106, 0x01, "a scale nibble"), (74, 0xFF, "a sign byte")] {
        layer.down[byte] ^= flip;
        let want = layer.reference(&layer.weights(), &x, &route);
        layer.down[byte] ^= flip;
        refuses(&got, &want, NARROW, what);
    }

    let (x, route, got) = run_at(64, &mut buffers);
    hold("sound", &got, &layer.reference(&good, &x, &route), WIDE);
    let mut off = Route {
        ids: route.ids.clone(),
        weights: route.weights.clone(),
    };
    off.ids[9 * SMALL.top_k + 2] ^= 1;
    let want = layer.reference(&good, &x, &off);
    refuses(
        &got,
        &want,
        WIDE,
        "one pair of 256 given a neighbouring expert",
    );
}
