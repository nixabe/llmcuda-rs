//! The fused mixer steps against the launches they replace.

use super::*;

/// The fused mixer steps against the launches they stand in for: the
/// shared `qwen4` kernels' combine, stream norm and bottleneck, and this
/// set's quantization. Same operations in the same order, so every float
/// and every q8_1 byte is compared for equality.
#[test]
fn the_fused_mixer_steps_are_the_kernels_they_replace() {
    use llmcuda_hip::kernels::gq::Injection;
    use llmcuda_hip::kernels::qwen4::{Qwen4Kernels, Streams};
    if !llmcuda_hip::device::driver_available() {
        println!("SKIPPED: no HIP runtime present");
        return;
    }
    let ctx = Hip::open(0).expect("device 0");
    let stream = Hip::default_stream(&ctx);
    let gq = GqKernels::new(&ctx, &[], &[]).expect("compiles");
    let q4 = Qwen4Kernels::new(&ctx).expect("compiles");
    let mut rng = Rng(97);
    let eps = 1e-6f32;
    // The model's geometry at a decode step and over a short pass, and one
    // whose rows are shorter than a block of 1,024 threads.
    let cases = [
        (
            Streams {
                hidden: 2048,
                streams: 4,
                rank: 256,
            },
            1usize,
        ),
        (
            Streams {
                hidden: 2048,
                streams: 4,
                rank: 256,
            },
            5,
        ),
        (
            Streams {
                hidden: 96,
                streams: 3,
                rank: 32,
            },
            7,
        ),
    ];
    for (g, t) in cases {
        let (wide, row) = (g.wide(), g.bottleneck_row());
        let what = format!("{} streams of {}, {t} positions", g.streams, g.hidden);
        let mut fill =
            |n: usize, scale: f32| -> Vec<f32> { (0..n).map(|_| rng.uniform() * scale).collect() };
        let residual = fill(t * wide, 3.0);
        let output = fill(t * g.hidden, 2.0);
        let rows = fill(t * row, 4.0);
        let gain = fill(wide, 1.5);
        let d_output = Hip::upload(&stream, &output).unwrap();
        let d_gain = Hip::upload(&stream, &gain).unwrap();
        let q8_len = t * wide / 32 * Q8_1_BYTES;

        // --- combine, norm, quantize ---------------------------------------
        for combine in [true, false] {
            let d_rows = Hip::upload(&stream, &rows).unwrap();
            let mut want_res = Hip::upload(&stream, &residual).unwrap();
            let mut want_norm = Hip::alloc_zeros::<f32>(&stream, t * wide).unwrap();
            let want_q8 = Hip::alloc_zeros::<u8>(&stream, q8_len).unwrap();
            if combine {
                q4.combine(&stream, g, &mut want_res, &d_output, &d_rows, t)
                    .unwrap();
            }
            q4.stream_norm(&stream, g, &want_res, &d_gain, &mut want_norm, t, eps)
                .unwrap();
            gq.quantize(
                &stream,
                Span::of(&want_norm, &stream),
                wide,
                wide,
                t,
                Span::of(&want_q8, &stream),
            )
            .unwrap();

            let got_res = Hip::upload(&stream, &residual).unwrap();
            let got_norm = Hip::alloc_zeros::<f32>(&stream, t * wide).unwrap();
            let got_q8 = Hip::alloc_zeros::<u8>(&stream, q8_len).unwrap();
            gq.mix_in(
                &stream,
                Span::of(&got_res, &stream),
                combine.then(|| Injection {
                    output: Span::of(&d_output, &stream),
                    weights: Span::of(&d_rows, &stream),
                    stride: row,
                    offset: g.rank,
                }),
                Span::of(&d_gain, &stream),
                Span::of(&got_norm, &stream),
                Some(Span::of(&got_q8, &stream)),
                t,
                (g.hidden, g.streams),
                eps,
            )
            .unwrap();
            let bits = |b: &llmcuda_hip::HipBuffer<f32>| -> Vec<u32> {
                Hip::download(&stream, b)
                    .unwrap()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect()
            };
            assert_eq!(
                bits(&got_res),
                bits(&want_res),
                "{what}: the residual (combine {combine})"
            );
            assert_eq!(
                bits(&got_norm),
                bits(&want_norm),
                "{what}: the normalized residual (combine {combine})"
            );
            assert_eq!(
                Hip::download(&stream, &got_q8).unwrap(),
                Hip::download(&stream, &want_q8).unwrap(),
                "{what}: the q8_1 copy (combine {combine})"
            );

            // Without a q8_1 copy asked for, the same floats.
            let plain_res = Hip::upload(&stream, &residual).unwrap();
            let plain_norm = Hip::alloc_zeros::<f32>(&stream, t * wide).unwrap();
            gq.mix_in(
                &stream,
                Span::of(&plain_res, &stream),
                combine.then(|| Injection {
                    output: Span::of(&d_output, &stream),
                    weights: Span::of(&d_rows, &stream),
                    stride: row,
                    offset: g.rank,
                }),
                Span::of(&d_gain, &stream),
                Span::of(&plain_norm, &stream),
                None,
                t,
                (g.hidden, g.streams),
                eps,
            )
            .unwrap();
            assert_eq!(
                bits(&plain_norm),
                bits(&want_norm),
                "{what}: the normalized residual with no q8_1 copy (combine {combine})"
            );
        }

        // --- the bottleneck -------------------------------------------------
        let mut want_rows = Hip::upload(&stream, &rows).unwrap();
        let rank_q8 = t * g.rank / 32 * Q8_1_BYTES;
        let want_q8 = Hip::alloc_zeros::<u8>(&stream, rank_q8).unwrap();
        q4.mix_bottleneck(&stream, g, &mut want_rows, t, row)
            .unwrap();
        gq.quantize(
            &stream,
            Span::of(&want_rows, &stream),
            row,
            g.rank,
            t,
            Span::of(&want_q8, &stream),
        )
        .unwrap();
        let got_rows = Hip::upload(&stream, &rows).unwrap();
        let got_q8 = Hip::alloc_zeros::<u8>(&stream, rank_q8).unwrap();
        gq.mix_bottleneck_q8(
            &stream,
            Span::of(&got_rows, &stream),
            Span::of(&got_q8, &stream),
            t,
            (row, g.rank),
            1.0 / g.streams as f32,
        )
        .unwrap();
        let floats = |b: &llmcuda_hip::HipBuffer<f32>| -> Vec<u32> {
            Hip::download(&stream, b)
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect()
        };
        assert_eq!(
            floats(&got_rows),
            floats(&want_rows),
            "{what}: the bottleneck rows"
        );
        assert_eq!(
            Hip::download(&stream, &got_q8).unwrap(),
            Hip::download(&stream, &want_q8).unwrap(),
            "{what}: the bottleneck's q8_1 copy"
        );
    }
}

/// The MTP block's input columns against `llmcuda_kernels::qwen4::mtp_input`,
/// at the model's widths and at one whose rows are short of a block.
#[test]
fn the_mtp_input_matches_the_reference() {
    if !llmcuda_hip::device::driver_available() {
        println!("SKIPPED: no HIP runtime present");
        return;
    }
    let ctx = Hip::open(0).expect("device 0");
    let stream = Hip::default_stream(&ctx);
    let gq = GqKernels::new(&ctx, &[], &[]).expect("compiles");
    let eps = 1e-6f32;
    for (hidden, streams, positions) in [(2048usize, 4usize, 3usize), (96, 3, 5), (1024, 1, 1)] {
        let wide = hidden * streams;
        let mut rng = Rng(71);
        let mut fill = |n: usize| -> Vec<f32> { (0..n).map(|_| rng.uniform()).collect() };
        let (e, h) = (fill(positions * hidden), fill(positions * wide));
        let enorm: Vec<f32> = fill(hidden).iter().map(|v| 1.0 + 0.5 * v).collect();
        let hnorm: Vec<f32> = fill(wide).iter().map(|v| 1.0 + 0.5 * v).collect();
        let out = Hip::alloc_zeros::<f32>(&stream, positions * 2 * wide).unwrap();
        gq.mtp_input(
            &stream,
            Span::of(&Hip::upload(&stream, &e).unwrap(), &stream),
            Span::of(&Hip::upload(&stream, &h).unwrap(), &stream),
            Span::of(&Hip::upload(&stream, &enorm).unwrap(), &stream),
            Span::of(&Hip::upload(&stream, &hnorm).unwrap(), &stream),
            Span::of(&out, &stream),
            positions,
            (hidden, streams),
            eps,
        )
        .unwrap();
        let want: Vec<f32> = (0..positions)
            .flat_map(|p| {
                llmcuda_kernels::qwen4::mtp_input(
                    &e[p * hidden..][..hidden],
                    &h[p * wide..][..wide],
                    &enorm,
                    &hnorm,
                    eps,
                )
            })
            .collect();
        let got = Hip::download(&stream, &out).unwrap();
        let max = got
            .iter()
            .zip(&want)
            .map(|(g, w)| (g - w).abs())
            .fold(0f32, f32::max);
        let what = format!("MTP input, {streams} streams of {hidden}");
        compare(&what, &got, &want);
        assert!(max < 1e-4, "{what}: max-abs {max}");
    }
}
