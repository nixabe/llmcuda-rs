//! Gated attention over both cache formats.

use super::*;

/// Query and key preparation and gated attention, dense and sparse, against
/// the reference's arithmetic (`llmcuda_kernels::qwen4`'s `attention`): RMS
/// norm, the interleaved rotary at text positions and at the `(t, h, w)` of
/// a sequence with images, the cache in binary16 or q8_0 (each run of 32
/// through `quant::quantize_q8_0`), softmax over the rows a query reads,
/// the sigmoid output gate.
#[test]
fn gated_attention_matches_the_reference() {
    use llmcuda_kernels::mrope::{MropePos, apply_imrope};
    use llmcuda_kernels::norm::rms_norm;
    if !llmcuda_hip::device::driver_available() {
        println!("SKIPPED: no HIP runtime present");
        return;
    }
    let ctx = Hip::open(0).expect("device 0");
    let stream = Hip::default_stream(&ctx);
    let kernels = GqKernels::new(&ctx, &[], &[]).expect("compiles");
    let (qh, kvh, d, rope_dim) = (16usize, 2usize, 256usize, 64usize);
    let (theta, eps) = (1.0e7f32, 1e-6f32);
    let (block, keep) = (4usize, 6usize);
    let mut rng = Rng(17);
    let qn: Vec<f32> = (0..d).map(|_| 1.0 + 0.2 * rng.uniform()).collect();
    let kn: Vec<f32> = (0..d).map(|_| 1.0 + 0.2 * rng.uniform()).collect();
    let dqn = Hip::upload(&stream, &qn).unwrap();
    let dkn = Hip::upload(&stream, &kn).unwrap();
    // A row's position: its own, or three that differ as an image's do.
    let place = |p: usize, images: bool| {
        let p = p as u32;
        if images {
            MropePos {
                t: p / 3,
                h: p / 3 + p % 5,
                w: p / 3 + p % 4,
            }
        } else {
            MropePos::text(p)
        }
    };
    let rope = |v: &[f32], at: MropePos| apply_imrope(v, at, rope_dim as u32, [11, 11, 10], theta);

    // A prefix written by one pass, then a pass of `t` more positions.
    let cases = [
        (0usize, 7usize, false),
        (40, 1, false),
        (40, 5, true),
        (61, 1, true),
    ];
    for (images, q8, (prefix, t, sparse)) in [false, true]
        .into_iter()
        .flat_map(|images| [(images, false), (images, true)])
        .flat_map(|(images, q8)| cases.map(|c| (images, q8, c)))
    {
        let total = prefix + t;
        let row_bytes = if q8 {
            llmcuda_hip::kernels::gq::q8_cache_row_bytes(kvh, d)
        } else {
            2 * kvh * d
        };
        // A run of 32 as the cache holds it.
        let cached = |x: &[f32]| -> Vec<f32> {
            if q8 {
                x.chunks(32)
                    .flat_map(|run| {
                        let b = quant::quantize_q8_0(run.try_into().unwrap());
                        quant::dequantize_q8_0(&b)
                    })
                    .collect()
            } else {
                x.iter().map(|&v| half::f16::from_f32(v).to_f32()).collect()
            }
        };
        let qfull: Vec<f32> = (0..total * qh * 2 * d).map(|_| rng.uniform()).collect();
        let kraw: Vec<f32> = (0..total * kvh * d).map(|_| rng.uniform()).collect();
        let vraw: Vec<f32> = (0..total * kvh * d).map(|_| rng.uniform()).collect();
        let kc = Hip::alloc_zeros::<u8>(&stream, total * row_bytes).unwrap();
        let vc = Hip::alloc_zeros::<u8>(&stream, total * row_bytes).unwrap();
        let dqf = Hip::upload(&stream, &qfull).unwrap();
        let dkr = Hip::upload(&stream, &kraw).unwrap();
        let dvr = Hip::upload(&stream, &vraw).unwrap();
        let dq = Hip::alloc_zeros::<f32>(&stream, total * qh * d).unwrap();
        // Every position's keys go through the kernel, in two passes.
        for (start, len) in [(0, prefix), (prefix, t)] {
            if len == 0 {
                continue;
            }
            let triples: Vec<i32> = (start..start + len)
                .flat_map(|p| {
                    let at = place(p, true);
                    [at.t as i32, at.h as i32, at.w as i32]
                })
                .collect();
            let d_triples = Hip::upload(&stream, &triples).unwrap();
            kernels
                .qk_prep(
                    &stream,
                    Span::of(&dqf, &stream).skip::<f32>(start * qh * 2 * d),
                    Span::of(&dkr, &stream).skip::<f32>(start * kvh * d),
                    Span::of(&dvr, &stream).skip::<f32>(start * kvh * d),
                    Span::of(&dqn, &stream),
                    Span::of(&dkn, &stream),
                    Span::of(&dq, &stream).skip::<f32>(start * qh * d),
                    Span::of(&kc, &stream),
                    Span::of(&vc, &stream),
                    len,
                    (qh, kvh, d),
                    rope_dim,
                    theta,
                    eps,
                    start,
                    start,
                    q8,
                    images.then(|| Mrope {
                        triples: Span::of(&d_triples, &stream),
                        sections: [11, 11, 10],
                    }),
                )
                .unwrap();
        }
        // Of no query heads, the same cache rows and no query: how a layer
        // whose output nothing reads is run.
        {
            let kc_alone = Hip::alloc_zeros::<u8>(&stream, total * row_bytes).unwrap();
            let vc_alone = Hip::alloc_zeros::<u8>(&stream, total * row_bytes).unwrap();
            let untouched = Hip::alloc_zeros::<f32>(&stream, total * qh * d).unwrap();
            let triples: Vec<i32> = (0..total)
                .flat_map(|p| {
                    let at = place(p, true);
                    [at.t as i32, at.h as i32, at.w as i32]
                })
                .collect();
            let d_triples = Hip::upload(&stream, &triples).unwrap();
            kernels
                .qk_prep(
                    &stream,
                    Span::of(&dqf, &stream),
                    Span::of(&dkr, &stream),
                    Span::of(&dvr, &stream),
                    Span::of(&dqn, &stream),
                    Span::of(&dkn, &stream),
                    Span::of(&untouched, &stream),
                    Span::of(&kc_alone, &stream),
                    Span::of(&vc_alone, &stream),
                    total,
                    (0, kvh, d),
                    rope_dim,
                    theta,
                    eps,
                    0,
                    0,
                    q8,
                    images.then(|| Mrope {
                        triples: Span::of(&d_triples, &stream),
                        sections: [11, 11, 10],
                    }),
                )
                .unwrap();
            for (what, alone, beside) in [("keys", &kc_alone, &kc), ("values", &vc_alone, &vc)] {
                assert!(
                    Hip::download(&stream, alone).unwrap()
                        == Hip::download(&stream, beside).unwrap(),
                    "cached {what} without the queries, {total} positions, q8 {q8}"
                );
            }
            let queries = Hip::download(&stream, &untouched).unwrap();
            assert!(queries.iter().all(|&v| v == 0.0), "no query is written");
        }
        // The reference's rotated queries and keys, and the caches as stored.
        let mut q = vec![0f32; total * qh * d];
        let mut k = vec![0f32; total * kvh * d];
        let mut v = vec![0f32; total * kvh * d];
        for p in 0..total {
            for h in 0..qh {
                let raw = &qfull[(p * qh + h) * 2 * d..][..d];
                q[(p * qh + h) * d..][..d]
                    .copy_from_slice(&rope(&rms_norm(raw, &qn, eps), place(p, images)));
            }
            for h in 0..kvh {
                let raw = &kraw[(p * kvh + h) * d..][..d];
                let r = rope(&rms_norm(raw, &kn, eps), place(p, images));
                k[(p * kvh + h) * d..][..d].copy_from_slice(&cached(&r));
                v[(p * kvh + h) * d..][..d]
                    .copy_from_slice(&cached(&vraw[(p * kvh + h) * d..][..d]));
            }
        }
        let got_q = Hip::download(&stream, &dq).unwrap();
        compare(&format!("queries, {total} positions"), &got_q, &q);
        let bytes = Hip::download(&stream, &kc).unwrap();
        let got_k: Vec<f32> = bytes
            .chunks(row_bytes)
            .flat_map(|row| -> Vec<f32> {
                if q8 {
                    let (codes, scales) = row.split_at(kvh * d);
                    codes
                        .iter()
                        .enumerate()
                        .map(|(e, &c)| {
                            let s =
                                u16::from_le_bytes([scales[e / 32 * 2], scales[e / 32 * 2 + 1]]);
                            f32::from(c as i8) * half::f16::from_bits(s).to_f32()
                        })
                        .collect()
                } else {
                    row.chunks(2)
                        .map(|b| half::f16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32())
                        .collect()
                }
            })
            .collect();
        compare(
            &format!("cached keys, {total} positions, q8 {q8}"),
            &got_k,
            &k,
        );

        // Each query's chosen blocks: random, distinct, ascending.
        let mut blocks = vec![0i32; t * keep];
        let mut reads: Vec<Vec<usize>> = Vec::new();
        for i in 0..t {
            let p = prefix + i;
            let visible = (p + 1) / block;
            let mut chosen: Vec<usize> = (0..visible).collect();
            if sparse && visible > keep {
                while chosen.len() > keep {
                    let drop = (rng.next() % chosen.len() as u64) as usize;
                    chosen.remove(drop);
                }
                for (j, &b) in chosen.iter().enumerate() {
                    blocks[i * keep + j] = b as i32;
                }
                let mut rows: Vec<usize> = chosen
                    .iter()
                    .flat_map(|&b| b * block..(b + 1) * block)
                    .collect();
                rows.extend(visible * block..=p);
                reads.push(rows);
            } else {
                reads.push((0..=p).collect());
            }
        }
        let dblocks = Hip::upload(&stream, &blocks).unwrap();
        let max_rows = reads.iter().map(Vec::len).max().unwrap();
        let splits = GqKernels::attention_splits(t, max_rows);
        let part_o = Hip::alloc_zeros::<f32>(&stream, t * qh * splits * d).unwrap();
        let part_ml = Hip::alloc_zeros::<f32>(&stream, t * qh * splits * 2).unwrap();
        let out = Hip::alloc_zeros::<f32>(&stream, t * qh * d).unwrap();
        kernels
            .attention(
                &stream,
                Span::of(&dq, &stream).skip::<f32>(prefix * qh * d),
                Span::of(&dqf, &stream).skip::<f32>(prefix * qh * 2 * d),
                Span::of(&kc, &stream),
                Span::of(&vc, &stream),
                sparse.then(|| SparseRows {
                    blocks: Span::of(&dblocks, &stream),
                    keep,
                    block,
                }),
                Span::of(&part_o, &stream),
                Span::of(&part_ml, &stream),
                Span::of(&out, &stream),
                t,
                (qh, kvh, d),
                prefix,
                splits,
                q8,
            )
            .unwrap();
        let got = Hip::download(&stream, &out).unwrap();
        let scale = 1.0 / (d as f32).sqrt();
        let mut want = vec![0f32; t * qh * d];
        for i in 0..t {
            let p = prefix + i;
            for h in 0..qh {
                let kv = h / (qh / kvh);
                let query = &q[(p * qh + h) * d..][..d];
                let scores: Vec<f32> = reads[i]
                    .iter()
                    .map(|&s| {
                        query
                            .iter()
                            .zip(&k[(s * kvh + kv) * d..][..d])
                            .map(|(a, b)| a * b)
                            .sum::<f32>()
                            * scale
                    })
                    .collect();
                let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let w: Vec<f32> = scores.iter().map(|s| (s - max).exp()).collect();
                let sum: f32 = w.iter().sum();
                for j in 0..d {
                    let mut o = 0f32;
                    for (&s, wv) in reads[i].iter().zip(&w) {
                        o += wv / sum * v[(s * kvh + kv) * d + j];
                    }
                    let gate = qfull[(p * qh + h) * 2 * d + d + j];
                    want[(i * qh + h) * d + j] = o / (1.0 + (-gate).exp());
                }
            }
        }
        compare(
            &format!(
                "attention at {prefix}+{t}, {}",
                if sparse { "sparse" } else { "dense" }
            ),
            &got,
            &want,
        );
    }
}
