//! The sparse-attention indexer against the per-row kernels.

use super::*;

/// The thread-an-element indexer kernels against the ported per-row ones
/// (which the engine's CUDA differential holds to the reference), a sequence
/// fed in uneven pieces: inside a block, shorter than one, completing many,
/// and single positions as decode feeds them.
#[test]
fn the_indexer_keys_and_queries_match_the_per_row_kernels() {
    use llmcuda_hip::kernels::qwen4::Indexer;
    if !llmcuda_hip::device::driver_available() {
        println!("SKIPPED: no HIP runtime present");
        return;
    }
    let ix = Indexer {
        heads: 4,
        dim: 128,
        block: 16,
        keep: 4,
        rope_dim: 64,
        theta: 1e7,
        eps: 1e-6,
    };
    // The long piece takes the selection past 256 visible blocks, so that a
    // thread of its kernel owns several. The pieces of 512, 33 and 16 after
    // it are scored by tiles (a tile's rows and blocks cut short by the
    // pass's end), the one of 15 by a wave a pair.
    indexer_case(
        ix,
        &[5, 40, 3, 1, 1, 1, 70, 1, 1, 4300, 512, 33, 16, 15, 1, 1],
    );
    // qwen4exp's own geometry, blocks of 4 and 512 kept, deep enough that
    // the last steps see more blocks than the selection holds in shared
    // memory (8,192). Pieces of 4,000 keep the per-row pooling kernel within
    // its block.
    let mut pieces = vec![700usize, 1, 3];
    pieces.extend([4000; 9]);
    pieces.extend([512, 33, 1, 1]);
    indexer_case(
        Indexer {
            block: 4,
            keep: 512,
            ..ix
        },
        &pieces,
    );
}

/// One sequence through both indexer sets in `pieces`; the selection is
/// compared for pieces of up to 512 positions and those that end inside the
/// first blocks, the scores' scratch being a piece's positions by every
/// block.
fn indexer_case(ix: llmcuda_hip::kernels::qwen4::Indexer, pieces: &[usize]) {
    use llmcuda_hip::kernels::qwen4::Qwen4Kernels;
    let ctx = Hip::open(0).expect("device 0");
    let stream = Hip::default_stream(&ctx);
    let gq = GqKernels::new(&ctx, &[], &[]).expect("compiles");
    let q4 = Qwen4Kernels::new(&ctx).expect("compiles");
    let total: usize = pieces.iter().sum();
    let mut rng = Rng(41);
    let mut fill = |n: usize| -> Vec<f32> { (0..n).map(|_| rng.uniform()).collect() };
    let mut raw = fill(total * ix.dim);
    // Blocks 3 and 5 identical, and 9 and 10: their keys tie wherever both
    // are visible, and the selection must break the tie the same way.
    for (from, to) in [(3usize, 5usize), (9, 10)] {
        let (b, n) = (ix.block * ix.dim, ix.block * ix.dim);
        let src = raw[from * b..][..n].to_vec();
        raw[to * b..][..n].copy_from_slice(&src);
    }
    let queries = fill(total * ix.heads * ix.dim);
    let k_norm: Vec<f32> = fill(ix.dim).iter().map(|v| 1.0 + 0.5 * v).collect();
    let q_norm: Vec<f32> = fill(ix.dim).iter().map(|v| 1.0 + 0.5 * v).collect();
    let blocks = total / ix.block;
    let d_k_norm = Hip::upload(&stream, &k_norm).unwrap();
    let d_q_norm = Hip::upload(&stream, &q_norm).unwrap();
    let mut partial = [
        Hip::alloc_zeros::<f32>(&stream, ix.dim).unwrap(),
        Hip::alloc_zeros::<f32>(&stream, ix.dim).unwrap(),
    ];
    let mut pooled = [
        Hip::alloc_zeros::<f32>(&stream, blocks * ix.dim).unwrap(),
        Hip::alloc_zeros::<f32>(&stream, blocks * ix.dim).unwrap(),
    ];
    let width = ix.heads * ix.dim;
    let lists = Hip::alloc_zeros::<i32>(&stream, GqKernels::index_lists_len(&ix)).unwrap();
    let mut at = 0;
    for &t in pieces {
        let position = Hip::upload(&stream, &[at as i32]).unwrap();
        let d_raw = Hip::upload(&stream, &raw[at * ix.dim..][..t * ix.dim]).unwrap();
        let rows = &queries[at * width..][..t * width];
        let mut want_q = Hip::upload(&stream, rows).unwrap();
        let got_q = Hip::upload(&stream, rows).unwrap();
        q4.index_pool(
            &stream,
            ix,
            &d_raw,
            &mut partial[0],
            &mut pooled[0],
            &d_k_norm,
            &position,
            at,
            t,
        )
        .unwrap();
        q4.index_query(&stream, ix, &mut want_q, &d_q_norm, &position, t)
            .unwrap();
        gq.index_pool(
            &stream,
            &ix,
            Span::of(&d_raw, &stream),
            Span::of(&partial[1], &stream),
            Span::of(&pooled[1], &stream),
            Span::of(&d_k_norm, &stream),
            Span::of(&position, &stream),
            at,
            t,
            None,
        )
        .unwrap();
        gq.index_query(
            &stream,
            &ix,
            Span::of(&got_q, &stream),
            Span::of(&d_q_norm, &stream),
            Span::of(&position, &stream),
            t,
            None,
        )
        .unwrap();
        let what = format!("indexer queries at {at}..{}", at + t);
        compare(
            &what,
            &Hip::download(&stream, &got_q).unwrap(),
            &Hip::download(&stream, &want_q).unwrap(),
        );
        if t > 512 && at + t > 64 * ix.block {
            at += t;
            continue;
        }
        // Both selections from the same queries and keys, the per-row
        // kernels' own.
        let mut scores = Hip::alloc_zeros::<f32>(&stream, t * blocks).unwrap();
        let mut want_out = Hip::upload(&stream, &vec![-1i32; t * ix.keep]).unwrap();
        let got_out = Hip::upload(&stream, &vec![-1i32; t * ix.keep]).unwrap();
        let listed_out = Hip::upload(&stream, &vec![-1i32; t * ix.keep]).unwrap();
        q4.index_select(
            &stream,
            ix,
            &want_q,
            &pooled[0],
            &mut scores,
            &mut want_out,
            &position,
            at,
            t,
            blocks,
        )
        .unwrap();
        gq.index_select(
            &stream,
            &ix,
            Span::of(&want_q, &stream),
            Span::of(&pooled[0], &stream),
            Span::of(&scores, &stream),
            Span::of(&got_out, &stream),
            Span::of(&position, &stream),
            at,
            t,
            blocks,
            None,
        )
        .unwrap();
        // And from shortlists, which a pass short of a tile that sees
        // enough blocks makes; any other ignores the room for them.
        gq.index_select(
            &stream,
            &ix,
            Span::of(&want_q, &stream),
            Span::of(&pooled[0], &stream),
            Span::of(&scores, &stream),
            Span::of(&listed_out, &stream),
            Span::of(&position, &stream),
            at,
            t,
            blocks,
            Some(Span::of(&lists, &stream)),
        )
        .unwrap();
        // And 64 queries at a time, each run told where it starts and all
        // of them sharing 64 rows of scores: how the forward keeps that
        // scratch short of a pass's width.
        let runs_out = Hip::upload(&stream, &vec![-1i32; t * ix.keep]).unwrap();
        let run = 64;
        let starts: Vec<i32> = (0..t).step_by(run).map(|row| (at + row) as i32).collect();
        let starts = Hip::upload(&stream, &starts).unwrap();
        let run_scores = Hip::alloc_zeros::<f32>(&stream, run.min(t) * blocks).unwrap();
        for (tile, row) in (0..t).step_by(run).enumerate() {
            gq.index_select(
                &stream,
                &ix,
                Span::of(&want_q, &stream).skip::<f32>(row * ix.heads * ix.dim),
                Span::of(&pooled[0], &stream),
                Span::of(&run_scores, &stream),
                Span::of(&runs_out, &stream).skip::<i32>(row * ix.keep),
                Span::of(&starts, &stream).skip::<i32>(tile),
                at + row,
                run.min(t - row),
                blocks,
                Some(Span::of(&lists, &stream)),
            )
            .unwrap();
        }
        let want_out = Hip::download(&stream, &want_out).unwrap();
        for (how, got) in [
            ("", &got_out),
            (" from shortlists", &listed_out),
            (" in runs of 64", &runs_out),
        ] {
            let got = Hip::download(&stream, got).unwrap();
            let mut differ = 0;
            for r in 0..t {
                let n = ix.blocks_read(at + r);
                if got[r * ix.keep..][..n] != want_out[r * ix.keep..][..n] {
                    differ += 1;
                }
            }
            println!(
                "indexer selection{how} at {at}..{}: {differ} of {t} rows differ",
                at + t
            );
            assert_eq!(differ, 0, "indexer selection{how} at {at}..{}", at + t);
        }
        at += t;
    }
    for (what, got, want) in [
        ("indexer block keys", &pooled[1], &pooled[0]),
        ("indexer carry", &partial[1], &partial[0]),
    ] {
        let (got, want) = (
            Hip::download(&stream, got).unwrap(),
            Hip::download(&stream, want).unwrap(),
        );
        let max = got
            .iter()
            .zip(&want)
            .map(|(g, w)| (g - w).abs())
            .fold(0f32, f32::max);
        compare(what, &got, &want);
        assert!(max < 1e-4, "{what}: max-abs {max}");
    }
}

/// The indexer's queries and block keys at the positions of a sequence with
/// images, against the reference's arithmetic: RMS norm, then
/// `llmcuda_kernels::mrope::apply_imrope` at a row's `(t, h, w)`, a block's
/// key (the mean of its members' raw keys, normalized) at its first
/// member's. Fed in pieces that leave a block open and complete several.
#[test]
fn the_indexer_rotates_to_image_positions() {
    use llmcuda_hip::kernels::qwen4::Indexer;
    use llmcuda_kernels::mrope::{MropePos, apply_imrope};
    use llmcuda_kernels::norm::rms_norm;
    if !llmcuda_hip::device::driver_available() {
        println!("SKIPPED: no HIP runtime present");
        return;
    }
    let ix = Indexer {
        heads: 4,
        dim: 128,
        block: 4,
        keep: 4,
        rope_dim: 64,
        theta: 1e7,
        eps: 1e-6,
    };
    let sections = [11u32, 11, 10];
    let ctx = Hip::open(0).expect("device 0");
    let stream = Hip::default_stream(&ctx);
    let gq = GqKernels::new(&ctx, &[], &[]).expect("compiles");
    let pieces = [3usize, 10, 1, 1, 13, 4];
    let total: usize = pieces.iter().sum();
    let blocks = total / ix.block;
    let mut rng = Rng(53);
    let mut fill = |n: usize| -> Vec<f32> { (0..n).map(|_| rng.uniform()).collect() };
    let raw = fill(total * ix.dim);
    let width = ix.heads * ix.dim;
    let queries = fill(total * width);
    let k_norm: Vec<f32> = fill(ix.dim).iter().map(|v| 1.0 + 0.5 * v).collect();
    let q_norm: Vec<f32> = fill(ix.dim).iter().map(|v| 1.0 + 0.5 * v).collect();
    // Positions that fall behind the row and differ among the three, as
    // an image's and the text after it do.
    let place = |p: usize| {
        let p = p as u32;
        MropePos {
            t: p / 2,
            h: p / 2 + p % 5,
            w: p / 2 + p % 3,
        }
    };
    let triple = |p: usize| {
        let at = place(p);
        [at.t as i32, at.h as i32, at.w as i32]
    };
    let rope =
        |v: &[f32], p: usize| apply_imrope(v, place(p), ix.rope_dim as u32, sections, ix.theta);
    let d_k_norm = Hip::upload(&stream, &k_norm).unwrap();
    let d_q_norm = Hip::upload(&stream, &q_norm).unwrap();
    let partial = Hip::alloc_zeros::<f32>(&stream, ix.dim).unwrap();
    let pooled = Hip::alloc_zeros::<f32>(&stream, blocks * ix.dim).unwrap();
    let mut got_q = Vec::new();
    let mut at = 0;
    for &t in &pieces {
        let position = Hip::upload(&stream, &[at as i32]).unwrap();
        let d_raw = Hip::upload(&stream, &raw[at * ix.dim..][..t * ix.dim]).unwrap();
        let d_q = Hip::upload(&stream, &queries[at * width..][..t * width]).unwrap();
        let rows: Vec<i32> = (at..at + t).flat_map(triple).collect();
        // One more than a piece can complete, so that a piece completing
        // none still has a buffer to name.
        let mut firsts: Vec<i32> = (at / ix.block..(at + t) / ix.block)
            .flat_map(|b| triple(b * ix.block))
            .collect();
        firsts.extend([0; 3]);
        let d_rows = Hip::upload(&stream, &rows).unwrap();
        let d_firsts = Hip::upload(&stream, &firsts).unwrap();
        gq.index_pool(
            &stream,
            &ix,
            Span::of(&d_raw, &stream),
            Span::of(&partial, &stream),
            Span::of(&pooled, &stream),
            Span::of(&d_k_norm, &stream),
            Span::of(&position, &stream),
            at,
            t,
            Some(Mrope {
                triples: Span::of(&d_firsts, &stream),
                sections,
            }),
        )
        .unwrap();
        gq.index_query(
            &stream,
            &ix,
            Span::of(&d_q, &stream),
            Span::of(&d_q_norm, &stream),
            Span::of(&position, &stream),
            t,
            Some(Mrope {
                triples: Span::of(&d_rows, &stream),
                sections,
            }),
        )
        .unwrap();
        got_q.extend(Hip::download(&stream, &d_q).unwrap());
        at += t;
    }
    let want_q: Vec<f32> = (0..total * ix.heads)
        .flat_map(|r| {
            rope(
                &rms_norm(&queries[r * ix.dim..][..ix.dim], &q_norm, ix.eps),
                r / ix.heads,
            )
        })
        .collect();
    let want_keys: Vec<f32> = (0..blocks)
        .flat_map(|b| {
            let mean: Vec<f32> = (0..ix.dim)
                .map(|j| {
                    (0..ix.block)
                        .map(|m| raw[(b * ix.block + m) * ix.dim + j])
                        .sum::<f32>()
                        / ix.block as f32
                })
                .collect();
            rope(&rms_norm(&mean, &k_norm, ix.eps), b * ix.block)
        })
        .collect();
    for (what, got, want) in [
        ("indexer queries at image positions", got_q, want_q),
        (
            "indexer block keys at image positions",
            Hip::download(&stream, &pooled).unwrap(),
            want_keys,
        ),
    ] {
        let max = got
            .iter()
            .zip(&want)
            .map(|(g, w)| (g - w).abs())
            .fold(0f32, f32::max);
        compare(what, &got, &want);
        assert!(max < 1e-4, "{what}: max-abs {max}");
    }
}
