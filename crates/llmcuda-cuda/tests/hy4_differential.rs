//! Differential tests of the Hy4.1-flash attention kernels against
//! `llmcuda_kernels::hy4`.
//!
//! ## What the gates mean
//!
//! Queries, cache rows, softmax weights and the per-head projections' inputs
//! are binary16 on the device and fp32 in the reference, so nothing here is
//! bit-equal to it and every bound is a multiple of binary16's half ulp,
//! `2^-11`, of the size of what it bounds. Where two device paths must agree
//! — a row alone and the same row beside others, a sequence that went back
//! and one that never left — the test is equality.
//!
//! Unwritten cache bytes are NaN, so a kernel that reads a row it should not
//! see says so.
//!
//! `CUDA_VISIBLE_DEVICES` picks the card; without one every test reports a
//! skip.

#[path = "hy4/gate.rs"]
mod gate;
#[path = "hy4/real.rs"]
mod real;
#[path = "hy4/rig.rs"]
mod rig;
#[path = "hy4/runs.rs"]
mod runs;
#[path = "hy4/selection.rs"]
mod selection;

use llmcuda_cuda::kernels::hy4::{
    AttentionOutput, NARROW_ROWS, OPEN_RING, RUN_ROWS, RowFormat, WINDOW, open_ring_reaches,
    pool_key_place, window_ring,
};
use llmcuda_cuda::kernels::hy4_trunk::Activations;
use llmcuda_kernels::f16::from_f16_bits;
use llmcuda_kernels::hy4 as reference;
use llmcuda_kernels::hy4::{INDEX_DIM, KEY, LATENT, SPARSE_BASE, WINDOW_BASE};
use llmcuda_kernels::rng::Xorshift64Star;

use gate::{Bound, HALF_ULP, KERNEL, LAYER, against_reference, errors, gate, stored_rows};
use rig::{EPS, HostWeights, Inputs, Layer, Rig, limits, rig};

#[test]
fn a_window_layer_matches_at_every_width_and_past_its_ring() {
    let Some(rig) = rig() else { return };
    let mut rng = Xorshift64Star::new(41);
    for heads in [64, 32, 16] {
        let w = HostWeights::random(&mut rng, heads);
        let x = Inputs::random(&mut rng, heads, 1_400, 6.0);
        // A ring the passes below go round twice.
        let ring = window_ring(WINDOW, 64, 16);
        assert_eq!(ring, 576);
        let mut layer = Layer::new(
            &rig,
            &w,
            false,
            RowFormat::Half,
            ring,
            0,
            1,
            limits(64, heads, 0),
        );
        let mut at = 0;
        // Lengths about 512 with every width, then on past two turns.
        for rows in [
            1, 2, 3, 7, 16, 64, 64, 64, 64, 64, 64, 64, 31, 1, 1, 1, 2, 3, 7, 16, 64, 64, 64, 64,
            64, 64, 64, 64, 64, 64, 64, 7, 3, 2, 1, 1,
        ] {
            against_reference(
                &rig,
                &mut layer,
                &w,
                &x,
                at,
                rows,
                &format!("{heads} heads"),
            );
            at += rows;
        }
        assert!(at > 2 * ring);
    }
}

#[test]
fn a_window_layer_matches_in_wide_passes() {
    let Some(rig) = rig() else { return };
    let mut rng = Xorshift64Star::new(42);
    let w = HostWeights::random(&mut rng, 64);
    let x = Inputs::random(&mut rng, 64, 1_537, 6.0);
    let ring = window_ring(WINDOW, 512, 0);
    let mut layer = Layer::new(
        &rig,
        &w,
        false,
        RowFormat::Half,
        ring,
        0,
        1,
        limits(512, 64, 0),
    );
    for (start, rows) in [(0, 512), (512, 512), (1_024, 512), (1_536, 1)] {
        against_reference(&rig, &mut layer, &w, &x, start, rows, "64 heads");
    }
}

/// A sparse layer fed to `start` in passes of `by`.
fn fed(rig: &Rig, layer: &mut Layer, x: &Inputs, start: usize, by: usize) {
    let mut at = 0;
    while at < start {
        let rows = by.min(start - at);
        layer.feed(rig, &[(x, 0, at, rows)]);
        at += rows;
    }
}

#[test]
fn a_sparse_layer_matches_at_every_width_and_alignment() {
    let Some(rig) = rig() else { return };
    let mut rng = Xorshift64Star::new(43);
    for (heads, format) in [
        (32, RowFormat::Half),
        (16, RowFormat::Half),
        (32, RowFormat::Q8_0),
    ] {
        let w = HostWeights::random(&mut rng, heads);
        let x = Inputs::random(&mut rng, heads, 2_900, 6.0);
        // The first pools, the last length that reads everything (2,047),
        // the first that must choose, and past it at every alignment.
        for (start, widths) in [
            (0, &[1, 2, 3, 7, 16, 64][..]),
            (509, &[1, 3, 16][..]),
            (2_044, &[3, 1, 1, 7, 2][..]),
            (2_049, &[2, 16, 1, 3, 7, 64, 1, 1, 1, 1][..]),
            (2_050, &[64, 7][..]),
            (2_302, &[512, 1][..]),
        ] {
            let mut layer = Layer::new(
                &rig,
                &w,
                true,
                format,
                0,
                2_900,
                1,
                limits(512, heads, 2_900),
            );
            fed(&rig, &mut layer, &x, start, 700);
            let mut at = start;
            for &rows in widths {
                let what = format!("{heads} heads, {format:?}");
                against_reference(&rig, &mut layer, &w, &x, at, rows, &what);
                at += rows;
            }
        }
    }
}

#[test]
fn cache_rows_are_the_references_rounded() {
    let Some(rig) = rig() else { return };
    let mut rng = Xorshift64Star::new(44);
    let w = HostWeights::random(&mut rng, 16);
    let x = Inputs::random(&mut rng, 16, 101, 1.0);
    for (sparse, base) in [(true, SPARSE_BASE), (false, WINDOW_BASE)] {
        let host: Vec<f32> = (0..101)
            .flat_map(|p| {
                let turn = reference::turn(x.positions[p], base);
                reference::latent_row(&x.kv[p * KEY..][..KEY], &w.kv_norm, EPS, &turn)
            })
            .collect();
        for format in [RowFormat::Half, RowFormat::Q8_0] {
            let l = limits(101, 16, 104);
            let mut layer = Layer::new(&rig, &w, sparse, format, 0, 104, 1, l);
            for (at, rows) in [(0, 1), (1, 6), (7, 94)] {
                layer.feed(&rig, &[(&x, 0, at, rows)]);
            }
            let stored = stored_rows(&rig.down(&layer.latent[0])[..format.bytes(104)], format)
                [..101 * KEY]
                .to_vec();
            for (r, (device, host)) in stored
                .as_chunks::<32>()
                .0
                .iter()
                .zip(host.as_chunks::<32>().0.iter())
                .enumerate()
            {
                // Binary16's half ulp at the block's largest; or half of
                // q8_0's step, and a half ulp each for the scale's own
                // rounding and its products'.
                let amax = host.iter().fold(0.0f32, |a, v| a.max(v.abs()));
                let step = match format {
                    RowFormat::Half => amax * HALF_ULP,
                    RowFormat::Q8_0 => amax * (0.5 / 127.0 + 2.0 * HALF_ULP),
                };
                for (d, h) in device.iter().zip(host) {
                    assert!((d - h).abs() <= step * 1.01, "block {r}: {d} for {h}");
                }
            }
        }
    }
}

#[test]
fn pool_keys_match_at_every_cut_of_the_sequence() {
    let Some(rig) = rig() else { return };
    let mut rng = Xorshift64Star::new(45);
    let w = HostWeights::random(&mut rng, 16);
    let n = 403;
    let x = Inputs::random(&mut rng, 16, n, 1.0);
    let host = reference::pool_keys(&w.indexer(), &x.index_k, &x.positions);
    let run = |cuts: &[usize]| {
        let mut layer = Layer::new(&rig, &w, true, RowFormat::Half, 0, n, 1, limits(n, 16, n));
        let mut at = 0;
        for &rows in cuts.iter().cycle() {
            let rows = rows.min(n - at);
            layer.feed(&rig, &[(&x, 0, at, rows)]);
            at += rows;
            if at == n {
                break;
            }
        }
        rig.down(&layer.pools[0])
    };
    let whole = run(&[n]);
    let device: Vec<f32> = (0..host.len())
        .map(|i| from_f16_bits(whole[pool_key_place(i / INDEX_DIM, i % INDEX_DIM)]))
        .collect();
    let bound = Bound {
        worst: 6.0,
        typical: 1.0,
    };
    gate("pool keys", &device, &host, bound);
    // One key, however its members came: one at a time, across the ring's
    // own length, at every alignment.
    for cuts in [
        &[1][..],
        &[2],
        &[3],
        &[5],
        &[28],
        &[29],
        &[31, 1],
        &[33, 2, 30],
    ] {
        assert_eq!(run(cuts), whole, "cut by {cuts:?}");
    }
}

#[test]
fn a_sink_that_takes_everything_or_nothing() {
    let Some(rig) = rig() else { return };
    let mut rng = Xorshift64Star::new(48);
    let mut w = HostWeights::random(&mut rng, 32);
    let x = Inputs::text(&mut rng, 32, 700, 6.0);
    for (sink, sparse) in [
        (-60.0, false),
        (-60.0, true),
        (9.0, false),
        (9.0, true),
        (30.0, false),
        (30.0, true),
    ] {
        w.sinks.fill(sink);
        let ring = if sparse {
            0
        } else {
            window_ring(WINDOW, RUN_ROWS, 0)
        };
        for rows in [1, 80, RUN_ROWS] {
            let l = limits(RUN_ROWS, 32, 700);
            let mut layer = Layer::new(&rig, &w, sparse, RowFormat::Half, ring, 700, 1, l);
            let mut at = 0;
            while at < 700 - rows {
                let feed = 80.min(700 - rows - at);
                layer.feed(&rig, &[(&x, 0, at, feed)]);
                at += feed;
            }
            let what = format!("sink {sink}, sparse {sparse}");
            against_reference(&rig, &mut layer, &w, &x, at, rows, &what);
        }
    }
}

/// The output gate where the layer is given one, against the same pass
/// without: in fp32, in binary16 and in both.
#[test]
fn the_output_gate_is_applied_where_there_is_one() {
    let Some(rig) = rig() else { return };
    let mut rng = Xorshift64Star::new(52);
    for (heads, sparse) in [(64, false), (32, true)] {
        let w = HostWeights::random(&mut rng, heads);
        let x = Inputs::random(&mut rng, heads, 1_100, 6.0);
        let ring = if sparse {
            0
        } else {
            window_ring(WINDOW, 450, 0)
        };
        let l = limits(450, heads, 1_100);
        let mut layer = Layer::new(&rig, &w, sparse, RowFormat::Half, ring, 1_100, 1, l);
        fed(&rig, &mut layer, &x, 610, 80);
        for rows in [1, 3, 40, 450] {
            let takes = [(&x, 0, 610, rows)];
            let plain = layer.run(&rig, &takes);
            let logits = rng.vec_f32(plain.len(), -8.0, 8.0);
            let want: Vec<f32> = plain
                .iter()
                .zip(&logits)
                .map(|(v, g)| v / (1.0 + (-g).exp()))
                .collect();
            let logits = rig.up(&logits);
            let mut full = rig.up(&vec![f32::NAN; want.len()]);
            let mut half = rig.up(&vec![0xffffu16; want.len()]);
            for (to_full, to_half) in [(true, false), (false, true), (true, true)] {
                let to = Activations {
                    full: to_full.then_some(&mut full),
                    half: to_half.then_some(&mut half),
                };
                let logits = Some(&logits);
                layer.run_to(&rig, &takes, AttentionOutput { gate: logits, to });
                let what = format!("{rows} gated rows, sparse {sparse}");
                if to_full {
                    // The sigmoid's own fp32 rounding.
                    let bound = Bound {
                        worst: 0.01,
                        typical: 0.001,
                    };
                    gate(&what, &rig.down(&full), &want, bound);
                }
                if to_half {
                    let got: Vec<f32> = rig.down(&half).into_iter().map(from_f16_bits).collect();
                    gate(&format!("{what}, binary16"), &got, &want, KERNEL);
                }
                full = rig.up(&vec![f32::NAN; want.len()]);
                half = rig.up(&vec![0xffffu16; want.len()]);
            }
        }
    }
}

#[test]
fn a_narrow_row_has_the_same_bits_alone_and_beside_others() {
    let Some(rig) = rig() else { return };
    let mut rng = Xorshift64Star::new(49);
    for (heads, sparse, start) in [(64, false, 1_003), (32, true, 2_301), (32, true, 130)] {
        let w = HostWeights::random(&mut rng, heads);
        let n = start + NARROW_ROWS;
        let x = [
            Inputs::random(&mut rng, heads, n, 6.0),
            Inputs::random(&mut rng, heads, n, 6.0),
            Inputs::random(&mut rng, heads, n, 6.0),
        ];
        let ring = if sparse {
            0
        } else {
            window_ring(WINDOW, 200, 24)
        };
        let l = limits(200, heads, n);
        let mut layer = Layer::new(&rig, &w, sparse, RowFormat::Half, ring, n, 3, l);
        let feed = |layer: &mut Layer, s: usize, to: usize| {
            let mut at = 0;
            while at < to {
                let rows = 200.min(to - at);
                layer.feed(&rig, &[(&x[s], s as u32, at, rows)]);
                at += rows;
            }
        };
        // Three sequences of three lengths, a window of rows each.
        let takes = [(0, start, 5), (1, start - 7, 1), (2, start - 1, 17)];
        for &(s, from, _) in &takes {
            feed(&mut layer, s, from);
        }
        let together: Vec<_> = takes
            .iter()
            .map(|&(s, from, rows)| (&x[s], s as u32, from, rows))
            .collect();
        let together = layer.run(&rig, &together);
        let mut alone = Vec::new();
        for &(s, from, rows) in &takes {
            for p in from..from + rows {
                alone.extend(layer.run(&rig, &[(&x[s], s as u32, p, 1)]));
            }
        }
        assert!(together == alone, "{heads} heads, sparse {sparse}");
    }
}

#[test]
fn a_sequence_that_went_back_is_one_that_never_left() {
    let Some(rig) = rig() else { return };
    let mut rng = Xorshift64Star::new(50);
    for (heads, sparse) in [(64, false), (32, true)] {
        let w = HostWeights::random(&mut rng, heads);
        let n = 2_200;
        let x = Inputs::random(&mut rng, heads, n, 6.0);
        // What was drafted and thrown away.
        let wrong = Inputs::random(&mut rng, heads, n, 6.0);
        let ring = if sparse {
            0
        } else {
            window_ring(WINDOW, 17, 16)
        };
        let l = limits(700, heads, n);
        let run = |drafts: bool| {
            // The straight ring needs room for its feeds alone.
            let ring = if sparse { 0 } else { ring + 700 };
            let mut layer = Layer::new(&rig, &w, sparse, RowFormat::Half, ring, n, 1, l);
            let mut at = 0;
            while at < 2_099 {
                let rows = 700.min(2_099 - at);
                layer.feed(&rig, &[(&x, 0, at, rows)]);
                at += rows;
            }
            let mut out = Vec::new();
            for keep in [1usize, 2, 3, 4, 5, 1, 17] {
                if drafts {
                    assert!(open_ring_reaches(at, at + 16));
                    layer.run(&rig, &[(&wrong, 0, at, 16)]);
                }
                out.extend(layer.run(&rig, &[(&x, 0, at, keep)]));
                at += keep;
            }
            out
        };
        assert!(run(false) == run(true), "{heads} heads, sparse {sparse}");
    }
    assert!(open_ring_reaches(103, 103 + OPEN_RING - 3));
    assert!(!open_ring_reaches(103, 103 + OPEN_RING - 2));
    assert!(open_ring_reaches(104, 1_000_000));
}

#[test]
fn a_run_of_the_heads_is_that_run_of_the_whole() {
    // What a card of a tensor-parallel set computes: its heads' slices, over
    // whole cache rows.
    let Some(rig) = rig() else { return };
    let mut rng = Xorshift64Star::new(51);
    for (heads, cards, sparse, at) in [
        (64, 4, false, 2_090),
        (64, 2, false, 1_600),
        (32, 2, true, 2_090),
        (32, 4, true, 2_090),
    ] {
        let w = HostWeights::random(&mut rng, heads);
        let n = 2_110;
        let x = Inputs::random(&mut rng, heads, n, 6.0);
        let ring = if sparse {
            0
        } else {
            window_ring(WINDOW, 700, 0)
        };
        let run = |w: &HostWeights, x: &Inputs| {
            let l = limits(700, w.heads, n);
            let mut layer = Layer::new(&rig, w, sparse, RowFormat::Half, ring, n, 1, l);
            fed(&rig, &mut layer, x, at, 700);
            layer.run(&rig, &[(x, 0, at, n - at)])
        };
        let whole = run(&w, &x);
        let share = heads / cards;
        for card in 0..cards {
            let part = |v: &[f32], each: usize| v[card * share * each..][..share * each].to_vec();
            let bytes = |v: &[u8]| {
                let each = v.len() / heads;
                v[card * share * each..][..share * each].to_vec()
            };
            let slice = HostWeights {
                heads: share,
                eps: w.eps,
                k_b: (bytes(&w.k_b.0), part(&w.k_b.1, LATENT * 192)),
                v_b: (bytes(&w.v_b.0), part(&w.v_b.1, 256 * LATENT)),
                sinks: part(&w.sinks, 1),
                kv_norm: w.kv_norm.clone(),
                indexer: w.indexer.clone(),
            };
            let columns = |v: &[f32], width: usize| -> Vec<f32> {
                v.chunks_exact(heads * width)
                    .flat_map(|row| &row[card * share * width..][..share * width])
                    .copied()
                    .collect()
            };
            let y = Inputs {
                heads: share,
                q: columns(&x.q, 256),
                ..x.clone()
            };
            assert!(
                run(&slice, &y) == columns(&whole, 256),
                "card {card} of {cards}"
            );
        }
    }
}

#[test]
fn the_gate_catches_a_window_off_by_one_and_a_lost_key() {
    // The control: errors of the smallest kind the gate exists for.
    let Some(rig) = rig() else { return };
    let mut rng = Xorshift64Star::new(52);
    let w = HostWeights::random(&mut rng, 32);
    let x = Inputs::random(&mut rng, 32, 1_100, 6.0);
    let ring = window_ring(WINDOW, 600, 0);
    let l = limits(600, 32, 0);
    let mut layer = Layer::new(&rig, &w, false, RowFormat::Half, ring, 0, 1, l);
    let n = 1_100;
    fed(&rig, &mut layer, &x, n - 450, 600);
    // As a long run is read, and as a short one is.
    for rows in [450, 100] {
        let device = layer.run(&rig, &[(&x, 0, n - rows, rows)]);
        let host = |w: &HostWeights, x: &Inputs| {
            reference::layer_attention(&w.layer(false), &x.view(n), n - rows..n)
        };
        let passes = |host: &[f32]| errors(&device, host, LAYER).is_ok();
        assert!(passes(&host(&w, &x)), "the control's own case");

        // Every key a position later, as an off-by-one in the cache would be.
        let mut late = x.clone();
        late.kv.rotate_right(KEY);
        assert!(!passes(&host(&w, &late)));
        // One key of the 512 gone.
        let mut lost = x.clone();
        lost.kv[850 * KEY..851 * KEY].fill(0.0);
        assert!(!passes(&host(&w, &lost)));
        // No sink.
        let mut bare = HostWeights::random(&mut Xorshift64Star::new(52), 32);
        bare.sinks.fill(-1e9);
        assert!(!passes(&host(&bare, &x)));
    }
}
