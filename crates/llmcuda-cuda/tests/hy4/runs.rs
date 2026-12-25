//! A window layer's long runs of one sequence, which are read out of the
//! latent.

use llmcuda_cuda::kernels::hy4::{RUN_ROWS, RowFormat, WINDOW, window_ring};
use llmcuda_kernels::rng::Xorshift64Star;

use crate::gate::{LAYER, against_reference, gate};
use crate::rig::{HostWeights, Inputs, Layer, limits, rig};

/// From the first position, where a row has fewer keys than a window, to past
/// the ring; blocks of rows whole and cut anywhere.
#[test]
fn a_long_run_matches_at_every_cut_and_past_its_ring() {
    let Some(rig) = rig() else { return };
    let mut rng = Xorshift64Star::new(61);
    for (heads, format) in [
        (64, RowFormat::Half),
        (32, RowFormat::Q8_0),
        (16, RowFormat::Half),
    ] {
        let w = HostWeights::random(&mut rng, heads);
        let x = Inputs::text(&mut rng, heads, 2_010, 6.0);
        let ring = window_ring(WINDOW, 600, 0);
        let l = limits(600, heads, 0);
        let mut layer = Layer::new(&rig, &w, false, format, ring, 0, 1, l);
        let mut at = 0;
        for rows in [RUN_ROWS, RUN_ROWS + 1, 600, 1, 512] {
            let what = format!("{heads} heads, {format:?}");
            against_reference(&rig, &mut layer, &w, &x, at, rows, &what);
            at += rows;
        }
        assert_eq!(at, x.positions.len());
        assert!(at > ring + WINDOW);
    }
}

/// Runs of many sequences in a pass, short ones between them: a long run has
/// the bits it has alone, however many others there are.
#[test]
fn long_and_short_runs_share_a_pass() {
    let Some(rig) = rig() else { return };
    let mut rng = Xorshift64Star::new(62);
    let heads = 16;
    let w = HostWeights::random(&mut rng, heads);
    // `(start, rows)` of a sequence each. Nine are long, and one a row short
    // of it.
    let runs = [
        (3, 5),
        (0, 450),
        (700, 500),
        (411, 1),
        (1, 447),
        (90, 448),
        (300, 451),
        (512, 449),
        (513, 448),
        (640, 470),
        (77, 448),
        (650, 7),
        (600, 460),
    ];
    let long = |rows: usize| rows >= RUN_ROWS;
    let x: Vec<Inputs> = runs
        .iter()
        .map(|&(start, rows)| Inputs::text(&mut rng, heads, start + rows, 6.0))
        .collect();
    let l = limits(runs.iter().map(|r| r.1).sum(), heads, 0);
    for format in [RowFormat::Half, RowFormat::Q8_0] {
        let ring = window_ring(WINDOW, 500, 0);
        let mut layer = Layer::new(&rig, &w, false, format, ring, 0, runs.len(), l);
        let takes: Vec<_> = runs
            .iter()
            .enumerate()
            .map(|(s, &(start, rows))| (&x[s], s as u32, start, rows))
            .collect();
        for &(x, s, start, _) in &takes {
            for at in (0..start).step_by(200) {
                layer.feed(&rig, &[(x, s, at, 200.min(start - at))]);
            }
        }
        let together = layer.run(&rig, &takes);
        let (mut at, mut longs) = (0, 0);
        for take in takes {
            let alone = layer.run(&rig, &[take]);
            let beside = &together[at..][..alone.len()];
            at += alone.len();
            longs += usize::from(long(take.3));
            if long(take.3) {
                assert!(beside == alone, "{format:?}, {} from {}", take.3, take.2);
            }
            let what = format!("{format:?}, {} rows from {}, not alone", take.3, take.2);
            gate(&what, beside, &alone, LAYER);
        }
        assert_eq!(longs, 9);
    }
}
