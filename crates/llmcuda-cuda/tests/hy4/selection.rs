//! The indexer's scores and picks, from pool keys given outright.

use cudarc::driver::CudaSlice;
use llmcuda_backend::{Backend, Collective};
use llmcuda_cuda::device::driver_available;
use llmcuda_cuda::kernels::hy4::{
    Hy4Limits, Hy4Scratch, IndexerInputs, LayerCaches, OPEN_RING_BYTES, Pass, RowFormat, Segment,
    Slot, pool_key_bytes, pool_key_place, slot_table,
};
use llmcuda_cuda::{Comm, CommConfig, CommError, Cuda, Rank, Team};
use llmcuda_kernels::f16::{round_through_f16, to_f16_bits};
use llmcuda_kernels::hy4 as reference;
use llmcuda_kernels::hy4::{INDEX_DIM, PICKS, POOL, VALUE};
use llmcuda_kernels::rng::Xorshift64Star;

use crate::gate::{HALF_ULP, exchanged, host_scores, rms};
use crate::rig::{DevicePass, DeviceWeights, HostWeights, Inputs, Rig, alone, limits, rig};

/// The last `rows` positions of a sequence whose pool keys are given: a pass
/// of them, and the caches it reads.
struct Asked {
    pass: DevicePass,
    caches: LayerCaches,
    /// What the caches point to.
    _held: (CudaSlice<u16>, CudaSlice<u64>),
}

fn asked(rig: &Rig, x: &Inputs, keys: &[f32], start: usize, rows: usize) -> Asked {
    let pools = placed(rig, keys);
    let slots = rig.up(&[0u64, Cuda::address(&pools, &rig.stream).raw(), 0]);
    // The inputs hold only the rows that ask: they are the pass's rows
    // 0.., at positions `start..`.
    let segment = Segment {
        sequence: 0,
        start: start as u32,
        rows: rows as u32,
    };
    let mut pass = DevicePass::new(rig, &[(x, 0, 0, rows)]);
    pass.pass = Pass::new(&[segment]);
    pass.table = rig.up(pass.pass.table());
    let caches = LayerCaches {
        slots: Cuda::address(&slots, &rig.stream),
        format: RowFormat::Half,
        ring: 0,
    };
    Asked {
        pass,
        caches,
        _held: (pools, slots),
    }
}

/// Selects for the last `rows` positions of a sequence whose pool keys are
/// `keys`, and holds the pick to the device's own scores exactly.
///
/// Returns the picks, `[rows][511]`.
fn select(rig: &Rig, x: &Inputs, keys: &[f32], start: usize, rows: usize) -> Vec<i32> {
    let Asked {
        pass,
        caches,
        _held,
    } = asked(rig, x, keys, start, rows);
    let stride = pass.pass.pools().next_multiple_of(8);
    // As much as a forward has, where a long run of rows is picked for by way
    // of int8.
    let room = (stride * rows.next_multiple_of(8)).max(Hy4Limits::SCORE_BYTES / 4);
    let mut scores = rig.up(&vec![f32::NAN; room]);
    let mut own = rig.up(&vec![f32::NAN; stride * rows]);
    rig.kernels
        .score_pools(
            &rig.stream,
            &pass.view(),
            &caches,
            &pass.indexer(),
            0..rows,
            &mut own,
        )
        .expect("scores");
    let mut picks = rig.up(&vec![-1i32; rows * PICKS]);
    rig.kernels
        .select(
            &rig.stream,
            &pass.view(),
            &caches,
            &pass.indexer(),
            &mut scores,
            &mut picks,
        )
        .expect("select");
    let (scores, picks) = (rig.down(&own), rig.down(&picks));
    for (r, picks) in picks.as_chunks::<PICKS>().0.iter().enumerate() {
        let visible = (start + r) / POOL;
        let own = &scores[r * stride..][..visible];
        if visible <= PICKS {
            assert!(picks.iter().all(|&p| p == -1));
            continue;
        }
        let best: Vec<i32> = reference::best_pools(own, PICKS)
            .iter()
            .map(|&p| p as i32)
            .collect();
        assert_eq!(picks[..], best, "row {r} of its own scores");
    }
    // In slices of three rows, the same.
    let mut few = rig.up(&vec![f32::NAN; stride * 3]);
    let mut again = rig.up(&vec![-1i32; rows * PICKS]);
    rig.kernels
        .select(
            &rig.stream,
            &pass.view(),
            &caches,
            &pass.indexer(),
            &mut few,
            &mut again,
        )
        .expect("select in slices");
    assert_eq!(rig.down(&again), picks);
    picks
}

#[test]
fn the_selection_is_the_references_at_every_length() {
    let Some(rig) = rig() else { return };
    let mut rng = Xorshift64Star::new(46);
    // About the budget, each way a thread holds its share of a row, and the
    // million-position end.
    for (pools, rows) in [
        (512, 9),
        (2_048, 3),
        (2_050, 16),
        (8_190, 11),
        (9_000, 7),
        (65_540, 5),
        (262_143, 9),
    ] {
        let start = pools * POOL - 2;
        let x = Inputs::random(&mut rng, 16, rows, 1.0);
        let keys = rng.vec_f32((pools + 4) * INDEX_DIM, -1.5, 1.5);
        let picks = select(&rig, &x, &keys, start, rows);
        let rounded: Vec<f32> = keys.iter().map(|&v| round_through_f16(v)).collect();
        let mut moved = 0;
        let mut chosen = 0;
        std::thread::scope(|scope| {
            let threads: Vec<_> = picks
                .as_chunks::<PICKS>()
                .0
                .iter()
                .enumerate()
                .map(|(r, picks)| {
                    let (x, rounded) = (&x, &rounded);
                    scope.spawn(move || {
                        let visible = (start + r) / POOL;
                        if visible <= PICKS {
                            return None;
                        }
                        let scores = host_scores(x, rounded, r, visible);
                        // Two half ulps of a score's own size.
                        Some(exchanged(picks, &scores, 2.0 * HALF_ULP * rms(&scores)))
                    })
                })
                .collect();
            for t in threads {
                if let Some(m) = t.join().expect("the row agrees") {
                    moved += m;
                    chosen += PICKS;
                }
            }
        });
        println!("{pools} pools: {moved} of {chosen} picks exchanged within rounding");
        assert!(chosen > 0 && moved * 50 <= chosen);
    }
}

#[test]
fn ties_go_to_the_earlier_pool_however_many_there_are() {
    let Some(rig) = rig() else { return };
    let mut rng = Xorshift64Star::new(47);
    for pools in [600, 5_000, 20_000, 70_000] {
        let mut x = Inputs::random(&mut rng, 16, 2, 1.0);
        let start = pools * POOL;
        // Every score zero: the first 511.
        x.index_w.fill(0.0);
        let keys = rng.vec_f32((pools + 1) * INDEX_DIM, -1.5, 1.5);
        let picks = select(&rig, &x, &keys, start, 2);
        assert!(
            picks
                .iter()
                .zip((0..PICKS as i32).cycle())
                .all(|(a, b)| *a == b)
        );
        // Three hundred pools over an ocean of equals, and some under it.
        let x = first_element(&mut rng, 2);
        let mut keys = vec![0.0f32; (pools + 1) * INDEX_DIM];
        let mut over = Vec::new();
        for p in 0..pools {
            keys[p * INDEX_DIM] = 0.5;
            if p % 7 == 3 {
                keys[p * INDEX_DIM] = 0.25;
            } else if p > pools - 400 && over.len() < 300 {
                keys[p * INDEX_DIM] = 0.75 + p as f32 / 65_536.0;
                over.push(p as i32);
            }
        }
        let picks = select(&rig, &x, &keys, start, 2);
        let mut expected: Vec<i32> = (0..pools as i32)
            .filter(|p| p % 7 != 3 && !over.contains(p))
            .take(PICKS - 300)
            .collect();
        expected.extend(&over);
        expected.sort_unstable();
        assert_eq!(picks[..PICKS], expected, "{pools} pools");
    }
}

/// Inputs whose every row scores a pool by its key's first element alone.
fn first_element(rng: &mut Xorshift64Star, rows: usize) -> Inputs {
    let mut x = Inputs::random(rng, 16, rows, 1.0);
    x.index_w.fill(1.0);
    x.index_q.fill(0.0);
    for q in x.index_q.as_chunks_mut::<INDEX_DIM>().0.iter_mut() {
        q[0] = 1.0;
    }
    x
}

#[test]
fn a_floor_guessed_wrong_costs_nothing_but_time() {
    let Some(rig) = rig() else { return };
    let mut rng = Xorshift64Star::new(48);
    for (pools, rows) in [
        (60_000usize, 2usize),
        (262_100, 3),
        (60_000, 17),
        (60_000, 70),
        (262_100, 64),
    ] {
        let x = first_element(&mut rng, rows);
        // The pools a long sequence's floor is a sample of: `hy_place_pool`.
        {
            // One of sixteen at least for a long run.
            let step = pools.div_ceil(8_192).max(if rows < 64 { 1 } else { 16 });
            let sample = |p: usize| {
                let hash = ((p / step) as u32).wrapping_mul(0x9E37_79B1) >> 16;
                p / step * step + ((hash as usize * step) >> 16)
            };
            let mut keys = vec![0.0f32; (pools + rows) * INDEX_DIM];
            let value = |p: usize| 0.25 + (p * 7_919 % 1_021) as f32 / 8_192.0;
            // Every pool that is not sampled over all of those that are: a
            // list many times too long.
            for p in 0..pools {
                keys[p * INDEX_DIM] = value(p) + if p != sample(p) { 0.5 } else { 0.0 };
            }
            select(&rig, &x, &keys, pools * POOL, rows);
            // Four hundred over the rest, every one of them sampled: a list
            // too short.
            for p in 0..pools {
                let over = p == sample(p) && p / step < 400;
                keys[p * INDEX_DIM] = value(p) + if over { 0.5 } else { 0.0 };
            }
            select(&rig, &x, &keys, pools * POOL, rows);
        }
    }
}

/// A long run of rows, whose pools are first looked through in int8: the
/// picks are still those of the scores, to the last one, whatever the bound
/// on what int8 loses has to allow for.
#[test]
fn a_wide_pass_picks_by_its_scores_and_not_by_their_int8() {
    let Some(rig) = rig() else { return };
    let mut rng = Xorshift64Star::new(54);
    let bell = |rng: &mut Xorshift64Star, n: usize| -> Vec<f32> {
        let mut sum = rng.vec_f32(n, -0.5, 0.5);
        for _ in 0..7 {
            let more = rng.vec_f32(n, -0.5, 0.5);
            sum.iter_mut().zip(more).for_each(|(s, m)| *s += m);
        }
        sum
    };
    for (pools, rows) in [(8_193, 64), (9_000, 97), (40_001, 300), (262_100, 64)] {
        let start = pools * POOL - 3;
        let n = (pools + rows) * INDEX_DIM;
        for case in 0..7 {
            let mut x = Inputs::random(&mut rng, 16, rows, 1.0);
            let mut keys = bell(&mut rng, n);
            match case {
                0 => {}
                // Heads that point the same way, and some that count against.
                1 => {
                    for q in x.index_q.chunks_mut(16 * INDEX_DIM) {
                        let first = q[..INDEX_DIM].to_vec();
                        for (h, q) in q.as_chunks_mut::<INDEX_DIM>().0.iter_mut().enumerate() {
                            let own = 0.1 * h as f32;
                            q.iter_mut()
                                .zip(&first)
                                .for_each(|(q, f)| *q = f + own * *q);
                        }
                    }
                    x.index_w.iter_mut().step_by(3).for_each(|w| *w = -*w);
                }
                // One element so large that a code is worth a tenth of the
                // others, in keys and in queries.
                2 => {
                    keys.iter_mut().step_by(131).for_each(|k| *k *= 40.0);
                    x.index_q.iter_mut().step_by(129).for_each(|q| *q *= 40.0);
                }
                // All pools one key and a little: scores closer to one
                // another than int8 can tell.
                3 => {
                    let one = keys[..INDEX_DIM].to_vec();
                    for key in keys.as_chunks_mut::<INDEX_DIM>().0 {
                        key.iter_mut()
                            .zip(&one)
                            .for_each(|(k, o)| *k = o + 0.01 * *k);
                    }
                }
                // Some thousand such pools over all others: a row has more to
                // score than a block has room for, and at the greatest depth
                // a list it takes in two parts.
                4 => {
                    let one: Vec<f32> = keys[..INDEX_DIM].iter().map(|k| 4.0 * k).collect();
                    let alike = if pools > 65_536 { 12_000 } else { 6_000 };
                    let keys = keys.as_chunks_mut::<INDEX_DIM>().0;
                    for p in 0..alike {
                        let key = &mut keys[p * pools / alike];
                        key.iter_mut()
                            .zip(&one)
                            .for_each(|(k, o)| *k = o + 0.004 * *k);
                    }
                }
                // All pools the same: no list has room for them, and the picks
                // are the first.
                5 => {
                    let one = keys[..INDEX_DIM].to_vec();
                    let keys = keys.as_chunks_mut::<INDEX_DIM>().0;
                    keys.iter_mut().for_each(|key| key.copy_from_slice(&one));
                }
                // Queries of nothing, whose rows are left among others that
                // are not, and pools of nothing.
                _ => {
                    x.index_q[..3 * 16 * INDEX_DIM].fill(0.0);
                    for key in keys.as_chunks_mut::<INDEX_DIM>().0.iter_mut().step_by(5) {
                        key.fill(0.0);
                    }
                }
            }
            println!("{pools} pools, {rows} rows, case {case}");
            select(&rig, &x, &keys, start, rows);
        }
    }
}

/// What a rank of [`cards_that_share_a_selection_have_all_of_it`] has ready
/// before it meets the other: each pass on its card, and its picks alone.
struct Ready {
    rig: Rig,
    asked: Vec<(Asked, usize)>,
    scores: CudaSlice<f32>,
    alone: Vec<Vec<i32>>,
}

impl Ready {
    /// The picks of case `case`, with whoever is `among`.
    fn pick(&mut self, case: usize, among: Option<&Comm>) -> Vec<i32> {
        let (rig, (a, rows)) = (&self.rig, &self.asked[case]);
        let mut picks = rig.up(&vec![-1i32; (rows + 1) * PICKS]);
        let own = a.pass.indexer();
        let (view, x) = (a.pass.view(), IndexerInputs { among, ..own });
        rig.kernels
            .select(
                &rig.stream,
                &view,
                &a.caches,
                &x,
                &mut self.scores,
                &mut picks,
            )
            .expect("select");
        rig.down(&picks)
    }
}

/// Two cards that share a pass's selection each pick for half of its rows, or
/// each look through half of the pools for all of a few, and both have what
/// one alone has: of a row more than halves divide too, kept whole and by
/// lists, with rows that see too few pools to pick, and where the lists of
/// both have no room.
///
/// For some rounds, so that each exchange finds in the mailboxes what others
/// of other shapes have left there.
#[test]
fn cards_that_share_a_selection_have_all_of_it() {
    const ROUNDS: usize = 40;
    let _card = alone();
    if !driver_available() {
        println!("SKIPPED: no CUDA driver present");
        return;
    }
    let cards = Cuda::device_count().expect("counted");
    let mut rng = Xorshift64Star::new(49);
    let cases: Vec<_> = [
        (500, 90),
        (600, 64),
        (9_000, 65),
        (60_000, 201),
        (3_000, 63),
        (65_537, 1),
        (70_001, 20),
        (66_000, 33),
    ]
    .into_iter()
    .map(|(pools, rows)| {
        let x = Inputs::random(&mut rng, 16, rows, 1.0);
        let keys = rng.vec_f32((pools + rows) * INDEX_DIM, -1.5, 1.5);
        (x, keys, pools * POOL, rows)
    })
    .collect();
    // Kernels are loaded, and run a first time, before the ranks meet: see
    // `alone`.
    let made = |rank: &Rank| {
        let rig = Rig::of(rank);
        let on_card = |(x, keys, start, rows): &(Inputs, Vec<f32>, usize, usize)| {
            (asked(&rig, x, keys, *start, *rows), *rows)
        };
        let mut ready = Ready {
            asked: cases.iter().map(on_card).collect(),
            scores: rig.up(&vec![f32::NAN; 40 * 8_192]),
            alone: Vec::new(),
            rig,
        };
        for case in 0..cases.len() {
            let alone = ready.pick(case, None);
            ready.alone.push(alone);
        }
        Ok::<_, CommError>(ready)
    };
    let mut team = Team::new(&[0, 1 % cards], &CommConfig::tensor(), made).expect("the cards join");
    team.run(|rank, ready| {
        for (round, case) in (0..ROUNDS).flat_map(|r| (0..cases.len()).map(move |c| (r, c))) {
            let shared = ready.pick(case, Some(&rank.comm));
            // A rank that gave the other up has written nothing.
            rank.comm.check()?;
            let (_, _, start, rows) = &cases[case];
            let row = (0..*rows).find(|r| {
                let row = r * PICKS..(r + 1) * PICKS;
                ready.alone[case][row.clone()] != shared[row]
            });
            let me = rank.comm.rank();
            assert_eq!(
                row, None,
                "round {round}, {rows} rows from {start}, on {me}"
            );
        }
        Ok::<_, CommError>(())
    })
    .unwrap_or_else(|e| panic!("{e}"));
}

/// Pool keys where the kernels look for them.
fn placed(rig: &Rig, keys: &[f32]) -> CudaSlice<u16> {
    let mut halves = vec![0xffffu16; pool_key_bytes(keys.len() / INDEX_DIM * POOL) / 2];
    for (p, key) in keys.as_chunks::<INDEX_DIM>().0.iter().enumerate() {
        for (i, &v) in key.iter().enumerate() {
            halves[pool_key_place(p, i)] = to_f16_bits(v);
        }
    }
    rig.up(&halves)
}

/// A decode step chooses in the launch its layer begins with, and picks what
/// `Hy4Kernels::select` does: at both ends of what each keeps, in one row
/// and eight, with scores all different, of seven values, and all the same.
#[test]
fn a_decode_step_picks_what_the_selection_does() {
    let Some(rig) = rig() else { return };
    let cases = [
        (513, 3),
        (2_049, 8),
        (8_192, 1),
        (8_192, 8),
        (8_193, 4),
        (70_001, 8),
        (262_140, 1),
        (262_140, 3),
    ];
    decode_steps_pick(&rig, None, &cases);
}

/// The same where two cards each look through half of the pools: both pick
/// what one that looks through all of them does.
#[test]
fn cards_that_share_a_decode_steps_scan_pick_the_same() {
    let _card = alone();
    if !driver_available() {
        println!("SKIPPED: no CUDA driver present");
        return;
    }
    let ordinals = [0, 1 % Cuda::device_count().expect("counted")];
    let made = |rank: &Rank| Ok::<_, CommError>(Rig::of(rank));
    let mut team = Team::new(&ordinals, &CommConfig::tensor(), made).expect("the cards join");
    team.run(|rank, rig| {
        let cases = [(8_193, 2), (65_536, 1), (70_001, 8), (262_140, 3)];
        decode_steps_pick(rig, Some(&rank.comm), &cases);
        Ok::<_, CommError>(())
    })
    .unwrap_or_else(|e| panic!("{e}"));
}

/// Layers of one row a sequence, for `cases` of pools and sequences, against
/// the selection of one card.
fn decode_steps_pick(rig: &Rig, among: Option<&Comm>, cases: &[(usize, usize)]) {
    let mut rng = Xorshift64Star::new(53);
    let w = HostWeights::random(&mut rng, 16);
    let weights = DeviceWeights::new(rig, &w);
    for &(pools, sequences) in cases {
        let latent = Cuda::alloc_zeros::<u8>(&rig.stream, RowFormat::Half.bytes(pools * POOL + 4))
            .expect("latent cache");
        let open: Vec<_> = (0..sequences)
            .map(|_| rig.up(&vec![0.0f32; OPEN_RING_BYTES / 4]))
            .collect();
        for case in 0..3 {
            let mut x = match case {
                1 => first_element(&mut rng, sequences),
                _ => Inputs::random(&mut rng, 16, sequences, 1.0),
            };
            let mut keys = rng.vec_f32((pools + 1) * INDEX_DIM, -1.5, 1.5);
            if case == 1 {
                for (p, key) in keys.as_chunks_mut::<INDEX_DIM>().0.iter_mut().enumerate() {
                    key[0] = (p * 7_919 % 7) as f32 / 8.0;
                }
            } else if case == 2 {
                x.index_w.fill(0.0);
            }
            // No row completes a pool, so all may share the keys; each sees
            // one fewer than the one before.
            let segments: Vec<Segment> = (0..sequences)
                .map(|s| Segment {
                    sequence: s as u32,
                    start: ((pools - s) * POOL + s % 3) as u32,
                    rows: 1,
                })
                .collect();
            let mut pass = DevicePass::new(rig, &[(&x, 0, 0, sequences)]);
            pass.pass = Pass::new(&segments);
            pass.table = rig.up(pass.pass.table());
            let keys = placed(rig, &keys);
            let slots: Vec<Slot> = open
                .iter()
                .map(|open| Slot {
                    latent: Cuda::address(&latent, &rig.stream),
                    pools: Cuda::address(&keys, &rig.stream),
                    open: Cuda::address(open, &rig.stream),
                })
                .collect();
            let slots = rig.up(&slot_table(&slots));
            let caches = LayerCaches {
                slots: Cuda::address(&slots, &rig.stream),
                format: RowFormat::Half,
                ring: 0,
            };
            let limits = limits(sequences, 16, pools * POOL + 4);
            let mut scratch = Hy4Scratch::new(&rig.stream, limits).expect("scratch");
            let mut out = rig.up(&vec![0.0f32; sequences * 16 * VALUE]);
            let mut scores = rig.up(&vec![
                0.0f32;
                sequences * pools.max(8_192).next_multiple_of(8)
            ]);
            let mut picks = rig.up(&vec![0i32; sequences * PICKS]);
            let (stream, view, indexer) = (&rig.stream, pass.view(), pass.indexer());
            let shared = IndexerInputs {
                among,
                ..pass.indexer()
            };
            // Twice: the first leaves the launch's counts as it found them.
            for _ in 0..2 {
                rig.kernels
                    .sparse_layer(
                        stream,
                        &view,
                        &caches,
                        &weights.layer(),
                        &weights.indexer(),
                        &pass.q,
                        &pass.kv,
                        &shared,
                        &mut scratch,
                        &mut out,
                    )
                    .expect("the layer runs");
                let step = rig.down(&scratch.picks);
                if let Some(comm) = among {
                    comm.check().expect("the cards met");
                }
                rig.kernels
                    .select(stream, &view, &caches, &indexer, &mut scores, &mut picks)
                    .expect("select");
                let whole = rig.down(&picks);
                for (s, (a, b)) in step.chunks(PICKS).zip(whole.chunks(PICKS)).enumerate() {
                    assert!(
                        (pools - s) <= PICKS || a == b,
                        "case {case}, {pools} pools, row {s} of {sequences}"
                    );
                }
            }
        }
    }
}
