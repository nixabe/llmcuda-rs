use super::*;
use crate::compare::{Tolerance, assert_matches};
use crate::mrope::MropePos;
use crate::rng::Xorshift64Star;

const TIGHT: Tolerance = Tolerance {
    max_abs_error: 2e-5,
    max_rel_error: f32::INFINITY,
    min_cosine_similarity: 1.0 - 1e-6,
    allow_non_finite: false,
};

#[test]
fn a_pair_turns_by_its_own_component() {
    let base = turn(MropePos { t: 5, h: 5, w: 5 }, WINDOW_BASE);
    let changed = |pos| -> Vec<usize> {
        let other = turn(pos, WINDOW_BASE);
        (0..ROPE / 2).filter(|&i| other[i] != base[i]).collect()
    };
    let every = |from: usize| (from..30).step_by(3).collect::<Vec<_>>();
    assert_eq!(changed(MropePos { t: 5, h: 9, w: 5 }), every(1));
    assert_eq!(changed(MropePos { t: 5, h: 5, w: 9 }), every(2));
    let mut time = every(0);
    time.extend([30, 31]);
    assert_eq!(changed(MropePos { t: 9, h: 5, w: 5 }), time);
}

#[test]
fn a_rotation_moves_neighbours_and_keeps_products_relative() {
    // The product of a query at p and a key at j is a function of p - j.
    let mut rng = Xorshift64Star::new(3);
    let (q, k) = (rng.vec_f32(ROPE, -1.0, 1.0), rng.vec_f32(ROPE, -1.0, 1.0));
    let product = |p: u32, j: u32| {
        let (mut q, mut k) = (q.clone(), k.clone());
        rotate(&mut q, &turn(MropePos::text(p), SPARSE_BASE));
        rotate(&mut k, &turn(MropePos::text(j), SPARSE_BASE));
        dot(&q, &k)
    };
    assert!((product(9, 4) - product(1_000_005, 1_000_000)).abs() < 1e-5);
    assert!((product(9, 4) - product(9, 5)).abs() > 1e-3);

    let mut one = vec![0.0f32; ROPE];
    one[6] = 1.0;
    rotate(&mut one, &turn(MropePos::text(3), WINDOW_BASE));
    let moved: Vec<usize> = (0..ROPE).filter(|&i| one[i] != 0.0).collect();
    assert_eq!(moved, [6, 7], "pair 3 is elements 6 and 7");
}

/// Random weights of a layer with `heads` heads.
struct Weights {
    heads: usize,
    k_b: Vec<f32>,
    v_b: Vec<f32>,
    sinks: Vec<f32>,
    kv_norm: Vec<f32>,
    square: [Vec<f32>; 2],
    ape: Vec<f32>,
    norms: [Vec<f32>; 2],
}

impl Weights {
    fn new(rng: &mut Xorshift64Star, heads: usize) -> Self {
        let mut square = || rng.vec_f32(INDEX_DIM * INDEX_DIM, -0.2, 0.2);
        let square = [square(), square()];
        Self {
            heads,
            k_b: rng.vec_f32(heads * LATENT * NOPE, -0.05, 0.05),
            v_b: rng.vec_f32(heads * VALUE * LATENT, -0.05, 0.05),
            sinks: rng.vec_f32(heads, -1.0, 3.0),
            kv_norm: rng.vec_f32(LATENT, 0.5, 1.5),
            square,
            ape: rng.vec_f32(POOL * INDEX_DIM, -0.5, 0.5),
            norms: [
                rng.vec_f32(INDEX_DIM, 0.5, 1.5),
                rng.vec_f32(INDEX_DIM, 0.5, 1.5),
            ],
        }
    }

    fn indexer(&self) -> Indexer<'_> {
        Indexer {
            k_norm: &self.norms[0],
            value: &self.square[0],
            gate: &self.square[1],
            ape: &self.ape,
            comp_norm: &self.norms[1],
            eps: 1e-5,
        }
    }

    fn layer(&self, sparse: bool) -> LayerWeights<'_> {
        LayerWeights {
            heads: self.heads,
            k_b: &self.k_b,
            v_b: &self.v_b,
            sinks: &self.sinks,
            kv_norm: &self.kv_norm,
            eps: 1e-5,
            indexer: sparse.then(|| self.indexer()),
        }
    }
}

#[test]
fn absorbing_the_key_matrix_leaves_the_scores_alone() {
    // q . (k_b^T latent) = (k_b q) . latent: the multi-head form the
    // absorbed one stands for, a head at a time.
    let (heads, mut rng) = (3, Xorshift64Star::new(11));
    let w = Weights::new(&mut rng, heads);
    let q = rng.vec_f32(heads * QUERY, -1.0, 1.0);
    let kv = rng.vec_f32(KEY, -1.0, 1.0);
    let (tq, tk) = (
        turn(MropePos::text(40), WINDOW_BASE),
        turn(MropePos::text(33), WINDOW_BASE),
    );
    let row = latent_row(&kv, &w.kv_norm, 1e-5, &tk);
    let absorbed = absorbed_query(&q, &w.k_b, heads, &tq);
    for h in 0..heads {
        let k_b = &w.k_b[h * LATENT * NOPE..][..LATENT * NOPE];
        let mut key = vec![0.0f32; NOPE];
        for (row, l) in k_b.as_chunks::<NOPE>().0.iter().zip(&row[..LATENT]) {
            for (k, w) in key.iter_mut().zip(row) {
                *k += w * l;
            }
        }
        key.extend_from_slice(&row[LATENT..]);
        let mut query = q[h * QUERY..][..QUERY].to_vec();
        rotate_tail(&mut query, &tq);
        let whole = dot(&query, &key);
        let absorbed = dot(&absorbed[h * KEY..][..KEY], &row);
        assert!(
            (whole - absorbed).abs() < 2e-5,
            "{whole} against {absorbed}"
        );
    }
}

#[test]
fn a_window_read_out_of_the_latent_is_the_one_read_in_it() {
    let (heads, n, mut rng) = (3, 20, Xorshift64Star::new(12));
    let w = Weights::new(&mut rng, heads);
    let at = |p: usize| turn(MropePos::text(p as u32), WINDOW_BASE);
    let cache: Vec<Vec<f32>> = (0..n)
        .map(|p| latent_row(&rng.vec_f32(KEY, -1.0, 1.0), &w.kv_norm, 1e-5, &at(p)))
        .collect();
    let rows: Vec<Unfolded> = cache
        .iter()
        .map(|row| unfold_row(row, &w.k_b, &w.v_b, heads))
        .collect();
    let q = rng.vec_f32(heads * QUERY, -4.0, 4.0);
    let (keys, sinks) = ((3..n).collect::<Vec<_>>(), [0.5, -30.0, 2.0]);
    let absorbed = absorbed_query(&q, &w.k_b, heads, &at(n - 1));
    let read = attend(&absorbed, &cache.concat(), &keys, &sinks);
    let folded = project_heads(&w.v_b, &read, heads);
    let unfolded = attend_unfolded(&turned_query(&q, &at(n - 1)), rows[3..].iter(), &sinks);
    assert!(folded.iter().any(|v| v.abs() > 1e-2));
    for (a, b) in folded.iter().zip(&unfolded) {
        assert!((a - b).abs() < 2e-5, "{a} against {b}");
    }
}

#[test]
fn a_sink_takes_weight_and_gives_nothing() {
    let mut rng = Xorshift64Star::new(5);
    let q = rng.vec_f32(3 * KEY, -1.0, 1.0);
    let cache = rng.vec_f32(9 * KEY, -1.0, 1.0);
    let keys: Vec<usize> = (0..9).collect();
    let out = attend(&q, &cache, &keys, &[f32::NEG_INFINITY, 80.0, 1.5]);

    // Without a sink the weights sum to one: every value one, output one.
    let mut ones = cache.clone();
    for row in ones.as_chunks_mut::<KEY>().0.iter_mut() {
        row[LATENT - 1] = 1.0;
    }
    let q0 = [&q[..LATENT - 1], &[0.0], &q[LATENT..KEY]].concat();
    let plain = attend(&q0, &ones, &keys, &[f32::NEG_INFINITY]);
    assert!((plain[LATENT - 1] - 1.0).abs() < 1e-6);
    let sunk = attend(&q0, &ones, &keys, &[1.0]);
    assert!(sunk[LATENT - 1] < 0.95 && sunk[LATENT - 1] > 0.5);

    assert!(out[..LATENT].iter().any(|v| v.abs() > 1e-2));
    assert!(out[LATENT..2 * LATENT].iter().all(|v| v.abs() < 1e-12));
}

#[test]
fn a_pool_of_equal_gates_is_the_mean_of_its_values() {
    let mut rng = Xorshift64Star::new(8);
    let w = Weights::new(&mut rng, 1);
    let zeros = vec![0.0f32; INDEX_DIM * INDEX_DIM];
    let ones = vec![1.0f32; INDEX_DIM];
    let ix = Indexer {
        gate: &zeros,
        ape: &zeros[..POOL * INDEX_DIM],
        comp_norm: &ones,
        ..w.indexer()
    };
    let raw = rng.vec_f32(POOL * INDEX_DIM, -1.0, 1.0);
    let still = turn(MropePos::text(0), SPARSE_BASE);
    let mut mean = vec![0.0f32; INDEX_DIM];
    for raw in raw.as_chunks::<INDEX_DIM>().0.iter() {
        for (m, v) in mean.iter_mut().zip(ix.member(raw).0) {
            *m += v / POOL as f32;
        }
    }
    let mean = crate::norm::rms_norm(&mean, &ones, ix.eps);
    assert_matches(&pool_key(&ix, &raw, &still), &mean, &TIGHT);

    // The place in the pool matters: exchanging two members moves the key
    // once the places have biases of their own.
    let biased = Indexer { ape: &w.ape, ..ix };
    let swapped = [&raw[INDEX_DIM..2 * INDEX_DIM], &raw[..INDEX_DIM]].concat();
    let swapped = [&swapped[..], &raw[2 * INDEX_DIM..]].concat();
    let (a, b) = (
        pool_key(&biased, &raw, &still),
        pool_key(&biased, &swapped, &still),
    );
    assert!(a.iter().zip(&b).any(|(a, b)| (a - b).abs() > 1e-3));
}

#[test]
fn the_best_pools_are_ascending_and_ties_go_to_the_earlier() {
    assert_eq!(best_pools(&[1.0, 3.0, 2.0, 3.0, 2.0], 3), [1, 2, 3]);
    assert_eq!(best_pools(&[0.0; 6], 2), [0, 1]);
    assert_eq!(best_pools(&[5.0, -1.0], 511), [0, 1]);
    assert_eq!(best_pools(&[-2.0, -1.0, 0.0], 1), [2]);
}

#[test]
fn a_query_sees_whole_pools_before_its_own_and_its_own_up_to_itself() {
    assert_eq!(sparse_keys(9, &[0]), [0, 1, 2, 3, 8, 9]);
    assert_eq!(sparse_keys(3, &[]), [0, 1, 2, 3]);
    assert_eq!(sparse_keys(4, &[0]), [0, 1, 2, 3, 4]);
    let mut positions: Vec<_> = (0..600).map(MropePos::text).collect();
    assert_eq!(window_keys(&positions, 3), 0..=3);
    assert_eq!(window_keys(&positions, 511), 0..=511);
    assert_eq!(window_keys(&positions, 512), 1..=512);
    // Four positions, 8 to 11, of one time.
    for (i, at) in positions.iter_mut().enumerate().skip(8) {
        at.t = (i as u32 - 3).max(8);
    }
    assert_eq!(window_keys(&positions, 522), 8..=522);
    assert_eq!(window_keys(&positions, 523), 12..=523);
}

/// A sequence's projections.
struct Inputs {
    positions: Vec<MropePos>,
    q: Vec<f32>,
    kv: Vec<f32>,
    index: [Vec<f32>; 3],
}

impl Inputs {
    fn new(rng: &mut Xorshift64Star, heads: usize, n: usize) -> Self {
        Self {
            positions: (0..n as u32).map(MropePos::text).collect(),
            q: rng.vec_f32(n * heads * QUERY, -2.0, 2.0),
            kv: rng.vec_f32(n * KEY, -1.0, 1.0),
            index: [
                rng.vec_f32(n * INDEX_DIM, -1.0, 1.0),
                rng.vec_f32(n * INDEX_HEADS * INDEX_DIM, -1.0, 1.0),
                rng.vec_f32(n * INDEX_HEADS, -1.0, 1.0),
            ],
        }
    }

    fn view(&self) -> LayerInputs<'_> {
        LayerInputs {
            positions: &self.positions,
            q: &self.q,
            kv: &self.kv,
            index_k: &self.index[0],
            index_q: &self.index[1],
            index_w: &self.index[2],
        }
    }
}

#[test]
fn a_layer_reads_what_its_kind_says() {
    let (heads, n) = (2, 2_100);
    let mut rng = Xorshift64Star::new(21);
    let w = Weights::new(&mut rng, heads);
    let mut x = Inputs::new(&mut rng, heads, n);
    let rows = [n - 1];
    let read = |w: &LayerWeights, x: &Inputs| layer_attention(w, &x.view(), rows[0]..n);
    let (window, sparse) = (w.layer(false), w.layer(true));
    let (seen_w, seen_s) = (read(&window, &x), read(&sparse, &x));
    let picks = layer_picks(&w.indexer(), &x.view(), n - 1..n).remove(0);
    assert_eq!(picks.len(), PICKS);
    assert_eq!((n - 1) / POOL, 524, "more pools than are kept");

    // Changing a position's latent changes the output of exactly the layers
    // that read it.
    let skipped = (0..524).find(|p| !picks.contains(p)).expect("13 are") as usize;
    let taken = picks[0] as usize;
    let mut poke = |p: usize| {
        let old = x.kv[p * KEY];
        x.kv[p * KEY] += 5.0;
        let moved = (read(&window, &x) != seen_w, read(&sparse, &x) != seen_s);
        x.kv[p * KEY] = old;
        moved
    };
    assert!(!poke(n - WINDOW - 1).0);
    assert!(poke(n - WINDOW).0);
    assert!(poke(taken * POOL + 3).1);
    assert!(!poke(skipped * POOL + 1).1);
    assert_eq!(poke(n - 1), (true, true));
}
