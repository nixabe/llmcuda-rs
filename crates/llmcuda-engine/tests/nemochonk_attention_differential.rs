//! `nemochonk`'s attention kernels against the CPU reference: the index
//! keys, the pick of positions and the attention over them.
//!
//! Skips without a device, and says so.

use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream};
use llmcuda_backend::{Backend, Element};
use llmcuda_cuda::Cuda;
use llmcuda_cuda::device::driver_available;
use llmcuda_cuda::kernels::nemo::{
    Attend, CacheRow, GEMV_MAX_ROWS, HEAD_DIM, INDEX_DIM, INDEX_HEADS, KeyValue, NemoKernels,
    Q_HEADS, RowAt,
};
use llmcuda_kernels::f16::{from_f16_bits, to_f16_bits};
use llmcuda_kernels::nemochonk::{indexer_score, layer_norm, sparse_selection};
use llmcuda_kernels::quant::quantize_q8_0;
use llmcuda_kernels::rng::Xorshift64Star;

fn device() -> Option<(Arc<CudaStream>, NemoKernels)> {
    if !driver_available() {
        println!("SKIPPED: no CUDA driver on this host");
        return None;
    }
    let ctx = Cuda::open(0).expect("device 0 opens");
    let stream = Cuda::default_stream(&ctx);
    let kernels = NemoKernels::new(&ctx).expect("the kernels compile");
    Some((stream, kernels))
}

fn up<T: Element>(stream: &Arc<CudaStream>, host: &[T]) -> CudaSlice<T> {
    Cuda::upload(stream, host).unwrap()
}

fn address<T: Element>(stream: &Arc<CudaStream>, buffer: &CudaSlice<T>) -> u64 {
    Cuda::address(buffer, stream).raw()
}

fn halves(x: &[f32]) -> Vec<u16> {
    x.iter().map(|&v| to_f16_bits(v)).collect()
}

fn values(x: &[u16]) -> Vec<f32> {
    x.iter().map(|&v| from_f16_bits(v)).collect()
}

#[test]
fn the_layer_norm_matches_and_halves_round_once() {
    let Some((stream, k)) = device() else {
        return;
    };
    let mut rng = Xorshift64Star::new(61);
    for (rows, n) in [(1, 128), (33, 128), (5, 3072)] {
        let x = rng.vec_f32(rows * n, -1.0, 3.0);
        let (w, b) = (rng.vec_f32(n, 0.0, 2.0), rng.vec_f32(n, -1.0, 1.0));
        let want: Vec<f32> = x
            .chunks(n)
            .flat_map(|x| layer_norm(x, &w, &b, 1e-6))
            .collect();
        let mut half = Cuda::alloc_zeros::<u16>(&stream, rows * n).unwrap();
        let mut full = Cuda::alloc_zeros::<f32>(&stream, rows * n).unwrap();
        let (x, w, b) = (up(&stream, &x), up(&stream, &w), up(&stream, &b));
        k.layer_norm(
            &stream,
            &x,
            &w,
            &b,
            Some(&mut half),
            Some(&mut full),
            rows,
            n,
            1e-6,
        )
        .unwrap();
        let got = Cuda::download(&stream, &full).unwrap();
        let worst = got
            .iter()
            .zip(&want)
            .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
        println!("layer norm {rows} x {n}: {worst:.2e}");
        assert!(worst < 5e-6, "{worst}");
        assert_eq!(Cuda::download(&stream, &half).unwrap(), halves(&got));
        let to = Cuda::alloc_zeros::<u16>(&stream, rows * n).unwrap();
        // SAFETY: `to` holds as many halves, and nothing else uses it.
        unsafe { k.put16(&stream, &full, address(&stream, &to), rows * n) }.unwrap();
        assert_eq!(Cuda::download(&stream, &to).unwrap(), halves(&got));
    }
}

/// How the index keys and queries of a case are drawn.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Draw {
    /// Scores all different, or nearly.
    Spread,
    /// Scores close together: the last bin searched is a narrow one.
    Near,
    /// Few distinct keys: long runs of equal scores.
    Few,
    /// No key answers any query: every score is zero.
    Zero,
}

/// Rows whose exact scores separate the budget's last pick from the next by
/// less than the scores' own rounding may differ from the reference; a pick
/// is then right when it is as good.
fn pick_is_as_good(got: &[i32], scores: &[f32], budget: usize, slack: f32) {
    assert_eq!(got.len(), budget);
    assert!(got.windows(2).all(|p| p[0] < p[1]), "not ascending");
    assert!(got[0] >= 0 && (got[budget - 1] as usize) < scores.len());
    let want = sparse_selection(scores, budget);
    let least = want
        .iter()
        .map(|&p| scores[p as usize])
        .fold(f32::INFINITY, f32::min);
    for &p in got {
        assert!(scores[p as usize] >= least - slack, "position {p}");
    }
    let mut in_got = vec![false; scores.len()];
    got.iter().for_each(|&p| in_got[p as usize] = true);
    for &p in &want {
        assert!(
            in_got[p as usize] || scores[p as usize] <= least + slack,
            "position {p} is missing"
        );
    }
}

#[test]
fn the_picked_positions_are_the_reference_s() {
    let Some((stream, k)) = device() else {
        return;
    };
    let mut rng = Xorshift64Star::new(62);
    let scale = 1.0 / ((INDEX_HEADS * INDEX_DIM) as f32).sqrt();
    for (first, rows, budget, tile) in [
        (0, 40, 16, 8),
        (30, 7, 64, 1),
        (2040, 24, 2048, 5),
        (20_000, 40, 2048, 34),
        (70_001, 3, 2048, 3),
        (20_001, 6, 2048, 6),
    ] {
        for draw in [Draw::Spread, Draw::Near, Draw::Few, Draw::Zero] {
            let total = first + rows;
            let mut keys = rng.vec_f32(total * INDEX_DIM, -1.0, 1.0);
            let mut q = rng.vec_f32(rows * INDEX_HEADS * INDEX_DIM, -1.0, 1.0);
            let mut w = rng.vec_f32(rows * INDEX_HEADS, -0.5, 2.0);
            match draw {
                Draw::Spread => {}
                Draw::Near => {
                    keys.iter_mut().for_each(|v| *v = 0.8 + 0.2 * *v);
                    q.iter_mut().for_each(|v| *v = v.abs());
                    w.iter_mut().for_each(|v| *v = v.abs() + 0.5);
                }
                Draw::Few => {
                    for p in 7..total {
                        keys.copy_within(
                            (p % 7) * INDEX_DIM..(p % 7 + 1) * INDEX_DIM,
                            p * INDEX_DIM,
                        );
                    }
                }
                Draw::Zero => {
                    keys.iter_mut().for_each(|v| *v = v.abs());
                    q.iter_mut().for_each(|v| *v = -v.abs());
                    w.iter_mut().for_each(|v| *v = v.abs());
                }
            }
            let index = up(&stream, &halves(&keys));
            let keys = values(&halves(&keys));
            let mut sel = up(&stream, &vec![-1i32; rows * budget]);
            let mut scores = Cuda::alloc_zeros::<f32>(&stream, tile * total + total / 2).unwrap();
            let work = NemoKernels::pick_workspace(tile.min(6));
            let mut work = Cuda::alloc_zeros::<u32>(&stream, work).unwrap();
            let at = Attend {
                first,
                rows,
                budget,
            };
            let (qd, wd) = (up(&stream, &q), up(&stream, &w));
            let mut q16 = Cuda::alloc_zeros::<u16>(&stream, q.len()).unwrap();
            if rows > GEMV_MAX_ROWS {
                q = values(&halves(&q));
            }
            // SAFETY: `index` holds `first + rows` rows of 128 halves.
            unsafe {
                let kv = KeyValue {
                    row: CacheRow::F16,
                    keys: 0,
                    values: 0,
                    index: address(&stream, &index),
                    capacity: total,
                };
                k.select(
                    &stream,
                    &qd,
                    &mut q16,
                    &wd,
                    kv,
                    &mut scores,
                    &mut work,
                    &mut sel,
                    at,
                    scale,
                )
            }
            .unwrap();
            let sel = Cuda::download(&stream, &sel).unwrap();
            for r in 0..rows {
                let got = &sel[r * budget..][..budget];
                if first + r < budget {
                    assert!(got.iter().all(|&p| p == -1), "row {r} needs no list");
                    continue;
                }
                let q = &q[r * INDEX_HEADS * INDEX_DIM..][..INDEX_HEADS * INDEX_DIM];
                let w: Vec<f32> = w[r * INDEX_HEADS..][..INDEX_HEADS]
                    .iter()
                    .map(|w| w * scale)
                    .collect();
                let scores: Vec<f32> = keys[..(first + r + 1) * INDEX_DIM]
                    .chunks(INDEX_DIM)
                    .map(|k| indexer_score(q, k, &w))
                    .collect();
                if draw == Draw::Zero {
                    // Every score equal: the earliest positions.
                    let want: Vec<i32> = (0..budget as i32).collect();
                    assert_eq!(got, want, "row {r}");
                }
                pick_is_as_good(got, &scores, budget, 2e-6);
            }
            println!("{at:?} {draw:?}: ok");
        }
    }
}

/// Rows as a q8_0 cache holds them, and what those bytes read as.
fn q8_rows(x: &[f32]) -> (Vec<u8>, Vec<f32>) {
    let (mut bytes, mut read) = (Vec::new(), Vec::new());
    for row in x.chunks(HEAD_DIM) {
        let blocks: Vec<_> = row.as_chunks::<32>().0.iter().map(quantize_q8_0).collect();
        bytes.extend(blocks.iter().flat_map(|b| b.qs.map(|q| q as u8)));
        bytes.extend(blocks.iter().flat_map(|b| b.d.to_le_bytes()));
        for b in &blocks {
            // The code times the scale, rounded once to binary16.
            let scale = b.d.to_f32();
            read.extend(b.qs.map(|q| from_f16_bits(to_f16_bits(f32::from(q) * scale))));
        }
    }
    (bytes, read)
}

/// Rows as a cache of `row` holds them, and what those bytes read as.
fn held(row: CacheRow, x: &[f32]) -> (Vec<u8>, Vec<f32>) {
    match row {
        CacheRow::F16 => {
            let half = halves(x);
            let bytes = half.iter().flat_map(|h| h.to_le_bytes()).collect();
            (bytes, values(&half))
        }
        CacheRow::Q8_0 => q8_rows(x),
    }
}

/// How far `got`, a row's heads of attention with the queries `q` over the
/// positions `read`, is from the sums in fp64.
fn off_by(got: &[f32], q: &[f32], keys: &[f32], vals: &[f32], read: &[usize], scale: f32) -> f32 {
    let d = HEAD_DIM;
    let mut worst = 0.0f64;
    for (got, q) in got.chunks(d).zip(q.chunks(d)) {
        let score = |&j: &usize| {
            let pairs = q.iter().zip(&keys[j * d..][..d]);
            let dot: f64 = pairs.map(|(a, b)| f64::from(*a) * f64::from(*b)).sum();
            dot * f64::from(scale)
        };
        let scores: Vec<f64> = read.iter().map(score).collect();
        let top = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let weights: Vec<f64> = scores.iter().map(|s| (s - top).exp()).collect();
        let sum: f64 = weights.iter().sum();
        let mut want = vec![0.0f64; d];
        for (&j, w) in read.iter().zip(&weights) {
            for (o, v) in want.iter_mut().zip(&vals[j * d..][..d]) {
                *o += w / sum * f64::from(*v);
            }
        }
        for (g, w) in got.iter().zip(&want) {
            worst = worst.max((f64::from(*g) - w).abs());
        }
    }
    worst as f32
}

#[test]
fn a_q8_0_cache_holds_the_reference_s_bytes() {
    let Some((stream, k)) = device() else {
        return;
    };
    let mut rng = Xorshift64Star::new(64);
    let rows = 37;
    let mut x = rng.vec_f32(rows * HEAD_DIM, -3.0, 3.0);
    x[HEAD_DIM..HEAD_DIM + 32].fill(0.0);
    x[2 * HEAD_DIM + 40] = 900.0;
    let row = CacheRow::Q8_0.bytes();
    let to = Cuda::alloc_zeros::<u8>(&stream, (rows + 3) * row).unwrap();
    let from = address(&stream, &to) + 2 * row as u64;
    // SAFETY: `to` has room for the rows from its third on.
    unsafe { k.append(&stream, &up(&stream, &x), CacheRow::Q8_0, from, rows) }.unwrap();
    let got = Cuda::download(&stream, &to).unwrap();
    assert!(
        got[2 * row..(rows + 2) * row] == q8_rows(&x).0,
        "the bytes differ"
    );
    let around = got[..2 * row].iter().chain(&got[(rows + 2) * row..]);
    assert!(around.into_iter().all(|b| *b == 0), "written past the rows");
}

#[test]
fn attention_reads_the_listed_positions() {
    attention_reads(CacheRow::F16);
}

#[test]
fn attention_reads_a_q8_0_cache() {
    attention_reads(CacheRow::Q8_0);
}

fn attention_reads(row: CacheRow) {
    let Some((stream, k)) = device() else {
        return;
    };
    let mut rng = Xorshift64Star::new(63);
    let (h, d) = (Q_HEADS, HEAD_DIM);
    let scale = 1.0 / (d as f32).sqrt();
    // Dense only, dense into sparse, sparse only; one row (many splits), a
    // few, and a pass. The narrow ones among them lie over the positions at
    // which a row takes a split more.
    for (first, rows, budget) in [
        (0, 1, 2048),
        (0, 37, 2048),
        (15, 2, 2048),
        (2000, 100, 2048),
        (1300, 1, 2048),
        (5000, 1, 2048),
        (5000, 5, 2048),
        (300, 33, 40),
        (62, 4, 2048),
        (126, 3, 2048),
        (1021, 4, 2048),
        (2046, 4, 2048),
        (2043, 6, 2048),
        (5000, 9, 2048),
    ] {
        let total = first + rows;
        // Keys and queries large enough that the softmax is not flat.
        let q = rng.vec_f32(rows * h * d, -2.0, 2.0);
        let keys = rng.vec_f32(total * d, -2.0, 2.0);
        let vals = rng.vec_f32(total * d, -1.0, 1.0);
        let mut sel = vec![0i32; rows * budget];
        for r in 0..rows {
            let visible = first + r + 1;
            if visible > budget {
                let scores = rng.vec_f32(visible, 0.0, 1.0);
                let list = sparse_selection(&scores, budget);
                for (s, p) in sel[r * budget..].iter_mut().zip(list) {
                    *s = p as i32;
                }
            }
        }
        let ((kb, keys), (vb, vals)) = (held(row, &keys), held(row, &vals));
        let (kd, vd) = (up(&stream, &kb), up(&stream, &vb));
        let (qd, seld) = (up(&stream, &halves(&q)), up(&stream, &sel));
        let kv = KeyValue {
            row,
            keys: address(&stream, &kd),
            values: address(&stream, &vd),
            index: 0,
            capacity: total,
        };
        let at = Attend {
            first,
            rows,
            budget,
        };
        let mut out = Cuda::alloc_zeros::<f32>(&stream, rows * h * d).unwrap();
        let sums = NemoKernels::attention_workspace(rows);
        let mut part = Cuda::alloc_zeros::<f32>(&stream, sums).unwrap();
        // SAFETY: the caches hold `total` positions, the lists earlier ones.
        unsafe { k.attend(&stream, &qd, kv, &seld, &mut out, &mut part, at, scale) }.unwrap();
        let got = Cuda::download(&stream, &out).unwrap();
        let q_all = q;
        let q = values(&halves(&q_all));
        let mut worst = 0.0f32;
        for (r, (got, q)) in got.chunks(h * d).zip(q.chunks(h * d)).enumerate() {
            let visible = first + r + 1;
            let read: Vec<usize> = if visible > budget {
                sel[r * budget..][..budget]
                    .iter()
                    .map(|&p| p as usize)
                    .collect()
            } else {
                (0..visible).collect()
            };
            worst = worst.max(off_by(got, q, &keys, &vals, &read, scale));
        }
        // A drafted step is a step a row: a row of a narrow pass has the bits
        // it has alone.
        for r in 0..rows * usize::from(rows <= GEMV_MAX_ROWS) {
            let (qd, seld) = (
                up(&stream, &halves(&q_all[r * h * d..][..h * d])),
                up(&stream, &sel[r * budget..][..budget]),
            );
            let mut out = Cuda::alloc_zeros::<f32>(&stream, h * d).unwrap();
            let at = Attend {
                first: first + r,
                rows: 1,
                budget,
            };
            // SAFETY: as above.
            unsafe { k.attend(&stream, &qd, kv, &seld, &mut out, &mut part, at, scale) }.unwrap();
            let alone = Cuda::download(&stream, &out).unwrap();
            let same = alone.iter().zip(&got[r * h * d..][..h * d]);
            let same = same.filter(|(a, b)| a.to_bits() == b.to_bits()).count();
            assert_eq!(same, h * d, "{at:?} beside {rows} rows from {first}");
        }
        let splits = NemoKernels::attention_splits(at);
        println!("{at:?}, {splits} splits: {worst:.2e}");
        // The probabilities are binary16: 2^-11 of each at most.
        assert!(worst < 6e-4, "{at:?}: {worst}");
    }
}

/// One sequence of a pass of several: its caches, on the host up to the
/// position before the pass's row, and what that row brings.
struct Own {
    at: usize,
    /// `[at + 1][..]`, the pass's row last.
    keys: Vec<f32>,
    vals: Vec<f32>,
    index: Vec<f32>,
    /// The row's index key before its norm.
    raw: Vec<f32>,
    on: [CudaSlice<u8>; 2],
    index_on: CudaSlice<u16>,
    kv: KeyValue,
}

/// Positions of a cache after the row's own, which nothing may write.
const AFTER: usize = 2;

impl Own {
    fn new(stream: &Arc<CudaStream>, rng: &mut Xorshift64Star, row: CacheRow, at: usize) -> Self {
        let (d, capacity) = (HEAD_DIM, at + 1 + AFTER);
        let keys = rng.vec_f32((at + 1) * d, -2.0, 2.0);
        let vals = rng.vec_f32((at + 1) * d, -1.0, 1.0);
        let index = rng.vec_f32(at * INDEX_DIM, -1.0, 1.0);
        let before = |x: &[f32]| {
            let mut bytes = held(row, &x[..at * d]).0;
            bytes.resize(capacity * row.bytes(), 0);
            up(stream, &bytes)
        };
        let on = [before(&keys), before(&vals)];
        let mut halves = halves(&index);
        halves.resize(capacity * INDEX_DIM, 0);
        let index_on = up(stream, &halves);
        let kv = KeyValue {
            row,
            keys: address(stream, &on[0]),
            values: address(stream, &on[1]),
            index: address(stream, &index_on),
            capacity,
        };
        Self {
            at,
            keys,
            vals,
            index,
            raw: rng.vec_f32(INDEX_DIM, -1.0, 3.0),
            on,
            index_on,
            kv,
        }
    }
}

/// A pass of a row each of several sequences, some within the budget and some
/// past it: every row's caches, picks and output are the reference's, and to
/// the bit what a pass of that row alone gives.
#[test]
fn rows_of_several_sequences_keep_to_their_own_caches() {
    let Some((stream, k)) = device() else {
        return;
    };
    let mut rng = Xorshift64Star::new(65);
    const BUDGET: usize = 2048;
    let (h, d) = (Q_HEADS, HEAD_DIM);
    let (norm, bias) = (
        rng.vec_f32(INDEX_DIM, 0.0, 2.0),
        rng.vec_f32(INDEX_DIM, -1.0, 1.0),
    );
    let (norm_on, bias_on) = (up(&stream, &norm), up(&stream, &bias));
    let cases: [&[usize]; 6] = [
        &[3, 2047, 2048, 9000],
        &[20_000, 100],
        &[0, 6000, 0],
        &[2046, 2047],
        &[5000, 4999, 5001, 300],
        &[2047, 9000, 40, 2048, 5000, 3],
    ];
    for (case, row) in cases
        .into_iter()
        .flat_map(|c| [CacheRow::F16, CacheRow::Q8_0].map(|row| (c, row)))
    {
        let n = case.len();
        let own: Vec<Own> = case
            .iter()
            .map(|&at| Own::new(&stream, &mut rng, row, at))
            .collect();
        let rows: Vec<RowAt> = own.iter().map(|o| RowAt { kv: o.kv, at: o.at }).collect();
        let last = |of: fn(&Own) -> &Vec<f32>, width: usize| -> Vec<f32> {
            own.iter()
                .flat_map(|o| of(o)[of(o).len() - width..].to_vec())
                .collect()
        };
        // What each row brings to its own caches, and nothing beside it.
        let (new_k, new_v) = (last(|o| &o.keys, d), last(|o| &o.vals, d));
        let raw = up(&stream, &last(|o| &o.raw, INDEX_DIM));
        // SAFETY: each row's caches hold its position, and are its own.
        unsafe {
            let (new_k, new_v) = (up(&stream, &new_k), up(&stream, &new_v));
            k.append_each(&stream, &new_k, &new_v, &rows).unwrap();
            k.index_each(&stream, &raw, &norm_on, &bias_on, &rows, 1e-6)
                .unwrap();
        }
        let mut normed = Cuda::alloc_zeros::<u16>(&stream, n * INDEX_DIM).unwrap();
        let to = Some(&mut normed);
        k.layer_norm(
            &stream, &raw, &norm_on, &bias_on, to, None, n, INDEX_DIM, 1e-6,
        )
        .unwrap();
        let normed = Cuda::download(&stream, &normed).unwrap();
        let mut keys_of = Vec::new();
        for (o, normed) in own.iter().zip(normed.chunks(INDEX_DIM)) {
            for (on, x) in o.on.iter().zip([&o.keys, &o.vals]) {
                let mut want = held(row, x).0;
                want.resize((o.at + 1 + AFTER) * row.bytes(), 0);
                let got = Cuda::download(&stream, on).unwrap();
                assert!(got == want, "a cache of {row:?} at {} in {case:?}", o.at);
            }
            let mut want = halves(&o.index);
            want.extend(normed);
            want.resize((o.at + 1 + AFTER) * INDEX_DIM, 0);
            let got = Cuda::download(&stream, &o.index_on).unwrap();
            assert!(got == want, "index keys at {} in {case:?}", o.at);
            let reference = layer_norm(&o.raw, &norm, &bias, 1e-6);
            let near = values(normed);
            let near = near.iter().zip(&reference);
            assert!(near.fold(0.0f32, |m, (a, b)| m.max((a - b).abs())) < 4e-3);
            keys_of.push(values(&got[..(o.at + 1) * INDEX_DIM]));
        }

        // The picks, with room for the scores of two rows at a time.
        let index_scale = 1.0 / ((INDEX_HEADS * INDEX_DIM) as f32).sqrt();
        let iq = rng.vec_f32(n * INDEX_HEADS * INDEX_DIM, -1.0, 1.0);
        let w = rng.vec_f32(n * INDEX_HEADS, -0.5, 2.0);
        let most = case.iter().max().unwrap() + 1;
        let mut scores = Cuda::alloc_zeros::<f32>(&stream, 2 * most).unwrap();
        let work = NemoKernels::pick_workspace(4);
        let mut work = Cuda::alloc_zeros::<u32>(&stream, work).unwrap();
        let mut picks = |rows: &[RowAt], from: usize| {
            let mut sel = up(&stream, &vec![-1i32; rows.len() * BUDGET]);
            let (q, w) = (
                up(&stream, &iq[from * INDEX_HEADS * INDEX_DIM..]),
                up(&stream, &w[from * INDEX_HEADS..]),
            );
            // SAFETY: the index keys were just written, up to each row's own.
            unsafe {
                let (scores, work, sel) = (&mut scores, &mut work, &mut sel);
                k.select_each(
                    &stream,
                    &q,
                    &w,
                    rows,
                    scores,
                    work,
                    sel,
                    BUDGET,
                    index_scale,
                )
            }
            .unwrap();
            sel
        };
        let sel_on = picks(&rows, 0);
        let sel = Cuda::download(&stream, &sel_on).unwrap();
        for (r, keys) in keys_of.iter().enumerate() {
            let got = &sel[r * BUDGET..][..BUDGET];
            let alone = Cuda::download(&stream, &picks(&rows[r..=r], r)).unwrap();
            assert_eq!(got, alone, "picks of row {r} of {case:?}");
            if case[r] < BUDGET {
                assert!(got.iter().all(|&p| p == -1), "row {r} needs no list");
                continue;
            }
            let q = &iq[r * INDEX_HEADS * INDEX_DIM..][..INDEX_HEADS * INDEX_DIM];
            let w = w[r * INDEX_HEADS..][..INDEX_HEADS].iter();
            let w: Vec<f32> = w.map(|w| w * index_scale).collect();
            let scores = keys.chunks(INDEX_DIM).map(|k| indexer_score(q, k, &w));
            pick_is_as_good(got, &scores.collect::<Vec<f32>>(), BUDGET, 2e-6);
        }

        // The attention over them.
        let scale = 1.0 / (d as f32).sqrt();
        let q = rng.vec_f32(n * h * d, -2.0, 2.0);
        let sums = NemoKernels::attention_workspace(n);
        let mut part = Cuda::alloc_zeros::<f32>(&stream, sums).unwrap();
        let mut attend = |rows: &[RowAt], from: usize, sel: &CudaSlice<i32>| {
            let q = up(&stream, &halves(&q[from * h * d..][..rows.len() * h * d]));
            let mut out = Cuda::alloc_zeros::<f32>(&stream, rows.len() * h * d).unwrap();
            // SAFETY: the caches hold each row's position, the lists earlier
            // ones or its own.
            unsafe { k.attend_each(&stream, &q, rows, sel, &mut out, &mut part, BUDGET, scale) }
                .unwrap();
            Cuda::download(&stream, &out).unwrap()
        };
        let got = attend(&rows, 0, &sel_on);
        let mut worst = 0.0f32;
        for (r, o) in own.iter().enumerate() {
            let own_sel = &sel[r * BUDGET..][..BUDGET];
            let got = &got[r * h * d..][..h * d];
            let alone = attend(&rows[r..=r], r, &up(&stream, own_sel));
            let same = alone.iter().zip(got);
            let same = same.filter(|(a, b)| a.to_bits() == b.to_bits()).count();
            assert_eq!(same, h * d, "row {r} of {case:?} alone");
            let read: Vec<usize> = match o.at < BUDGET {
                true => (0..=o.at).collect(),
                false => own_sel.iter().map(|&p| p as usize).collect(),
            };
            let q = values(&halves(&q[r * h * d..][..h * d]));
            let (keys, vals) = (held(row, &o.keys).1, held(row, &o.vals).1);
            worst = worst.max(off_by(got, &q, &keys, &vals, &read, scale));
        }
        println!("rows at {case:?}, {row:?}: {worst:.2e}");
        assert!(worst < 6e-4, "{case:?}: {worst}");
    }
}
