//! What a device's output is held to.

use llmcuda_kernels::compare::compare;
use llmcuda_kernels::f16::{from_f16_bits, round_through_f16};
use llmcuda_kernels::hy4 as reference;
use llmcuda_kernels::hy4::{INDEX_DIM, INDEX_HEADS, KEY, PICKS, POOL, SPARSE_BASE, WINDOW_BASE};

use llmcuda_cuda::kernels::hy4::{RUN_ROWS, RowFormat, WINDOW};

use crate::rig::{HostWeights, Inputs, Layer, Rig};

/// Half an ulp of a binary16 of size one.
pub const HALF_ULP: f32 = 1.0 / 2048.0;

/// Below this an error is binary16's subnormals.
pub const FLOOR: f32 = 1.0e-6;

pub fn rms(x: &[f32]) -> f32 {
    (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32).sqrt()
}

/// How far a device's output may be from its reference, in half ulps of the
/// reference's rms: the worst element, and the rms of all of them.
///
/// The worst of eight million elements says little about a kernel that is a
/// little wrong everywhere, and the rms little about one that is very wrong
/// in one place.
#[derive(Clone, Copy)]
pub struct Bound {
    pub worst: f32,
    pub typical: f32,
}

/// From the reference over the operands the products get: the cache rows as
/// stored and the queries as rounded. What is left is the rounding of the
/// softmax weights and of what the heads read. A weight in binary16 is off by
/// 0.41 half ulps of itself, rms, and so is a mean under such weights of its
/// own size: the typical error measured is 0.32 to 0.44.
pub const KERNEL: Bound = Bound {
    worst: 8.0,
    typical: 0.6,
};

/// From the reference in fp32 throughout, where every operand's rounding
/// moves the scores as well.
pub const LAYER: Bound = Bound {
    worst: 48.0,
    typical: 3.0,
};

/// The two errors, in half ulps, or what is wrong with them.
pub fn errors(device: &[f32], host: &[f32], bound: Bound) -> Result<Bound, String> {
    let result = compare(device, host);
    // An output of nothing but zeros has no size of its own.
    let size = (rms(host) * HALF_ULP).max(f32::MIN_POSITIVE);
    let gaps: Vec<f32> = device.iter().zip(host).map(|(d, h)| d - h).collect();
    let found = Bound {
        worst: result.max_abs_error / size,
        typical: rms(&gaps) / size,
    };
    let holds = |error: f32, bound: f32| error * size <= bound * size + FLOOR;
    if result.non_finite_count == 0
        && holds(found.worst, bound.worst)
        && holds(found.typical, bound.typical)
    {
        Ok(found)
    } else {
        Err(format!(
            "worst {:.2} (of {}), typical {:.3} (of {}) half ulps of rms {:.2e}: {result:?}",
            found.worst,
            bound.worst,
            found.typical,
            bound.typical,
            rms(host)
        ))
    }
}

/// `device` with the error of an element larger than the rms divided by how
/// many times larger it is: what the worst element of an unfolded read is
/// held by. Its typical error is held as any other's.
///
/// Where a head reads one key the output is that key's value, which is
/// binary16 once it is taken out of the latent, and the device and the host
/// may round it to neighbours: an ulp of its own size apart.
fn sized(device: &[f32], host: &[f32]) -> Vec<f32> {
    let size = rms(host);
    let own = |h: f32| (h.abs() / size).max(1.0);
    let pairs = device.iter().zip(host);
    pairs.map(|(d, h)| h + (d - h) / own(*h)).collect()
}

pub fn gate(what: &str, device: &[f32], host: &[f32], bound: Bound) {
    match errors(device, host, bound) {
        Ok(e) => println!(
            "{what}: worst {:.2}, typical {:.3} half ulps of rms {:.3}",
            e.worst,
            e.typical,
            rms(host)
        ),
        Err(e) => panic!("{what}: {e}"),
    }
}

pub fn rounded(x: &[f32]) -> Vec<f32> {
    x.iter().map(|&v| round_through_f16(v)).collect()
}

/// A pass of `rows` rows from `start`, against both references.
pub fn against_reference(
    rig: &Rig,
    layer: &mut Layer,
    w: &HostWeights,
    x: &Inputs,
    start: usize,
    rows: usize,
    what: &str,
) {
    let what = format!("{what}, {rows} rows from {start}");
    let device = layer.run(rig, &[(x, 0, start, rows)]);
    let (n, heads) = (start + rows, w.heads);
    let base = if layer.sparse {
        SPARSE_BASE
    } else {
        WINDOW_BASE
    };
    let stored = stored_rows(&rig.down(&layer.latent[0]), layer.format);
    let picks = rig.down(&layer.scratch.picks);
    let picks: Vec<Vec<u32>> = (start..n)
        .map(|p| {
            let row = &picks[(p - start) * PICKS..][..PICKS];
            match p / POOL {
                own if own <= PICKS => (0..own as u32).collect(),
                _ => row.iter().map(|&pool| pool as u32).collect(),
            }
        })
        .collect();
    let keys = |p: usize| match layer.sparse {
        true => reference::sparse_keys(p, &picks[p - start]),
        false => reference::window_keys(&x.positions, p).collect(),
    };
    let (k_b, v_b) = (rounded(&w.k_b.1), rounded(&w.v_b.1));
    // A long run of a window layer has its keys and values in binary16, not
    // its absorbed queries nor what the heads read.
    let text = |p: usize| keys(p).len() == WINDOW.min(p + 1);
    let unfolds = !layer.sparse && rows >= RUN_ROWS && (start..n).all(text);
    let first = (start + 1).saturating_sub(WINDOW);
    let unfolded: Vec<reference::Unfolded> = if unfolds {
        let row = |p: usize| if layer.ring > 0 { p % layer.ring } else { p };
        let of = |p: usize| {
            let mut x = reference::unfold_row(&stored[row(p) * KEY..][..KEY], &k_b, &v_b, heads);
            x.keys = rounded(&x.keys);
            x.values = rounded(&x.values);
            x
        };
        each(first..n, of)
    } else {
        Vec::new()
    };
    let seen = each_row(start..n, |p| {
        let turn = reference::turn(x.positions[p], base);
        if unfolds {
            let q = rounded(&reference::turned_query(
                &x.q[p * heads * 256..][..heads * 256],
                &turn,
            ));
            let seen = keys(p)[0] - first..p + 1 - first;
            return reference::attend_unfolded(&q, unfolded[seen].iter(), &w.sinks);
        }
        // `k_b`'s input is rounded; the rotated part only once it is turned.
        let mut q = x.q[p * heads * 256..][..heads * 256].to_vec();
        for q in q.as_chunks_mut::<256>().0.iter_mut() {
            q[..192].iter_mut().for_each(|v| *v = round_through_f16(*v));
        }
        let q = rounded(&reference::absorbed_query(&q, &k_b, heads, &turn));
        let mut at = keys(p);
        if layer.ring > 0 {
            at.iter_mut().for_each(|j| *j %= layer.ring);
        }
        let read = reference::attend(&q, &stored, &at, &w.sinks);
        reference::project_heads(&v_b, &rounded(&read), heads)
    });
    let what_stored = format!("{what}, as stored");
    if unfolds {
        let (worst, typical) = (f32::INFINITY, f32::INFINITY);
        gate(&what_stored, &device, &seen, Bound { worst, ..KERNEL });
        let own = Bound { typical, ..KERNEL };
        gate(&what_stored, &sized(&device, &seen), &seen, own);
    } else {
        gate(&what_stored, &device, &seen, KERNEL);
    }

    if layer.format == RowFormat::Q8_0 {
        return;
    }
    let cache = each_row(0..n, |p| {
        let turn = reference::turn(x.positions[p], base);
        reference::latent_row(&x.kv[p * KEY..][..KEY], &w.kv_norm, w.eps, &turn)
    });
    let host = each_row(start..n, |p| {
        let turn = reference::turn(x.positions[p], base);
        let q = &x.q[p * heads * 256..][..heads * 256];
        let q = reference::absorbed_query(q, &w.k_b.1, heads, &turn);
        let read = reference::attend(&q, &cache, &keys(p), &w.sinks);
        reference::project_heads(&w.v_b.1, &read, heads)
    });
    gate(&format!("{what}, fp32"), &device, &host, LAYER);
    if layer.sparse && (n - 1) / POOL > PICKS {
        let pools =
            reference::pool_keys(&w.indexer(), &x.index_k[..n * INDEX_DIM], &x.positions[..n]);
        let moved: usize = (start..n)
            .filter(|p| p / POOL > PICKS)
            .map(|p| {
                let scores = host_scores(x, &pools, p, p / POOL);
                let picks: Vec<i32> = picks[p - start].iter().map(|&p| p as i32).collect();
                exchanged(&picks, &scores, 6.0 * HALF_ULP * rms(&scores))
            })
            .sum();
        println!("{what}: {moved} picks exchanged within rounding");
    }
}

/// `f` of every row end to end, dealt to the host's threads.
pub fn each_row(rows: std::ops::Range<usize>, f: impl Fn(usize) -> Vec<f32> + Sync) -> Vec<f32> {
    each(rows, f).concat()
}

/// `f` of every row, dealt to the host's threads.
pub fn each<T: Send>(rows: std::ops::Range<usize>, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let share = rows.len().div_ceil(12).max(1);
    let f = &f;
    std::thread::scope(|scope| {
        let parts: Vec<_> = rows
            .clone()
            .step_by(share)
            .map(|from| {
                let part = from..rows.end.min(from + share);
                scope.spawn(move || part.map(f).collect::<Vec<T>>())
            })
            .collect();
        parts
            .into_iter()
            .flat_map(|part| part.join().expect("a reference row"))
            .collect()
    })
}

/// The values a cache's rows stand for, as a kernel reads them.
pub fn stored_rows(bytes: &[u8], format: RowFormat) -> Vec<f32> {
    let half = |at: usize| from_f16_bits(u16::from_le_bytes([bytes[at], bytes[at + 1]]));
    let rows = bytes.len() / format.bytes(POOL) * POOL;
    (0..rows * KEY)
        .map(|i| {
            let (row, e) = (i / KEY, i % KEY);
            match format {
                RowFormat::Half => half(i * 2),
                RowFormat::Q8_0 => {
                    let (pool, member) = (row / 4 * 2_448, row % 4);
                    let code = bytes[pool + member * KEY + e] as i8;
                    let scale = half(pool + 2_304 + (e / 32 * 4 + member) * 2);
                    round_through_f16(f32::from(code) * scale)
                }
            }
        })
        .collect()
}

/// `picks` against the reference's scores: a pool may be exchanged for
/// another only where the two scores are within `slack`.
pub fn exchanged(picks: &[i32], scores: &[f32], slack: f32) -> usize {
    let best = reference::best_pools(scores, PICKS);
    assert_eq!(picks.len(), PICKS);
    assert!(picks.is_sorted_by(|a, b| a < b), "ascending, no pool twice");
    let level = best
        .iter()
        .map(|&p| scores[p as usize])
        .fold(f32::INFINITY, f32::min);
    let mut moved = 0;
    for &p in picks {
        if best.binary_search(&(p as u32)).is_err() {
            moved += 1;
            let s = scores[p as usize];
            assert!(s >= level - slack, "pool {p} at {s} under {level}");
        }
    }
    for &p in &best {
        if picks.binary_search(&(p as i32)).is_err() {
            let s = scores[p as usize];
            assert!(s <= level + slack, "pool {p} at {s} missed, over {level}");
        }
    }
    moved
}

pub fn host_scores(x: &Inputs, keys: &[f32], r: usize, visible: usize) -> Vec<f32> {
    let q = reference::index_query(
        &x.index_q[r * INDEX_HEADS * INDEX_DIM..][..INDEX_HEADS * INDEX_DIM],
        &reference::turn(x.positions[r], SPARSE_BASE),
    );
    let w = reference::index_weights(&x.index_w[r * INDEX_HEADS..][..INDEX_HEADS]);
    reference::score_pools(&q, &w, keys, visible)
}
