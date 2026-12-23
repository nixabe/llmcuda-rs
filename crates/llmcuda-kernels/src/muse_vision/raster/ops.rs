//! The operators, over rows.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};

// ---------------------------------------------------------------------------
// Arithmetic
// ---------------------------------------------------------------------------

/// `sum_i a[i] * b[i]` in fp32 with a fixed order: eight interleaved
/// partial sums over the leading multiple of eight elements, combined
/// pairwise, plus the remaining elements in order. The same on every
/// machine and at every thread count; not ggml's order.
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "dot of unequal lengths");
    let mut lanes = [0.0f32; 8];
    let (ab, at) = a.as_chunks::<8>();
    let (bb, bt) = b.as_chunks::<8>();
    for (x, y) in ab.iter().zip(bb) {
        for l in 0..8 {
            lanes[l] += x[l] * y[l];
        }
    }
    combine(&lanes, at, bt)
}

fn combine(l: &[f32; 8], at: &[f32], bt: &[f32]) -> f32 {
    let tail: f32 = at.iter().zip(bt).map(|(x, y)| x * y).sum();
    (((l[0] + l[4]) + (l[1] + l[5])) + ((l[2] + l[6]) + (l[3] + l[7]))) + tail
}

/// Four [`dot`]s against one shared `x`, bit-identical to four calls.
pub(super) fn dot4(w: [&[f32]; 4], x: &[f32]) -> [f32; 4] {
    let mut acc = [[0.0f32; 8]; 4];
    let (xb, xt) = x.as_chunks::<8>();
    let wb = w.map(|r| r.as_chunks::<8>().0);
    for (i, xc) in xb.iter().enumerate() {
        for (a, wr) in acc.iter_mut().zip(&wb) {
            let wc = &wr[i];
            for l in 0..8 {
                a[l] += wc[l] * xc[l];
            }
        }
    }
    let mut out = [0.0f32; 4];
    for k in 0..4 {
        out[k] = combine(&acc[k], &w[k][xb.len() * 8..], xt);
    }
    out
}

/// Fill `rows` rows of `width` values, each from its own index, on every
/// available thread. Rows are independent, so the result does not depend
/// on the thread count.
fn par_rows(rows: usize, width: usize, fill: impl Fn(usize, &mut [f32]) + Sync) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * width];
    if out.is_empty() {
        return out;
    }
    let threads = std::thread::available_parallelism().map_or(1, usize::from);
    let per = rows.div_ceil(threads).max(1);
    let fill = &fill;
    std::thread::scope(|scope| {
        for (chunk, block) in out.chunks_mut(per * width).enumerate() {
            scope.spawn(move || {
                for (i, row) in block.chunks_mut(width).enumerate() {
                    fill(chunk * per + i, row);
                }
            });
        }
    });
    out
}

/// `y = W x + b` for every `n_in`-wide row of `x`; `w` is `[out][in]`.
/// Returns `[rows][out]`. Each output is one [`dot`].
///
/// Parallel over blocks of output columns, so each thread streams its
/// part of `W` once per 64 rows of `x`.
pub fn linear(x: &[f32], n_in: usize, w: &[f32], bias: Option<&[f32]>) -> Vec<f32> {
    assert!(n_in > 0, "empty input width");
    assert!(
        x.len().is_multiple_of(n_in) && w.len().is_multiple_of(n_in),
        "operand sizes do not divide by the input width"
    );
    let rows = x.len() / n_in;
    let n_out = w.len() / n_in;
    if let Some(b) = bias {
        assert_eq!(b.len(), n_out, "bias length");
    }
    if rows == 0 || n_out == 0 {
        return vec![0.0; rows * n_out];
    }
    const ROW_BLOCK: usize = 64;
    let threads = std::thread::available_parallelism().map_or(1, usize::from);
    // Column blocks, a multiple of four, about four per thread.
    let cols = n_out.div_ceil(threads * 4).next_multiple_of(4).max(4);
    let n_blocks = n_out.div_ceil(cols);
    let parts: Vec<OnceLock<Vec<f32>>> = (0..n_blocks).map(|_| OnceLock::new()).collect();
    let cursor = AtomicUsize::new(0);
    std::thread::scope(|s| {
        for _ in 0..threads.min(n_blocks) {
            s.spawn(|| {
                loop {
                    let blk = cursor.fetch_add(1, Ordering::Relaxed);
                    if blk >= n_blocks {
                        break;
                    }
                    let c0 = blk * cols;
                    let c1 = (c0 + cols).min(n_out);
                    let nc = c1 - c0;
                    let mut part = vec![0.0f32; rows * nc];
                    let wrow = |o: usize| &w[o * n_in..(o + 1) * n_in];
                    for r0 in (0..rows).step_by(ROW_BLOCK) {
                        let r1 = (r0 + ROW_BLOCK).min(rows);
                        let mut o = c0;
                        while o + 4 <= c1 {
                            let ws = [wrow(o), wrow(o + 1), wrow(o + 2), wrow(o + 3)];
                            for r in r0..r1 {
                                let y = dot4(ws, &x[r * n_in..(r + 1) * n_in]);
                                part[r * nc + o - c0..][..4].copy_from_slice(&y);
                            }
                            o += 4;
                        }
                        for o in o..c1 {
                            for r in r0..r1 {
                                part[r * nc + o - c0] = dot(wrow(o), &x[r * n_in..(r + 1) * n_in]);
                            }
                        }
                    }
                    let _ = parts[blk].set(part);
                }
            });
        }
    });
    let mut out = vec![0.0f32; rows * n_out];
    for (blk, part) in parts.into_iter().enumerate() {
        let part = part.into_inner().expect("every block ran");
        let c0 = blk * cols;
        let nc = part.len() / rows;
        for r in 0..rows {
            out[r * n_out + c0..][..nc].copy_from_slice(&part[r * nc..][..nc]);
        }
    }
    if let Some(b) = bias {
        for row in out.chunks_exact_mut(n_out) {
            for (y, &b) in row.iter_mut().zip(b) {
                *y += b;
            }
        }
    }
    out
}

/// LayerNorm over each of `rows` rows of `n`: `ggml_norm` (mean and
/// biased variance summed in f64, `eps` inside the square root, the
/// centred values scaled in fp32), then `* w`, then `+ b`, as three fp32
/// operations like the graph's.
pub fn layer_norm(x: &[f32], w: &[f32], b: &[f32], rows: usize, n: usize, eps: f32) -> Vec<f32> {
    assert_eq!(x.len(), rows * n, "LayerNorm input size");
    assert!(w.len() == n && b.len() == n, "LayerNorm parameter size");
    par_rows(rows, n, |r, y| {
        let row = &x[r * n..(r + 1) * n];
        let sum: f64 = row.iter().map(|&v| f64::from(v)).sum();
        let mean = (sum / n as f64) as f32;
        let mut sum2 = 0.0f64;
        for (y, &v) in y.iter_mut().zip(row) {
            let d = v - mean;
            *y = d;
            sum2 += f64::from(d * d);
        }
        let variance = (sum2 / n as f64) as f32;
        let scale = 1.0 / (variance + eps).sqrt();
        for ((y, &w), &b) in y.iter_mut().zip(w).zip(b) {
            *y = *y * scale * w + b;
        }
    })
}

/// The error function, f64.
pub fn erf(x: f64) -> f64 {
    crate::inkling_vision::erf(x)
}

/// The exact GELU, `x/2 * (1 + erf(x / sqrt(2)))`: ggml's `GELU_ERF`, not
/// the tanh approximation. Evaluated in f64 and rounded once.
pub fn gelu_erf(x: f32) -> f32 {
    crate::inkling_vision::gelu_erf(x)
}

pub(super) fn gelu_erf_all(x: &mut [f32]) {
    let threads = std::thread::available_parallelism().map_or(1, usize::from);
    let per = x.len().div_ceil(threads).max(1);
    std::thread::scope(|s| {
        for chunk in x.chunks_mut(per) {
            s.spawn(move || {
                for v in chunk {
                    *v = gelu_erf(*v);
                }
            });
        }
    });
}

// ---------------------------------------------------------------------------
// Stages
// ---------------------------------------------------------------------------

/// Patch embedding (spec §2): the still image through both temporal
/// slices of the kt = 2 Conv3d, `conv(W0, img) + conv(W1, img)`, each a
/// bias-free GEMM over [`patches`](super::image::patches) and the two summed in fp32 — the
/// `n_batch == 1` branch of `build_inp_temporal_merge`. Returns
/// `[n][width]`, raster order.
pub fn patch_embed(patches: &[f32], patch0: &[f32], patch1: &[f32], patch_len: usize) -> Vec<f32> {
    let a = linear(patches, patch_len, patch0, None);
    let b = linear(patches, patch_len, patch1, None);
    a.iter().zip(&b).map(|(a, b)| a + b).collect()
}

/// The learned `side × side` position table (spec §3.1) resized to the
/// `wp × hp` patch grid, `[hp * wp][width]` in raster order.
///
/// Bilinear, half-pixel centres, edges clamped, no antialiasing, in fp32
/// and ggml's operation order (`ggml_compute_forward_upscale_f32`,
/// `GGML_SCALE_MODE_BILINEAR`): per axis `sf = out / in`,
/// `s = (i + 0.5) / sf - 0.5`. llama.cpp always runs it; at
/// `side × side` it is the identity.
pub fn position_embed(table: &[f32], wp: usize, hp: usize, width: usize) -> Vec<f32> {
    assert!(width > 0 && table.len().is_multiple_of(width));
    let rows = table.len() / width;
    let side = rows.isqrt();
    assert_eq!(side * side, rows, "position table is not square");
    let axis = |i: usize, out: usize| {
        let sf = out as f32 / side as f32;
        let s = (i as f32 + 0.5) / sf - 0.5;
        let last = side as i64 - 1;
        let i0 = s.floor() as i64;
        let (i0, i1) = (i0.clamp(0, last), (i0 + 1).clamp(0, last));
        let d = (s - i0 as f32).clamp(0.0, 1.0);
        (i0 as usize, i1 as usize, d)
    };
    let at = |gy: usize, gx: usize| &table[(gy * side + gx) * width..][..width];
    let mut out = Vec::with_capacity(wp * hp * width);
    for y in 0..hp {
        let (y0, y1, dy) = axis(y, hp);
        for x in 0..wp {
            let (x0, x1, dx) = axis(x, wp);
            let (a, b, c, d) = (at(y0, x0), at(y0, x1), at(y1, x0), at(y1, x1));
            for ch in 0..width {
                out.push(
                    a[ch] * (1.0 - dx) * (1.0 - dy)
                        + b[ch] * dx * (1.0 - dy)
                        + c[ch] * (1.0 - dx) * dy
                        + d[ch] * dx * dy,
                );
            }
        }
    }
    out
}

/// 2D rotary embedding of `[wp * hp][heads * head_dim]` queries or keys
/// in place (spec §3.2). Row `t` sits at the one-indexed position
/// `(t % wp + 1, t / wp + 1)`.
///
/// Per head, dims `[0, head_dim / 2)` rotate by the x position and
/// `[head_dim / 2, head_dim)` by the y position, each half in ggml's NORM
/// pairing of adjacent dims `(2j, 2j + 1)`:
/// `x0' = x0 cos - x1 sin`, `x1' = x0 sin + x1 cos`, angle
/// `pos * theta^(-2j / (head_dim / 2))`. As `ggml_rope_cache_init` builds
/// it: fp32, `theta_scale = powf(theta, -2 / n_dims)`, the angle
/// multiplied by it once per pair.
pub fn rope_2d(x: &mut [f32], wp: usize, hp: usize, heads: usize, head_dim: usize, theta: f32) {
    let width = heads * head_dim;
    assert_eq!(x.len(), wp * hp * width, "RoPE input size");
    assert!(
        head_dim.is_multiple_of(4),
        "head must split into two halves of pairs"
    );
    let n_dims = head_dim / 2;
    let pairs = n_dims / 2;
    let theta_scale = theta.powf(-2.0 / n_dims as f32);
    let table = |len: usize| -> Vec<Vec<(f32, f32)>> {
        (1..=len)
            .map(|p| {
                let mut th = p as f32;
                (0..pairs)
                    .map(|_| {
                        let cs = (th.cos(), th.sin());
                        th *= theta_scale;
                        cs
                    })
                    .collect()
            })
            .collect()
    };
    let (tx, ty) = (table(wp), table(hp));
    for (t, row) in x.chunks_exact_mut(width).enumerate() {
        let (cx, cy) = (&tx[t % wp], &ty[t / wp]);
        for head in row.chunks_exact_mut(head_dim) {
            for (offset, cs) in [(0, cx), (n_dims, cy)] {
                for (j, &(cos, sin)) in cs.iter().enumerate() {
                    let at = offset + 2 * j;
                    let (x0, x1) = (head[at], head[at + 1]);
                    head[at] = x0 * cos - x1 * sin;
                    head[at + 1] = x0 * sin + x1 * cos;
                }
            }
        }
    }
}

/// The attention window of raster patch `t` on a `wp`-wide grid, numbered
/// in raster order over `window × window` windows anchored at (0, 0):
/// `(y / window) * ceil(wp / window) + x / window`. Edge windows are
/// partial.
pub fn window_of(t: usize, wp: usize, window: usize) -> usize {
    let (x, y) = (t % wp, t / wp);
    (y / window) * wp.div_ceil(window) + x / window
}

/// Bidirectional multi-head attention, `softmax(Q K^T / sqrt(head_dim)) V`
/// per head, over `[n][heads * head_dim]` rows in raster order on a
/// `wp`-wide grid. With `window = Some(w)` a query sees only keys in its
/// own [`window_of`] (the block-diagonal mask of the windowed blocks);
/// with `None` it sees every key (the global blocks).
///
/// Returns `[n][heads * head_dim]` before the output projection. Scores
/// and the weighted sum are fp32; the normalizer is summed in f64, as
/// `ggml_soft_max` sums it.
pub fn attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    heads: usize,
    head_dim: usize,
    wp: usize,
    window: Option<usize>,
) -> Vec<f32> {
    let width = heads * head_dim;
    let n = q.len() / width;
    assert!(q.len() == n * width && k.len() == q.len() && v.len() == q.len());
    let scale = 1.0 / (head_dim as f32).sqrt();
    let win: Vec<usize> = (0..n)
        .map(|t| window.map_or(0, |w| window_of(t, wp, w)))
        .collect();
    par_rows(n, width, |i, out| {
        let keys: Vec<usize> = (0..n).filter(|&j| win[j] == win[i]).collect();
        let mut probs = vec![0.0f32; keys.len()];
        for h in 0..heads {
            let span = h * head_dim..(h + 1) * head_dim;
            let qh = &q[i * width..][span.clone()];
            for (p, &j) in probs.iter_mut().zip(&keys) {
                *p = dot(qh, &k[j * width..][span.clone()]) * scale;
            }
            let max = probs.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut total = 0.0f64;
            for p in probs.iter_mut() {
                *p = (*p - max).exp();
                total += f64::from(*p);
            }
            let inv = (1.0 / total) as f32;
            let o = &mut out[span.clone()];
            for (&p, &j) in probs.iter().zip(&keys) {
                let weight = p * inv;
                for (o, &val) in o.iter_mut().zip(&v[j * width..][span.clone()]) {
                    *o += weight * val;
                }
            }
        }
    })
}
