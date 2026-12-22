//! `gq::GqMuseVision` against `llmcuda_kernels::muse_vision::raster`, on random
//! rows at the tower's geometry (1,536 wide, sixteen heads of 96).
//!
//! - **Rows**: the LayerNorm with bias, and the three bias modes (add, erf's
//!   GELU, into the residual).
//! - **Heads**: the biases and the two-dimensional rotation of the queries
//!   and keys, and all three to binary16.
//! - **Attention**: a 36 x 34 patch grid — two windows across and two down,
//!   the far ones partial — global and windowed. The device runs it as the
//!   tower does, rows in llama.cpp's window-grouped order and a query's
//!   keys its window's interval; the output, put back in raster order, is
//!   held to the reference's raster-order attention with the
//!   block-diagonal mask, over the same binary16-rounded inputs.
//! - **Merge**: the 2 x 2 gather from window-grouped rows into the
//!   reference's channel-interleaved raster rows.
//!
//! SKIPS without a HIP runtime.

use llmcuda_backend::Backend;
use llmcuda_hip::Hip;
use llmcuda_hip::kernels::gq::{Bias, GqMuseVision, Span, VISION_HEAD};
use llmcuda_kernels::muse_vision::raster as mv;

const WIDTH: usize = 1536;
const HEADS: usize = 16;

/// A deterministic generator: SplitMix64.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn uniform(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0
    }
    fn vec(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| self.uniform()).collect()
    }
}

fn compare(what: &str, got: &[f32], want: &[f32], min_cos: f64, max_rel: f32) {
    assert_eq!(got.len(), want.len(), "{what}: lengths");
    let (mut dot, mut ng, mut nw, mut max_err, mut scale) = (0f64, 0f64, 0f64, 0f32, 0f32);
    for (&g, &w) in got.iter().zip(want) {
        assert!(g.is_finite(), "{what}: non-finite output");
        dot += f64::from(g) * f64::from(w);
        ng += f64::from(g) * f64::from(g);
        nw += f64::from(w) * f64::from(w);
        max_err = max_err.max((g - w).abs());
        scale = scale.max(w.abs());
    }
    let cos = dot / (ng.sqrt() * nw.sqrt()).max(1e-30);
    let rel = max_err / scale.max(1e-30);
    println!("{what}: cosine {cos:.7}, max-abs {max_err:.3e} ({rel:.3e} of the largest)");
    assert!(cos > min_cos, "{what}: cosine {cos}");
    assert!(
        rel < max_rel,
        "{what}: max-abs {max_err} against scale {scale}"
    );
}

fn f16_round(x: &[f32]) -> Vec<f32> {
    x.iter().map(|&v| half::f16::from_f32(v).to_f32()).collect()
}

fn f16_bits(x: &[f32]) -> Vec<u16> {
    x.iter()
        .map(|&v| half::f16::from_f32(v).to_bits())
        .collect()
}

fn from_bits(x: &[u16]) -> Vec<f32> {
    x.iter()
        .map(|&b| half::f16::from_bits(b).to_f32())
        .collect()
}

struct Device {
    stream: std::sync::Arc<llmcuda_hip::HipStream>,
    k: GqMuseVision,
}

fn device() -> Option<Device> {
    if !llmcuda_hip::device::driver_available() {
        println!("SKIPPED: no HIP runtime present");
        return None;
    }
    let ctx = Hip::open(0).expect("device 0");
    let stream = Hip::default_stream(&ctx);
    let k = GqMuseVision::new(&ctx).expect("compiles");
    Some(Device { stream, k })
}

/// llama.cpp's window-grouped order on a `wp x hp` grid: each raster
/// patch's place in it, the order itself, and a row's key interval there.
fn grouping(wp: usize, hp: usize, win: usize) -> (Vec<usize>, Vec<usize>, Vec<i32>) {
    let mut perm = Vec::new();
    let mut range = vec![0i32; 2 * wp * hp];
    for wy in 0..hp.div_ceil(win) {
        for wx in 0..wp.div_ceil(win) {
            let start = perm.len();
            for y in wy * win..((wy + 1) * win).min(hp) {
                for x in wx * win..((wx + 1) * win).min(wp) {
                    perm.push(y * wp + x);
                }
            }
            for i in start..perm.len() {
                range[2 * i] = start as i32;
                range[2 * i + 1] = perm.len() as i32;
            }
        }
    }
    let mut inv = vec![0usize; wp * hp];
    for (i, &r) in perm.iter().enumerate() {
        inv[r] = i;
    }
    (inv, perm, range)
}

fn rows_of(x: &[f32], order: &[usize], width: usize) -> Vec<f32> {
    order
        .iter()
        .flat_map(|&r| x[r * width..(r + 1) * width].iter().copied())
        .collect()
}

#[test]
fn rows_match_the_reference() {
    let Some(d) = device() else { return };
    let s = &d.stream;
    let rows = 5usize;
    let mut rng = Rng(11);
    let x: Vec<f32> = rng
        .vec(rows * WIDTH)
        .iter()
        .map(|v| v * 3.0 + 0.7)
        .collect();
    let w: Vec<f32> = (0..WIDTH).map(|_| 1.0 + 0.3 * rng.uniform()).collect();
    let b = rng.vec(WIDTH);
    let dx = Hip::upload(s, &x).unwrap();
    let dw = Hip::upload(s, &w).unwrap();
    let db = Hip::upload(s, &b).unwrap();
    let dout = Hip::alloc_zeros::<f32>(s, rows * WIDTH).unwrap();
    d.k.layer_norm(
        s,
        Span::of(&dx, s),
        Span::of(&dw, s),
        Span::of(&db, s),
        Span::of(&dout, s),
        rows,
        WIDTH,
        1e-5,
    )
    .unwrap();
    let want = mv::layer_norm(&x, &w, &b, rows, WIDTH, 1e-5);
    compare(
        "layer norm",
        &Hip::download(s, &dout).unwrap(),
        &want,
        0.999_999,
        1e-5,
    );

    // Each bias mode.
    let res = rng.vec(rows * WIDTH);
    for mode in [Bias::Add, Bias::Gelu, Bias::Residual] {
        let dx = Hip::upload(s, &x).unwrap();
        let dres = Hip::upload(s, &res).unwrap();
        d.k.bias(
            s,
            Span::of(&dx, s),
            Some(Span::of(&db, s)),
            Some(Span::of(&dres, s)),
            rows,
            WIDTH,
            mode,
        )
        .unwrap();
        let biased: Vec<f32> = x
            .iter()
            .enumerate()
            .map(|(i, &v)| v + b[i % WIDTH])
            .collect();
        let (got, want) = match mode {
            Bias::Add => (Hip::download(s, &dx).unwrap(), biased),
            Bias::Gelu => (
                Hip::download(s, &dx).unwrap(),
                biased.iter().map(|&v| mv::gelu_erf(v)).collect(),
            ),
            Bias::Residual => (
                Hip::download(s, &dres).unwrap(),
                res.iter().zip(&biased).map(|(r, v)| r + v).collect(),
            ),
        };
        compare(&format!("bias {mode:?}"), &got, &want, 0.999_999, 1e-5);
    }
}

#[test]
fn heads_are_biased_rotated_and_rounded() {
    let Some(d) = device() else { return };
    let s = &d.stream;
    let (wp, hp) = (6usize, 4usize);
    let n = wp * hp;
    let mut rng = Rng(12);
    let (q, k, v) = (rng.vec(n * WIDTH), rng.vec(n * WIDTH), rng.vec(n * WIDTH));
    let (bq, bk, bv) = (rng.vec(WIDTH), rng.vec(WIDTH), rng.vec(WIDTH));
    let pos: Vec<i32> = (0..n)
        .flat_map(|t| [(t % wp) as i32 + 1, (t / wp) as i32 + 1])
        .collect();
    let up = |x: &[f32]| Hip::upload(s, x).unwrap();
    let (dq, dk, dv, dbq, dbk, dbv) = (up(&q), up(&k), up(&v), up(&bq), up(&bk), up(&bv));
    let dpos = Hip::upload(s, &pos).unwrap();
    let out: Vec<_> = (0..3)
        .map(|_| Hip::alloc_zeros::<u16>(s, n * WIDTH).unwrap())
        .collect();
    d.k.qkv(
        s,
        [Span::of(&dq, s), Span::of(&dk, s), Span::of(&dv, s)],
        [Span::of(&dbq, s), Span::of(&dbk, s), Span::of(&dbv, s)],
        Span::of(&dpos, s),
        [
            Span::of(&out[0], s),
            Span::of(&out[1], s),
            Span::of(&out[2], s),
        ],
        n,
        HEADS,
        10_000.0,
    )
    .unwrap();
    let add = |x: &[f32], b: &[f32]| -> Vec<f32> {
        x.iter()
            .enumerate()
            .map(|(i, &v)| v + b[i % WIDTH])
            .collect()
    };
    let (mut wq, mut wk, wv) = (add(&q, &bq), add(&k, &bk), add(&v, &bv));
    mv::rope_2d(&mut wq, wp, hp, HEADS, VISION_HEAD, 10_000.0);
    mv::rope_2d(&mut wk, wp, hp, HEADS, VISION_HEAD, 10_000.0);
    for (name, got, want) in [
        ("queries", &out[0], wq),
        ("keys", &out[1], wk),
        ("values", &out[2], wv),
    ] {
        let got = from_bits(&Hip::download(s, got).unwrap());
        // Within a binary16 step of the reference.
        compare(name, &got, &f16_round(&want), 0.999_99, 2e-3);
    }
}

#[test]
fn windowed_and_global_attention_match_the_reference() {
    let Some(d) = device() else { return };
    let s = &d.stream;
    let (wp, hp, win) = (36usize, 34usize, 32usize);
    let n = wp * hp;
    let mut rng = Rng(13);
    // Rounded first: the device reads binary16, the reference these values.
    let q = f16_round(
        &rng.vec(n * WIDTH)
            .iter()
            .map(|v| v * 4.0)
            .collect::<Vec<_>>(),
    );
    let k = f16_round(
        &rng.vec(n * WIDTH)
            .iter()
            .map(|v| v * 4.0)
            .collect::<Vec<_>>(),
    );
    let v = f16_round(&rng.vec(n * WIDTH));
    let (inv, perm, range) = grouping(wp, hp, win);
    let up16 = |x: &[f32]| Hip::upload(s, &f16_bits(&rows_of(x, &perm, WIDTH))).unwrap();
    let (dq, dk, dv) = (up16(&q), up16(&k), up16(&v));
    let drange = Hip::upload(s, &range).unwrap();
    let dout = Hip::alloc_zeros::<f32>(s, n * WIDTH).unwrap();
    let scale = 1.0 / (VISION_HEAD as f32).sqrt();
    for windowed in [false, true] {
        d.k.attention(
            s,
            [Span::of(&dq, s), Span::of(&dk, s), Span::of(&dv, s)],
            windowed.then(|| Span::of(&drange, s)),
            Span::of(&dout, s),
            n,
            HEADS,
            scale,
        )
        .unwrap();
        let grouped = Hip::download(s, &dout).unwrap();
        let got = rows_of(&grouped, &inv, WIDTH);
        let want = mv::attention(&q, &k, &v, HEADS, VISION_HEAD, wp, windowed.then_some(win));
        let what = if windowed {
            "windowed attention"
        } else {
            "global attention"
        };
        compare(what, &got, &want, 0.9999, 5e-3);
    }
}

#[test]
fn the_merge_matches_the_reference() {
    let Some(d) = device() else { return };
    let s = &d.stream;
    let (wp, hp, win) = (36usize, 34usize, 32usize);
    let n = wp * hp;
    let x = Rng(14).vec(n * WIDTH);
    let (inv, perm, _) = grouping(wp, hp, win);
    let mut src = Vec::new();
    for oy in 0..hp / 2 {
        for ox in 0..wp / 2 {
            for (ry, rx) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                src.push(inv[(oy * 2 + ry) * wp + ox * 2 + rx] as i32);
            }
        }
    }
    let dx = Hip::upload(s, &rows_of(&x, &perm, WIDTH)).unwrap();
    let dsrc = Hip::upload(s, &src).unwrap();
    let dout = Hip::alloc_zeros::<f32>(s, n * WIDTH).unwrap();
    d.k.merge(
        s,
        Span::of(&dx, s),
        Span::of(&dsrc, s),
        Span::of(&dout, s),
        n,
        n / 4,
        WIDTH,
    )
    .unwrap();
    let got = Hip::download(s, &dout).unwrap();
    assert_eq!(
        got,
        mv::merge(&x, wp, hp, WIDTH),
        "the merge moves values exactly"
    );
}
