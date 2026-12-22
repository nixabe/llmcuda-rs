//! `muse-glimmer`'s kernels on this backend (`kernels::gq::GqMuse`,
//! `native/gq_muse.h`) against the CPU reference, `llmcuda_kernels::muse`
//! and `llmcuda_kernels::norm`: the row norms and the post-norm residual,
//! the heads' norms and rotation with the cache append (binary16 rings, and
//! a q8_0 linear cache through `quant::quantize_q8_0`), the gated attention
//! of prefill rows and of a decode step's rows of several sequences, and
//! the cap and argmax. Thresholds are cosine and max-abs relative to the
//! output's scale.
//!
//! Also held: that a decode row's attention is the same bits launched
//! alone as beside other sequences' rows.
//!
//! Skips, and says so, with no HIP runtime.

use llmcuda_backend::Backend;
use llmcuda_hip::Hip;
use llmcuda_hip::kernels::gq::{
    GqMuse, MUSE_HEAD, MUSE_Q8_HEAD_BYTES, MuseAttn, MuseRows, Span, Spans, top_k_scratch,
};
use llmcuda_kernels::{muse, norm, quant};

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

/// One position's row of keys or values, `[kv_heads][128]`, as a q8_0
/// cache row: every head's codes, then every head's four scales.
fn q8_row(x: &[f32], kv_heads: usize) -> Vec<u8> {
    let mut codes = Vec::with_capacity(kv_heads * MUSE_Q8_HEAD_BYTES);
    let mut scales = Vec::new();
    for run in x.chunks(32) {
        let b = quant::quantize_q8_0(run.try_into().unwrap());
        codes.extend(b.qs.iter().map(|&q| q as u8));
        scales.extend(b.d.to_le_bytes());
    }
    codes.extend(scales);
    codes
}

/// What a q8_0 cache row holds, as floats.
fn q8_values(row: &[u8], kv_heads: usize) -> Vec<f32> {
    let n = kv_heads * MUSE_HEAD;
    (0..n)
        .map(|e| {
            let at = n + (e / 32) * 2;
            let d = half::f16::from_le_bytes([row[at], row[at + 1]]).to_f32();
            f32::from(row[e] as i8) * d
        })
        .collect()
}

struct Device {
    stream: std::sync::Arc<llmcuda_hip::HipStream>,
    k: GqMuse,
}

fn device() -> Option<Device> {
    if !llmcuda_hip::device::driver_available() {
        println!("SKIPPED: no HIP runtime present");
        return None;
    }
    let ctx = Hip::open(0).expect("device 0");
    let stream = Hip::default_stream(&ctx);
    let k = GqMuse::new(&ctx).expect("compiles");
    Some(Device { stream, k })
}

#[test]
fn rows_match_the_reference() {
    let Some(d) = device() else { return };
    let s = &d.stream;
    let (rows, n) = (3usize, 6656usize);
    let mut rng = Rng(3);
    let x = rng.vec(rows * n);
    let o: Vec<f32> = rng.vec(rows * n).iter().map(|v| v * 40.0).collect();
    let w: Vec<f32> = (0..n).map(|_| 1.0 + 0.3 * rng.uniform()).collect();
    let w2: Vec<f32> = (0..n).map(|_| 0.5 + 0.3 * rng.uniform()).collect();
    let (eps, post_eps) = (1e-5f32, 1e-8f32);
    let dx = Hip::upload(s, &x).unwrap();
    let dw = Hip::upload(s, &w).unwrap();
    let dw2 = Hip::upload(s, &w2).unwrap();
    let mut dh = Hip::upload(s, &x).unwrap();
    let dout = Hip::alloc_zeros::<f32>(s, rows * n).unwrap();

    // With a weight, and in place without one.
    d.k.norm(
        s,
        Span::of(&dx, s),
        Some(Span::of(&dw, s)),
        Span::of(&dout, s),
        rows,
        n,
        eps,
    )
    .unwrap();
    let got = Hip::download(s, &dout).unwrap();
    let want: Vec<f32> = x
        .chunks(n)
        .flat_map(|r| norm::rms_norm(r, &w, eps))
        .collect();
    compare("norm", &got, &want, 0.999_999, 1e-5);
    d.k.norm(s, Span::of(&dh, s), None, Span::of(&dh, s), rows, n, eps)
        .unwrap();
    let got = Hip::download(s, &dh).unwrap();
    let want: Vec<f32> = x
        .chunks(n)
        .flat_map(|r| muse::rms_norm_plain(r, eps))
        .collect();
    compare("norm, no weight, in place", &got, &want, 0.999_999, 1e-5);

    // The residual add, then the next pre-norm.
    Hip::copy_from_host(s, &x, &mut dh, 0).unwrap();
    let dof = Hip::upload(s, &o).unwrap();
    let dy = Hip::alloc_zeros::<u8>(s, rows * n / 32 * 36).unwrap();
    d.k.post(
        s,
        Span::of(&dh, s),
        Span::of(&dof, s),
        Span::of(&dw, s),
        post_eps,
        Some((Span::of(&dw2, s), eps)),
        Span::of(&dout, s),
        Some(Span::of(&dy, s)),
        rows,
        n,
    )
    .unwrap();
    let h_got = Hip::download(s, &dh).unwrap();
    let out_got = Hip::download(s, &dout).unwrap();
    let mut h_want = Vec::new();
    let mut out_want = Vec::new();
    for (hr, or) in x.chunks(n).zip(o.chunks(n)) {
        let h = muse::post_norm_residual(hr, or, &w, post_eps);
        out_want.extend(norm::rms_norm(&h, &w2, eps));
        h_want.extend(h);
    }
    compare("post: the stream", &h_got, &h_want, 0.999_999, 1e-5);
    compare("post: the next norm", &out_got, &out_want, 0.999_999, 1e-5);
    q8_1_is_of("post", &Hip::download(s, &dy).unwrap(), &out_got);
}

/// `y` holds the q8_1 of `x` as llama.cpp's `quantize_q8_1` makes it: the
/// codes and the scale exact, the block's sum, which adds in another
/// order, to rounding.
fn q8_1_is_of(what: &str, y: &[u8], x: &[f32]) {
    assert_eq!(y.len(), x.len() / 32 * 36, "{what}");
    for (b, (y, x)) in y.chunks(36).zip(x.chunks(32)).enumerate() {
        let half = |i: usize| half::f16::from_le_bytes([y[i], y[i + 1]]);
        let amax = x.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let d = amax / 127.0;
        assert_eq!(half(0), half::f16::from_f32(d), "{what}: block {b}'s scale");
        for (i, (&q, &v)) in y[4..].iter().zip(x).enumerate() {
            let want = if amax == 0.0 {
                0
            } else {
                (v / d).round() as i8
            };
            assert_eq!(q as i8, want, "{what}: block {b}, value {i}");
        }
        let sum: f32 = x.iter().sum();
        assert!(
            (half(2).to_f32() - sum).abs() <= 2e-3 * (amax * 32.0),
            "{what}: block {b}'s sum {} for {sum}",
            half(2)
        );
    }
}

/// The table of one layer's caches, a segment each: `(keys, values)`.
fn table(
    s: &std::sync::Arc<llmcuda_hip::HipStream>,
    caches: &[(&llmcuda_hip::HipBuffer<u8>, &llmcuda_hip::HipBuffer<u8>)],
) -> llmcuda_hip::HipBuffer<u64> {
    let t: Vec<u64> = caches
        .iter()
        .flat_map(|(k, v)| [Hip::address(*k, s).raw(), Hip::address(*v, s).raw()])
        .collect();
    Hip::upload(s, &t).unwrap()
}

#[test]
fn heads_and_cache_append_match_the_reference() {
    let Some(d) = device() else { return };
    let s = &d.stream;
    let (qh, kvh) = (32usize, 2usize);
    let (q_rows, kv_rows) = (qh * MUSE_HEAD, kvh * MUSE_HEAD);
    let stride = 2 * q_rows + 2 * kv_rows;
    let (q_off, k_off, v_off) = (0, 2 * q_rows, 2 * q_rows + kv_rows);
    let (base, eps) = (500_000f32, 1e-5f32);
    let mut rng = Rng(11);
    let qn: Vec<f32> = (0..MUSE_HEAD).map(|_| 1.0 + 0.2 * rng.uniform()).collect();
    let kn: Vec<f32> = (0..MUSE_HEAD).map(|_| 1.0 + 0.2 * rng.uniform()).collect();
    let dqn = Hip::upload(s, &qn).unwrap();
    let dkn = Hip::upload(s, &kn).unwrap();

    // A sliding layer, binary16 rings: three rows of one sequence deep
    // past half a million, where the rotation's phase is what matters, and
    // one row of another near the start. Then a full layer, q8_0 linear
    // caches, no rotation.
    for (sliding, q8) in [(true, false), (false, true)] {
        let ring = 4096usize;
        let (slots, mask) = if sliding {
            (ring, ring as i32 - 1)
        } else {
            (700, -1)
        };
        let segs: [(usize, usize); 2] = if sliding {
            [(0, 600_121), (3, 5)]
        } else {
            [(0, 640), (3, 5)]
        };
        let rows = 4usize;
        let qkv = rng.vec(rows * stride);
        let row_bytes = if q8 {
            kvh * MUSE_Q8_HEAD_BYTES
        } else {
            kv_rows * 2
        };
        let caches: Vec<llmcuda_hip::HipBuffer<u8>> = (0..4)
            .map(|_| Hip::alloc_zeros::<u8>(s, slots * row_bytes).unwrap())
            .collect();
        let dt = table(s, &[(&caches[0], &caches[1]), (&caches[2], &caches[3])]);
        let seg: Vec<i32> = segs
            .iter()
            .flat_map(|&(r, p)| [r as i32, p as i32])
            .collect();
        let dseg = Hip::upload(s, &seg).unwrap();
        let dqkv = Hip::upload(s, &qkv).unwrap();
        let dq16 = Hip::alloc_zeros::<u16>(s, rows * q_rows).unwrap();
        let attn = MuseAttn {
            q_heads: qh,
            kv_heads: kvh,
            window: if sliding { 2048 } else { 0 },
            mask,
            q8,
        };
        let mrows = MuseRows {
            table: Span::of(&dt, s),
            layer: 0,
            max_segments: 2,
            seg: Span::of(&dseg, s),
            segments: 2,
        };
        let drope = Hip::alloc_zeros::<f32>(s, rows * MUSE_HEAD).unwrap();
        d.k.rope(s, &mrows, rows, base, Span::of(&drope, s))
            .unwrap();
        // SAFETY: the table names four live caches of `slots` rows, and
        // every row's position is below `slots` or masked into the ring.
        unsafe {
            d.k.qk(
                s,
                Span::of(&dqkv, s),
                stride,
                (q_off, k_off, v_off),
                Span::of(&dqn, s),
                Span::of(&dkn, s),
                Span::of(&dq16, s),
                &mrows,
                rows,
                attn,
                sliding.then(|| Span::of(&drope, s)),
                eps,
            )
        }
        .unwrap();
        let q_got = from_bits(&Hip::download(s, &dq16).unwrap());
        let mut q_want = Vec::new();
        let host: Vec<Vec<u8>> = caches
            .iter()
            .map(|c| Hip::download(s, c).unwrap())
            .collect();
        let (mut k_got, mut k_want, mut v_got, mut v_want) = (vec![], vec![], vec![], vec![]);
        for r in 0..rows {
            let seg_i = usize::from(r >= 3);
            let pos = segs[seg_i].1 + r - segs[seg_i].0;
            let src = &qkv[r * stride..][..stride];
            let mut q = src[q_off..q_off + q_rows].to_vec();
            let mut k = src[k_off..k_off + kv_rows].to_vec();
            let v = src[v_off..v_off + kv_rows].to_vec();
            muse::head_norm(&mut q, &qn, eps);
            muse::head_norm(&mut k, &kn, eps);
            if sliding {
                for head in q.chunks_mut(MUSE_HEAD).chain(k.chunks_mut(MUSE_HEAD)) {
                    muse::rope_norm(head, pos, base);
                }
            }
            q_want.extend(f16_round(&q));
            let slot = (pos as i64 & i64::from(mask)) as usize;
            let row_of = |c: &[u8]| -> Vec<f32> {
                let b = &c[slot * row_bytes..][..row_bytes];
                if q8 {
                    q8_values(b, kvh)
                } else {
                    let bits: Vec<u16> = b
                        .chunks(2)
                        .map(|p| u16::from_le_bytes([p[0], p[1]]))
                        .collect();
                    from_bits(&bits)
                }
            };
            k_got.extend(row_of(&host[2 * seg_i]));
            v_got.extend(row_of(&host[2 * seg_i + 1]));
            let cached = |x: &[f32]| -> Vec<f32> {
                if q8 {
                    q8_values(&q8_row(x, kvh), kvh)
                } else {
                    f16_round(x)
                }
            };
            k_want.extend(cached(&k));
            v_want.extend(cached(&v));
        }
        let what = if sliding { "sliding" } else { "full, q8_0" };
        compare(
            &format!("{what}: queries"),
            &q_got,
            &q_want,
            0.999_999,
            2e-3,
        );
        compare(&format!("{what}: keys"), &k_got, &k_want, 0.999_99, 1e-2);
        compare(&format!("{what}: values"), &v_got, &v_want, 0.999_99, 1e-2);
    }
}

/// A sequence's cache as the kernels read it, and as the reference does.
struct Seq {
    keys: llmcuda_hip::HipBuffer<u8>,
    values: llmcuda_hip::HipBuffer<u8>,
    /// `[positions][kv_heads][128]` of what the cache holds, as floats.
    k: Vec<f32>,
    v: Vec<f32>,
}

fn sequence(
    s: &std::sync::Arc<llmcuda_hip::HipStream>,
    rng: &mut Rng,
    positions: usize,
    kvh: usize,
    slots: usize,
    mask: i32,
    q8: bool,
) -> Seq {
    let kv_rows = kvh * MUSE_HEAD;
    let row_bytes = if q8 {
        kvh * MUSE_Q8_HEAD_BYTES
    } else {
        kv_rows * 2
    };
    let mut kb = vec![0u8; slots * row_bytes];
    let mut vb = vec![0u8; slots * row_bytes];
    let (mut k, mut v) = (Vec::new(), Vec::new());
    for p in 0..positions {
        // Keys of a scale a normed, rotated head has; values of any.
        let kr: Vec<f32> = rng.vec(kv_rows).iter().map(|x| x * 2.0).collect();
        let vr = rng.vec(kv_rows);
        let slot = (p as i64 & i64::from(mask)) as usize;
        for (raw, bytes, held) in [(&kr, &mut kb, &mut k), (&vr, &mut vb, &mut v)] {
            let row: Vec<u8> = if q8 {
                q8_row(raw, kvh)
            } else {
                f16_bits(raw).iter().flat_map(|b| b.to_le_bytes()).collect()
            };
            bytes[slot * row_bytes..][..row_bytes].copy_from_slice(&row);
            held.extend(if q8 {
                q8_values(&row, kvh)
            } else {
                f16_round(raw)
            });
        }
    }
    Seq {
        keys: Hip::upload(s, &kb).unwrap(),
        values: Hip::upload(s, &vb).unwrap(),
        k,
        v,
    }
}

/// The reference's gated attention of one row at `p` against `seq`.
fn reference_row(
    seq: &Seq,
    q: &[f32],
    gate: &[f32],
    p: usize,
    (qh, kvh): (usize, usize),
    window: usize,
) -> Vec<f32> {
    let a = muse::attention(
        q,
        &seq.k,
        &seq.v,
        p,
        1,
        qh,
        kvh,
        MUSE_HEAD,
        (window > 0).then_some(window),
        1.0 / (MUSE_HEAD as f32).sqrt(),
    );
    muse::output_gate(&a, gate)
}

#[allow(clippy::too_many_arguments)]
fn run_attention(
    d: &Device,
    seqs: &[&Seq],
    segs: &[(usize, usize)],
    rows: usize,
    q16: &[u16],
    gate: &[f32],
    attn: MuseAttn,
    spans: Spans,
) -> Vec<f32> {
    let s = &d.stream;
    let q_rows = attn.q_heads * MUSE_HEAD;
    let pairs: Vec<_> = seqs.iter().map(|q| (&q.keys, &q.values)).collect();
    let dt = table(s, &pairs);
    let seg: Vec<i32> = segs
        .iter()
        .flat_map(|&(r, p)| [r as i32, p as i32])
        .collect();
    let dseg = Hip::upload(s, &seg).unwrap();
    let dq = Hip::upload(s, q16).unwrap();
    let dgate = Hip::upload(s, gate).unwrap();
    let dpart = Hip::alloc_zeros::<f32>(s, spans.part_floats(rows, attn.q_heads)).unwrap();
    let dout = Hip::alloc_zeros::<f32>(s, rows * q_rows).unwrap();
    let dy = Hip::alloc_zeros::<u8>(s, rows * q_rows / 32 * 36).unwrap();
    let mrows = MuseRows {
        table: Span::of(&dt, s),
        layer: 0,
        max_segments: seqs.len(),
        seg: Span::of(&dseg, s),
        segments: segs.len(),
    };
    // SAFETY: the table names each sequence's live caches, which hold
    // every position up to its rows' own.
    unsafe {
        d.k.attention(
            s,
            Span::of(&dq, s),
            &mrows,
            Span::of(&dpart, s),
            Span::of(&dgate, s),
            q_rows,
            0,
            Span::of(&dout, s),
            Some(Span::of(&dy, s)),
            rows,
            attn,
            spans,
        )
    }
    .unwrap();
    let out = Hip::download(s, &dout).unwrap();
    q8_1_is_of("attention", &Hip::download(s, &dy).unwrap(), &out);
    out
}

#[test]
fn attention_matches_the_reference() {
    let Some(d) = device() else { return };
    let s = &d.stream;
    let (qh, kvh) = (32usize, 2usize);
    let q_rows = qh * MUSE_HEAD;
    let decode = Spans {
        min_keys: 256,
        max: 256,
    };
    let prefill = Spans {
        min_keys: 512,
        max: 4,
    };
    let mut rng = Rng(23);

    // A prefill piece of a sliding layer: 40 rows from 2,500, the window
    // reaching back past the ring's wrap.
    {
        let (ring, first, rows) = (4096usize, 2500usize, 40usize);
        let seq = sequence(s, &mut rng, first + rows, kvh, ring, ring as i32 - 1, false);
        let q = f16_round(&rng.vec(rows * q_rows));
        let gate = rng.vec(rows * q_rows);
        let attn = MuseAttn {
            q_heads: qh,
            kv_heads: kvh,
            window: 2048,
            mask: ring as i32 - 1,
            q8: false,
        };
        let got = run_attention(
            &d,
            &[&seq],
            &[(0, first)],
            rows,
            &f16_bits(&q),
            &gate,
            attn,
            prefill,
        );
        let want: Vec<f32> = (0..rows)
            .flat_map(|r| {
                reference_row(
                    &seq,
                    &q[r * q_rows..][..q_rows],
                    &gate[r * q_rows..][..q_rows],
                    first + r,
                    (qh, kvh),
                    2048,
                )
            })
            .collect();
        compare("prefill, sliding ring", &got, &want, 0.9999, 2e-2);
    }

    // Prefill pieces of a full layer, binary16 and q8_0: not whole blocks of
    // rows, from the first position and from one whose keys take every
    // span.
    for (q8, first, rows) in [(false, 0usize, 40usize), (true, 0, 40), (true, 2500, 70)] {
        let seq = sequence(s, &mut rng, first + rows, kvh, first + rows, -1, q8);
        let q = f16_round(&rng.vec(rows * q_rows));
        let gate = rng.vec(rows * q_rows);
        let attn = MuseAttn {
            q_heads: qh,
            kv_heads: kvh,
            window: 0,
            mask: -1,
            q8,
        };
        let segs = [(0, first)];
        let got = run_attention(
            &d,
            &[&seq],
            &segs,
            rows,
            &f16_bits(&q),
            &gate,
            attn,
            prefill,
        );
        let want: Vec<f32> = (0..rows)
            .flat_map(|r| {
                let of = |v: &'_ [f32]| v[r * q_rows..][..q_rows].to_vec();
                reference_row(&seq, &of(&q), &of(&gate), first + r, (qh, kvh), 0)
            })
            .collect();
        compare(
            &format!("prefill, full layer, q8_0 {q8}, from {first}"),
            &got,
            &want,
            0.9999,
            2e-2,
        );
    }

    // A decode step's rows, a sequence each at its own depth, on a full
    // layer: binary16 and q8_0 caches. And each row alone, to the bit.
    for q8 in [false, true] {
        let depths = [1usize, 300, 5000];
        let seqs: Vec<Seq> = depths
            .iter()
            .map(|&p| sequence(s, &mut rng, p + 1, kvh, p + 1, -1, q8))
            .collect();
        let rows = depths.len();
        let q = f16_round(&rng.vec(rows * q_rows));
        let gate = rng.vec(rows * q_rows);
        let attn = MuseAttn {
            q_heads: qh,
            kv_heads: kvh,
            window: 0,
            mask: -1,
            q8,
        };
        let segs: Vec<(usize, usize)> = depths.iter().enumerate().map(|(r, &p)| (r, p)).collect();
        let refs: Vec<&Seq> = seqs.iter().collect();
        let got = run_attention(&d, &refs, &segs, rows, &f16_bits(&q), &gate, attn, decode);
        let want: Vec<f32> = (0..rows)
            .flat_map(|r| {
                reference_row(
                    &seqs[r],
                    &q[r * q_rows..][..q_rows],
                    &gate[r * q_rows..][..q_rows],
                    depths[r],
                    (qh, kvh),
                    0,
                )
            })
            .collect();
        let what = if q8 {
            "decode, q8_0"
        } else {
            "decode, binary16"
        };
        compare(what, &got, &want, 0.9999, 2e-2);
        for (r, seq) in seqs.iter().enumerate() {
            let alone = run_attention(
                &d,
                &[seq],
                &[(0, depths[r])],
                1,
                &f16_bits(&q[r * q_rows..][..q_rows]),
                &gate[r * q_rows..][..q_rows],
                attn,
                decode,
            );
            assert!(
                alone
                    .iter()
                    .zip(&got[r * q_rows..][..q_rows])
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "{what}: row {r} differs launched alone"
            );
        }
    }
}

#[test]
fn cap_and_argmax_match_the_reference() {
    let Some(d) = device() else { return };
    let s = &d.stream;
    let (rows, n) = (3usize, 202_048usize);
    let mut rng = Rng(5);
    let x: Vec<f32> = rng.vec(rows * n).iter().map(|v| v * 300.0).collect();
    let dx = Hip::upload(s, &x).unwrap();
    let (scale, cap) = (0.196_116_13f32, 20.0f32);
    d.k.cap(s, Span::of(&dx, s), rows * n, scale, cap).unwrap();
    let got = Hip::download(s, &dx).unwrap();
    let mut want = x.clone();
    muse::cap_logits(&mut want, scale, cap);
    compare("cap", &got, &want, 0.999_999, 1e-5);
    let ids = Hip::alloc_zeros::<i32>(s, rows).unwrap();
    let scratch = Hip::alloc_zeros::<f32>(s, top_k_scratch(rows, n, 20)).unwrap();
    let scratch = Span::of(&scratch, s);
    d.k.argmax(s, Span::of(&dx, s), rows, n, scratch, Span::of(&ids, s))
        .unwrap();
    let got = Hip::download(s, &ids).unwrap();
    for (r, &id) in got.iter().enumerate() {
        let row = &want[r * n..][..n];
        let best = row
            .iter()
            .enumerate()
            .fold((0usize, f32::NEG_INFINITY), |b, (i, &v)| {
                if v > b.1 { (i, v) } else { b }
            });
        assert_eq!(
            row[id as usize], best.1,
            "argmax: row {r} chose {id}, the largest is at {}",
            best.0
        );
    }

    // The pick against the reference's, values and indices, over rows with
    // many equal values, some across parts, and one no longer than a part.
    for (rows, n, k) in [
        (3usize, 202_048usize, 20usize),
        (2, 6_000, 7),
        (1, 1_500, 20),
        (3, 202_048, 1),
    ] {
        let x: Vec<f32> = rng
            .vec(rows * n)
            .iter()
            .map(|v| (v * 40.0).round())
            .collect();
        let dx = Hip::upload(s, &x).unwrap();
        let ids = Hip::alloc_zeros::<i32>(s, rows * k).unwrap();
        let values = Hip::alloc_zeros::<f32>(s, rows * k).unwrap();
        d.k.top_k(
            s,
            Span::of(&dx, s),
            rows,
            n,
            k,
            scratch,
            Span::of(&ids, s),
            Some(Span::of(&values, s)),
        )
        .unwrap();
        let (ids, values) = (
            Hip::download(s, &ids).unwrap(),
            Hip::download(s, &values).unwrap(),
        );
        for r in 0..rows {
            let want = llmcuda_kernels::dflash2::top_k(&x[r * n..][..n], k);
            let got: Vec<(u32, f32)> = (0..k)
                .map(|j| (ids[r * k + j] as u32, values[r * k + j]))
                .collect();
            assert_eq!(got, want, "the {k} largest of row {r} of {n}");
        }
    }
}
