//! The ggml-format products (`src/kernels/gq.rs`) against the CPU
//! reference: every format they read, through the dense product at one and
//! at several columns and through the routed-expert product, against
//! `llmcuda_kernels::quant::dequantize_tensor` and an fp32 contraction.
//!
//! The device side is llama.cpp's integer vector dots; the host side
//! decodes the same bytes independently. Agreement holds both to the
//! format, to the q8_1 quantization of the activations: thresholds are
//! cosine and max-abs relative to the output's scale.
//!
//! The weights are random bytes with their binary16 scales overwritten by
//! small finite values, so every code a format has is exercised, not only
//! those a quantizer happens to produce.
//!
//! Skips, and says so, with no HIP runtime.

use llmcuda_backend::Backend;
use llmcuda_gguf::GgmlType;
use llmcuda_hip::Hip;
use llmcuda_hip::kernels::gq::{Format, GqKernels, Matrix, Q8_1_BYTES};
use llmcuda_kernels::quant;

/// Any buffer's address, whatever its element type.
trait Addr {
    fn addr(&self, stream: &<Hip as Backend>::Stream) -> llmcuda_backend::DeviceAddress;
}

impl<T: llmcuda_backend::Element> Addr for llmcuda_hip::HipBuffer<T> {
    fn addr(&self, stream: &<Hip as Backend>::Stream) -> llmcuda_backend::DeviceAddress {
        Hip::address(self, stream)
    }
}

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
}

/// Byte offsets of a block's binary16 scales (and mins), which random bytes
/// must not leave as NaN or infinity.
fn half_fields(ty: GgmlType) -> &'static [usize] {
    match ty {
        GgmlType::Q4_1 | GgmlType::Q5_1 | GgmlType::Q4K | GgmlType::Q5K => &[0, 2],
        GgmlType::Q2K => &[80, 82],
        GgmlType::Q3K => &[108],
        GgmlType::Q6K => &[208],
        _ => &[0],
    }
}

fn random_blocks(ty: GgmlType, rows: usize, cols: usize, rng: &mut Rng) -> Vec<u8> {
    let (qk, bytes) = (ty.block_size() as usize, ty.type_size() as usize);
    let blocks = rows * cols / qk;
    let mut out: Vec<u8> = (0..blocks * bytes).map(|_| rng.next() as u8).collect();
    for b in 0..blocks {
        for &at in half_fields(ty) {
            let v = half::f16::from_f32(0.002 + 0.01 * (rng.uniform() * 0.5 + 0.5));
            out[b * bytes + at..b * bytes + at + 2].copy_from_slice(&v.to_le_bytes());
        }
    }
    out
}

const FORMATS: [GgmlType; 17] = [
    GgmlType::Q4_0,
    GgmlType::Q4_1,
    GgmlType::Q5_0,
    GgmlType::Q5_1,
    GgmlType::Q8_0,
    GgmlType::Q2K,
    GgmlType::Q3K,
    GgmlType::Q4K,
    GgmlType::Q5K,
    GgmlType::Q6K,
    GgmlType::Iq2Xxs,
    GgmlType::Iq2Xs,
    GgmlType::Iq2S,
    GgmlType::Iq3Xxs,
    GgmlType::Iq3S,
    GgmlType::Iq4Nl,
    GgmlType::Iq4Xs,
];

fn format(ty: GgmlType) -> Format {
    Format(ty as u32)
}

fn compare(what: &str, got: &[f32], want: &[f32]) {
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
    println!("{what}: cosine {cos:.6}, max-abs {max_err:.3e} ({rel:.3e} of the largest)");
    assert!(cos > 0.999, "{what}: cosine {cos}");
    assert!(
        rel < 0.03,
        "{what}: max-abs {max_err} against scale {scale}"
    );
}

fn reference(w: &[f32], x: &[f32], rows: usize, cols: usize, ncols: usize) -> Vec<f32> {
    let mut out = vec![0f32; ncols * rows];
    for c in 0..ncols {
        for r in 0..rows {
            let mut acc = 0f64;
            for k in 0..cols {
                acc += f64::from(w[r * cols + k]) * f64::from(x[c * cols + k]);
            }
            out[c * rows + r] = acc as f32;
        }
    }
    out
}

#[test]
fn the_source_compiles_for_every_format() {
    let src = llmcuda_hip::kernels::gq::source(&FORMATS.map(format), &FORMATS.map(format));
    match llmcuda_hip::comgr::compile("gfx1201", &src, "gq every format") {
        Ok(image) => assert!(!image.is_empty()),
        Err(e) if e.contains("comgr is not available") => {
            println!("SKIPPED: {e}");
        }
        Err(e) => panic!("{e}"),
    }
}

#[test]
fn dense_products_match_the_reference_in_every_format() {
    if !llmcuda_hip::device::driver_available() {
        println!("SKIPPED: no HIP runtime present");
        return;
    }
    let ctx = Hip::open(0).expect("device 0");
    let stream = Hip::default_stream(&ctx);
    let kernels = GqKernels::new(&ctx, &FORMATS.map(format), &[]).expect("compiles");
    let mut rng = Rng(7);
    // Rows of one superblock and of four take the single-column product's
    // short-row kernel (a group of lanes a row) for the formats whose
    // product is otherwise eight waves a row; rows of 8,192 take that one.
    let shapes: [(usize, usize, &[usize]); 3] = [
        (96, 1024, &[1, 3, 8, 11]),
        (97, 256, &[1]),
        (40, 8192, &[1]),
    ];
    for ty in FORMATS {
        for &(rows, cols, widths) in &shapes {
            if !(cols as u64).is_multiple_of(ty.block_size()) {
                continue;
            }
            let bytes = random_blocks(ty, rows, cols, &mut rng);
            let w = llmcuda_kernels::quant::dequantize_tensor(ty, &bytes).expect("decodes");
            let dw = Hip::upload(&stream, &bytes).expect("upload");
            for &ncols in widths {
                let x: Vec<f32> = (0..ncols * cols).map(|_| rng.uniform()).collect();
                let dx = Hip::upload(&stream, &x).expect("upload");
                let dy = Hip::alloc_zeros::<u8>(&stream, ncols * cols / 32 * Q8_1_BYTES)
                    .expect("allocate");
                let dout = Hip::alloc_zeros::<f32>(&stream, ncols * rows).expect("allocate");
                let m = Matrix {
                    at: Hip::address(&dw, &stream),
                    ty: format(ty),
                    rows,
                    cols,
                };
                // SAFETY: every buffer is sized for the call as documented.
                unsafe {
                    kernels
                        .quantize(
                            &stream,
                            Hip::address(&dx, &stream),
                            cols,
                            cols,
                            ncols,
                            Hip::address(&dy, &stream),
                        )
                        .expect("quantize");
                    kernels
                        .matmul_q8(
                            &stream,
                            &m,
                            Hip::address(&dy, &stream),
                            ncols,
                            Hip::address(&dout, &stream),
                            rows,
                            false,
                        )
                        .expect("product");
                }
                let got = Hip::download(&stream, &dout).expect("download");
                let want = reference(&w, &x, rows, cols, ncols);
                compare(
                    &format!("{} {rows}x{cols} x {ncols}", ty.name()),
                    &got,
                    &want,
                );
            }
        }
    }
}

#[test]
fn float_products_match_the_reference() {
    if !llmcuda_hip::device::driver_available() {
        println!("SKIPPED: no HIP runtime present");
        return;
    }
    let ctx = Hip::open(0).expect("device 0");
    let stream = Hip::default_stream(&ctx);
    let kernels = GqKernels::new(&ctx, &[], &[]).expect("compiles");
    let mut rng = Rng(11);
    // 300 values: whole sixteen bytes in f32 only, so one column takes the
    // block-a-row product for f32 and the wave-a-row one otherwise; 2,048
    // takes the former in all three, at one row (qwen4exp's shared-expert
    // gate) and at 256 (its router).
    for (rows, cols) in [(70usize, 300usize), (1, 2048), (256, 2048)] {
        for ty in [GgmlType::F32, GgmlType::F16, GgmlType::Bf16] {
            let wf: Vec<f32> = (0..rows * cols).map(|_| rng.uniform()).collect();
            let bytes: Vec<u8> = match ty {
                GgmlType::F32 => wf.iter().flat_map(|v| v.to_le_bytes()).collect(),
                GgmlType::F16 => wf
                    .iter()
                    .flat_map(|&v| half::f16::from_f32(v).to_le_bytes())
                    .collect(),
                _ => wf
                    .iter()
                    .flat_map(|&v| half::bf16::from_f32(v).to_le_bytes())
                    .collect(),
            };
            let w = llmcuda_kernels::quant::dequantize_tensor(ty, &bytes).expect("decodes");
            let dw = Hip::upload(&stream, &bytes).expect("upload");
            for ncols in [1usize, 9] {
                let x: Vec<f32> = (0..ncols * cols).map(|_| rng.uniform()).collect();
                let dx = Hip::upload(&stream, &x).expect("upload");
                let dout = Hip::alloc_zeros::<f32>(&stream, ncols * rows).expect("allocate");
                let m = Matrix {
                    at: Hip::address(&dw, &stream),
                    ty: format(ty),
                    rows,
                    cols,
                };
                // SAFETY: sized as documented.
                unsafe {
                    kernels
                        .matmul_float(
                            &stream,
                            &m,
                            Hip::address(&dx, &stream),
                            cols,
                            ncols,
                            Hip::address(&dout, &stream),
                            rows,
                            false,
                        )
                        .expect("product");
                }
                let got = Hip::download(&stream, &dout).expect("download");
                let want = reference(&w, &x, rows, cols, ncols);
                compare(&format!("{} x {ncols}", ty.name()), &got, &want);
            }
        }
    }
}

#[test]
fn a_routed_mixture_matches_the_reference() {
    if !llmcuda_hip::device::driver_available() {
        println!("SKIPPED: no HIP runtime present");
        return;
    }
    let ctx = Hip::open(0).expect("device 0");
    let stream = Hip::default_stream(&ctx);
    let (gate_ty, down_ty) = (GgmlType::Iq2S, GgmlType::Iq3S);
    let kernels = GqKernels::new(&ctx, &[], &[format(gate_ty), format(down_ty)]).expect("compiles");
    let mut rng = Rng(13);
    let (experts, k, hidden, inter) = (16usize, 4usize, 512usize, 256usize);
    let gate_b = random_blocks(gate_ty, experts * inter, hidden, &mut rng);
    let up_b = random_blocks(gate_ty, experts * inter, hidden, &mut rng);
    let down_b = random_blocks(down_ty, experts * hidden, inter, &mut rng);
    let gate = llmcuda_kernels::quant::dequantize_tensor(gate_ty, &gate_b).unwrap();
    let up = llmcuda_kernels::quant::dequantize_tensor(gate_ty, &up_b).unwrap();
    let down = llmcuda_kernels::quant::dequantize_tensor(down_ty, &down_b).unwrap();
    let (dg, du, dd) = (
        Hip::upload(&stream, &gate_b).unwrap(),
        Hip::upload(&stream, &up_b).unwrap(),
        Hip::upload(&stream, &down_b).unwrap(),
    );
    for tokens in [1usize, 5, 37] {
        let x: Vec<f32> = (0..tokens * hidden).map(|_| rng.uniform()).collect();
        let logits: Vec<f32> = (0..tokens * experts).map(|_| rng.uniform() * 3.0).collect();
        let pairs = tokens * k;
        let width = GqKernels::moe_width(tokens);
        let max_chunks = GqKernels::max_chunks(pairs, experts, width);
        let dx = Hip::upload(&stream, &x).unwrap();
        let dl = Hip::upload(&stream, &logits).unwrap();
        let ids = Hip::alloc_zeros::<i32>(&stream, pairs).unwrap();
        let wts = Hip::alloc_zeros::<f32>(&stream, pairs).unwrap();
        let sorted = Hip::alloc_zeros::<i32>(&stream, pairs).unwrap();
        let chunks = Hip::alloc_zeros::<i32>(&stream, 3 * max_chunks).unwrap();
        let nchunks = Hip::alloc_zeros::<i32>(&stream, 1).unwrap();
        let yx = Hip::alloc_zeros::<u8>(&stream, tokens * hidden / 32 * Q8_1_BYTES).unwrap();
        let act = Hip::alloc_zeros::<f32>(&stream, pairs * inter).unwrap();
        let ya = Hip::alloc_zeros::<u8>(&stream, pairs * inter / 32 * Q8_1_BYTES).unwrap();
        let eo = Hip::alloc_zeros::<f32>(&stream, pairs * hidden).unwrap();
        let out = Hip::alloc_zeros::<f32>(&stream, tokens * hidden).unwrap();
        let a = |b: &dyn Addr| b.addr(&stream);
        let mg = Matrix {
            at: a(&dg),
            ty: format(gate_ty),
            rows: inter,
            cols: hidden,
        };
        let mu = Matrix {
            at: a(&du),
            ty: format(gate_ty),
            rows: inter,
            cols: hidden,
        };
        let md = Matrix {
            at: a(&dd),
            ty: format(down_ty),
            rows: hidden,
            cols: inter,
        };
        // SAFETY: every buffer is sized for its call as documented.
        unsafe {
            kernels
                .route(&stream, a(&dl), tokens, experts, k, a(&ids), a(&wts))
                .unwrap();
            kernels
                .sort(
                    &stream,
                    a(&ids),
                    pairs,
                    experts,
                    width,
                    a(&sorted),
                    a(&chunks),
                    a(&nchunks),
                )
                .unwrap();
            kernels
                .quantize(&stream, a(&dx), hidden, hidden, tokens, a(&yx))
                .unwrap();
            kernels
                .experts(
                    &stream,
                    Some(&mg),
                    &mu,
                    a(&yx),
                    k,
                    width,
                    a(&sorted),
                    a(&chunks),
                    a(&nchunks),
                    max_chunks,
                    a(&act),
                )
                .unwrap();
            kernels
                .quantize(&stream, a(&act), inter, inter, pairs, a(&ya))
                .unwrap();
            kernels
                .experts(
                    &stream,
                    None,
                    &md,
                    a(&ya),
                    1,
                    width,
                    a(&sorted),
                    a(&chunks),
                    a(&nchunks),
                    max_chunks,
                    a(&eo),
                )
                .unwrap();
            kernels
                .combine(
                    &stream,
                    a(&eo),
                    a(&wts),
                    None,
                    None,
                    a(&out),
                    tokens,
                    hidden,
                    k,
                )
                .unwrap();
        }
        let got_ids = Hip::download(&stream, &ids).unwrap();
        let got = Hip::download(&stream, &out).unwrap();

        let mut want = vec![0f32; tokens * hidden];
        for t in 0..tokens {
            let route = llmcuda_kernels::moe::router::route_token(
                &logits[t * experts..(t + 1) * experts],
                k,
            );
            let ids_t: Vec<i32> = route.expert_ids.iter().map(|&e| e as i32).collect();
            assert_eq!(
                &got_ids[t * k..(t + 1) * k],
                &ids_t[..],
                "token {t}'s experts"
            );
            let xt = &x[t * hidden..(t + 1) * hidden];
            for (s, &e) in route.expert_ids.iter().enumerate() {
                let e = e as usize;
                let g = reference(
                    &gate[e * inter * hidden..(e + 1) * inter * hidden],
                    xt,
                    inter,
                    hidden,
                    1,
                );
                let u = reference(
                    &up[e * inter * hidden..(e + 1) * inter * hidden],
                    xt,
                    inter,
                    hidden,
                    1,
                );
                let h: Vec<f32> = g
                    .iter()
                    .zip(&u)
                    .map(|(&g, &u)| g / (1.0 + (-g).exp()) * u)
                    .collect();
                let d = reference(
                    &down[e * hidden * inter..(e + 1) * hidden * inter],
                    &h,
                    hidden,
                    inter,
                    1,
                );
                for (o, v) in want[t * hidden..(t + 1) * hidden].iter_mut().zip(d) {
                    *o += route.weights[s] * v;
                }
            }
        }
        compare(&format!("mixture over {tokens} tokens"), &got, &want);
    }
}

/// Query and key preparation and gated attention, dense and sparse, against
/// the reference's arithmetic (`llmcuda_kernels::qwen4`'s `attention`): RMS
/// norm, the text case of the interleaved rotary, the cache in binary16 or
/// q8_0 (each run of 32 through `quant::quantize_q8_0`), softmax over the
/// rows a query reads, the sigmoid output gate.
#[test]
fn gated_attention_matches_the_reference() {
    use llmcuda_kernels::mrope::{MropePos, apply_imrope};
    use llmcuda_kernels::norm::rms_norm;
    if !llmcuda_hip::device::driver_available() {
        println!("SKIPPED: no HIP runtime present");
        return;
    }
    let ctx = Hip::open(0).expect("device 0");
    let stream = Hip::default_stream(&ctx);
    let kernels = GqKernels::new(&ctx, &[], &[]).expect("compiles");
    let (qh, kvh, d, rope_dim) = (16usize, 2usize, 256usize, 64usize);
    let (theta, eps) = (1.0e7f32, 1e-6f32);
    let (block, keep) = (4usize, 6usize);
    let mut rng = Rng(17);
    let qn: Vec<f32> = (0..d).map(|_| 1.0 + 0.2 * rng.uniform()).collect();
    let kn: Vec<f32> = (0..d).map(|_| 1.0 + 0.2 * rng.uniform()).collect();
    let dqn = Hip::upload(&stream, &qn).unwrap();
    let dkn = Hip::upload(&stream, &kn).unwrap();
    let rope = |v: &[f32], p: usize| {
        apply_imrope(
            v,
            MropePos::text(p as u32),
            rope_dim as u32,
            [11, 11, 10],
            theta,
        )
    };

    // A prefix written by one pass, then a pass of `t` more positions.
    let cases = [
        (0usize, 7usize, false),
        (40, 1, false),
        (40, 5, true),
        (61, 1, true),
    ];
    for (q8, (prefix, t, sparse)) in [false, true]
        .into_iter()
        .flat_map(|q8| cases.map(|c| (q8, c)))
    {
        let total = prefix + t;
        let row_bytes = if q8 {
            llmcuda_hip::kernels::gq::q8_cache_row_bytes(kvh, d)
        } else {
            2 * kvh * d
        };
        // A run of 32 as the cache holds it.
        let cached = |x: &[f32]| -> Vec<f32> {
            if q8 {
                x.chunks(32)
                    .flat_map(|run| {
                        let b = quant::quantize_q8_0(run.try_into().unwrap());
                        quant::dequantize_q8_0(&b)
                    })
                    .collect()
            } else {
                x.iter().map(|&v| half::f16::from_f32(v).to_f32()).collect()
            }
        };
        let qfull: Vec<f32> = (0..total * qh * 2 * d).map(|_| rng.uniform()).collect();
        let kraw: Vec<f32> = (0..total * kvh * d).map(|_| rng.uniform()).collect();
        let vraw: Vec<f32> = (0..total * kvh * d).map(|_| rng.uniform()).collect();
        let kc = Hip::alloc_zeros::<u8>(&stream, total * row_bytes).unwrap();
        let vc = Hip::alloc_zeros::<u8>(&stream, total * row_bytes).unwrap();
        let dqf = Hip::upload(&stream, &qfull).unwrap();
        let dkr = Hip::upload(&stream, &kraw).unwrap();
        let dvr = Hip::upload(&stream, &vraw).unwrap();
        let dq = Hip::alloc_zeros::<f32>(&stream, total * qh * d).unwrap();
        let a = |b: &dyn Addr| b.addr(&stream);
        // Every position's keys go through the kernel, in two passes.
        for (start, len) in [(0, prefix), (prefix, t)] {
            if len == 0 {
                continue;
            }
            // SAFETY: the offsets stay inside each buffer.
            unsafe {
                kernels
                    .qk_prep(
                        &stream,
                        a(&dqf).element::<f32>(start * qh * 2 * d),
                        a(&dkr).element::<f32>(start * kvh * d),
                        a(&dvr).element::<f32>(start * kvh * d),
                        a(&dqn),
                        a(&dkn),
                        a(&dq).element::<f32>(start * qh * d),
                        a(&kc),
                        a(&vc),
                        len,
                        (qh, kvh, d),
                        rope_dim,
                        theta,
                        eps,
                        start,
                        start,
                        q8,
                    )
                    .unwrap();
            }
        }
        // The reference's rotated queries and keys, and the caches as stored.
        let mut q = vec![0f32; total * qh * d];
        let mut k = vec![0f32; total * kvh * d];
        let mut v = vec![0f32; total * kvh * d];
        for p in 0..total {
            for h in 0..qh {
                let raw = &qfull[(p * qh + h) * 2 * d..][..d];
                q[(p * qh + h) * d..][..d].copy_from_slice(&rope(&rms_norm(raw, &qn, eps), p));
            }
            for h in 0..kvh {
                let raw = &kraw[(p * kvh + h) * d..][..d];
                let r = rope(&rms_norm(raw, &kn, eps), p);
                k[(p * kvh + h) * d..][..d].copy_from_slice(&cached(&r));
                v[(p * kvh + h) * d..][..d]
                    .copy_from_slice(&cached(&vraw[(p * kvh + h) * d..][..d]));
            }
        }
        let got_q = Hip::download(&stream, &dq).unwrap();
        compare(&format!("queries, {total} positions"), &got_q, &q);
        let bytes = Hip::download(&stream, &kc).unwrap();
        let got_k: Vec<f32> = bytes
            .chunks(row_bytes)
            .flat_map(|row| -> Vec<f32> {
                if q8 {
                    let (codes, scales) = row.split_at(kvh * d);
                    codes
                        .iter()
                        .enumerate()
                        .map(|(e, &c)| {
                            let s =
                                u16::from_le_bytes([scales[e / 32 * 2], scales[e / 32 * 2 + 1]]);
                            f32::from(c as i8) * half::f16::from_bits(s).to_f32()
                        })
                        .collect()
                } else {
                    row.chunks(2)
                        .map(|b| half::f16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32())
                        .collect()
                }
            })
            .collect();
        compare(
            &format!("cached keys, {total} positions, q8 {q8}"),
            &got_k,
            &k,
        );

        // Each query's chosen blocks: random, distinct, ascending.
        let mut blocks = vec![0i32; t * keep];
        let mut reads: Vec<Vec<usize>> = Vec::new();
        for i in 0..t {
            let p = prefix + i;
            let visible = (p + 1) / block;
            let mut chosen: Vec<usize> = (0..visible).collect();
            if sparse && visible > keep {
                while chosen.len() > keep {
                    let drop = (rng.next() % chosen.len() as u64) as usize;
                    chosen.remove(drop);
                }
                for (j, &b) in chosen.iter().enumerate() {
                    blocks[i * keep + j] = b as i32;
                }
                let mut rows: Vec<usize> = chosen
                    .iter()
                    .flat_map(|&b| b * block..(b + 1) * block)
                    .collect();
                rows.extend(visible * block..=p);
                reads.push(rows);
            } else {
                reads.push((0..=p).collect());
            }
        }
        let dblocks = Hip::upload(&stream, &blocks).unwrap();
        let max_rows = reads.iter().map(Vec::len).max().unwrap();
        let splits = GqKernels::attention_splits(t, max_rows);
        let part_o = Hip::alloc_zeros::<f32>(&stream, t * qh * splits * d).unwrap();
        let part_ml = Hip::alloc_zeros::<f32>(&stream, t * qh * splits * 2).unwrap();
        let out = Hip::alloc_zeros::<f32>(&stream, t * qh * d).unwrap();
        // SAFETY: sized as documented.
        unsafe {
            kernels
                .attention(
                    &stream,
                    a(&dq).element::<f32>(prefix * qh * d),
                    a(&dqf).element::<f32>(prefix * qh * 2 * d),
                    a(&kc),
                    a(&vc),
                    sparse.then(|| (a(&dblocks), keep, block)),
                    a(&part_o),
                    a(&part_ml),
                    a(&out),
                    t,
                    (qh, kvh, d),
                    prefix,
                    splits,
                    q8,
                )
                .unwrap();
        }
        let got = Hip::download(&stream, &out).unwrap();
        let scale = 1.0 / (d as f32).sqrt();
        let mut want = vec![0f32; t * qh * d];
        for i in 0..t {
            let p = prefix + i;
            for h in 0..qh {
                let kv = h / (qh / kvh);
                let query = &q[(p * qh + h) * d..][..d];
                let scores: Vec<f32> = reads[i]
                    .iter()
                    .map(|&s| {
                        query
                            .iter()
                            .zip(&k[(s * kvh + kv) * d..][..d])
                            .map(|(a, b)| a * b)
                            .sum::<f32>()
                            * scale
                    })
                    .collect();
                let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let w: Vec<f32> = scores.iter().map(|s| (s - max).exp()).collect();
                let sum: f32 = w.iter().sum();
                for j in 0..d {
                    let mut o = 0f32;
                    for (&s, wv) in reads[i].iter().zip(&w) {
                        o += wv / sum * v[(s * kvh + kv) * d + j];
                    }
                    let gate = qfull[(p * qh + h) * 2 * d + d + j];
                    want[(i * qh + h) * d + j] = o / (1.0 + (-gate).exp());
                }
            }
        }
        compare(
            &format!(
                "attention at {prefix}+{t}, {}",
                if sparse { "sparse" } else { "dense" }
            ),
            &got,
            &want,
        );
    }
}

/// The Gated DeltaNet glue: the causal convolution over two passes (the
/// carried state between them), the decay and beta gates, and the
/// sigmoid-gated RMS norm, against `llmcuda_kernels`' conv and norm and the
/// reference's `delta_net` arithmetic.
#[test]
fn gated_deltanet_glue_matches_the_reference() {
    use llmcuda_kernels::conv::causal_depthwise_conv1d;
    use llmcuda_kernels::norm::{rms_norm, sigmoid, silu, softplus};
    if !llmcuda_hip::device::driver_available() {
        println!("SKIPPED: no HIP runtime present");
        return;
    }
    let ctx = Hip::open(0).expect("device 0");
    let stream = Hip::default_stream(&ctx);
    let kernels = GqKernels::new(&ctx, &[], &[]).expect("compiles");
    let a = |b: &dyn Addr| b.addr(&stream);
    let mut rng = Rng(19);
    let (key_dim, value_dim, kernel, vh, d) = (256usize, 512usize, 4usize, 4usize, 128usize);
    let channels = 2 * key_dim + value_dim;
    let stride = channels + value_dim;
    let weight: Vec<f32> = (0..channels * kernel).map(|_| rng.uniform()).collect();
    let dw = Hip::upload(&stream, &weight).unwrap();
    let dstate = Hip::alloc_zeros::<f32>(&stream, channels * (kernel - 1)).unwrap();
    let mut host_state = vec![0f32; channels * (kernel - 1)];
    for t in [5usize, 1, 2, 9] {
        let qkvz: Vec<f32> = (0..t * stride).map(|_| rng.uniform()).collect();
        let dx = Hip::upload(&stream, &qkvz).unwrap();
        let q = Hip::alloc_zeros::<f32>(&stream, t * key_dim).unwrap();
        let k = Hip::alloc_zeros::<f32>(&stream, t * key_dim).unwrap();
        let v = Hip::alloc_zeros::<f32>(&stream, t * value_dim).unwrap();
        // SAFETY: sized as documented.
        unsafe {
            kernels
                .gdn_conv(
                    &stream,
                    a(&dx),
                    stride,
                    (key_dim, value_dim),
                    a(&dw),
                    a(&dstate),
                    (a(&q), a(&k), a(&v)),
                    t,
                    kernel,
                )
                .unwrap();
        }
        let qkv: Vec<f32> = qkvz
            .chunks(stride)
            .flat_map(|r| r[..channels].iter().copied())
            .collect();
        let (conv, next) = causal_depthwise_conv1d(&qkv, &weight, &host_state, t, channels, kernel);
        host_state = next;
        let conv: Vec<f32> = conv.into_iter().map(silu).collect();
        let mut got = vec![0f32; t * channels];
        let (gq, gk, gv) = (
            Hip::download(&stream, &q).unwrap(),
            Hip::download(&stream, &k).unwrap(),
            Hip::download(&stream, &v).unwrap(),
        );
        for p in 0..t {
            got[p * channels..][..key_dim].copy_from_slice(&gq[p * key_dim..][..key_dim]);
            got[p * channels + key_dim..][..key_dim].copy_from_slice(&gk[p * key_dim..][..key_dim]);
            got[p * channels + 2 * key_dim..][..value_dim]
                .copy_from_slice(&gv[p * value_dim..][..value_dim]);
        }
        compare(&format!("convolution over {t}"), &got, &conv);
        compare(
            "carried state",
            &Hip::download(&stream, &dstate).unwrap(),
            &host_state,
        );

        // Gates.
        let ba: Vec<f32> = (0..t * 2 * vh).map(|_| rng.uniform() * 4.0).collect();
        let dt: Vec<f32> = (0..vh).map(|_| rng.uniform()).collect();
        let av: Vec<f32> = (0..vh).map(|_| -(rng.uniform() + 1.5)).collect();
        let (dba, ddt, da) = (
            Hip::upload(&stream, &ba).unwrap(),
            Hip::upload(&stream, &dt).unwrap(),
            Hip::upload(&stream, &av).unwrap(),
        );
        let beta = Hip::alloc_zeros::<f32>(&stream, t * vh).unwrap();
        let decay = Hip::alloc_zeros::<f32>(&stream, t * vh).unwrap();
        // SAFETY: sized as documented.
        unsafe {
            kernels
                .gdn_gates(
                    &stream,
                    a(&dba),
                    a(&ddt),
                    a(&da),
                    a(&beta),
                    a(&decay),
                    t,
                    vh,
                )
                .unwrap();
        }
        let want_beta: Vec<f32> = (0..t * vh)
            .map(|i| sigmoid(ba[(i / vh) * 2 * vh + i % vh]))
            .collect();
        let want_decay: Vec<f32> = (0..t * vh)
            .map(|i| softplus(ba[(i / vh) * 2 * vh + vh + i % vh] + dt[i % vh]) * av[i % vh])
            .collect();
        compare("beta", &Hip::download(&stream, &beta).unwrap(), &want_beta);
        compare(
            "log decay",
            &Hip::download(&stream, &decay).unwrap(),
            &want_decay,
        );

        // Gated norm.
        let out: Vec<f32> = (0..t * vh * d).map(|_| rng.uniform()).collect();
        let norm: Vec<f32> = (0..d).map(|_| 1.0 + 0.3 * rng.uniform()).collect();
        let (dout, dnorm) = (
            Hip::upload(&stream, &out).unwrap(),
            Hip::upload(&stream, &norm).unwrap(),
        );
        let gated = Hip::alloc_zeros::<f32>(&stream, t * vh * d).unwrap();
        // SAFETY: sized as documented; vh * d = value_dim.
        unsafe {
            kernels
                .gdn_norm_gate(
                    &stream,
                    a(&dout),
                    a(&dx),
                    stride,
                    channels,
                    a(&dnorm),
                    a(&gated),
                    t,
                    (vh, d),
                    1e-6,
                )
                .unwrap();
        }
        let mut want = vec![0f32; t * vh * d];
        for p in 0..t {
            for h in 0..vh {
                let r = rms_norm(&out[(p * vh + h) * d..][..d], &norm, 1e-6);
                for j in 0..d {
                    let z = qkvz[p * stride + channels + h * d + j];
                    want[(p * vh + h) * d + j] = r[j] * sigmoid(z);
                }
            }
        }
        compare(
            "gated norm",
            &Hip::download(&stream, &gated).unwrap(),
            &want,
        );
    }
}

#[test]
fn swiglu_matches_the_reference_in_place() {
    use llmcuda_kernels::norm::silu;
    if !llmcuda_hip::device::driver_available() {
        println!("SKIPPED: no HIP runtime present");
        return;
    }
    let ctx = Hip::open(0).expect("device 0");
    let stream = Hip::default_stream(&ctx);
    let kernels = GqKernels::new(&ctx, &[], &[]).expect("compiles");
    let mut rng = Rng(23);
    // Not a multiple of the block, and written over its gate input, as the
    // shared expert does.
    let n = 3 * 512 + 77;
    let gate: Vec<f32> = (0..n).map(|_| 6.0 * rng.uniform()).collect();
    let up: Vec<f32> = (0..n).map(|_| rng.uniform()).collect();
    let dg = Hip::upload(&stream, &gate).unwrap();
    let du = Hip::upload(&stream, &up).unwrap();
    // SAFETY: both buffers hold `n` floats; the output is the gate, read
    // and written by the same thread.
    unsafe {
        kernels
            .swiglu(
                &stream,
                dg.addr(&stream),
                du.addr(&stream),
                dg.addr(&stream),
                n,
            )
            .unwrap();
    }
    let got = Hip::download(&stream, &dg).unwrap();
    let want: Vec<f32> = gate.iter().zip(&up).map(|(g, u)| silu(*g) * u).collect();
    compare("swiglu", &got, &want);
}

#[test]
fn wave_matrix_products_match_the_reference_in_every_format() {
    if !llmcuda_hip::device::driver_available() {
        println!("SKIPPED: no HIP runtime present");
        return;
    }
    let ctx = Hip::open(0).expect("device 0");
    let stream = Hip::default_stream(&ctx);
    let formats: Vec<GgmlType> = FORMATS
        .into_iter()
        .filter(|&ty| format(ty).has_mma())
        .collect();
    let all: Vec<Format> = formats.iter().map(|&ty| format(ty)).collect();
    let kernels = GqKernels::new(&ctx, &all, &[]).expect("compiles");
    let mut rng = Rng(29);
    // Neither a whole number of row blocks (128) nor of token blocks (64).
    let (rows, cols) = (200, 512);
    for ty in formats {
        let bytes = random_blocks(ty, rows, cols, &mut rng);
        let w = llmcuda_kernels::quant::dequantize_tensor(ty, &bytes).expect("decodes");
        let dw = Hip::upload(&stream, &bytes).expect("upload");
        let m = Matrix {
            at: Hip::address(&dw, &stream),
            ty: format(ty),
            rows,
            cols,
        };
        assert!(kernels.has_mma(&m));
        for ncols in [9usize, 70] {
            let x: Vec<f32> = (0..ncols * cols).map(|_| rng.uniform()).collect();
            let dx = Hip::upload(&stream, &x).expect("upload");
            // Accumulated into what is there, a column every rows + 3.
            let ldd = rows + 3;
            let prior: Vec<f32> = (0..ncols * ldd).map(|_| rng.uniform()).collect();
            let dout = Hip::upload(&stream, &prior).expect("upload");
            // SAFETY: every buffer is sized for the call as documented.
            unsafe {
                kernels
                    .matmul_mma(
                        &stream,
                        &m,
                        dx.addr(&stream),
                        cols,
                        ncols,
                        dout.addr(&stream),
                        ldd,
                        true,
                    )
                    .expect("product");
            }
            let got = Hip::download(&stream, &dout).expect("download");
            let product = reference(&w, &x, rows, cols, ncols);
            let mut want = prior.clone();
            for c in 0..ncols {
                for r in 0..rows {
                    want[c * ldd + r] += product[c * rows + r];
                }
            }
            compare(
                &format!("{} x {ncols} (wave matrix)", ty.name()),
                &got,
                &want,
            );
        }
    }
}

#[test]
fn a_routed_mixture_on_the_wave_matrix_matches_the_reference() {
    if !llmcuda_hip::device::driver_available() {
        println!("SKIPPED: no HIP runtime present");
        return;
    }
    let ctx = Hip::open(0).expect("device 0");
    let stream = Hip::default_stream(&ctx);
    let (gate_ty, down_ty) = (GgmlType::Iq2S, GgmlType::Iq3Xxs);
    let kernels = GqKernels::new(&ctx, &[], &[format(gate_ty), format(down_ty)]).expect("compiles");
    let mut rng = Rng(31);
    let (experts, k, hidden, inter) = (16usize, 4usize, 512usize, 256usize);
    let gate_b = random_blocks(gate_ty, experts * inter, hidden, &mut rng);
    let up_b = random_blocks(gate_ty, experts * inter, hidden, &mut rng);
    let down_b = random_blocks(down_ty, experts * hidden, inter, &mut rng);
    let gate = llmcuda_kernels::quant::dequantize_tensor(gate_ty, &gate_b).unwrap();
    let up = llmcuda_kernels::quant::dequantize_tensor(gate_ty, &up_b).unwrap();
    let down = llmcuda_kernels::quant::dequantize_tensor(down_ty, &down_b).unwrap();
    let (dg, du, dd) = (
        Hip::upload(&stream, &gate_b).unwrap(),
        Hip::upload(&stream, &up_b).unwrap(),
        Hip::upload(&stream, &down_b).unwrap(),
    );
    let width = llmcuda_hip::kernels::gq::MMA_CHUNK;
    // Some experts with one pair, some with several chunks.
    for tokens in [3usize, 37, 150] {
        let x: Vec<f32> = (0..tokens * hidden).map(|_| rng.uniform()).collect();
        let logits: Vec<f32> = (0..tokens * experts).map(|_| rng.uniform() * 3.0).collect();
        let pairs = tokens * k;
        let max_chunks = GqKernels::max_chunks(pairs, experts, width);
        let dx = Hip::upload(&stream, &x).unwrap();
        let dl = Hip::upload(&stream, &logits).unwrap();
        let ids = Hip::alloc_zeros::<i32>(&stream, pairs).unwrap();
        let wts = Hip::alloc_zeros::<f32>(&stream, pairs).unwrap();
        let sorted = Hip::alloc_zeros::<i32>(&stream, pairs).unwrap();
        let chunks = Hip::alloc_zeros::<i32>(&stream, 3 * max_chunks).unwrap();
        let nchunks = Hip::alloc_zeros::<i32>(&stream, 1).unwrap();
        let act = Hip::alloc_zeros::<f32>(&stream, pairs * inter).unwrap();
        let eo = Hip::alloc_zeros::<f32>(&stream, pairs * hidden).unwrap();
        let out = Hip::alloc_zeros::<f32>(&stream, tokens * hidden).unwrap();
        let a = |b: &dyn Addr| b.addr(&stream);
        let mat = |at, ty, rows, cols| Matrix {
            at,
            ty: format(ty),
            rows,
            cols,
        };
        let (mg, mu, md) = (
            mat(a(&dg), gate_ty, inter, hidden),
            mat(a(&du), gate_ty, inter, hidden),
            mat(a(&dd), down_ty, hidden, inter),
        );
        // SAFETY: every buffer is sized for its call as documented.
        unsafe {
            kernels
                .route(&stream, a(&dl), tokens, experts, k, a(&ids), a(&wts))
                .unwrap();
            kernels
                .sort(
                    &stream,
                    a(&ids),
                    pairs,
                    experts,
                    width,
                    a(&sorted),
                    a(&chunks),
                    a(&nchunks),
                )
                .unwrap();
            kernels
                .experts_mma(
                    &stream,
                    Some(&mg),
                    &mu,
                    a(&dx),
                    hidden,
                    k,
                    a(&sorted),
                    a(&chunks),
                    a(&nchunks),
                    max_chunks,
                    a(&act),
                )
                .unwrap();
            kernels
                .experts_mma(
                    &stream,
                    None,
                    &md,
                    a(&act),
                    inter,
                    1,
                    a(&sorted),
                    a(&chunks),
                    a(&nchunks),
                    max_chunks,
                    a(&eo),
                )
                .unwrap();
            kernels
                .combine(
                    &stream,
                    a(&eo),
                    a(&wts),
                    None,
                    None,
                    a(&out),
                    tokens,
                    hidden,
                    k,
                )
                .unwrap();
        }
        let got = Hip::download(&stream, &out).unwrap();
        let mut want = vec![0f32; tokens * hidden];
        for t in 0..tokens {
            let route = llmcuda_kernels::moe::router::route_token(
                &logits[t * experts..(t + 1) * experts],
                k,
            );
            let xt = &x[t * hidden..(t + 1) * hidden];
            for (s, &e) in route.expert_ids.iter().enumerate() {
                let e = e as usize;
                let stack = |w: &[f32], rows, cols, x: &[f32]| {
                    reference(&w[e * rows * cols..(e + 1) * rows * cols], x, rows, cols, 1)
                };
                let g = stack(&gate, inter, hidden, xt);
                let u = stack(&up, inter, hidden, xt);
                let h: Vec<f32> = g
                    .iter()
                    .zip(&u)
                    .map(|(&g, &u)| g / (1.0 + (-g).exp()) * u)
                    .collect();
                let d = stack(&down, hidden, inter, &h);
                for (o, v) in want[t * hidden..(t + 1) * hidden].iter_mut().zip(d) {
                    *o += route.weights[s] * v;
                }
            }
        }
        compare(
            &format!("mixture over {tokens} tokens (wave matrix)"),
            &got,
            &want,
        );
    }
}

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
        // SAFETY: every buffer is sized above for the whole sequence or
        // this piece, the position one `i32`.
        unsafe {
            gq.index_pool(
                &stream,
                &ix,
                d_raw.addr(&stream),
                partial[1].addr(&stream),
                pooled[1].addr(&stream),
                d_k_norm.addr(&stream),
                position.addr(&stream),
                t,
            )
            .unwrap();
            gq.index_query(
                &stream,
                &ix,
                got_q.addr(&stream),
                d_q_norm.addr(&stream),
                position.addr(&stream),
                t,
            )
            .unwrap();
        }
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
        // SAFETY: as above; the scores are `t` rows of every block.
        unsafe {
            gq.index_select(
                &stream,
                &ix,
                want_q.addr(&stream),
                pooled[0].addr(&stream),
                scores.addr(&stream),
                got_out.addr(&stream),
                position.addr(&stream),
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
                want_q.addr(&stream),
                pooled[0].addr(&stream),
                scores.addr(&stream),
                listed_out.addr(&stream),
                position.addr(&stream),
                at,
                t,
                blocks,
                Some(lists.addr(&stream)),
            )
            .unwrap();
        }
        let want_out = Hip::download(&stream, &want_out).unwrap();
        for (how, got) in [("", &got_out), (" from shortlists", &listed_out)] {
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

/// Routing and the expert sort alone, at qwen4exp's 256 experts and past
/// the 256 the short router holds (600), at decode's one token and wider:
/// the experts and the order of the sorted pairs and chunks exactly, the
/// weights to the reference's rounding. Every fourth logit repeats its
/// neighbour's, so ties are broken as the reference breaks them.
#[test]
fn routing_and_the_expert_sort_match_the_reference() {
    if !llmcuda_hip::device::driver_available() {
        println!("SKIPPED: no HIP runtime present");
        return;
    }
    let ctx = Hip::open(0).expect("device 0");
    let stream = Hip::default_stream(&ctx);
    let kernels = GqKernels::new(&ctx, &[], &[]).expect("compiles");
    let mut rng = Rng(59);
    let k = 8;
    for experts in [256usize, 600] {
        for tokens in [1usize, 37, 300] {
            let mut logits: Vec<f32> = (0..tokens * experts).map(|_| rng.uniform() * 4.0).collect();
            for i in (1..logits.len()).step_by(4) {
                logits[i] = logits[i - 1];
            }
            let pairs = tokens * k;
            for width in [1usize, 8, 16] {
                let max_chunks = GqKernels::max_chunks(pairs, experts, width);
                let dl = Hip::upload(&stream, &logits).unwrap();
                let ids = Hip::alloc_zeros::<i32>(&stream, pairs).unwrap();
                let wts = Hip::alloc_zeros::<f32>(&stream, pairs).unwrap();
                let sorted = Hip::alloc_zeros::<i32>(&stream, pairs).unwrap();
                let chunks = Hip::alloc_zeros::<i32>(&stream, 3 * max_chunks).unwrap();
                let nchunks = Hip::alloc_zeros::<i32>(&stream, 1).unwrap();
                let a = |b: &dyn Addr| b.addr(&stream);
                // SAFETY: every buffer is sized for its call as documented.
                unsafe {
                    kernels
                        .route(&stream, a(&dl), tokens, experts, k, a(&ids), a(&wts))
                        .unwrap();
                    kernels
                        .sort(
                            &stream,
                            a(&ids),
                            pairs,
                            experts,
                            width,
                            a(&sorted),
                            a(&chunks),
                            a(&nchunks),
                        )
                        .unwrap();
                }
                let got_ids = Hip::download(&stream, &ids).unwrap();
                let got_wts = Hip::download(&stream, &wts).unwrap();
                let mut want_wts = Vec::new();
                for t in 0..tokens {
                    let route = llmcuda_kernels::moe::router::route_token(
                        &logits[t * experts..][..experts],
                        k,
                    );
                    let want: Vec<i32> = route.expert_ids.iter().map(|&e| e as i32).collect();
                    assert_eq!(
                        got_ids[t * k..][..k],
                        want[..],
                        "{experts} experts, token {t} of {tokens}"
                    );
                    want_wts.extend(route.weights);
                }
                for (g, w) in got_wts.iter().zip(&want_wts) {
                    assert!((g - w).abs() < 1e-5, "weights {g} against {w}");
                }
                // The sort: pairs by expert ascending, each expert's pairs in
                // order, then its chunks of `width`.
                let mut want_sorted = Vec::new();
                let mut want_chunks = Vec::new();
                for e in 0..experts as i32 {
                    let first = want_sorted.len();
                    want_sorted.extend((0..pairs as i32).filter(|&p| got_ids[p as usize] == e));
                    let n = want_sorted.len() - first;
                    for c in (0..n).step_by(width) {
                        want_chunks.extend([e, (first + c) as i32, width.min(n - c) as i32]);
                    }
                }
                let n = Hip::download(&stream, &nchunks).unwrap()[0] as usize;
                assert_eq!(n * 3, want_chunks.len(), "chunks at width {width}");
                assert_eq!(Hip::download(&stream, &sorted).unwrap(), want_sorted);
                assert_eq!(
                    Hip::download(&stream, &chunks).unwrap()[..3 * n],
                    want_chunks[..]
                );
            }
            println!("route and sort: {tokens} tokens over {experts} experts, widths 1, 8, 16");
        }
    }
}
