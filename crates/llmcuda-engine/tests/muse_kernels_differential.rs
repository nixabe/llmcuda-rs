//! The `muse-glimmer` kernels against their CPU references
//! (`llmcuda_kernels::muse`, `::norm`, `::quant`): the embedding and its
//! norm, the norms and residuals between the products, the head norms with
//! the rotation and the cache append, SwiGLU, the logit cap, the decode
//! products over Q4_K and IQ4_XS, a drafter's candidates (the largest
//! logits of a row), the weights of both in binary16 for the prefill GEMM,
//! and attention at prefill and decode width, on linear and ring caches,
//! with and without a window.
//!
//! Attention is held to the rounding of binary16 probabilities; the norms
//! and the product to fp32 reassociation. The decode product and the decode
//! attention must also give a row the same bits whatever else is in the
//! batch — the serving contract — and are checked for that exactly.
//!
//! SKIPS — reporting that it skipped — without a driver or a supported device.
#![cfg(feature = "cuda")]

use cudarc::driver::{CudaContext, CudaSlice, CudaStream};
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_cuda::device::{DeviceInfo, driver_available};
use llmcuda_cuda::kernels::hgemm::iq4xs_sequential;
use llmcuda_cuda::kernels::muse::{
    Act22, AttnShape, Gate, MMA_MAX_ROWS, MuseKernels, MuseWeight, PREFILL_MAX_RUNS, QkShape,
    QkvLayout, decode_splits, decode_workspace, prefill_workspace, top_k_scratch,
};
use llmcuda_kernels::compare::compare;
use llmcuda_kernels::f16::{from_f16_bits, round_through_f16, to_f16_bits};
use llmcuda_kernels::rng::Xorshift64Star;
use llmcuda_kernels::{dflash2, muse, norm, quant};
use std::sync::Arc;

fn device() -> Option<Arc<CudaContext>> {
    if !driver_available() {
        println!("SKIPPED: no CUDA driver present");
        return None;
    }
    let ctx = match Cuda::open(0) {
        Ok(c) => c,
        Err(e) => {
            println!("SKIPPED: could not create a context on device 0: {e}");
            return None;
        }
    };
    let info = DeviceInfo::from_context(0, &ctx).expect("device properties readable");
    if !info.is_supported() {
        println!("SKIPPED: device 0 is below the sm_75 minimum");
        return None;
    }
    Some(ctx)
}

/// Q4_K bytes of `rows` random rows of width `k`, and their values.
fn q4k_matrix(rng: &mut Xorshift64Star, rows: usize, k: usize) -> (Vec<u8>, Vec<f32>) {
    let mut bytes = Vec::with_capacity(rows * k / 256 * 144);
    for _ in 0..rows * k / 256 {
        let x: [f32; 256] = std::array::from_fn(|_| rng.next_f32_range(-0.5, 0.5));
        bytes.extend_from_slice(&quant::quantize_q4_k(&x).to_bytes());
    }
    let values = quant::dequantize_row_q4_k(&bytes).expect("whole blocks");
    (bytes, values)
}

/// `planes`, which a producer wrote beside its fp32 output `x` `[rows][k]`,
/// are the bits [`MuseKernels::quantize`] makes of `x`: the decode GEMV over
/// sixteen random Q4_K rows gives the same bits from both.
fn planes_are_quantize_of(
    stream: &Arc<CudaStream>,
    k: &MuseKernels,
    what: &str,
    planes: &Act22,
    x: &CudaSlice<f32>,
    rows: usize,
    kk: usize,
) {
    let mut rng = Xorshift64Star::new(0x3e5e_0016);
    let (bytes, _) = q4k_matrix(&mut rng, 16, kk);
    let d_w = Cuda::upload(stream, &bytes).unwrap();
    let mut mine = Act22::new(stream, rows * kk).unwrap();
    k.quantize(stream, x, &mut mine, rows, kk).unwrap();
    let mut a = Cuda::alloc_zeros::<f32>(stream, rows * 16).unwrap();
    let mut b = Cuda::alloc_zeros::<f32>(stream, rows * 16).unwrap();
    k.gemv(stream, &d_w, planes, &mut a, rows, 16, kk).unwrap();
    k.gemv(stream, &d_w, &mine, &mut b, rows, 16, kk).unwrap();
    let (a, b) = (
        Cuda::download(stream, &a).unwrap(),
        Cuda::download(stream, &b).unwrap(),
    );
    assert!(
        a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()),
        "{what}: the planes it wrote are not the quantized output"
    );
}

fn assert_close(what: &str, got: &[f32], want: &[f32], max_abs: f32, min_cos: f32) {
    let c = compare(got, want);
    println!(
        "{what}: max_abs {:.3e} cos {:.8} n {}",
        c.max_abs_error, c.cosine_similarity, c.len
    );
    assert_eq!(c.non_finite_count, 0, "{what}: non-finite output");
    assert!(
        c.max_abs_error <= max_abs,
        "{what}: max abs {} > {max_abs} at {}",
        c.max_abs_error,
        c.max_abs_error_index
    );
    assert!(
        c.cosine_similarity >= min_cos,
        "{what}: cosine {} < {min_cos}",
        c.cosine_similarity
    );
}

fn halves(x: &[f32]) -> Vec<u16> {
    x.iter().map(|&v| to_f16_bits(v)).collect()
}

fn floats(x: &[u16]) -> Vec<f32> {
    x.iter().map(|&v| from_f16_bits(v)).collect()
}

#[test]
fn the_embedding_is_the_rows_dequantized_and_normalized() {
    let Some(ctx) = device() else { return };
    let stream = Cuda::default_stream(&ctx);
    let k = MuseKernels::new(&ctx).expect("kernels compile");
    let mut rng = Xorshift64Star::new(0x3e5e_0001);
    let (vocab, n, eps) = (64usize, 6656usize, 1e-5f32);
    let (bytes, values) = q4k_matrix(&mut rng, vocab, n);
    let tokens: Vec<i32> = vec![3, 63, 0, 17, 17];
    let table = Cuda::upload(&stream, &bytes).unwrap();
    let d_tok = Cuda::upload(&stream, &tokens).unwrap();
    let mut h = Cuda::alloc_zeros::<f32>(&stream, tokens.len() * n).unwrap();
    k.embed(&stream, &table, &d_tok, &mut h, tokens.len(), n, eps)
        .unwrap();
    let got = Cuda::download(&stream, &h).unwrap();
    let want: Vec<f32> = tokens
        .iter()
        .flat_map(|&t| muse::rms_norm_plain(&values[t as usize * n..][..n], eps))
        .collect();
    assert_close("embed", &got, &want, 2e-5, 1.0 - 1e-7);

    // As the table has them: the drafter's rows, bit for bit.
    // SAFETY: every token is a row of the table.
    unsafe { k.gather(&stream, &table, &d_tok, &mut h, tokens.len(), n) }.unwrap();
    let got = Cuda::download(&stream, &h).unwrap();
    let want = tokens.iter().flat_map(|&t| &values[t as usize * n..][..n]);
    for (i, (got, want)) in got.iter().zip(want).enumerate() {
        assert_eq!(got.to_bits(), want.to_bits(), "gathered element {i}");
    }
}

#[test]
fn the_norms_and_residuals_match_the_reference() {
    let Some(ctx) = device() else { return };
    let stream = Cuda::default_stream(&ctx);
    let k = MuseKernels::new(&ctx).expect("kernels compile");
    let mut rng = Xorshift64Star::new(0x3e5e_0002);
    let (rows, n) = (7usize, 6656usize);
    let x = rng.vec_f32(rows * n, -3.0, 3.0);
    let o = rng.vec_f32(rows * n, -40.0, 40.0);
    let w = rng.vec_f32(n, 0.2, 2.0);
    let w2 = rng.vec_f32(n, 0.2, 2.0);
    let d_x = Cuda::upload(&stream, &x).unwrap();
    let d_o = Cuda::upload(&stream, &o).unwrap();
    let d_w = Cuda::upload(&stream, &w).unwrap();
    let d_w2 = Cuda::upload(&stream, &w2).unwrap();

    let mut o16 = Cuda::alloc_zeros::<u16>(&stream, rows * n).unwrap();
    let mut o32 = Cuda::alloc_zeros::<f32>(&stream, rows * n).unwrap();
    k.norm(
        &stream,
        &d_x,
        &d_w,
        Some(&mut o16),
        Some(&mut o32),
        rows,
        n,
        1e-5,
    )
    .unwrap();
    let want: Vec<f32> = (0..rows)
        .flat_map(|r| norm::rms_norm(&x[r * n..][..n], &w, 1e-5))
        .collect();
    assert_close(
        "norm f32",
        &Cuda::download(&stream, &o32).unwrap(),
        &want,
        2e-5,
        1.0 - 1e-7,
    );
    let want16: Vec<f32> = want.iter().map(|&v| round_through_f16(v)).collect();
    assert_close(
        "norm f16",
        &floats(&Cuda::download(&stream, &o16).unwrap()),
        &want16,
        4e-3,
        1.0 - 1e-6,
    );

    // The sandwich post-norm (eps 1e-8) and the next pre-norm.
    let mut h = Cuda::upload(&stream, &x).unwrap();
    let mut next32 = Cuda::alloc_zeros::<f32>(&stream, rows * n).unwrap();
    k.post(
        &stream,
        &mut h,
        &d_o,
        &d_w,
        1e-8,
        Some((&d_w2, 1e-5)),
        None,
        Some(&mut next32),
        rows,
        n,
    )
    .unwrap();
    let mut want_h = Vec::new();
    let mut want_next = Vec::new();
    for r in 0..rows {
        let hr = muse::post_norm_residual(&x[r * n..][..n], &o[r * n..][..n], &w, 1e-8);
        want_next.extend(norm::rms_norm(&hr, &w2, 1e-5));
        want_h.extend(hr);
    }
    assert_close(
        "post h",
        &Cuda::download(&stream, &h).unwrap(),
        &want_h,
        5e-5,
        1.0 - 1e-7,
    );
    assert_close(
        "post next",
        &Cuda::download(&stream, &next32).unwrap(),
        &want_next,
        5e-5,
        1.0 - 1e-7,
    );
}

/// Run the head-norm launch for one segment of `rows` rows at `first`
/// against caches of `slots` slots, and check queries and every slot the
/// rows wrote.
fn qk_case(
    stream: &Arc<CudaStream>,
    k: &MuseKernels,
    rng: &mut Xorshift64Star,
    rows: usize,
    first: usize,
    slots: usize,
    rope: bool,
) {
    let (qh, kh, d) = (32usize, 2usize, 128usize);
    let layout = QkvLayout {
        stride: qh * d * 2 + 2 * kh * d,
        q: 0,
        k: 2 * qh * d,
        v: 2 * qh * d + kh * d,
    };
    let qkv = rng.vec_f32(rows * layout.stride, -4.0, 4.0);
    let qn = rng.vec_f32(d, 0.5, 1.5);
    let kn = rng.vec_f32(d, 0.5, 1.5);
    let d_qkv = Cuda::upload(stream, &qkv).unwrap();
    let d_qn = Cuda::upload(stream, &qn).unwrap();
    let d_kn = Cuda::upload(stream, &kn).unwrap();
    let mut q16 = Cuda::alloc_zeros::<u16>(stream, rows * qh * d).unwrap();
    let kc = Cuda::alloc_zeros::<u16>(stream, slots * kh * d).unwrap();
    let vc = Cuda::alloc_zeros::<u16>(stream, slots * kh * d).unwrap();
    // Two layers, two segments: the launch is for layer 1, segment 0.
    let table: Vec<u64> = vec![
        0,
        0,
        0,
        0,
        Cuda::address(&kc, stream).raw(),
        Cuda::address(&vc, stream).raw(),
        0,
        0,
    ];
    let d_table = Cuda::upload(stream, &table).unwrap();
    let d_seg = Cuda::upload(stream, &[0i32, first as i32]).unwrap();
    let mask = (slots - 1) as i32;
    let shape = QkShape {
        q_heads: qh,
        kv_heads: kh,
        rope,
        base: 500_000.0,
        eps: 1e-5,
        mask,
    };
    // SAFETY: the table's layer-1 segment-0 entries are `kc` and `vc`, of
    // `slots` slots, a power of two, and `mask` keeps every slot in them.
    unsafe {
        k.qk(
            stream, &d_qkv, layout, &d_qn, &d_kn, &mut q16, &d_table, 1, 2, &d_seg, 1, rows, shape,
        )
    }
    .unwrap();
    let got_q = floats(&Cuda::download(stream, &q16).unwrap());
    let got_k = floats(&Cuda::download(stream, &kc).unwrap());
    let got_v = floats(&Cuda::download(stream, &vc).unwrap());
    let (mut want_q, mut gq) = (Vec::new(), Vec::new());
    let (mut want_kv, mut gkv) = (Vec::new(), Vec::new());
    for r in 0..rows {
        let p = first + r;
        let row = &qkv[r * layout.stride..][..layout.stride];
        for h in 0..qh {
            let mut x = row[layout.q + h * d..][..d].to_vec();
            muse::head_norm(&mut x, &qn, 1e-5);
            if rope {
                muse::rope_norm(&mut x, p, 500_000.0);
            }
            want_q.extend(x.iter().map(|&v| round_through_f16(v)));
            gq.extend_from_slice(&got_q[(r * qh + h) * d..][..d]);
        }
        let slot = p & (slots - 1);
        for h in 0..kh {
            let mut x = row[layout.k + h * d..][..d].to_vec();
            muse::head_norm(&mut x, &kn, 1e-5);
            if rope {
                muse::rope_norm(&mut x, p, 500_000.0);
            }
            want_kv.extend(x.iter().map(|&v| round_through_f16(v)));
            gkv.extend_from_slice(&got_k[(slot * kh + h) * d..][..d]);
            want_kv.extend(
                row[layout.v + h * d..][..d]
                    .iter()
                    .map(|&v| round_through_f16(v)),
            );
            gkv.extend_from_slice(&got_v[(slot * kh + h) * d..][..d]);
        }
    }
    let tag = if rope { "rope" } else { "nope" };
    assert_close(
        &format!("qk q {tag} at {first}"),
        &gq,
        &want_q,
        4e-3,
        1.0 - 1e-6,
    );
    assert_close(
        &format!("qk kv {tag} at {first}"),
        &gkv,
        &want_kv,
        4e-3,
        1.0 - 1e-6,
    );
}

#[test]
fn head_norms_rotate_and_land_in_their_cache_slots() {
    let Some(ctx) = device() else { return };
    let stream = Cuda::default_stream(&ctx);
    let k = MuseKernels::new(&ctx).expect("kernels compile");
    let mut rng = Xorshift64Star::new(0x3e5e_0003);
    // A pass at the start; one that wraps a 256-slot ring; one deep past
    // 500K on a sliding layer, where fp32 angles would have lost the phase.
    qk_case(&stream, &k, &mut rng, 37, 0, 4096, true);
    qk_case(&stream, &k, &mut rng, 40, 230, 256, true);
    qk_case(&stream, &k, &mut rng, 5, 600_123, 4096, true);
    qk_case(&stream, &k, &mut rng, 9, 77, 1024, false);
}

#[test]
fn swiglu_cap_and_argmax_match_the_reference() {
    let Some(ctx) = device() else { return };
    let stream = Cuda::default_stream(&ctx);
    let k = MuseKernels::new(&ctx).expect("kernels compile");
    let mut rng = Xorshift64Star::new(0x3e5e_0004);
    let (rows, n) = (3usize, 19968usize);
    let gu = rng.vec_f32(rows * 2 * n, -12.0, 12.0);
    let d_gu = Cuda::upload(&stream, &gu).unwrap();
    let mut out = Cuda::alloc_zeros::<f32>(&stream, rows * n).unwrap();
    let mut planes = Act22::new(&stream, rows * n).unwrap();
    k.swiglu(
        &stream,
        &d_gu,
        None,
        Some(&mut out),
        Some(&mut planes),
        rows,
        n,
    )
    .unwrap();
    planes_are_quantize_of(&stream, &k, "swiglu", &planes, &out, rows, n);
    let mut want = Vec::new();
    for r in 0..rows {
        want.extend(norm::swiglu(
            &gu[r * 2 * n..][..n],
            &gu[r * 2 * n + n..][..n],
        ));
    }
    assert_close(
        "swiglu",
        &Cuda::download(&stream, &out).unwrap(),
        &want,
        1e-4,
        1.0 - 1e-7,
    );

    let vocab = 202_048usize;
    let mut x = rng.vec_f32(rows * vocab, -150.0, 150.0);
    x[vocab + 77] = 400.0;
    x[2 * vocab + 5] = 400.0;
    x[2 * vocab + 6] = 400.0;
    let mut d_x = Cuda::upload(&stream, &x).unwrap();
    let scale = 0.196_116_13f32;
    k.cap(&stream, &mut d_x, rows * vocab, scale, 20.0).unwrap();
    let mut want = x.clone();
    muse::cap_logits(&mut want, scale, 20.0);
    assert_close(
        "cap",
        &Cuda::download(&stream, &d_x).unwrap(),
        &want,
        // A few ulps at 20: the device's `tanhf` against the host's `tanh`.
        1e-5,
        1.0 - 1e-7,
    );
    let mut ids = Cuda::alloc_zeros::<i32>(&stream, rows).unwrap();
    k.argmax(&stream, &d_x, rows, vocab, &mut ids).unwrap();
    let got = Cuda::download(&stream, &ids).unwrap();
    let want_ids: Vec<i32> = (0..rows)
        .map(|r| {
            let row = &want[r * vocab..][..vocab];
            let mut best = 0usize;
            for (i, &v) in row.iter().enumerate() {
                if v > row[best] {
                    best = i;
                }
            }
            best as i32
        })
        .collect();
    assert_eq!(got, want_ids);
}

/// The decode GEMV, which rounds activations at 2^-21 of their block's
/// largest, within 2e-5 of the reference's scale; row 0's bits the same at
/// every width. Measured: max-abs 2.2e-4 at 300x6656 (the fp32 GEMV it
/// replaced: 1.9e-4), 3.4e-4 at 64x19968 (6.3e-4).
#[test]
fn the_decode_product_matches_and_is_batch_invariant() {
    let Some(ctx) = device() else { return };
    let stream = Cuda::default_stream(&ctx);
    let k = MuseKernels::new(&ctx).expect("kernels compile");
    let mut rng = Xorshift64Star::new(0x3e5e_0015);
    for (n_rows, kk) in [(296usize, 6656usize), (64, 19968), (32, 4096)] {
        let (bytes, w) = q4k_matrix(&mut rng, n_rows, kk);
        let mut x = rng.vec_f32(8 * kk, -2.0, 2.0);
        // A block of zeros and one of a single outlier: the scale's edges.
        x[..32].fill(0.0);
        x[64..96].fill(1e-3);
        x[70] = 50.0;
        let d_w = Cuda::upload(&stream, &bytes).unwrap();
        let d_x = Cuda::upload(&stream, &x).unwrap();
        let mut act = Act22::new(&stream, 8 * kk).unwrap();
        let mut y = Cuda::alloc_zeros::<f32>(&stream, 8 * n_rows).unwrap();
        let mut first = Vec::new();
        for rows in 1..=8usize {
            k.quantize(&stream, &d_x, &mut act, rows, kk).unwrap();
            k.gemv(&stream, &d_w, &act, &mut y, rows, n_rows, kk)
                .unwrap();
            let got = Cuda::download(&stream, &y).unwrap();
            let want = muse::matmul(&x[..rows * kk], &w, rows, n_rows, kk);
            let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            assert_close(
                &format!("gemv {n_rows}x{kk} rows {rows}"),
                &got[..rows * n_rows],
                &want,
                2e-5 * scale.max(1.0),
                1.0 - 1e-7,
            );
            if rows == 1 {
                first = got[..n_rows].to_vec();
            } else {
                assert!(
                    got[..n_rows]
                        .iter()
                        .zip(&first)
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "gemv row 0 changed with {rows} rows"
                );
            }
        }
    }
}

/// The planes are `quantize22`'s, and the tensor-core product over them is
/// `q4k_planes_product`'s bit for bit, at every width up to sixteen rows
/// and on matrices whose rows end inside a block of four warps — and, of
/// 8,200 rows and an odd count of superblocks, inside the block of eight
/// that a matrix that wide takes past four rows: so a row's result is the
/// same whatever runs beside it.
#[test]
fn the_tensor_core_product_is_the_reference_bit_for_bit() {
    let Some(ctx) = device() else { return };
    let stream = Cuda::default_stream(&ctx);
    let k = MuseKernels::new(&ctx).expect("kernels compile");
    let mut rng = Xorshift64Star::new(0x3e5e_0019);
    for (n_rows, kk) in [(296usize, 6656usize), (64, 19968), (40, 4096), (8200, 768)] {
        let (bytes, _) = q4k_matrix(&mut rng, n_rows, kk);
        let rows = MMA_MAX_ROWS;
        let mut x = rng.vec_f32(rows * kk, -2.0, 2.0);
        x[..32].fill(0.0);
        x[64..96].fill(1e-3);
        x[70] = 50.0;
        x[kk + 5] = -80.0;
        let d_w = Cuda::upload(&stream, &bytes).unwrap();
        let d_x = Cuda::upload(&stream, &x).unwrap();
        let mut act = Act22::new(&stream, rows * kk).unwrap();
        k.quantize(&stream, &d_x, &mut act, rows, kk).unwrap();
        let got = act.download(&stream, rows * kk).unwrap();
        let planes = muse::quantize22(&x);
        let same = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits());
        assert!(
            got.hi == planes.hi
                && got.mid == planes.mid
                && got.lo == planes.lo
                && same(&got.d, &planes.d)
                && same(&got.sum, &planes.sum),
            "the device's planes are not quantize22's"
        );
        let want = muse::q4k_planes_product(&bytes, &planes, rows, n_rows, kk);
        let mut y = Cuda::alloc_zeros::<f32>(&stream, rows * n_rows).unwrap();
        for width in [1usize, 2, 3, 7, 8, 9, 13, 16] {
            let fill = vec![f32::NAN; rows * n_rows];
            Cuda::copy_from_host(&stream, &fill, &mut y, 0).unwrap();
            k.mma(&stream, &d_w, &act, &mut y, width, n_rows, kk)
                .unwrap();
            let got = Cuda::download(&stream, &y).unwrap();
            let bad = got[..width * n_rows]
                .iter()
                .zip(&want[..width * n_rows])
                .position(|(a, b)| a.to_bits() != b.to_bits());
            assert!(
                bad.is_none(),
                "mma {n_rows}x{kk} width {width}: output {} is {} not {}",
                bad.unwrap(),
                got[bad.unwrap()],
                want[bad.unwrap()]
            );
            assert!(
                got[width * n_rows..].iter().all(|v| v.is_nan()),
                "mma width {width} wrote past its rows"
            );
        }
    }
}

/// A row's largest values, picked in parts and merged, are the one-pass
/// pick's (`dflash2::top_k`), bit for bit and in order: at the
/// vocabulary's width, at widths that leave a short last part, with the
/// largest value several times over in different parts, a run of equals
/// across a part's edge, and -inf.
#[test]
fn the_candidates_are_the_reference_s_in_order_ties_included() {
    let Some(ctx) = device() else { return };
    let stream = Cuda::default_stream(&ctx);
    let kernels = MuseKernels::new(&ctx).expect("kernels compile");
    let mut rng = Xorshift64Star::new(0x70b_4e11);
    for (rows, n, k) in [
        (7usize, 202_048usize, 16usize),
        (3, 202_048, 1),
        (2, 202_048, 64),
        (4, 4097, 16),
        (2, 2049, 64),
        (1, 64, 64),
    ] {
        let mut x = rng.vec_f32(rows * n, -20.0, 20.0);
        if n > 4000 {
            // The largest three times over, in three parts; a run of equals
            // over a part's edge; and a row's tail at -inf.
            for i in [5usize, n / 2, n - 1] {
                x[i] = 25.0;
            }
            for i in 2040..2056 {
                x[n + i] = 24.5;
            }
            x[(rows - 1) * n..][n - 300..n].fill(f32::NEG_INFINITY);
        }
        let d_x = Cuda::upload(&stream, &x).unwrap();
        let scratch = top_k_scratch(rows, n, k);
        let mut sv = Cuda::alloc_zeros::<f32>(&stream, scratch).unwrap();
        let mut si = Cuda::alloc_zeros::<i32>(&stream, scratch).unwrap();
        let mut ids = Cuda::alloc_zeros::<i32>(&stream, rows * k).unwrap();
        let mut values = Cuda::alloc_zeros::<f32>(&stream, rows * k).unwrap();
        kernels
            .top_k(
                &stream,
                &d_x,
                rows,
                n,
                k,
                &mut sv,
                &mut si,
                &mut ids,
                &mut values,
            )
            .expect("the pick launches");
        let ids = Cuda::download(&stream, &ids).unwrap();
        let values = Cuda::download(&stream, &values).unwrap();
        for row in 0..rows {
            let want = dflash2::top_k(&x[row * n..][..n], k);
            let got: Vec<(u32, f32)> = (0..k)
                .map(|a| (ids[row * k + a] as u32, values[row * k + a]))
                .collect();
            assert_eq!(got, want, "row {row} of {rows} of {n}, {k} candidates");
        }
    }
}

/// The Q4_K weights in binary16 for the library GEMM are, bit for bit, the
/// values the tensor-core GEMM stages (`quant::half_row_q4_k`): quantizer
/// output, and raw bytes whose scales and minima take every six-bit value
/// and both halves of the packing.
#[test]
fn q4k_in_binary16_is_what_the_gemm_stages() {
    let Some(ctx) = device() else { return };
    let stream = Cuda::default_stream(&ctx);
    let k = MuseKernels::new(&ctx).expect("kernels compile");
    let mut rng = Xorshift64Star::new(0x3e5e_0017);
    let (n_rows, kk) = (40usize, 6656usize);
    let (mut bytes, values) = q4k_matrix(&mut rng, n_rows - 8, kk);
    for _ in 0..8 * kk / 256 {
        let d = half::f16::from_f32(rng.next_f32_range(1e-4, 2e-2)).to_bits();
        let dmin = half::f16::from_f32(rng.next_f32_range(1e-4, 2e-2)).to_bits();
        bytes.extend_from_slice(&d.to_le_bytes());
        bytes.extend_from_slice(&dmin.to_le_bytes());
        bytes.extend((0..140).map(|_| rng.next_u64() as u8));
    }
    let want = quant::half_row_q4_k(&bytes).expect("whole blocks");
    // The staging is the dequantization to within binary16 rounding of the
    // scale, the minimum and the sum: an ulp of the larger of each 32-block's
    // terms, which is the block's largest magnitude, not the value's own.
    for (hs, vs) in want.chunks(32).zip(values.chunks(32)) {
        let scale = vs.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        for (h, v) in hs.iter().zip(vs) {
            assert!((h - v).abs() <= 2e-3 * scale, "{h} against {v}");
        }
    }
    let d_w = Cuda::upload(&stream, &bytes).unwrap();
    let mut out = Cuda::alloc_zeros::<u16>(&stream, n_rows * kk).unwrap();
    // Whole, and as the two halves a library call takes it in.
    for (row0, rows) in [(0, n_rows), (0, n_rows / 2), (n_rows / 2, n_rows / 2)] {
        k.half(&stream, &d_w, row0, &mut out, rows, kk).unwrap();
        let got = Cuda::download(&stream, &out).unwrap();
        let want = &want[row0 * kk..(row0 + rows) * kk];
        let wrong = got[..rows * kk]
            .iter()
            .zip(want)
            .filter(|&(g, w)| *g != to_f16_bits(*w))
            .count();
        assert_eq!(
            wrong,
            0,
            "rows {row0}..: {wrong} of {} weights differ",
            want.len()
        );
    }
}

/// Keys and values for positions `0 .. n`, binary16-rounded, as the CPU
/// reference reads them (`[pos][kv_heads][128]`).
fn random_kv(rng: &mut Xorshift64Star, n: usize, kh: usize) -> (Vec<f32>, Vec<f32>) {
    let k: Vec<f32> = rng
        .vec_f32(n * kh * 128, -1.0, 1.0)
        .into_iter()
        .map(round_through_f16)
        .collect();
    let v: Vec<f32> = rng
        .vec_f32(n * kh * 128, -1.0, 1.0)
        .into_iter()
        .map(round_through_f16)
        .collect();
    (k, v)
}

/// A cache of `slots` slots holding positions `0 .. n` the way serving
/// writes them: in order, each at `p & (slots - 1)` (linear when `slots`
/// covers `n`).
fn cache_of(
    stream: &Arc<CudaStream>,
    x: &[f32],
    n: usize,
    slots: usize,
    kh: usize,
) -> CudaSlice<u16> {
    let row = kh * 128;
    let mut c = vec![0u16; slots * row];
    for p in 0..n {
        let s = p & (slots - 1);
        c[s * row..][..row].copy_from_slice(&halves(&x[p * row..][..row]));
    }
    Cuda::upload(stream, &c).unwrap()
}

#[test]
fn prefill_attention_matches_on_linear_and_ring_caches() {
    let Some(ctx) = device() else { return };
    let stream = Cuda::default_stream(&ctx);
    let kern = MuseKernels::new(&ctx).expect("kernels compile");
    let mut rng = Xorshift64Star::new(0x3e5e_0006);
    let (qh, kh, d) = (32usize, 2usize, 128usize);
    let scale = 1.0 / (d as f32).sqrt();
    // (first, rows, window, slots): a first pass; a later pass on a linear
    // cache; a sliding layer whose ring has wrapped; a small window, so
    // rows of one tile see different key ranges.
    for (first, rows, window, slots) in [
        (0usize, 45usize, 0usize, 1024usize),
        (700, 70, 0, 1024),
        (5000, 100, 2048, 4096),
        (300, 50, 24, 128),
    ] {
        let n = first + rows;
        let (kx, vx) = random_kv(&mut rng, n, kh);
        let q: Vec<f32> = rng
            .vec_f32(rows * qh * d, -1.5, 1.5)
            .into_iter()
            .map(round_through_f16)
            .collect();
        let gate = rng.vec_f32(rows * qh * d, -4.0, 4.0);
        let kc = cache_of(&stream, &kx, n, slots, kh);
        let vc = cache_of(&stream, &vx, n, slots, kh);
        let d_q = Cuda::upload(&stream, &halves(&q)).unwrap();
        let d_gate = Cuda::upload(&stream, &gate).unwrap();
        let mut out = Cuda::alloc_zeros::<f32>(&stream, rows * qh * d).unwrap();
        let mut gated = Cuda::alloc_zeros::<f32>(&stream, rows * qh * d).unwrap();
        let mut in_runs = Cuda::alloc_zeros::<u16>(&stream, rows * qh * d).unwrap();
        let mut gated_runs = Cuda::alloc_zeros::<f32>(&stream, rows * qh * d).unwrap();
        let mut ws = Cuda::alloc_zeros::<f32>(&stream, prefill_workspace(rows, qh)).unwrap();
        let mask = if window == 0 { -1 } else { (slots - 1) as i32 };
        let shape = AttnShape {
            q_heads: qh,
            kv_heads: kh,
            window,
            mask,
            scale,
        };
        let (ka, va) = (Cuda::address(&kc, &stream), Cuda::address(&vc, &stream));
        // SAFETY: `kc`/`vc` hold `slots` slots and every position the pass
        // reads, at `p & mask`.
        unsafe {
            kern.attn_prefill(
                &stream,
                &d_q,
                ka,
                va,
                None,
                None,
                Some(&mut out),
                None,
                rows,
                first,
                shape,
            )
            .unwrap();
            kern.attn_prefill(
                &stream,
                &d_q,
                ka,
                va,
                Some(Gate {
                    buf: &d_gate,
                    stride: qh * d,
                    offset: 0,
                }),
                None,
                Some(&mut gated),
                None,
                rows,
                first,
                shape,
            )
            .unwrap();
            // The keys in three runs, merged: binary16 out, and gated fp32.
            kern.attn_prefill(
                &stream,
                &d_q,
                ka,
                va,
                None,
                Some(&mut in_runs),
                None,
                Some((&mut ws, 3)),
                rows,
                first,
                shape,
            )
            .unwrap();
            kern.attn_prefill(
                &stream,
                &d_q,
                ka,
                va,
                Some(Gate {
                    buf: &d_gate,
                    stride: qh * d,
                    offset: 0,
                }),
                None,
                Some(&mut gated_runs),
                Some((&mut ws, PREFILL_MAX_RUNS)),
                rows,
                first,
                shape,
            )
            .unwrap();
        }
        let want = muse::attention(
            &q,
            &kx,
            &vx,
            first,
            rows,
            qh,
            kh,
            d,
            (window > 0).then_some(window),
            scale,
        );
        assert_close(
            &format!("prefill attn first {first} rows {rows} window {window}"),
            &Cuda::download(&stream, &out).unwrap(),
            &want,
            4e-3,
            1.0 - 2e-5,
        );
        let want_gated = muse::output_gate(&want, &gate);
        assert_close(
            &format!("prefill attn gated first {first}"),
            &Cuda::download(&stream, &gated).unwrap(),
            &want_gated,
            4e-3,
            1.0 - 2e-5,
        );
        let runs = floats(&Cuda::download(&stream, &in_runs).unwrap());
        assert_close(
            &format!("prefill attn in three runs first {first} rows {rows} window {window}"),
            &runs,
            &want,
            6e-3,
            1.0 - 2e-5,
        );
        assert_close(
            &format!("prefill attn gated in four runs first {first}"),
            &Cuda::download(&stream, &gated_runs).unwrap(),
            &want_gated,
            4e-3,
            1.0 - 2e-5,
        );
    }
}

#[test]
fn decode_attention_matches_and_is_batch_invariant() {
    let Some(ctx) = device() else { return };
    let stream = Cuda::default_stream(&ctx);
    let kern = MuseKernels::new(&ctx).expect("kernels compile");
    let mut rng = Xorshift64Star::new(0x3e5e_0007);
    let (qh, kh, d) = (32usize, 2usize, 128usize);
    let scale = 1.0 / (d as f32).sqrt();
    // (window, slots, positions of the three rows)
    for (window, slots, positions) in [
        (0usize, 1usize << 17, [5usize, 3000, 70_001]),
        (2048, 4096, [9000, 100, 2047]),
        (24, 128, [500, 23, 24]),
    ] {
        let mut caches = Vec::new();
        let mut table = vec![0u64; 3 * 2];
        let mut want = Vec::new();
        let q: Vec<f32> = rng
            .vec_f32(3 * qh * d, -1.5, 1.5)
            .into_iter()
            .map(round_through_f16)
            .collect();
        for (r, &p) in positions.iter().enumerate() {
            let n = p + 1;
            let (kx, vx) = random_kv(&mut rng, n, kh);
            let kc = cache_of(&stream, &kx, n, slots, kh);
            let vc = cache_of(&stream, &vx, n, slots, kh);
            table[2 * r] = Cuda::address(&kc, &stream).raw();
            table[2 * r + 1] = Cuda::address(&vc, &stream).raw();
            caches.push((kc, vc));
            want.extend(muse::attention(
                &q[r * qh * d..][..qh * d],
                &kx,
                &vx,
                p,
                1,
                qh,
                kh,
                d,
                (window > 0).then_some(window),
                scale,
            ));
        }
        let d_table = Cuda::upload(&stream, &table).unwrap();
        let d_q = Cuda::upload(&stream, &halves(&q)).unwrap();
        let pos: Vec<i32> = positions.iter().map(|&p| p as i32).collect();
        let d_pos = Cuda::upload(&stream, &pos).unwrap();
        let visible = |p: usize| {
            if window > 0 {
                (p + 1).min(window)
            } else {
                p + 1
            }
        };
        let max_splits = positions
            .iter()
            .map(|&p| decode_splits(visible(p)))
            .max()
            .unwrap();
        let mut ws =
            Cuda::alloc_zeros::<f32>(&stream, decode_workspace(3, kh, max_splits)).unwrap();
        let mut out = Cuda::alloc_zeros::<f32>(&stream, 3 * qh * d).unwrap();
        let mut planes = Act22::new(&stream, 3 * qh * d).unwrap();
        let mask = if window == 0 { -1 } else { (slots - 1) as i32 };
        let shape = AttnShape {
            q_heads: qh,
            kv_heads: kh,
            window,
            mask,
            scale,
        };
        // SAFETY: segment `r` of layer 0 is row `r`'s caches, holding
        // every position up to its own at `p & mask`.
        unsafe {
            kern.attn_decode(
                &stream,
                &d_q,
                &d_table,
                0,
                3,
                &d_pos,
                &mut ws,
                max_splits,
                None,
                None,
                Some(&mut out),
                Some(&mut planes),
                3,
                shape,
            )
        }
        .unwrap();
        planes_are_quantize_of(&stream, &kern, "decode attn", &planes, &out, 3, qh * d);
        let got = Cuda::download(&stream, &out).unwrap();
        assert_close(
            &format!("decode attn window {window} at {positions:?}"),
            &got,
            &want,
            4e-3,
            1.0 - 2e-5,
        );
        // Each row alone, as segment 0 of its own table: the same bits.
        for (r, &p) in positions.iter().enumerate() {
            let one = Cuda::upload(&stream, &table[2 * r..2 * r + 2]).unwrap();
            let q1 = Cuda::upload(&stream, &halves(&q[r * qh * d..][..qh * d])).unwrap();
            let p1 = Cuda::upload(&stream, &[p as i32]).unwrap();
            let splits = decode_splits(visible(p));
            let mut ws1 =
                Cuda::alloc_zeros::<f32>(&stream, decode_workspace(1, kh, splits)).unwrap();
            let mut o1 = Cuda::alloc_zeros::<f32>(&stream, qh * d).unwrap();
            // SAFETY: as above, for row `r` alone.
            unsafe {
                kern.attn_decode(
                    &stream,
                    &q1,
                    &one,
                    0,
                    1,
                    &p1,
                    &mut ws1,
                    splits,
                    None,
                    None,
                    Some(&mut o1),
                    None,
                    1,
                    shape,
                )
            }
            .unwrap();
            let alone = Cuda::download(&stream, &o1).unwrap();
            assert!(
                alone
                    .iter()
                    .zip(&got[r * qh * d..][..qh * d])
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "decode row {r} changed bits with the batch"
            );
        }
        drop(caches);
    }
}

/// IQ4_XS bytes, in the file's layout, of `rows` random rows of width `k`,
/// and their values; every fourth superblock is raw bytes under a small
/// scale, so the sub-block scales take every six-bit value. Row 0's second
/// sub-block is all index 0 (-127), against which an activation block at
/// the planes' full scale makes a dot product no 32-bit integer holds.
fn iq4xs_matrix(rng: &mut Xorshift64Star, rows: usize, k: usize) -> (Vec<u8>, Vec<f32>) {
    let mut bytes = Vec::with_capacity(rows * k / 256 * 136);
    for b in 0..rows * k / 256 {
        if b % 4 == 3 {
            let d = half::f16::from_f32(rng.next_f32_range(1e-4, 4e-4)).to_bits();
            bytes.extend_from_slice(&d.to_le_bytes());
            bytes.extend((0..134).map(|_| rng.next_u64() as u8));
        } else {
            let x: [f32; 256] = std::array::from_fn(|_| rng.next_f32_range(-0.5, 0.5));
            bytes.extend_from_slice(&quant::quantize_iq4_xs(&x));
        }
    }
    bytes[8 + 16..8 + 32].fill(0);
    let values = quant::dequantize_row_iq4_xs(&bytes).expect("whole blocks");
    (bytes, values)
}

/// `bytes` in the order the kernels read IQ4_XS, on the device.
fn iq4xs_upload(stream: &Arc<CudaStream>, bytes: &[u8]) -> CudaSlice<u8> {
    let mut seq = bytes.to_vec();
    iq4xs_sequential(&mut seq);
    Cuda::upload(stream, &seq).unwrap()
}

/// The decode GEMV over IQ4_XS, as the Q4_K one is held: within 2e-5 of
/// the reference's scale, row 0's bits the same at every width.
#[test]
fn the_iq4_xs_decode_product_matches_and_is_batch_invariant() {
    let Some(ctx) = device() else { return };
    let stream = Cuda::default_stream(&ctx);
    let k = MuseKernels::new(&ctx).expect("kernels compile");
    let mut rng = Xorshift64Star::new(0x3e5e_001a);
    // 8,704 rows are 544 blocks at one row of activations: more than six to a
    // processor of this card and no more than eight, which is a launch of its
    // own (`GEMV_ONE_IQ4`).
    for (n_rows, kk) in [(296usize, 6656usize), (64, 19968), (32, 4096), (8704, 512)] {
        let (bytes, w) = iq4xs_matrix(&mut rng, n_rows, kk);
        let mut x = rng.vec_f32(8 * kk, -2.0, 2.0);
        x[..32].fill(0.0);
        x[32..64].fill(3.0);
        x[64..96].fill(1e-3);
        x[70] = 50.0;
        let d_w = iq4xs_upload(&stream, &bytes);
        let d_x = Cuda::upload(&stream, &x).unwrap();
        let mut act = Act22::new(&stream, 8 * kk).unwrap();
        let mut y = Cuda::alloc_zeros::<f32>(&stream, 8 * n_rows).unwrap();
        let mut first = Vec::new();
        for rows in 1..=8usize {
            k.quantize(&stream, &d_x, &mut act, rows, kk).unwrap();
            k.gemv(
                &stream,
                MuseWeight::Iq4Xs(&d_w),
                &act,
                &mut y,
                rows,
                n_rows,
                kk,
            )
            .unwrap();
            let got = Cuda::download(&stream, &y).unwrap();
            let want = muse::matmul(&x[..rows * kk], &w, rows, n_rows, kk);
            let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            assert_close(
                &format!("iq4_xs gemv {n_rows}x{kk} rows {rows}"),
                &got[..rows * n_rows],
                &want,
                2e-5 * scale.max(1.0),
                1.0 - 1e-7,
            );
            if rows == 1 {
                first = got[..n_rows].to_vec();
            } else {
                assert!(
                    got[..n_rows]
                        .iter()
                        .zip(&first)
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "iq4_xs gemv row 0 changed with {rows} rows"
                );
            }
        }
    }
}

/// The tensor-core product over IQ4_XS is `iq4xs_planes_product`'s bit for
/// bit, at every width up to sixteen rows, in both blocks.
#[test]
fn the_iq4_xs_tensor_core_product_is_the_reference_bit_for_bit() {
    let Some(ctx) = device() else { return };
    let stream = Cuda::default_stream(&ctx);
    let k = MuseKernels::new(&ctx).expect("kernels compile");
    let mut rng = Xorshift64Star::new(0x3e5e_001b);
    for (n_rows, kk) in [(296usize, 6656usize), (64, 19968), (40, 4096), (8200, 768)] {
        let (bytes, _) = iq4xs_matrix(&mut rng, n_rows, kk);
        let rows = MMA_MAX_ROWS;
        let mut x = rng.vec_f32(rows * kk, -2.0, 2.0);
        x[..32].fill(0.0);
        x[32..64].fill(3.0);
        x[64..96].fill(1e-3);
        x[70] = 50.0;
        x[kk + 5] = -80.0;
        let d_w = iq4xs_upload(&stream, &bytes);
        let d_x = Cuda::upload(&stream, &x).unwrap();
        let mut act = Act22::new(&stream, rows * kk).unwrap();
        k.quantize(&stream, &d_x, &mut act, rows, kk).unwrap();
        let want = muse::iq4xs_planes_product(&bytes, &muse::quantize22(&x), rows, n_rows, kk);
        let mut y = Cuda::alloc_zeros::<f32>(&stream, rows * n_rows).unwrap();
        for width in [1usize, 2, 3, 7, 8, 9, 13, 16] {
            let fill = vec![f32::NAN; rows * n_rows];
            Cuda::copy_from_host(&stream, &fill, &mut y, 0).unwrap();
            k.mma(
                &stream,
                MuseWeight::Iq4Xs(&d_w),
                &act,
                &mut y,
                width,
                n_rows,
                kk,
            )
            .unwrap();
            let got = Cuda::download(&stream, &y).unwrap();
            let bad = got[..width * n_rows]
                .iter()
                .zip(&want[..width * n_rows])
                .position(|(a, b)| a.to_bits() != b.to_bits());
            assert!(
                bad.is_none(),
                "iq4_xs mma {n_rows}x{kk} width {width}: output {} is {} not {}",
                bad.unwrap(),
                got[bad.unwrap()],
                want[bad.unwrap()]
            );
            assert!(
                got[width * n_rows..].iter().all(|v| v.is_nan()),
                "iq4_xs mma width {width} wrote past its rows"
            );
        }
    }
}

/// The IQ4_XS weights in binary16 for the library GEMM are, bit for bit,
/// the values `hgemm` stages (`quant::half_row_iq4_xs`), whole and as the
/// halves a library call takes.
#[test]
fn iq4_xs_in_binary16_is_what_the_gemm_stages() {
    let Some(ctx) = device() else { return };
    let stream = Cuda::default_stream(&ctx);
    let k = MuseKernels::new(&ctx).expect("kernels compile");
    let mut rng = Xorshift64Star::new(0x3e5e_001c);
    let (n_rows, kk) = (40usize, 6656usize);
    let (bytes, _) = iq4xs_matrix(&mut rng, n_rows, kk);
    let want = quant::half_row_iq4_xs(&bytes).expect("whole blocks");
    let d_w = iq4xs_upload(&stream, &bytes);
    let mut out = Cuda::alloc_zeros::<u16>(&stream, n_rows * kk).unwrap();
    for (row0, rows) in [(0, n_rows), (0, n_rows / 2), (n_rows / 2, n_rows / 2)] {
        k.half(&stream, MuseWeight::Iq4Xs(&d_w), row0, &mut out, rows, kk)
            .unwrap();
        let got = Cuda::download(&stream, &out).unwrap();
        let want = &want[row0 * kk..(row0 + rows) * kk];
        let wrong = got[..rows * kk]
            .iter()
            .zip(want)
            .filter(|&(g, w)| *g != to_f16_bits(*w))
            .count();
        assert_eq!(
            wrong,
            0,
            "rows {row0}..: {wrong} of {} weights differ",
            want.len()
        );
    }
}
