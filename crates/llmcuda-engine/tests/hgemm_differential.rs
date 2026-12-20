//! The fp16 weight-only GEMM against a scalar oracle that rounds exactly where
//! the kernel says it rounds.
//!
//! The kernel's contract is `sum_k half(x) * half(w)` in fp32: activations
//! rounded to fp16 once, each weight converted to the correctly rounded fp16
//! of its stored value (`q * d` for Q8_0; the bf16 value at a power-of-two
//! scale for bf16), and nothing rounded inside the contraction except the
//! fp32 accumulator itself. The oracle computes exactly those operands and
//! sums their products in f64, so the only freedom left to the device is
//! the order (and the tensor core's internal width) of the fp32 sum — which
//! is what the tolerance below has to absorb, and all it has to absorb.
//!
//! Shapes cover one row and one token, a tile and a tile plus a tail on both
//! axes, a contraction of one stage and of many, an output stride wider than
//! the row count, and accumulation into an existing residual — each through
//! both the 128-row and the 256-row tile, unsplit and split-K two to four ways
//! (a split is a different place to break the fp32 sum, so it gets the same
//! bound and its own coverage).
//!
//! SKIPS — reporting that it skipped — without a driver or a supported device.

use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaStream};
use llmcuda_cuda::device::{DeviceInfo, driver_available};
use llmcuda_cuda::kernels::hgemm::{
    HalfWeight, HgemmKernels, HgemmPlan, bf16_half_exponent, iq4xs_sequential, nv4_tile_major,
    nv4_tiles_fit,
};
use llmcuda_cuda::kernels::q8_repack::Q8Repack;
use llmcuda_kernels::f16::round_through_f16;
use llmcuda_kernels::quant::quantize_q8_0;
use llmcuda_kernels::rng::Xorshift64Star;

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

/// Q8_0 bytes for `rows x k` weights, plus the dequantized fp16-rounded copy
/// the oracle multiplies with.
fn q8_0_weights(rows: usize, k: usize, seed: u64) -> (Vec<u8>, Vec<f32>) {
    let mut rng = Xorshift64Star::new(seed);
    let mut bytes = Vec::with_capacity(rows * k / 32 * 34);
    let mut deq = Vec::with_capacity(rows * k);
    for r in 0..rows {
        for _ in 0..k / 32 {
            // Vary block magnitude by row so scales span several binades.
            let scale = 0.01 + (r % 7) as f32 * 0.03;
            let mut block = [0.0f32; 32];
            for v in &mut block {
                *v = rng.next_f32_range(-scale, scale);
            }
            let q = quantize_q8_0(&block);
            bytes.extend_from_slice(&q.d.to_bits().to_le_bytes());
            bytes.extend(q.qs.iter().map(|&v| v as u8));
            let d = q.d.to_f32();
            deq.extend(q.qs.iter().map(|&v| round_through_f16(f32::from(v) * d)));
        }
    }
    (bytes, deq)
}

/// bf16 bytes for `rows x k` weights spanning many binades (the kind of range
/// a real projection has, tiny values included), plus the exact values.
fn bf16_weights(rows: usize, k: usize, seed: u64) -> (Vec<u8>, Vec<f32>) {
    let mut rng = Xorshift64Star::new(seed);
    let mut bytes = Vec::with_capacity(rows * k * 2);
    let mut vals = Vec::with_capacity(rows * k);
    for i in 0..rows * k {
        let mag = 2f32.powi(-((i % 23) as i32)) * 0.4;
        let v = rng.next_f32_range(-mag, mag);
        let bits = (v.to_bits() >> 16) as u16;
        bytes.extend_from_slice(&bits.to_le_bytes());
        vals.push(f32::from_bits(u32::from(bits) << 16));
    }
    (bytes, vals)
}

/// NVFP4 bytes for `rows x k` weights and the values they store. Scale bytes
/// cover the subnormal exponent, the two encodings of zero and a set sign
/// bit; nibbles cover all sixteen codes.
fn nvfp4_weights(rows: usize, k: usize, seed: u64) -> (Vec<u8>, Vec<f32>) {
    let mut rng = Xorshift64Star::new(seed);
    let mut bytes = Vec::with_capacity(rows * k / 64 * 36);
    for block in 0..rows * k / 64 {
        for sub in 0..4 {
            let pick = (rng.next_f32_range(0.0, 1.0) * 97.0) as usize;
            let byte = match (block + sub) % 29 {
                0 => 0u8,
                1 => 0x7F,
                2 => 0x80 | ((pick % 80) as u8 + 8),
                _ => (pick % 88) as u8,
            };
            bytes.push(byte);
        }
        for _ in 0..32 {
            bytes.push((rng.next_f32_range(0.0, 1.0) * 255.99) as u8);
        }
    }
    let vals = llmcuda_kernels::quant::dequantize_row_nvfp4(&bytes).unwrap();
    (bytes, vals)
}

/// The per-matrix factor the NVFP4 cases pass, as an expert's scale would be.
const NVFP4_SCALE: f32 = 0.371;

enum Format {
    Q8_0,
    Bf16,
    Nvfp4,
}

#[allow(clippy::too_many_arguments)]
fn run_case(
    stream: &Arc<CudaStream>,
    mma: &Q8Repack,
    hg: &HgemmKernels,
    format: &Format,
    plan: HgemmPlan,
    tokens: usize,
    rows: usize,
    k: usize,
    ldo: usize,
    accumulate: bool,
    seed: u64,
) {
    // An NVFP4 row is whole 64-element blocks.
    let k = if matches!(format, Format::Nvfp4) {
        k.next_multiple_of(64)
    } else {
        k
    };
    let mut rng = Xorshift64Star::new(seed ^ 0x5eed);
    let x = rng.vec_f32(tokens * k, -3.0, 3.0);
    let prior: Vec<f32> = rng.vec_f32(tokens * ldo, -1.0, 1.0);
    let xd = Cuda::upload(stream, &x).unwrap();
    let mut xh = Cuda::alloc_zeros::<u16>(stream, tokens * k).unwrap();
    hg.to_half(stream, &xd, &mut xh, tokens * k).unwrap();
    let mut out = Cuda::upload(stream, &prior).unwrap();
    let mut workspace =
        Cuda::alloc_zeros::<f32>(stream, (plan.splits * tokens * rows).max(1)).unwrap();

    let deq = match format {
        Format::Q8_0 => {
            let (bytes, deq) = q8_0_weights(rows, k, seed);
            let src = Cuda::upload(stream, &bytes).unwrap();
            let mut wq = Cuda::alloc_zeros::<i8>(stream, rows * k).unwrap();
            let mut ws = Cuda::alloc_zeros::<u16>(stream, rows * k / 32).unwrap();
            mma.repack_q8_0_half(stream, &src, &mut wq, &mut ws, rows * k)
                .unwrap();
            let w = HalfWeight::Q8_0 {
                q: &wq,
                scales: &ws,
            };
            hg.gemm_with_plan(
                stream,
                w,
                &xh,
                &mut out,
                Some(&mut workspace),
                tokens,
                rows,
                k,
                ldo,
                accumulate,
                plan,
            )
            .unwrap();
            deq
        }
        Format::Bf16 => {
            let (bytes, vals) = bf16_weights(rows, k, seed);
            let exponent = bf16_half_exponent(&bytes);
            // The oracle's weights are the fp16 of each value at that scale,
            // mapped back — which is the bf16 value itself wherever the
            // scaled value is an fp16 normal.
            let scale = 2f32.powi(exponent);
            let deq: Vec<f32> = vals
                .iter()
                .map(|&v| round_through_f16(v * scale) / scale)
                .collect();
            let dev = Cuda::upload(stream, &bytes).unwrap();
            let w = HalfWeight::Bf16 {
                bytes: &dev,
                exponent,
            };
            hg.gemm_with_plan(
                stream,
                w,
                &xh,
                &mut out,
                Some(&mut workspace),
                tokens,
                rows,
                k,
                ldo,
                accumulate,
                plan,
            )
            .unwrap();
            deq
        }
        Format::Nvfp4 => {
            // The staged weights are the stored values exactly; the factor
            // multiplies the fp32 sum.
            let (bytes, vals) = nvfp4_weights(rows, k, seed);
            assert!(vals.iter().all(|v| round_through_f16(*v) == *v));
            let dev = Cuda::upload(stream, &bytes).unwrap();
            let w = HalfWeight::Nvfp4 {
                bytes: &dev,
                scale: NVFP4_SCALE,
                partner: 0,
            };
            hg.gemm_with_plan(
                stream,
                w,
                &xh,
                &mut out,
                Some(&mut workspace),
                tokens,
                rows,
                k,
                ldo,
                accumulate,
                plan,
            )
            .unwrap();
            vals.iter().map(|v| v * NVFP4_SCALE).collect()
        }
    };
    let got = Cuda::download(stream, &out).unwrap();

    let mut want = prior.clone();
    let mut magnitude = 0.0f64;
    for t in 0..tokens {
        for r in 0..rows {
            let mut s = 0.0f64;
            let mut m = 0.0f64;
            for i in 0..k {
                let p = f64::from(round_through_f16(x[t * k + i])) * f64::from(deq[r * k + i]);
                s += p;
                m += p.abs();
            }
            magnitude = magnitude.max(m);
            let base = if accumulate {
                f64::from(prior[t * ldo + r])
            } else {
                0.0
            };
            want[t * ldo + r] = (base + s) as f32;
        }
    }
    // Columns past `rows` in a wide stride must be untouched.
    for t in 0..tokens {
        for c in rows..ldo {
            assert_eq!(
                got[t * ldo + c].to_bits(),
                prior[t * ldo + c].to_bits(),
                "column {c} of token {t} is outside the output and was written"
            );
        }
    }
    let mut worst = 0.0f64;
    for (g, w) in got.iter().zip(&want) {
        assert!(g.is_finite());
        worst = worst.max((f64::from(*g) - f64::from(*w)).abs());
    }
    // fp32 accumulation of `k` products whose absolute sum is `magnitude`:
    // each addition errs by at most half an ulp of the running sum, so the
    // total is bounded by ~k * 2^-24 * magnitude. Allow 2x that bound
    // (tensor-core adds may truncate rather than round) plus the final
    // rounding to fp32; a wrong fragment or a wrong dequant is orders of
    // magnitude above it.
    let bound = 2.0 * (k as f64) * magnitude * 2f64.powi(-24) + 1e-6;
    let name = match format {
        Format::Q8_0 => "q8_0",
        Format::Bf16 => "bf16",
        Format::Nvfp4 => "nvfp4",
    };
    println!(
        "{name} {plan:?} tokens {tokens:4} rows {rows:5} k {k:5} ldo {ldo:5} acc \
         {accumulate:5}: max_abs {worst:.3e} (bound {bound:.3e}, |sum| {magnitude:.2})"
    );
    assert!(worst <= bound, "max_abs {worst} exceeds {bound}");
}

#[test]
fn half_gemm_matches_its_rounding_contract() {
    let Some(ctx) = device() else { return };
    let stream = Cuda::default_stream(&ctx);
    let mma = Q8Repack::new(&ctx).expect("the Q8_0 repack loads");
    let hg = HgemmKernels::new(&ctx).expect("fp16 GEMM kernels compile");
    let shapes = [
        (1, 8, 32, 8, false),
        (1, 1, 64, 2, true),
        (37, 130, 96, 130, false),
        (128, 128, 64, 128, false),
        (129, 257, 128, 260, true),
        (300, 513, 1024, 514, false),
        (513, 384, 320, 384, true),
    ];
    // Split-K needs a whole number of 8-block scale groups and an even row
    // count; these do, with uneven last splits among them (k = 1280 is 40
    // k-blocks: 3 ways is 16 + 16 + 8).
    let split_shapes = [
        (37, 130, 1280, 130, false),
        (129, 258, 1024, 260, true),
        (300, 512, 2048, 512, false),
        (513, 384, 768, 384, true),
    ];
    let mut seed = 17;
    for format in [Format::Q8_0, Format::Bf16, Format::Nvfp4] {
        for wide in [false, true] {
            let whole = HgemmPlan { wide, splits: 1 };
            for &(tokens, rows, k, ldo, accumulate) in &shapes {
                run_case(
                    &stream, &mma, &hg, &format, whole, tokens, rows, k, ldo, accumulate, seed,
                );
                seed += 1;
            }
            for splits in 2..=4 {
                let plan = HgemmPlan { wide, splits };
                for &(tokens, rows, k, ldo, accumulate) in &split_shapes {
                    run_case(
                        &stream, &mma, &hg, &format, plan, tokens, rows, k, ldo, accumulate, seed,
                    );
                    seed += 1;
                }
            }
        }
    }
}

/// The grouped launch: each 128-token tile against the matrix its owner
/// names, scaled by that owner's factor; unowned tiles untouched.
/// `gemm_grouped_packed` says which slots of a tile hold a row, and by the
/// table's length how many slots a tile is. The rows of filled slots have
/// to be what `gemm_grouped` gives the same rows as slots of 128-slot
/// tiles, bit for bit, whatever a backend does about the empty ones and
/// whichever of its tile sizes is used; a tile nobody owns stays as it
/// was.
#[test]
fn a_packed_grouped_gemm_gives_filled_slots_what_the_unpacked_one_does() {
    for &tile in llmcuda_cuda::kernels::hgemm::GROUPED_TILES {
        packed_against_unpacked(tile);
    }
}

fn packed_against_unpacked(tile: usize) {
    let Some(ctx) = device() else { return };
    let stream = Cuda::default_stream(&ctx);
    let mma = Q8Repack::new(&ctx).expect("the Q8_0 repack loads");
    let hg = HgemmKernels::new(&ctx).expect("fp16 GEMM kernels compile");
    let (stack, rows, k) = (4usize, 130usize, 192usize);
    // A full tile, one nobody owns, and tiles filled to under a sub-tile,
    // exactly half, one past half, and not at all. Eight tiles of 32 are
    // two of 128, which is what the unpacked launch takes.
    let owners: Vec<i32> = vec![1, -1, 2, 0, 1, 3, 2, 2];
    let filled = [tile, 0, 5, tile / 2, tile / 2 + 1, 0, 1, tile - 1];
    let tiles = owners.len();
    let tokens = tiles * tile;
    const EMPTY: i32 = 9999;
    let slots: Vec<i32> = (0..tokens)
        .map(|m| {
            if m % tile < filled[m / tile] {
                m as i32
            } else {
                EMPTY
            }
        })
        .collect();
    let d_owners = Cuda::upload(&stream, &owners).unwrap();
    let d_slots = Cuda::upload(&stream, &slots).unwrap();
    let mut rng = Xorshift64Star::new(0x9ac4ed);
    let x = rng.vec_f32(tokens * k, -3.0, 3.0);
    let xd = Cuda::upload(&stream, &x).unwrap();
    let mut xh = Cuda::alloc_zeros::<u16>(&stream, tokens * k).unwrap();
    hg.to_half(&stream, &xd, &mut xh, tokens * k).unwrap();
    let (bytes, _) = q8_0_weights(stack * rows, k, 97);
    let src = Cuda::upload(&stream, &bytes).unwrap();
    let mut wq = Cuda::alloc_zeros::<i8>(&stream, stack * rows * k).unwrap();
    let mut ws = Cuda::alloc_zeros::<u16>(&stream, stack * rows * k / 32).unwrap();
    mma.repack_q8_0_half(&stream, &src, &mut wq, &mut ws, stack * rows * k)
        .unwrap();
    for wide in [false, true] {
        let prior = rng.vec_f32(tokens * rows, -1.0, 1.0);
        let weight = || HalfWeight::Q8_0 {
            q: &wq,
            scales: &ws,
        };
        // The reference: the same rows as slots of 128-slot tiles, one
        // owner a tile, which the unpacked launch contracts whole. A tile
        // of the reference holds one tile of the packed launch at its
        // front and rows nobody compares after it.
        let wide_tokens = tiles * 128;
        let mut wide_x = vec![0.0f32; wide_tokens * k];
        for t in 0..tiles {
            wide_x[t * 128 * k..][..tile * k].copy_from_slice(&x[t * tile * k..][..tile * k]);
        }
        let wxd = Cuda::upload(&stream, &wide_x).unwrap();
        let mut wxh = Cuda::alloc_zeros::<u16>(&stream, wide_tokens * k).unwrap();
        hg.to_half(&stream, &wxd, &mut wxh, wide_tokens * k)
            .unwrap();
        let mut plain = Cuda::alloc_zeros::<f32>(&stream, wide_tokens * rows).unwrap();
        hg.gemm_grouped(
            &stream,
            weight(),
            stack,
            &d_owners,
            None,
            &wxh,
            &mut plain,
            rows,
            k,
            wide,
        )
        .unwrap();
        let mut packed = Cuda::upload(&stream, &prior).unwrap();
        hg.gemm_grouped_packed(
            &stream,
            weight(),
            stack,
            &d_owners,
            &d_slots,
            EMPTY,
            None,
            &xh,
            &mut packed,
            rows,
            k,
            wide,
        )
        .unwrap();
        let plain = Cuda::download(&stream, &plain).unwrap();
        let packed = Cuda::download(&stream, &packed).unwrap();
        for (m, &slot) in slots.iter().enumerate() {
            let (t, row) = (m / tile, m * rows..(m + 1) * rows);
            let want = (t * 128 + m % tile) * rows..(t * 128 + m % tile + 1) * rows;
            if owners[t] < 0 {
                assert!(
                    packed[row.clone()] == prior[row],
                    "slot {m} of a tile nobody owns was written (tile {tile}, wide {wide})"
                );
            } else if slot != EMPTY {
                assert!(
                    packed[row.clone()] == plain[want] && packed[row.clone()] != prior[row],
                    "filled slot {m} differs from the unpacked launch (tile {tile}, wide {wide})"
                );
            }
        }
    }
}

#[test]
fn grouped_gemm_contracts_each_tile_with_its_owner() {
    let Some(ctx) = device() else { return };
    let stream = Cuda::default_stream(&ctx);
    let mma = Q8Repack::new(&ctx).expect("the Q8_0 repack loads");
    let hg = HgemmKernels::new(&ctx).expect("fp16 GEMM kernels compile");
    let (stack, rows, k) = (5usize, 130usize, 192usize);
    let owners: Vec<i32> = vec![3, -1, 0, 4, 3, -1, 1];
    let tiles = owners.len();
    let tokens = tiles * 128;
    let factors: Vec<f32> = (0..stack).map(|e| 0.25 + e as f32 * 0.31).collect();
    let d_owners = Cuda::upload(&stream, &owners).unwrap();
    let d_factors = Cuda::upload(&stream, &factors).unwrap();
    let mut rng = Xorshift64Star::new(0xface);
    let x = rng.vec_f32(tokens * k, -3.0, 3.0);
    let xd = Cuda::upload(&stream, &x).unwrap();
    let mut xh = Cuda::alloc_zeros::<u16>(&stream, tokens * k).unwrap();
    hg.to_half(&stream, &xd, &mut xh, tokens * k).unwrap();
    for (name, format) in [
        ("q8_0", Format::Q8_0),
        ("bf16", Format::Bf16),
        ("nvfp4", Format::Nvfp4),
    ] {
        for wide in [false, true] {
            let prior = rng.vec_f32(tokens * rows, -1.0, 1.0);
            let mut out = Cuda::upload(&stream, &prior).unwrap();
            // What each output is compared with: the staged weight, and the
            // factor the launch applies on top.
            let (deq, scaled) = match format {
                Format::Q8_0 => {
                    let (bytes, deq) = q8_0_weights(stack * rows, k, 91);
                    let src = Cuda::upload(&stream, &bytes).unwrap();
                    let mut wq = Cuda::alloc_zeros::<i8>(&stream, stack * rows * k).unwrap();
                    let mut ws = Cuda::alloc_zeros::<u16>(&stream, stack * rows * k / 32).unwrap();
                    mma.repack_q8_0_half(&stream, &src, &mut wq, &mut ws, stack * rows * k)
                        .unwrap();
                    let w = HalfWeight::Q8_0 {
                        q: &wq,
                        scales: &ws,
                    };
                    hg.gemm_grouped(
                        &stream, w, stack, &d_owners, None, &xh, &mut out, rows, k, wide,
                    )
                    .unwrap();
                    (deq, false)
                }
                Format::Bf16 => {
                    let (bytes, vals) = bf16_weights(stack * rows, k, 92);
                    let exponent = bf16_half_exponent(&bytes);
                    let scale = 2f32.powi(exponent);
                    let dev = Cuda::upload(&stream, &bytes).unwrap();
                    let w = HalfWeight::Bf16 {
                        bytes: &dev,
                        exponent,
                    };
                    hg.gemm_grouped(
                        &stream, w, stack, &d_owners, None, &xh, &mut out, rows, k, wide,
                    )
                    .unwrap();
                    let deq = vals
                        .iter()
                        .map(|&v| round_through_f16(v * scale) / scale)
                        .collect();
                    (deq, false)
                }
                Format::Nvfp4 => {
                    let (bytes, vals) = nvfp4_weights(stack * rows, k, 93);
                    let dev = Cuda::upload(&stream, &bytes).unwrap();
                    let w = HalfWeight::Nvfp4 {
                        bytes: &dev,
                        scale: 1.0,
                        partner: 0,
                    };
                    hg.gemm_grouped(
                        &stream,
                        w,
                        stack,
                        &d_owners,
                        Some(&d_factors),
                        &xh,
                        &mut out,
                        rows,
                        k,
                        wide,
                    )
                    .unwrap();
                    // A stack of whole tiles, as stored and tile-major
                    // under both pairings the decode GEMM uses: a
                    // different address for every byte, the same bits out.
                    let rows = 288usize;
                    let (bytes, _) = nvfp4_weights(stack * rows, k, 94);
                    let per = rows * k / 64 * 36;
                    let seed = rng.vec_f32(tokens * rows, -1.0, 1.0);
                    let run = |bytes: &[u8], partner: usize| {
                        let dev = Cuda::upload(&stream, bytes).unwrap();
                        let mut out = Cuda::upload(&stream, &seed).unwrap();
                        hg.gemm_grouped(
                            &stream,
                            HalfWeight::Nvfp4 {
                                bytes: &dev,
                                scale: 1.0,
                                partner,
                            },
                            stack,
                            &d_owners,
                            Some(&d_factors),
                            &xh,
                            &mut out,
                            rows,
                            k,
                            wide,
                        )
                        .unwrap();
                        Cuda::download(&stream, &out).unwrap()
                    };
                    let stored = run(&bytes, 0);
                    assert!(stored.iter().zip(&seed).any(|(a, b)| a != b));
                    for partner in [8, rows / 2] {
                        assert!(nv4_tiles_fit(rows, partner));
                        let mut packed = vec![0u8; bytes.len()];
                        for (src, dst) in bytes.chunks_exact(per).zip(packed.chunks_exact_mut(per))
                        {
                            nv4_tile_major(src, dst, rows, k, partner);
                        }
                        let got = run(&packed, partner);
                        assert!(
                            got.iter()
                                .zip(&stored)
                                .all(|(a, b)| a.to_bits() == b.to_bits()),
                            "tile-major NVFP4 (partner {partner}, wide {wide}) is not the stored rows' bits"
                        );
                    }
                    (vals, true)
                }
            };
            let got = Cuda::download(&stream, &out).unwrap();
            let mut worst = 0.0f64;
            let mut bound = 0.0f64;
            for (tile, &owner) in owners.iter().enumerate() {
                for t in tile * 128..(tile + 1) * 128 {
                    for r in 0..rows {
                        let g = got[t * rows + r];
                        if owner < 0 {
                            assert_eq!(g.to_bits(), prior[t * rows + r].to_bits());
                            continue;
                        }
                        let e = owner as usize;
                        let factor = if scaled { f64::from(factors[e]) } else { 1.0 };
                        let (mut s, mut m) = (0.0f64, 0.0f64);
                        for i in 0..k {
                            let p = f64::from(round_through_f16(x[t * k + i]))
                                * f64::from(deq[(e * rows + r) * k + i]);
                            s += p;
                            m += p.abs();
                        }
                        worst = worst.max((f64::from(g) - s * factor).abs());
                        bound = bound.max(2.0 * (k as f64) * m * factor * 2f64.powi(-24) + 1e-6);
                    }
                }
            }
            println!("grouped {name} wide {wide}: max_abs {worst:.3e} (bound {bound:.3e})");
            assert!(
                worst <= bound,
                "grouped {name}: max_abs {worst} exceeds {bound}"
            );
        }
    }
}

/// Activations laid out for an NVFP4 contraction: pair `p` of each
/// 16-element group holds elements `p` and `p + 8`.
fn byte_order(x: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0; x.len()];
    for (g, group) in x.chunks(16).enumerate() {
        for e in 0..16 {
            out[g * 16 + ((e & 7) << 1) + (e >> 3)] = group[e];
        }
    }
    out
}

fn situ(gate: f64, up: f64, beta: f64, lb: f64) -> f64 {
    beta * (gate / beta).tanh() / (1.0 + (-gate).exp()) * lb * (up / lb).tanh()
}

/// The decode-shaped GEMM (`DecodeGemm`): dense with three activation
/// planes, and the expert gate/up and down projections, in every format,
/// against the same rounding contract as the prefill GEMM.
#[test]
fn decode_gemm_matches_its_rounding_contract() {
    use llmcuda_cuda::kernels::inkling::DecodeGemm;
    let Some(ctx) = device() else { return };
    let stream = Cuda::default_stream(&ctx);
    let mma = Q8Repack::new(&ctx).expect("the Q8_0 repack loads");
    let hg = HgemmKernels::new(&ctx).expect("fp16 GEMM kernels compile");
    let dg = DecodeGemm::new(&ctx).expect("decode GEMM compiles");
    let mut rng = Xorshift64Star::new(0xdec0de);
    let half = |x: &[f32]| {
        let d = Cuda::upload(&stream, x).unwrap();
        let mut h = Cuda::alloc_zeros::<u16>(&stream, x.len()).unwrap();
        hg.to_half(&stream, &d, &mut h, x.len()).unwrap();
        h
    };
    // The device operands for a `stack x rows x k` weight in a format, and
    // the values the oracle multiplies with.
    struct Staged {
        q: Option<(
            cudarc::driver::CudaSlice<i8>,
            cudarc::driver::CudaSlice<u16>,
        )>,
        bytes: Option<cudarc::driver::CudaSlice<u8>>,
        exponent: i32,
        deq: Vec<f32>,
        /// NVFP4: 0 as stored, else tile-major with this partner distance.
        partner: usize,
    }
    let stage = |format: &Format, n: usize, k: usize, seed: u64| -> Staged {
        match format {
            Format::Q8_0 => {
                let (bytes, deq) = q8_0_weights(n, k, seed);
                let src = Cuda::upload(&stream, &bytes).unwrap();
                let mut wq = Cuda::alloc_zeros::<i8>(&stream, n * k).unwrap();
                let mut ws = Cuda::alloc_zeros::<u16>(&stream, n * k / 32).unwrap();
                mma.repack_q8_0_half(&stream, &src, &mut wq, &mut ws, n * k)
                    .unwrap();
                Staged {
                    q: Some((wq, ws)),
                    bytes: None,
                    exponent: 0,
                    deq,
                    partner: 0,
                }
            }
            Format::Bf16 => {
                let (bytes, vals) = bf16_weights(n, k, seed);
                let exponent = bf16_half_exponent(&bytes);
                let scale = 2f32.powi(exponent);
                Staged {
                    q: None,
                    bytes: Some(Cuda::upload(&stream, &bytes).unwrap()),
                    exponent,
                    partner: 0,
                    deq: vals
                        .iter()
                        .map(|&v| round_through_f16(v * scale) / scale)
                        .collect(),
                }
            }
            Format::Nvfp4 => {
                let (bytes, vals) = nvfp4_weights(n, k, seed);
                Staged {
                    q: None,
                    bytes: Some(Cuda::upload(&stream, &bytes).unwrap()),
                    exponent: 0,
                    deq: vals,
                    partner: 0,
                }
            }
        }
    };
    fn operand<'a>(format: &Format, s: &'a Staged) -> HalfWeight<'a> {
        match format {
            Format::Q8_0 => {
                let (q, scales) = s.q.as_ref().unwrap();
                HalfWeight::Q8_0 { q, scales }
            }
            Format::Bf16 => HalfWeight::Bf16 {
                bytes: s.bytes.as_ref().unwrap(),
                exponent: s.exponent,
            },
            Format::Nvfp4 => HalfWeight::Nvfp4 {
                bytes: s.bytes.as_ref().unwrap(),
                scale: 1.0,
                partner: s.partner,
            },
        }
    }
    let dot = |x: &[f32], w: &[f32]| -> (f64, f64) {
        x.iter().zip(w).fold((0.0, 0.0), |(s, m), (a, b)| {
            let p = f64::from(round_through_f16(*a)) * f64::from(*b);
            (s + p, m + p.abs())
        })
    };

    // Dense: weight rows [0, 32), [32, 64), [64, 96) read planes 0, 1, 2.
    let (rows, k, plane_rows, ldo) = (96usize, 128usize, 8usize, 100usize);
    for (name, format) in [("q8_0", Format::Q8_0), ("bf16", Format::Bf16)] {
        let w = stage(&format, rows, k, 7);
        for tokens in [1usize, 3, 8] {
            let x = rng.vec_f32(3 * plane_rows * k, -3.0, 3.0);
            let xh = half(&x);
            let prior = rng.vec_f32(tokens * ldo, -1.0, 1.0);
            let mut out = Cuda::upload(&stream, &prior).unwrap();
            dg.dense(
                &stream,
                operand(&format, &w),
                &xh,
                &mut out,
                rows,
                k,
                tokens,
                ldo,
                plane_rows,
                32,
                64,
            )
            .unwrap();
            let got = Cuda::download(&stream, &out).unwrap();
            let (mut worst, mut bound) = (0.0f64, 0.0f64);
            for t in 0..tokens {
                for r in 0..ldo {
                    if r >= rows {
                        assert_eq!(got[t * ldo + r].to_bits(), prior[t * ldo + r].to_bits());
                        continue;
                    }
                    let plane = r / 32;
                    let xr = &x[(plane * plane_rows + t) * k..][..k];
                    let (s, m) = dot(xr, &w.deq[r * k..][..k]);
                    worst = worst.max((f64::from(got[t * ldo + r]) - s).abs());
                    bound = bound.max(2.0 * k as f64 * m * 2f64.powi(-24) + 1e-6);
                }
            }
            println!(
                "decode dense {name} tokens {tokens}: max_abs {worst:.3e} (bound {bound:.3e})"
            );
            assert!(
                worst <= bound,
                "decode dense {name}: {worst} exceeds {bound}"
            );
        }
    }

    // Experts: three tokens routed to two experts each, out of five.
    let (stack, n, ff, topk, tokens) = (5usize, 128usize, 64usize, 2usize, 3usize);
    let pairs = tokens * topk;
    let ids: Vec<i32> = vec![4, 0, 2, 2, 1, 4];
    let factors: Vec<f32> = (0..stack).map(|e| 0.2 + e as f32 * 0.17).collect();
    let pair_w: Vec<f32> = (0..pairs).map(|p| 0.5 + p as f32 * 0.4).collect();
    let (d_ids, d_factors, d_pair_w) = (
        Cuda::upload(&stream, &ids).unwrap(),
        Cuda::upload(&stream, &factors).unwrap(),
        Cuda::upload(&stream, &pair_w).unwrap(),
    );
    let (beta, lb) = (4.0f32, 25.0f32);
    for (name, format) in [
        ("q8_0", Format::Q8_0),
        ("bf16", Format::Bf16),
        ("nvfp4", Format::Nvfp4),
    ] {
        let nv = matches!(format, Format::Nvfp4);
        let mut gate_up = stage(&format, stack * 2 * ff, n, 11);
        let mut down = stage(&format, stack * n, ff, 13);
        // The decode GEMM reads NVFP4 experts tile-major, each projection
        // under its own pairing.
        if nv {
            for (staged, rows, k, partner) in [(&mut gate_up, 2 * ff, n, ff), (&mut down, n, ff, 8)]
            {
                let stored = Cuda::download(&stream, staged.bytes.as_ref().unwrap()).unwrap();
                let per = rows * k / 64 * 36;
                let mut packed = vec![0u8; stored.len()];
                for (src, dst) in stored.chunks_exact(per).zip(packed.chunks_exact_mut(per)) {
                    nv4_tile_major(src, dst, rows, k, partner);
                }
                staged.bytes = Some(Cuda::upload(&stream, &packed).unwrap());
                staged.partner = partner;
            }
        }
        let scale_of = |e: usize| if nv { f64::from(factors[e]) } else { 1.0 };
        // Small activations keep the gates off SiTU's flat ends.
        let x = rng.vec_f32(tokens * n, -0.3, 0.3);
        let xh = half(&if nv { byte_order(&x) } else { x.clone() });
        let mut hidden = Cuda::alloc_zeros::<u16>(&stream, pairs * ff).unwrap();
        dg.gate_up(
            &stream,
            operand(&format, &gate_up),
            stack,
            &d_ids,
            nv.then_some(&d_factors),
            &xh,
            &mut hidden,
            2 * ff,
            n,
            pairs,
            topk,
            nv,
            beta,
            lb,
        )
        .unwrap();
        let got: Vec<f32> = Cuda::download(&stream, &hidden)
            .unwrap()
            .iter()
            .map(|h| half::f16::from_bits(*h).to_f32())
            .collect();
        let mut want_hidden = vec![0.0f32; pairs * ff];
        let mut worst = 0.0f64;
        for (pair, &e) in ids.iter().enumerate() {
            let e = e as usize;
            let xr = &x[(pair / topk) * n..][..n];
            for i in 0..ff {
                let (g, _) = dot(xr, &gate_up.deq[(e * 2 * ff + i) * n..][..n]);
                let (u, _) = dot(xr, &gate_up.deq[(e * 2 * ff + ff + i) * n..][..n]);
                let v = situ(
                    g * scale_of(e),
                    u * scale_of(e),
                    f64::from(beta),
                    f64::from(lb),
                );
                want_hidden[pair * ff + i] = v as f32;
                let at = if nv {
                    (i & !15) + ((i & 7) << 1) + ((i & 15) >> 3)
                } else {
                    i
                };
                let err = (f64::from(got[pair * ff + at]) - v).abs() / v.abs().max(1e-2);
                worst = worst.max(err);
            }
        }
        println!("decode gate/up {name}: worst relative error {worst:.3e}");
        // binary16 output: half an ulp is 2^-11 relative, plus the fp32
        // sums' own error through SiTU's slope.
        assert!(worst < 2e-3, "decode gate/up {name}: {worst}");

        // Down, from the oracle's hidden values so the two are separable.
        let hh = half(&if nv {
            byte_order(&want_hidden)
        } else {
            want_hidden.clone()
        });
        let mut out = Cuda::alloc_zeros::<f32>(&stream, pairs * n).unwrap();
        dg.down(
            &stream,
            operand(&format, &down),
            stack,
            &d_ids,
            nv.then_some(&d_factors),
            &hh,
            &d_pair_w,
            &mut out,
            n,
            ff,
            pairs,
        )
        .unwrap();
        let got = Cuda::download(&stream, &out).unwrap();
        let (mut worst, mut bound) = (0.0f64, 0.0f64);
        for (pair, &e) in ids.iter().enumerate() {
            let e = e as usize;
            let f = scale_of(e) * f64::from(pair_w[pair]);
            for r in 0..n {
                let (s, m) = dot(
                    &want_hidden[pair * ff..][..ff],
                    &down.deq[(e * n + r) * ff..][..ff],
                );
                worst = worst.max((f64::from(got[pair * n + r]) - s * f).abs());
                bound = bound.max(2.0 * ff as f64 * m * f * 2f64.powi(-24) + 1e-6);
            }
        }
        println!("decode down {name}: max_abs {worst:.3e} (bound {bound:.3e})");
        assert!(
            worst <= bound,
            "decode down {name}: {worst} exceeds {bound}"
        );
    }
}

/// Q8_0 in records is the same matrix in another order of memory: both
/// GEMMs must give what they give for it row-major, bit for bit, at every
/// plan, with rows that end inside a tile and with a prior to add to.
#[test]
fn q8_0_in_records_contracts_as_it_does_row_major() {
    use llmcuda_cuda::kernels::hgemm::{Q8_RECORDS, q8_records};
    use llmcuda_cuda::kernels::inkling::DecodeGemm;

    if !Q8_RECORDS {
        println!("SKIPPED: this backend has no kernels for Q8_0 in records");
        return;
    }
    let Some(ctx) = device() else { return };
    let stream = Cuda::default_stream(&ctx);
    let hg = HgemmKernels::new(&ctx).unwrap();
    let dg = DecodeGemm::new(&ctx).unwrap();
    let mut rng = Xorshift64Star::new(0x7ec0);

    let split = |bytes: &[u8]| -> (Vec<i8>, Vec<u16>) {
        let mut q = Vec::new();
        let mut scales = Vec::new();
        for block in bytes.as_chunks::<34>().0 {
            scales.push(u16::from_le_bytes([block[0], block[1]]));
            q.extend(block[2..].iter().map(|b| *b as i8));
        }
        (q, scales)
    };

    // The prefill GEMM: rows of whole tiles and not, both blocks, split and
    // whole, overwriting and accumulating.
    for (tokens, rows, k) in [(200usize, 304usize, 256usize), (130, 90, 512), (64, 16, 64)] {
        let (bytes, _) = q8_0_weights(rows, k, 41 + rows as u64);
        let (q, scales) = split(&bytes);
        let (rq, rs) = q8_records(&q, &scales, rows, k);
        let (dq, ds) = (
            Cuda::upload(&stream, &q).unwrap(),
            Cuda::upload(&stream, &scales).unwrap(),
        );
        let (drq, drs) = (
            Cuda::upload(&stream, &rq).unwrap(),
            Cuda::upload(&stream, &rs).unwrap(),
        );
        let x = rng.vec_f32(tokens * k, -3.0, 3.0);
        let xd = Cuda::upload(&stream, &x).unwrap();
        let mut xh = Cuda::alloc_zeros::<u16>(&stream, tokens * k).unwrap();
        hg.to_half(&stream, &xd, &mut xh, tokens * k).unwrap();
        let ldo = rows + 2;
        let prior = rng.vec_f32(tokens * ldo, -1.0, 1.0);
        for wide in [false, true] {
            for splits in [1usize, 2] {
                if splits > 1 && !(k / 32).is_multiple_of(8) {
                    continue;
                }
                for accumulate in [false, true] {
                    let plan = HgemmPlan { wide, splits };
                    let run = |w: HalfWeight<'_>| {
                        let mut out = Cuda::upload(&stream, &prior).unwrap();
                        let mut workspace =
                            Cuda::alloc_zeros::<f32>(&stream, splits * tokens * rows).unwrap();
                        hg.gemm_with_plan(
                            &stream,
                            w,
                            &xh,
                            &mut out,
                            Some(&mut workspace),
                            tokens,
                            rows,
                            k,
                            ldo,
                            accumulate,
                            plan,
                        )
                        .unwrap();
                        Cuda::download(&stream, &out).unwrap()
                    };
                    let want = run(HalfWeight::Q8_0 {
                        q: &dq,
                        scales: &ds,
                    });
                    let got = run(HalfWeight::Q8Records {
                        q: &drq,
                        scales: &drs,
                    });
                    let differing = want
                        .iter()
                        .zip(&got)
                        .filter(|(a, b)| a.to_bits() != b.to_bits())
                        .count();
                    assert_eq!(
                        differing, 0,
                        "prefill {tokens} x {rows} x {k}, wide {wide}, {splits} splits, \
                         accumulate {accumulate}: {differing} outputs differ"
                    );
                    assert!(want.iter().any(|v| *v != 0.0));
                }
            }
        }
        // And the plan the launcher picks for it.
        let mut out = Cuda::alloc_zeros::<f32>(&stream, tokens * rows).unwrap();
        hg.gemm(
            &stream,
            HalfWeight::Q8Records {
                q: &drq,
                scales: &drs,
            },
            &xh,
            &mut out,
            None,
            tokens,
            rows,
            k,
            rows,
            false,
        )
        .unwrap();
        let mut want = Cuda::alloc_zeros::<f32>(&stream, tokens * rows).unwrap();
        hg.gemm_with_plan(
            &stream,
            HalfWeight::Q8_0 {
                q: &dq,
                scales: &ds,
            },
            &xh,
            &mut want,
            None,
            tokens,
            rows,
            k,
            rows,
            false,
            HgemmPlan {
                wide: false,
                splits: 1,
            },
        )
        .unwrap();
        let (got, want) = (
            Cuda::download(&stream, &out).unwrap(),
            Cuda::download(&stream, &want).unwrap(),
        );
        assert!(
            got.iter()
                .zip(&want)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "prefill {tokens} x {rows} x {k}: the launcher's own plan differs"
        );
    }

    // The decode GEMM's dense entry: three planes, one to eight tokens.
    let (rows, k, plane_rows, ldo) = (96usize, 192usize, 8usize, 100usize);
    let (bytes, _) = q8_0_weights(rows, k, 43);
    let (q, scales) = split(&bytes);
    let (rq, rs) = q8_records(&q, &scales, rows, k);
    let (dq, ds) = (
        Cuda::upload(&stream, &q).unwrap(),
        Cuda::upload(&stream, &scales).unwrap(),
    );
    let (drq, drs) = (
        Cuda::upload(&stream, &rq).unwrap(),
        Cuda::upload(&stream, &rs).unwrap(),
    );
    for tokens in [1usize, 3, 8] {
        let x = rng.vec_f32(3 * plane_rows * k, -3.0, 3.0);
        let xd = Cuda::upload(&stream, &x).unwrap();
        let mut xh = Cuda::alloc_zeros::<u16>(&stream, x.len()).unwrap();
        hg.to_half(&stream, &xd, &mut xh, x.len()).unwrap();
        let prior = rng.vec_f32(tokens * ldo, -1.0, 1.0);
        let run = |w: HalfWeight<'_>| {
            let mut out = Cuda::upload(&stream, &prior).unwrap();
            dg.dense(
                &stream, w, &xh, &mut out, rows, k, tokens, ldo, plane_rows, 32, 64,
            )
            .unwrap();
            Cuda::download(&stream, &out).unwrap()
        };
        let want = run(HalfWeight::Q8_0 {
            q: &dq,
            scales: &ds,
        });
        let got = run(HalfWeight::Q8Records {
            q: &drq,
            scales: &drs,
        });
        assert!(
            got.iter()
                .zip(&want)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "decode dense, {tokens} tokens: records differ from row-major"
        );
        assert!(want.iter().any(|v| *v != 0.0));
    }
}

#[test]
fn the_bf16_exponent_keeps_the_max_under_fp16s_top_binade() {
    let enc = |v: f32| ((v.to_bits() >> 16) as u16).to_le_bytes();
    let bytes: Vec<u8> = [0.3203f32, -0.01, 1e-9]
        .iter()
        .flat_map(|&v| enc(v))
        .collect();
    // 0.32 is in [2^-2, 2^-1): scaled by 2^16 it lands in [2^14, 2^15).
    assert_eq!(bf16_half_exponent(&bytes), 16);
    assert_eq!(bf16_half_exponent(&[0, 0, 0, 0]), 0);
}

fn k_quant_weights(kind: u8, rows: usize, k: usize, seed: u64) -> (Vec<u8>, Vec<f32>) {
    use llmcuda_kernels::quant::{QK_K, quantize_q4_k, quantize_q5_k, quantize_q6_k};
    let mut rng = Xorshift64Star::new(seed);
    let mut bytes = Vec::new();
    let mut staged = Vec::with_capacity(rows * k);
    for r in 0..rows {
        for _ in 0..k / QK_K {
            let scale = 0.02 + (r % 7) as f32 * 0.04;
            let mut block = [0.0f32; QK_K];
            for v in &mut block {
                *v = rng.next_f32_range(-scale, scale);
            }
            match kind {
                6 => {
                    let b = quantize_q6_k(&block);
                    let raw = b.to_bytes();
                    bytes.extend_from_slice(&raw);
                    let d = b.d.to_f32();
                    for half in 0..2 {
                        let ql = &raw[half * 64..];
                        let qh = &raw[128 + half * 32..];
                        let sc = &raw[192 + half * 8..];
                        for grp in 0..4 {
                            for l in 0..32 {
                                let lo_byte = ql[(grp & 1) * 32 + l];
                                let lo = if grp < 2 { lo_byte & 0xF } else { lo_byte >> 4 };
                                let hi = (qh[l] >> (2 * grp)) & 3;
                                let code = i32::from(lo | (hi << 4)) - 32;
                                let s = sc[grp * 2 + (l >> 4)] as i8;
                                let step = round_through_f16(d * f32::from(s));
                                staged.push(round_through_f16((code as f32) * step));
                            }
                        }
                    }
                }
                5 | 4 => {
                    let raw: Vec<u8> = if kind == 5 {
                        quantize_q5_k(&block).to_bytes().to_vec()
                    } else {
                        quantize_q4_k(&block).to_bytes().to_vec()
                    };
                    bytes.extend_from_slice(&raw);
                    let d = half::f16::from_le_bytes([raw[0], raw[1]]).to_f32();
                    let dmin = half::f16::from_le_bytes([raw[2], raw[3]]).to_f32();
                    let scales = &raw[4..16];
                    let qs = if kind == 5 { &raw[48..] } else { &raw[16..] };
                    let qh = &raw[16..48];
                    for g in 0..4 {
                        for sub in 0..2 {
                            let js = g * 2 + sub;
                            let (sc, mn) = if js < 4 {
                                (scales[js] & 63, scales[js + 4] & 63)
                            } else {
                                (
                                    (scales[js + 4] & 0xF) | ((scales[js - 4] >> 6) << 4),
                                    (scales[js + 4] >> 4) | ((scales[js] >> 6) << 4),
                                )
                            };
                            let d1 = round_through_f16(d * f32::from(sc));
                            let neg_m1 = round_through_f16(-(dmin * f32::from(mn)));
                            for l in 0..32 {
                                let b = qs[g * 32 + l];
                                let mut code = if sub == 0 { b & 0xF } else { b >> 4 };
                                if kind == 5 {
                                    code |= ((qh[l] >> js) & 1) << 4;
                                }
                                // `fma.rn.f16`: single rounding of `code * d1 + neg_m1`.
                                staged
                                    .push(round_through_f16((f32::from(code)).mul_add(d1, neg_m1)));
                            }
                        }
                    }
                }
                8 => {
                    // The file's layout; the staged values are the CPU
                    // reference's (`quant::half_row_iq4_xs`).
                    let raw = llmcuda_kernels::quant::quantize_iq4_xs(&block);
                    bytes.extend_from_slice(&raw);
                    staged.extend(llmcuda_kernels::quant::half_row_iq4_xs(&raw).unwrap());
                }
                _ => unreachable!(),
            }
        }
    }
    (bytes, staged)
}

#[test]
fn k_quant_half_gemm_matches_its_rounding_contract() {
    if !llmcuda_cuda::kernels::hgemm::K_QUANTS {
        println!("SKIPPED: K_QUANTS is false on this backend");
        return;
    }
    let Some(ctx) = device() else { return };
    let stream = Cuda::default_stream(&ctx);
    let hg = HgemmKernels::new(&ctx).expect("fp16 GEMM kernels compile");
    // Odd and even superblock counts (256, 768, 1280, 2048) exercise both 0
    // and 2 mod 4 addresses on 210-byte Q6_K superblocks.
    let shapes = [
        (1, 8, 256, 8, false),
        (1, 1, 256, 2, true),
        (37, 130, 768, 130, false),
        (129, 257, 512, 260, true),
        (300, 513, 2048, 514, false),
    ];
    let split_shapes = [
        (37, 130, 1280, 130, false),
        (129, 258, 1024, 260, true),
        (300, 512, 2048, 512, false),
    ];
    let mut seed = 901u64;
    for (kind, name) in [(6u8, "q6_k"), (5, "q5_k"), (4, "q4_k"), (8, "iq4_xs")] {
        for wide in [false, true] {
            for (splits, list) in [
                (1usize, &shapes[..]),
                (2, &split_shapes[..]),
                (3, &split_shapes[..]),
            ] {
                let plan = HgemmPlan { wide, splits };
                for &(tokens, rows, k, ldo, accumulate) in list {
                    let mut rng = Xorshift64Star::new(seed ^ 0x5eed);
                    let x = rng.vec_f32(tokens * k, -3.0, 3.0);
                    let prior = rng.vec_f32(tokens * ldo, -1.0, 1.0);
                    let xd = Cuda::upload(&stream, &x).unwrap();
                    let mut xh = Cuda::alloc_zeros::<u16>(&stream, tokens * k).unwrap();
                    hg.to_half(&stream, &xd, &mut xh, tokens * k).unwrap();
                    let mut out = Cuda::upload(&stream, &prior).unwrap();
                    let mut workspace =
                        Cuda::alloc_zeros::<f32>(&stream, (splits * tokens * rows).max(1)).unwrap();
                    let (mut bytes, deq) = k_quant_weights(kind, rows, k, seed);
                    if kind == 8 {
                        iq4xs_sequential(&mut bytes);
                    }
                    let dev = Cuda::upload(&stream, &bytes).unwrap();
                    let w = match kind {
                        6 => HalfWeight::Q6K { bytes: &dev },
                        5 => HalfWeight::Q5K { bytes: &dev },
                        4 => HalfWeight::Q4K { bytes: &dev },
                        8 => HalfWeight::Iq4Xs { bytes: &dev },
                        _ => unreachable!(),
                    };
                    hg.gemm_with_plan(
                        &stream,
                        w,
                        &xh,
                        &mut out,
                        Some(&mut workspace),
                        tokens,
                        rows,
                        k,
                        ldo,
                        accumulate,
                        plan,
                    )
                    .unwrap();
                    let got = Cuda::download(&stream, &out).unwrap();
                    let mut magnitude = 0.0f64;
                    let mut worst = 0.0f64;
                    for t in 0..tokens {
                        for c in rows..ldo {
                            assert_eq!(got[t * ldo + c].to_bits(), prior[t * ldo + c].to_bits());
                        }
                        for r in 0..rows {
                            let mut s = 0.0f64;
                            let mut m = 0.0f64;
                            for i in 0..k {
                                let p = f64::from(round_through_f16(x[t * k + i]))
                                    * f64::from(deq[r * k + i]);
                                s += p;
                                m += p.abs();
                            }
                            magnitude = magnitude.max(m);
                            let base = if accumulate {
                                f64::from(prior[t * ldo + r])
                            } else {
                                0.0
                            };
                            let want = (base + s) as f32;
                            let g = got[t * ldo + r];
                            assert!(g.is_finite());
                            worst = worst.max((f64::from(g) - f64::from(want)).abs());
                        }
                    }
                    let bound = 2.0 * (k as f64) * magnitude * 2f64.powi(-24) + 1e-6;
                    println!(
                        "{name} {plan:?} tokens {tokens:4} rows {rows:5} k {k:5} ldo {ldo:5} acc \
                         {accumulate:5}: max_abs {worst:.3e} (bound {bound:.3e})"
                    );
                    assert!(
                        worst <= bound,
                        "{name} {plan:?}: max_abs {worst} exceeds {bound}"
                    );
                    seed += 1;
                }
            }
        }
    }
}
