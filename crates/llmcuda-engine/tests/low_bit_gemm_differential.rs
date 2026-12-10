//! The tensor-core GEMMs over IQ2_S and Q2_0 expert stacks against a scalar
//! oracle that rounds where the kernels round.
//!
//! Both formats reach the kernels tile-major (`iq2s_tile_major`,
//! `q2_0_tile_major`) and become sixteen int8 codes and one fp16 scale a
//! thread, staged as Q8_0 is. The contract is `sum_k half(x) * half(w)` in
//! fp32, where `half(w)` is `quant::half_row_iq2_s` for IQ2_S (the sub-block
//! step rounded to binary16, then the product with the code rounded again)
//! and the stored value itself for Q2_0. The oracle multiplies exactly those
//! operands in f64, so the tolerance absorbs the order of the fp32 sum and
//! nothing else.
//!
//! Covered: the grouped prefill launch under both tile pairings and both
//! block widths, with per-expert scales and unowned tiles; the decode
//! gate/up launch (pairing `rows / 2`, SiTU epilogue) and the decode down
//! launch (pairing 8, router weights). The weight bytes are random, so every
//! codebook index, sign pattern and scale nibble occurs.
//!
//! SKIPS — reporting that it skipped — without a driver or a supported device.

use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaSlice, CudaStream};
use llmcuda_cuda::device::{DeviceInfo, driver_available};
use llmcuda_cuda::kernels::hgemm::{
    HalfWeight, HgemmKernels, IQ2S_BLOCK_BYTES, Q2_0_BLOCK_BYTES, iq2s_tile_major, nv4_tiles_fit,
    q2_0_tile_major,
};
use llmcuda_cuda::kernels::inkling::DecodeGemm;
use llmcuda_kernels::f16::round_through_f16;
use llmcuda_kernels::iq2s_grid::IQ2S_GRID;
use llmcuda_kernels::quant;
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

#[derive(Clone, Copy, PartialEq)]
enum Format {
    Iq2S,
    Q2,
}

impl Format {
    fn name(self) -> &'static str {
        match self {
            Format::Iq2S => "iq2_s",
            Format::Q2 => "q2_0",
        }
    }

    /// Bytes of `rows x k` weights.
    fn bytes(self, rows: usize, k: usize) -> usize {
        match self {
            Format::Iq2S => rows * k / 256 * IQ2S_BLOCK_BYTES,
            Format::Q2 => rows * k / 64 * Q2_0_BLOCK_BYTES,
        }
    }
}

/// Random stored bytes for `rows x k` weights with block scales that keep
/// every value an fp16 normal, and the values the kernels stage for them.
fn weights(format: Format, rows: usize, k: usize, seed: u64) -> (Vec<u8>, Vec<f32>) {
    let mut rng = Xorshift64Star::new(seed);
    let mut bytes: Vec<u8> = (0..format.bytes(rows, k))
        .map(|_| (rng.next_f32_range(0.0, 1.0) * 255.99) as u8)
        .collect();
    let block = match format {
        Format::Iq2S => IQ2S_BLOCK_BYTES,
        Format::Q2 => Q2_0_BLOCK_BYTES,
    };
    for (i, b) in bytes.chunks_exact_mut(block).enumerate() {
        let magnitude = rng.next_f32_range(0.002, 0.02);
        let d = if i % 3 == 0 { -magnitude } else { magnitude };
        b[..2].copy_from_slice(&half::f16::from_f32(d).to_bits().to_le_bytes());
    }
    let staged = match format {
        Format::Iq2S => quant::half_row_iq2_s(&bytes).unwrap(),
        Format::Q2 => quant::dequantize_row_q2_0(&bytes).unwrap(),
    };
    assert!(staged.iter().all(|v| round_through_f16(*v) == *v));
    (bytes, staged)
}

/// A stack as stored, repacked tile-major for `partner` and uploaded.
fn tile_major(
    stream: &Arc<CudaStream>,
    format: Format,
    stored: &[u8],
    rows: usize,
    k: usize,
    partner: usize,
) -> CudaSlice<u8> {
    assert!(nv4_tiles_fit(rows, partner));
    let per = format.bytes(rows, k);
    let mut packed = vec![0u8; stored.len()];
    for (src, dst) in stored.chunks_exact(per).zip(packed.chunks_exact_mut(per)) {
        match format {
            Format::Iq2S => iq2s_tile_major(src, dst, rows, k, partner),
            Format::Q2 => q2_0_tile_major(src, dst, rows, k, partner),
        }
    }
    Cuda::upload(stream, &packed).unwrap()
}

fn operand<'a>(
    format: Format,
    bytes: &'a CudaSlice<u8>,
    grid: &'a CudaSlice<u64>,
    partner: usize,
) -> HalfWeight<'a> {
    match format {
        Format::Iq2S => HalfWeight::Iq2S {
            bytes,
            grid,
            scale: 1.0,
            partner,
        },
        Format::Q2 => HalfWeight::Q2_0 {
            bytes,
            scale: 1.0,
            partner,
        },
    }
}

/// `sum half(a) * b` and the sum of the products' magnitudes, in f64.
fn dot(a: &[f32], b: &[f32]) -> (f64, f64) {
    let (mut s, mut m) = (0.0f64, 0.0f64);
    for (a, b) in a.iter().zip(b) {
        let p = f64::from(round_through_f16(*a)) * f64::from(*b);
        s += p;
        m += p.abs();
    }
    (s, m)
}

#[test]
fn tile_major_repacks_are_permutations() {
    for (format, rows, k) in [(Format::Iq2S, 32usize, 512usize), (Format::Q2, 32, 128)] {
        let (stored, _) = weights(format, rows, k, 5);
        for partner in [8, rows / 2] {
            let mut packed = vec![0u8; stored.len()];
            match format {
                Format::Iq2S => iq2s_tile_major(&stored, &mut packed, rows, k, partner),
                Format::Q2 => q2_0_tile_major(&stored, &mut packed, rows, k, partner),
            }
            // Q2_0 moves whole bytes; IQ2_S splits its scale and high-bit
            // bytes into nibbles, so count set bits there.
            let ones = |b: &[u8]| b.iter().map(|v| v.count_ones() as usize).sum::<usize>();
            assert_eq!(ones(&stored), ones(&packed), "{} {partner}", format.name());
            if format == Format::Q2 {
                let (mut a, mut b) = (stored.clone(), packed.clone());
                a.sort_unstable();
                b.sort_unstable();
                assert_eq!(a, b);
            }
        }
    }
}

/// The grouped prefill launch: each 128-token tile against the expert its
/// owner names, times that expert's scale; unowned tiles untouched.
#[test]
fn grouped_gemm_contracts_low_bit_stacks_with_their_owners() {
    let Some(ctx) = device() else { return };
    let stream = Cuda::default_stream(&ctx);
    let hg = HgemmKernels::new(&ctx).expect("fp16 GEMM kernels compile");
    let grid = Cuda::upload(&stream, &IQ2S_GRID[..]).unwrap();
    let (stack, rows, k) = (5usize, 288usize, 512usize);
    let owners: Vec<i32> = vec![3, -1, 0, 4, 3, -1, 1];
    let tokens = owners.len() * 128;
    let factors: Vec<f32> = (0..stack).map(|e| 0.25 + e as f32 * 0.31).collect();
    let d_owners = Cuda::upload(&stream, &owners).unwrap();
    let d_factors = Cuda::upload(&stream, &factors).unwrap();
    let mut rng = Xorshift64Star::new(0x10b1);
    let x = rng.vec_f32(tokens * k, -3.0, 3.0);
    let xd = Cuda::upload(&stream, &x).unwrap();
    let mut xh = Cuda::alloc_zeros::<u16>(&stream, tokens * k).unwrap();
    hg.to_half(&stream, &xd, &mut xh, tokens * k).unwrap();
    for format in [Format::Iq2S, Format::Q2] {
        let (stored, deq) = weights(format, stack * rows, k, 77);
        for partner in [8, rows / 2] {
            let dev = tile_major(&stream, format, &stored, rows, k, partner);
            for wide in [false, true] {
                let prior = rng.vec_f32(tokens * rows, -1.0, 1.0);
                let mut out = Cuda::upload(&stream, &prior).unwrap();
                hg.gemm_grouped(
                    &stream,
                    operand(format, &dev, &grid, partner),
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
                let got = Cuda::download(&stream, &out).unwrap();
                let (mut worst, mut bound) = (0.0f64, 0.0f64);
                for (tile, &owner) in owners.iter().enumerate() {
                    for t in tile * 128..(tile + 1) * 128 {
                        for r in 0..rows {
                            let g = got[t * rows + r];
                            if owner < 0 {
                                assert_eq!(g.to_bits(), prior[t * rows + r].to_bits());
                                continue;
                            }
                            let e = owner as usize;
                            let f = f64::from(factors[e]);
                            let (s, m) = dot(&x[t * k..][..k], &deq[(e * rows + r) * k..][..k]);
                            worst = worst.max((f64::from(g) - s * f).abs());
                            bound = bound.max(2.0 * k as f64 * m * f * 2f64.powi(-24) + 1e-6);
                        }
                    }
                }
                println!(
                    "grouped {} partner {partner} wide {wide}: max_abs {worst:.3e} (bound {bound:.3e})",
                    format.name()
                );
                assert!(
                    worst <= bound,
                    "grouped {}: max_abs {worst} exceeds {bound}",
                    format.name()
                );
            }
        }
    }
}

/// The packed grouped launch, as the engine's experts make it: every tile
/// size a backend has, both block widths, tiles full, part filled and
/// unowned. 288 rows are a block of 256 and one of 32, so the wide block's
/// last waves hold no row at all.
#[test]
fn packed_grouped_gemm_contracts_low_bit_stacks_at_every_tile() {
    let Some(ctx) = device() else { return };
    let stream = Cuda::default_stream(&ctx);
    let hg = HgemmKernels::new(&ctx).expect("fp16 GEMM kernels compile");
    let grid = Cuda::upload(&stream, &IQ2S_GRID[..]).unwrap();
    let (stack, rows, k) = (5usize, 288usize, 512usize);
    let owners: Vec<i32> = vec![3, -1, 0, 4, 3, -1, 1, 2];
    const EMPTY: i32 = i32::MAX;
    let factors: Vec<f32> = (0..stack).map(|e| 0.25 + e as f32 * 0.31).collect();
    let d_owners = Cuda::upload(&stream, &owners).unwrap();
    let d_factors = Cuda::upload(&stream, &factors).unwrap();
    for &tile in llmcuda_cuda::kernels::hgemm::GROUPED_TILES {
        let filled = [tile, 0, 5, tile / 2, tile / 2 + 1, 0, 1, tile - 1];
        let tokens = owners.len() * tile;
        let slots: Vec<i32> = (0..tokens)
            .map(|m| {
                if m % tile < filled[m / tile] {
                    m as i32
                } else {
                    EMPTY
                }
            })
            .collect();
        let d_slots = Cuda::upload(&stream, &slots).unwrap();
        let mut rng = Xorshift64Star::new(0x5107 + tile as u64);
        let x = rng.vec_f32(tokens * k, -3.0, 3.0);
        let xd = Cuda::upload(&stream, &x).unwrap();
        let mut xh = Cuda::alloc_zeros::<u16>(&stream, tokens * k).unwrap();
        hg.to_half(&stream, &xd, &mut xh, tokens * k).unwrap();
        for format in [Format::Iq2S, Format::Q2] {
            let (stored, deq) = weights(format, stack * rows, k, 131);
            let partner = rows / 2;
            let dev = tile_major(&stream, format, &stored, rows, k, partner);
            for wide in [false, true] {
                let prior = rng.vec_f32(tokens * rows, -1.0, 1.0);
                let mut out = Cuda::upload(&stream, &prior).unwrap();
                hg.gemm_grouped_packed(
                    &stream,
                    operand(format, &dev, &grid, partner),
                    stack,
                    &d_owners,
                    &d_slots,
                    EMPTY,
                    Some(&d_factors),
                    &xh,
                    &mut out,
                    rows,
                    k,
                    wide,
                )
                .unwrap();
                let got = Cuda::download(&stream, &out).unwrap();
                let (mut worst, mut bound) = (0.0f64, 0.0f64);
                for t in 0..tokens {
                    let owner = owners[t / tile];
                    for r in 0..rows {
                        let g = got[t * rows + r];
                        if owner < 0 {
                            assert_eq!(
                                g.to_bits(),
                                prior[t * rows + r].to_bits(),
                                "slot {t} of a tile nobody owns was written (tile {tile}, wide {wide})"
                            );
                            continue;
                        }
                        // An empty slot's row is the backend's to write or leave.
                        if slots[t] == EMPTY {
                            continue;
                        }
                        let e = owner as usize;
                        let f = f64::from(factors[e]);
                        let (s, m) = dot(&x[t * k..][..k], &deq[(e * rows + r) * k..][..k]);
                        worst = worst.max((f64::from(g) - s * f).abs());
                        bound = bound.max(2.0 * k as f64 * m * f * 2f64.powi(-24) + 1e-6);
                    }
                }
                println!(
                    "packed {} tile {tile} wide {wide}: max_abs {worst:.3e} (bound {bound:.3e})",
                    format.name()
                );
                assert!(
                    worst <= bound,
                    "packed {} tile {tile} wide {wide}: max_abs {worst} exceeds {bound}",
                    format.name()
                );
            }
        }
    }
}

fn situ(gate: f64, up: f64, beta: f64, lb: f64) -> f64 {
    beta * (gate / beta).tanh() / (1.0 + (-gate).exp()) * lb * (up / lb).tanh()
}

/// The decode launches: gate/up with SiTU and down with router weights.
#[test]
fn decode_gemm_contracts_low_bit_stacks() {
    let Some(ctx) = device() else { return };
    let stream = Cuda::default_stream(&ctx);
    let hg = HgemmKernels::new(&ctx).expect("fp16 GEMM kernels compile");
    let dg = DecodeGemm::new(&ctx).expect("decode GEMM compiles");
    let grid = Cuda::upload(&stream, &IQ2S_GRID[..]).unwrap();
    let mut rng = Xorshift64Star::new(0xdec0de);
    let half = |x: &[f32]| {
        let d = Cuda::upload(&stream, x).unwrap();
        let mut h = Cuda::alloc_zeros::<u16>(&stream, x.len()).unwrap();
        hg.to_half(&stream, &d, &mut h, x.len()).unwrap();
        h
    };
    // `ff` hidden units of `n` inputs; both a multiple of 256 so either
    // format serves either projection. How many 64-element chunks of the
    // contraction a warp gets is the backend's choice, and a kernel may
    // take a warp's chunks several at a time with the rest one by one: the
    // two geometries give a warp runs of 2, 4, 6 and 14 chunks on one
    // backend and of 3, 4 and 5 on the other.
    for (stack, n, ff) in [(6usize, 768usize, 256usize), (3, 1792, 1792)] {
        let (topk, tokens) = (3usize, 5usize);
        let pairs = tokens * topk;
        let ids: Vec<i32> = (0..pairs).map(|p| ((p * 5 + 1) % stack) as i32).collect();
        let factors: Vec<f32> = (0..stack).map(|e| 0.6 + e as f32 * 0.17).collect();
        let pair_w: Vec<f32> = (0..pairs).map(|p| 0.1 + p as f32 * 0.05).collect();
        let (d_ids, d_factors, d_pair_w) = (
            Cuda::upload(&stream, &ids).unwrap(),
            Cuda::upload(&stream, &factors).unwrap(),
            Cuda::upload(&stream, &pair_w).unwrap(),
        );
        let (beta, lb) = (4.0f32, 25.0f32);
        for format in [Format::Iq2S, Format::Q2] {
            let name = format.name();
            let (gu_stored, gu) = weights(format, stack * 2 * ff, n, 11);
            let (down_stored, down) = weights(format, stack * n, ff, 13);
            let gu_dev = tile_major(&stream, format, &gu_stored, 2 * ff, n, ff);
            let down_dev = tile_major(&stream, format, &down_stored, n, ff, 8);
            // Small activations keep the gates off SiTU's flat ends.
            let x = rng.vec_f32(tokens * n, -0.3, 0.3);
            let xh = half(&x);
            let mut hidden = Cuda::alloc_zeros::<u16>(&stream, pairs * ff).unwrap();
            dg.gate_up(
                &stream,
                operand(format, &gu_dev, &grid, ff),
                stack,
                &d_ids,
                Some(&d_factors),
                &xh,
                &mut hidden,
                2 * ff,
                n,
                pairs,
                topk,
                false,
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
                let f = f64::from(factors[e]);
                let xr = &x[(pair / topk) * n..][..n];
                for i in 0..ff {
                    let (g, _) = dot(xr, &gu[(e * 2 * ff + i) * n..][..n]);
                    let (u, _) = dot(xr, &gu[(e * 2 * ff + ff + i) * n..][..n]);
                    let v = situ(g * f, u * f, f64::from(beta), f64::from(lb));
                    want_hidden[pair * ff + i] = v as f32;
                    let err = (f64::from(got[pair * ff + i]) - v).abs() / v.abs().max(1e-2);
                    worst = worst.max(err);
                }
            }
            println!("decode gate/up {name}: worst relative error {worst:.3e}");
            // binary16 output: half an ulp is 2^-11 relative, plus the fp32
            // sums' own error through SiTU's slope.
            assert!(worst < 2e-3, "decode gate/up {name}: {worst}");

            // Down, from the oracle's hidden values so the two are separable.
            let hh = half(&want_hidden);
            let mut out = Cuda::alloc_zeros::<f32>(&stream, pairs * n).unwrap();
            dg.down(
                &stream,
                operand(format, &down_dev, &grid, 8),
                stack,
                &d_ids,
                Some(&d_factors),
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
                let f = f64::from(factors[e]) * f64::from(pair_w[pair]);
                for r in 0..n {
                    let (s, m) = dot(
                        &want_hidden[pair * ff..][..ff],
                        &down[(e * n + r) * ff..][..ff],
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
}
