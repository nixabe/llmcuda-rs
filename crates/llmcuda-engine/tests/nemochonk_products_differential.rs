//! `nemochonk`'s matrix products against the CPU reference: the low-bit
//! codebook formats and Q6_K on the prefill GEMM and the decode GEMV, and the
//! decode products over Q4_K, IQ4_XS, Q8_0, bf16 and fp32.
//!
//! Skips without a device, and says so.

use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaSlice, CudaStream};
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_cuda::comm::WireOut;
use llmcuda_cuda::device::driver_available;
use llmcuda_cuda::kernels::hgemm::{HalfWeight, HgemmKernels, HgemmPlan, LowBit, iq4xs_sequential};
use llmcuda_cuda::kernels::muse::{Act22, MuseKernels, MuseWeight};
use llmcuda_cuda::kernels::nemo::{
    GEMV_MAX_ROWS, NemoKernels, NemoWeight, PLAIN_ROWS, StackRun, StackWeight, WiredRun,
};
use llmcuda_gguf::GgmlType;
use llmcuda_kernels::f16::round_through_f16;
use llmcuda_kernels::iq_grids::{IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID};
use llmcuda_kernels::iq2s_grid::IQ2S_GRID;
use llmcuda_kernels::quant::{dequantize_tensor, half_row_iq4_xs, half_row_q4_k};
use llmcuda_kernels::rng::Xorshift64Star;

fn device() -> Option<(Arc<CudaContext>, Arc<CudaStream>)> {
    if !driver_available() {
        println!("SKIPPED: no CUDA driver on this host");
        return None;
    }
    let ctx = Cuda::open(0).expect("device 0 opens");
    let stream = Cuda::default_stream(&ctx);
    Some((ctx, stream))
}

fn ggml(format: LowBit) -> GgmlType {
    match format {
        LowBit::Iq2Xxs => GgmlType::Iq2Xxs,
        LowBit::Iq2S => GgmlType::Iq2S,
        LowBit::Iq3Xxs => GgmlType::Iq3Xxs,
        LowBit::Iq3S => GgmlType::Iq3S,
        LowBit::Q6K => GgmlType::Q6K,
    }
}

/// A matrix of random superblocks, any bits of which are a valid block once
/// the scale is a sane one, and its values.
fn low_bit(format: LowBit, rows: usize, k: usize, rng: &mut Xorshift64Star) -> (Vec<u8>, Vec<f32>) {
    let mut bytes = Vec::new();
    for _ in 0..rows * k / 256 {
        let d = half::f16::from_f32(rng.next_f32_range(1e-4, 1e-2));
        let from = bytes.len();
        bytes.extend((0..format.block_bytes()).map(|_| rng.next_u64() as u8));
        bytes[from + format.scale_at()..][..2].copy_from_slice(&d.to_le_bytes());
    }
    let values = dequantize_tensor(ggml(format), &bytes).unwrap();
    (bytes, values)
}

/// `values` of a matrix `bytes` as the wide GEMM stages them, less the
/// format's power of two: rounded to binary16 once, but for Q6_K, whose step
/// is rounded before its product with the code is.
fn staged(format: LowBit, bytes: &[u8], values: &[f32]) -> Vec<f32> {
    let unit = format.unit();
    if format != LowBit::Q6K {
        let once = |&v: &f32| round_through_f16(v / unit) * unit;
        return values.iter().map(once).collect();
    }
    let step = |i: usize| {
        let block = &bytes[i / 256 * 210..][..210];
        let d = half::f16::from_le_bytes([block[208], block[209]]).to_f32();
        d * f32::from(block[192 + i % 256 / 16] as i8)
    };
    let twice = |(i, &v): (usize, &f32)| match step(i) {
        0.0 => 0.0,
        step => {
            let code = 4.0 * (v / step).round();
            round_through_f16(code * round_through_f16(16.0 * step)) * unit
        }
    };
    values.iter().enumerate().map(twice).collect()
}

fn codebooks(stream: &Arc<CudaStream>) -> CudaSlice<u64> {
    let words = LowBit::codebooks(&IQ2S_GRID, &IQ2XXS_GRID, &IQ3S_GRID, &IQ3XXS_GRID);
    Cuda::upload(stream, &words).unwrap()
}

/// Largest error against the exact product, over the sum of magnitudes that
/// bounds its rounding.
fn worst(got: &[f32], x: &[f32], w: &[f32], rows: usize, n: usize, k: usize) -> f64 {
    let mut worst = 0.0f64;
    for r in 0..rows {
        for (j, row) in w.chunks_exact(k).enumerate() {
            let (mut sum, mut size) = (0.0f64, 1e-30f64);
            for (a, b) in x[r * k..][..k].iter().zip(row) {
                let p = f64::from(*a) * f64::from(*b);
                sum += p;
                size += p.abs();
            }
            worst = worst.max((f64::from(got[r * n + j]) - sum).abs() / size);
        }
    }
    worst
}

#[test]
fn the_low_bit_gemm_matches_its_rounding_contract() {
    let Some((ctx, stream)) = device() else {
        return;
    };
    let mut hg = HgemmKernels::new(&ctx).unwrap();
    hg.enable_low_bit(&ctx).unwrap();
    let grids = codebooks(&stream);
    let mut rng = Xorshift64Star::new(41);
    for format in LowBit::ALL {
        for (tokens, n, k, wide, splits) in [
            (1, 8, 256, false, 1),
            (37, 130, 768, false, 1),
            (129, 258, 1536, true, 1),
            (200, 384, 3072, false, 3),
            (300, 512, 4096, true, 2),
        ] {
            let (bytes, values) = low_bit(format, n, k, &mut rng);
            let planes = Cuda::upload(&stream, &format.planes(&bytes, n, k)).unwrap();
            let x = rng.vec_f32(tokens * k, -3.0, 3.0);
            let xd = Cuda::upload(&stream, &x).unwrap();
            let mut xh = Cuda::alloc_zeros::<u16>(&stream, tokens * k).unwrap();
            hg.to_half(&stream, &xd, &mut xh, tokens * k).unwrap();
            let mut out = Cuda::alloc_zeros::<f32>(&stream, tokens * n).unwrap();
            let mut ws = Cuda::alloc_zeros::<f32>(&stream, splits * tokens * n).unwrap();
            let w = HalfWeight::LowBit {
                format,
                bytes: &planes,
                codebooks: &grids,
            };
            let plan = HgemmPlan { wide, splits };
            let ws = Some(&mut ws);
            hg.gemm_with_plan(&stream, w, &xh, &mut out, ws, tokens, n, k, n, false, plan)
                .unwrap();
            let got = Cuda::download(&stream, &out).unwrap();
            // Both operands in binary16; the weight's power of two is
            // outside its rounding.
            let x16: Vec<f32> = x.iter().map(|&v| round_through_f16(v)).collect();
            let w16 = staged(format, &bytes, &values);
            let error = worst(&got, &x16, &w16, tokens, n, k);
            println!("{format:?} {tokens} x {n} x {k} {plan:?}: {error:.2e}");
            assert!(error < 2e-6, "{format:?}: {error}");
        }
    }
}

#[test]
fn the_decode_products_match_the_exact_ones() {
    let Some((ctx, stream)) = device() else {
        return;
    };
    let nemo = NemoKernels::new(&ctx).unwrap();
    let muse = MuseKernels::new(&ctx).unwrap();
    let grids = codebooks(&stream);
    let mut rng = Xorshift64Star::new(43);
    // An odd count of superblocks (768) and the model's widths.
    for (n, k) in [(8, 256), (40, 768), (72, 1536), (264, 3072), (48, 12_288)] {
        for rows in 1..=GEMV_MAX_ROWS {
            let x = rng.vec_f32(rows * k, -3.0, 3.0);
            let xd = Cuda::upload(&stream, &x).unwrap();
            let mut planes = Act22::new(&stream, rows * k).unwrap();
            nemo.quantize(&stream, &xd, &mut planes, rows, k).unwrap();
            let mut y = Cuda::alloc_zeros::<f32>(&stream, rows * n).unwrap();
            let check = |name: &str, y: &CudaSlice<f32>, values: &[f32]| {
                let got = Cuda::download(&stream, y).unwrap();
                let error = worst(&got, &x, values, rows, n, k);
                println!("{name} {rows} x {n} x {k}: {error:.2e}");
                assert!(error < 1e-6, "{name} {rows} x {n} x {k}: {error}");
            };
            for format in LowBit::ALL {
                let (bytes, values) = low_bit(format, n, k, &mut rng);
                let bytes = Cuda::upload(&stream, &format.planes(&bytes, n, k)).unwrap();
                let w = NemoWeight::LowBit {
                    format,
                    bytes: &bytes,
                    codebooks: &grids,
                };
                nemo.gemv(&stream, w, &planes, &mut y, rows, n, k).unwrap();
                check(&format!("{format:?}"), &y, &values);
            }

            // As the file has it, and an odd count of superblocks too.
            let bytes = blocks(n, k, 144, 2, &mut rng);
            let values = dequantize_tensor(GgmlType::Q4K, &bytes).unwrap();
            let bytes = Cuda::upload(&stream, &bytes).unwrap();
            let w = MuseWeight::Q4K(&bytes);
            muse.gemv(&stream, w, &planes, &mut y, rows, n, k).unwrap();
            // Its minimums' sum is of its codes' size, and cancels with it.
            let got = Cuda::download(&stream, &y).unwrap();
            let error = worst(&got, &x, &values, rows, n, k);
            println!("Q4_K {rows} x {n} x {k}: {error:.2e}");
            assert!(error < 2e-6, "Q4_K {rows} x {n} x {k}: {error}");
            let mut bytes = blocks(n, k, 136, 1, &mut rng);
            let values = dequantize_tensor(GgmlType::Iq4Xs, &bytes).unwrap();
            iq4xs_sequential(&mut bytes);
            let bytes = Cuda::upload(&stream, &bytes).unwrap();
            let w = MuseWeight::Iq4Xs(&bytes);
            muse.gemv(&stream, w, &planes, &mut y, rows, n, k).unwrap();
            check("IQ4_XS", &y, &values);

            let q: Vec<i8> = (0..n * k).map(|_| (rng.next_u64() % 255) as i8).collect();
            let steps: Vec<half::f16> = (0..n * k / 32)
                .map(|_| half::f16::from_f32(rng.next_f32_range(1e-4, 1e-2)))
                .collect();
            let values: Vec<f32> = (0..n * k)
                .map(|i| f32::from(q[i]) * steps[i / 32].to_f32())
                .collect();
            let bits: Vec<u16> = steps.iter().map(|s| s.to_bits()).collect();
            let (q, scales) = (
                Cuda::upload(&stream, &q).unwrap(),
                Cuda::upload(&stream, &bits).unwrap(),
            );
            let w = NemoWeight::Q8_0 {
                q: &q,
                scales: &scales,
            };
            nemo.gemv(&stream, w, &planes, &mut y, rows, n, k).unwrap();
            check("Q8_0", &y, &values);

            let w = rng.vec_f32(n * k, -0.1, 0.1);
            let wd = Cuda::upload(&stream, &w).unwrap();
            nemo.gemv_f32(&stream, &wd, &xd, &mut y, rows, n, k)
                .unwrap();
            check("fp32", &y, &w);
            let bytes: Vec<u8> = w
                .iter()
                .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
                .collect();
            let values = dequantize_tensor(GgmlType::Bf16, &bytes).unwrap();
            let wd = Cuda::upload(&stream, &bytes).unwrap();
            nemo.gemv_bf16(&stream, &wd, &xd, &mut y, rows, n, k)
                .unwrap();
            check("bf16", &y, &values);
        }
    }
}

#[test]
fn a_matrix_in_binary16_is_its_values_rounded_once() {
    let Some((ctx, stream)) = device() else {
        return;
    };
    let nemo = NemoKernels::new(&ctx).unwrap();
    let grids = codebooks(&stream);
    let mut rng = Xorshift64Star::new(47);
    let (n, k) = (40, 768);
    // All of it, some rows of its middle, and none.
    for rows in [0..n, 11..30, 5..5] {
        let check = |w: NemoWeight<'_>, values: &[f32], name: &str| {
            let mut out = Cuda::alloc_zeros::<u16>(&stream, n * k).unwrap();
            nemo.half(&stream, w, rows.clone(), &mut out, n, k).unwrap();
            let got = Cuda::download(&stream, &out).unwrap();
            let want = values[rows.start * k..rows.end * k].iter();
            for (i, (g, v)) in got.iter().zip(want).enumerate() {
                let (g, v) = (half::f16::from_bits(*g).to_f32(), round_through_f16(*v));
                assert_eq!(g, v, "{name} {rows:?}: weight {i}");
            }
            assert!(got[rows.len() * k..].iter().all(|&v| v == 0), "{name}");
        };
        for format in LowBit::ALL {
            let (bytes, values) = low_bit(format, n, k, &mut rng);
            let planes = Cuda::upload(&stream, &format.planes(&bytes, n, k)).unwrap();
            let w = NemoWeight::LowBit {
                format,
                bytes: &planes,
                codebooks: &grids,
            };
            check(w, &values, &format!("{format:?}"));
        }
        let q: Vec<i8> = (0..n * k).map(|_| rng.next_u64() as i8).collect();
        let scales: Vec<half::f16> = (0..n * k / 32)
            .map(|_| half::f16::from_f32(rng.next_f32_range(1e-4, 1e-2)))
            .collect();
        let values: Vec<f32> = q
            .iter()
            .enumerate()
            .map(|(i, q)| f32::from(*q) * scales[i / 32].to_f32())
            .collect();
        let bits: Vec<u16> = scales.iter().map(|s| s.to_bits()).collect();
        let q = Cuda::upload(&stream, &q).unwrap();
        let scales = Cuda::upload(&stream, &bits).unwrap();
        let w = NemoWeight::Q8_0 {
            q: &q,
            scales: &scales,
        };
        check(w, &values, "Q8_0");
    }
}

/// The two four-bit formats of a wide pass at an odd count of superblocks,
/// which the latent space's 768 is, and at the model's width: turned into
/// binary16 as their reference is, bit for bit, and in the GEMM's own loop.
#[test]
fn the_four_bit_formats_of_a_wide_pass_match_their_staged_values() {
    let Some((ctx, stream)) = device() else {
        return;
    };
    let muse = MuseKernels::new(&ctx).unwrap();
    let hg = HgemmKernels::new(&ctx).unwrap();
    let mut rng = Xorshift64Star::new(59);
    for (n, k) in [(264, 768), (72, 3072), (36, 3072), (12, 3072), (4, 3072)] {
        for q4 in [true, false] {
            let name = if q4 { "Q4_K" } else { "IQ4_XS" };
            let (bytes, staged) = if q4 {
                let bytes = blocks(n, k, 144, 2, &mut rng);
                let staged = half_row_q4_k(&bytes).unwrap();
                (bytes, staged)
            } else {
                let mut bytes = blocks(n, k, 136, 1, &mut rng);
                let staged = half_row_iq4_xs(&bytes).unwrap();
                iq4xs_sequential(&mut bytes);
                (bytes, staged)
            };
            let bytes = Cuda::upload(&stream, &bytes).unwrap();
            let mut half = Cuda::alloc_zeros::<u16>(&stream, n * k).unwrap();
            let w = match q4 {
                true => MuseWeight::Q4K(&bytes),
                false => MuseWeight::Iq4Xs(&bytes),
            };
            muse.half(&stream, w, 0, &mut half, n, k).unwrap();
            let got = Cuda::download(&stream, &half).unwrap();
            for (i, (got, want)) in got.iter().zip(&staged).enumerate() {
                let got = half::f16::from_bits(*got).to_f32();
                assert_eq!(got, *want, "{name} {n} x {k}: weight {i}");
            }
            for tokens in [9, 200, 1000] {
                let x = rng.vec_f32(tokens * k, -3.0, 3.0);
                let xd = Cuda::upload(&stream, &x).unwrap();
                let mut xh = Cuda::alloc_zeros::<u16>(&stream, tokens * k).unwrap();
                hg.to_half(&stream, &xd, &mut xh, tokens * k).unwrap();
                let mut out = Cuda::alloc_zeros::<f32>(&stream, tokens * n).unwrap();
                let room = hg.workspace_elems(tokens, n, k).max(1);
                let mut ws = Cuda::alloc_zeros::<f32>(&stream, room).unwrap();
                let w = match q4 {
                    true => HalfWeight::Q4K { bytes: &bytes },
                    false => HalfWeight::Iq4Xs { bytes: &bytes },
                };
                let ws = Some(&mut ws);
                hg.gemm(&stream, w, &xh, &mut out, ws, tokens, n, k, n, false)
                    .unwrap();
                let got = Cuda::download(&stream, &out).unwrap();
                let x16: Vec<f32> = x.iter().map(|&v| round_through_f16(v)).collect();
                let error = worst(&got, &x16, &staged, tokens, n, k);
                println!("{name} {tokens} x {n} x {k}: {error:.2e}");
                assert!(error < 2e-6, "{name} {tokens} x {n} x {k}: {error}");
            }
        }
    }
}

/// A matrix of blocks of `bytes` for 256 weights whose first `scales`
/// binary16 are its scales, and the rest any bits.
fn blocks(rows: usize, k: usize, bytes: usize, scales: usize, rng: &mut Xorshift64Star) -> Vec<u8> {
    let mut all = Vec::new();
    for _ in 0..rows * k / 256 {
        for _ in 0..scales {
            let d = half::f16::from_f32(rng.next_f32_range(1e-4, 1e-2));
            all.extend_from_slice(&d.to_le_bytes());
        }
        all.extend((2 * scales..bytes).map(|_| rng.next_u64() as u8));
    }
    all
}

#[test]
fn a_stack_of_matrices_has_each_ones_own_bits() {
    let Some((ctx, stream)) = device() else {
        return;
    };
    let nemo = NemoKernels::new(&ctx).unwrap();
    let muse = MuseKernels::new(&ctx).unwrap();
    let grids = codebooks(&stream);
    let mut rng = Xorshift64Star::new(53);
    let k = 1536;
    // Rows by format, every one, with runs shorter than a block, some of
    // whole tiles of four alone, and odd ones of the float formats.
    let sizes = [40, 12, 72, 256, 36, 20, 104, 136, 72, 4];
    // Of `muse`'s, whose own launch takes eight at a time, the last four are
    // left out of the stack.
    let taken = |i: usize| match i {
        6 | 7 => sizes[i] - 4,
        _ => sizes[i],
    };
    let low: Vec<_> = LowBit::ALL
        .iter()
        .zip(sizes)
        .map(|(&format, n)| {
            let (bytes, _) = low_bit(format, n, k, &mut rng);
            Cuda::upload(&stream, &format.planes(&bytes, n, k)).unwrap()
        })
        .collect();
    let q: Vec<i8> = (0..sizes[5] * k).map(|_| rng.next_u64() as i8).collect();
    let d: Vec<u16> = (0..sizes[5] * k / 32)
        .map(|_| half::f16::from_f32(rng.next_f32_range(1e-4, 1e-2)).to_bits())
        .collect();
    let (q, d) = (
        Cuda::upload(&stream, &q).unwrap(),
        Cuda::upload(&stream, &d).unwrap(),
    );
    let upload = |bytes: Vec<u8>| Cuda::upload(&stream, &bytes).unwrap();
    let q4 = upload(blocks(sizes[6], k, 144, 2, &mut rng));
    let iq4 = upload(blocks(sizes[7], k, 136, 1, &mut rng));
    let brain: Vec<u8> = rng
        .vec_f32(sizes[8] * k, -0.1, 0.1)
        .iter()
        .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
        .collect();
    let brain = upload(brain);
    let full = Cuda::upload(&stream, &rng.vec_f32(sizes[9] * k, -0.1, 0.1)).unwrap();
    let weight = |i: usize| match i {
        0..5 => StackWeight::Nemo(NemoWeight::LowBit {
            format: LowBit::ALL[i],
            bytes: &low[i],
            codebooks: &grids,
        }),
        5 => StackWeight::Nemo(NemoWeight::Q8_0 { q: &q, scales: &d }),
        6 => StackWeight::Q4K(&q4),
        7 => StackWeight::Iq4Xs(&iq4),
        8 => StackWeight::Bf16(&brain),
        _ => StackWeight::F32(&full),
    };
    for rows in 1..=GEMV_MAX_ROWS {
        let x = Cuda::upload(&stream, &rng.vec_f32(rows * k, -3.0, 3.0)).unwrap();
        let mut planes = Act22::new(&stream, rows * k).unwrap();
        nemo.quantize(&stream, &x, &mut planes, rows, k).unwrap();
        for picked in [
            &[0, 1, 2, 3, 4, 5][..],
            &[9, 7, 8, 6],
            &[8, 6, 7, 0, 9, 3],
            &[4, 6, 6, 4, 6, 6],
            // All that a file has whose experts alone are in fewer bits.
            &[5, 8, 5, 9],
            &[2],
        ] {
            let make = |n: usize| Cuda::alloc_zeros::<f32>(&stream, rows * n).unwrap();
            let mut outs: Vec<_> = picked.iter().map(|&i| make(taken(i))).collect();
            let mut runs: Vec<_> = picked
                .iter()
                .zip(&mut outs)
                .map(|(&i, out)| StackRun {
                    w: weight(i),
                    out,
                    rows: taken(i),
                })
                .collect();
            nemo.stack(&stream, &planes, &x, &mut runs, rows, k)
                .unwrap();
            for (i, out) in picked.iter().zip(&outs) {
                let n = sizes[*i];
                let mut alone = make(n);
                let y = &mut alone;
                match weight(*i) {
                    StackWeight::Nemo(w) => nemo.gemv(&stream, w, &planes, y, rows, n, k),
                    StackWeight::Q4K(b) => {
                        muse.gemv(&stream, MuseWeight::Q4K(b), &planes, y, rows, n, k)
                    }
                    StackWeight::Iq4Xs(b) => {
                        muse.gemv(&stream, MuseWeight::Iq4Xs(b), &planes, y, rows, n, k)
                    }
                    StackWeight::Bf16(b) => nemo.gemv_bf16(&stream, b, &x, y, rows, n, k),
                    StackWeight::F32(w) => nemo.gemv_f32(&stream, w, &x, y, rows, n, k),
                }
                .unwrap();
                let bits = |b: &CudaSlice<f32>| -> Vec<u32> {
                    let values = Cuda::download(&stream, b).unwrap();
                    values.iter().map(|v| v.to_bits()).collect()
                };
                let alone = bits(&alone);
                let alone = alone.chunks(n).flat_map(|row| &row[..taken(*i)]);
                let alone: Vec<u32> = alone.copied().collect();
                assert!(alone.iter().any(|&b| b != 0), "format {i} made nothing");
                assert!(bits(out) == alone, "{rows} rows, format {i} of {picked:?}");
            }
        }
    }
}

/// Whichever kernel has a stack of Q8_0 and floats, and however many rows of
/// activations it has them with, a row's products are the bits of one row's
/// with each matrix alone.
#[test]
fn the_kernels_of_q8_0_have_the_bits_of_one_row_alone() {
    let Some((ctx, stream)) = device() else {
        return;
    };
    let nemo = NemoKernels::new(&ctx).unwrap();
    let mut rng = Xorshift64Star::new(67);
    // Whole trips and an odd superblock behind one; runs shorter than a block.
    for k in [1536, 768, 3072, 256] {
        let sizes = [40, 12, 296];
        let codes: Vec<_> = sizes
            .iter()
            .map(|n| {
                let q: Vec<i8> = (0..n * k).map(|_| rng.next_u64() as i8).collect();
                let step = |_| half::f16::from_f32(rng.next_f32_range(1e-4, 1e-2)).to_bits();
                let d: Vec<u16> = (0..n * k / 32).map(step).collect();
                let q = Cuda::upload(&stream, &q).unwrap();
                (q, Cuda::upload(&stream, &d).unwrap())
            })
            .collect();
        let brain = rng.vec_f32(20 * k, -0.1, 0.1);
        let upper = |v: &f32| ((v.to_bits() >> 16) as u16).to_le_bytes();
        let brain: Vec<u8> = brain.iter().flat_map(upper).collect();
        let brain = Cuda::upload(&stream, &brain).unwrap();
        let mut all: Vec<(StackWeight<'_>, usize)> = Vec::new();
        for ((q, scales), n) in codes.iter().zip(sizes) {
            all.push((StackWeight::Nemo(NemoWeight::Q8_0 { q, scales }), n));
        }
        all.insert(1, (StackWeight::Bf16(&brain), 20));
        let x = rng.vec_f32(GEMV_MAX_ROWS * k, -3.0, 3.0);
        let planes_of = |x: &[f32]| {
            let rows = x.len() / k;
            let x = Cuda::upload(&stream, x).unwrap();
            let mut planes = Act22::new(&stream, rows * k).unwrap();
            nemo.quantize(&stream, &x, &mut planes, rows, k).unwrap();
            (x, planes)
        };
        let bits = |b: &CudaSlice<f32>| -> Vec<u32> {
            let values = Cuda::download(&stream, b).unwrap();
            values.iter().map(|v| v.to_bits()).collect()
        };
        // `[matrix][row]`, each from the matrix's own launch for one row.
        let alone: Vec<Vec<Vec<u32>>> = all
            .iter()
            .map(|(w, n)| {
                let of = |x: &[f32]| {
                    let (x, planes) = planes_of(x);
                    let mut y = Cuda::alloc_zeros::<f32>(&stream, *n).unwrap();
                    match w {
                        StackWeight::Bf16(b) => nemo.gemv_bf16(&stream, b, &x, &mut y, 1, *n, k),
                        StackWeight::Nemo(w) => nemo.gemv(&stream, *w, &planes, &mut y, 1, *n, k),
                        _ => unreachable!("there is no other"),
                    }
                    .unwrap();
                    bits(&y)
                };
                x.chunks(k).map(of).collect()
            })
            .collect();
        for rows in 1..=GEMV_MAX_ROWS {
            let (x, planes) = planes_of(&x[..rows * k]);
            for picked in [0..4, 3..4, 0..1] {
                let some = &all[picked.clone()];
                for plain in [true, false] {
                    let there = match plain {
                        true => PLAIN_ROWS.contains(&rows),
                        false => k % 512 == 0,
                    };
                    if !there {
                        continue;
                    }
                    let outs: Vec<_> = some
                        .iter()
                        .map(|(_, n)| Cuda::alloc_zeros::<f32>(&stream, rows * n).unwrap())
                        .collect();
                    let runs = some.iter().zip(&outs).map(|(&(w, rows), out)| WiredRun {
                        w,
                        rows,
                        some: rows,
                        out: Cuda::address(out, &stream).raw(),
                        apart: rows,
                        to: WireOut::NONE,
                    });
                    let x = Some(&x);
                    // SAFETY: every output has the products of its rows.
                    unsafe {
                        match plain {
                            true => nemo.plain(&stream, &planes, x, runs, &[], rows, k),
                            false => nemo.stack_formats(&stream, &planes, x, runs, &[], rows, k),
                        }
                    }
                    .unwrap();
                    for (i, out) in picked.clone().zip(&outs) {
                        let want = alone[i][..rows].concat();
                        assert!(want.iter().any(|&b| b != 0), "matrix {i} made nothing");
                        let same = bits(out) == want;
                        assert!(same, "k {k}, {rows} rows, plain {plain}: matrix {i}");
                    }
                }
            }
        }
    }
}

/// A matrix of a few rows is less than a tile of the wide product, which may
/// read what lies behind it and has to leave that out.
#[test]
fn a_short_matrix_is_not_mixed_with_what_lies_behind_it() {
    let Some((ctx, stream)) = device() else {
        return;
    };
    let hg = HgemmKernels::new(&ctx).unwrap();
    let mut rng = Xorshift64Star::new(61);
    let k = 3072;
    for n in [4, 12, 20, 36, 72] {
        let bytes = blocks(n, k, 144, 2, &mut rng);
        for tokens in [9, 200, 452, 1000] {
            let x = Cuda::upload(&stream, &rng.vec_f32(tokens * k, -3.0, 3.0)).unwrap();
            let mut xh = Cuda::alloc_zeros::<u16>(&stream, tokens * k).unwrap();
            hg.to_half(&stream, &x, &mut xh, tokens * k).unwrap();
            let room = hg.workspace_elems(tokens, n, k).max(1);
            let with = |behind: u8| -> Vec<u32> {
                let mut all = bytes.clone();
                all.resize(bytes.len() + 128 * k / 256 * 144, behind);
                let all = Cuda::upload(&stream, &all).unwrap();
                let mut out = Cuda::alloc_zeros::<f32>(&stream, tokens * n).unwrap();
                let mut ws = Cuda::alloc_zeros::<f32>(&stream, room).unwrap();
                let w = HalfWeight::Q4K { bytes: &all };
                let ws = Some(&mut ws);
                hg.gemm(&stream, w, &xh, &mut out, ws, tokens, n, k, n, false)
                    .unwrap();
                let out = Cuda::download(&stream, &out).unwrap();
                out.iter().map(|v| v.to_bits()).collect()
            };
            let clean = with(0);
            for behind in [0x7f, 0xff, 0x55] {
                assert!(with(behind) == clean, "{tokens} x {n}, {behind:#x} behind");
            }
        }
    }
}
