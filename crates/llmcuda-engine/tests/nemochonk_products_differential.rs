//! `nemochonk`'s matrix products against the CPU reference: the low-bit
//! codebook formats on the prefill GEMM and the decode GEMV, and the decode
//! products over Q8_0, bf16 and fp32.
//!
//! Skips without a device, and says so.

use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaSlice, CudaStream};
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_cuda::device::driver_available;
use llmcuda_cuda::kernels::hgemm::{HalfWeight, HgemmKernels, HgemmPlan, LowBit};
use llmcuda_cuda::kernels::muse::{Act22, MuseKernels, MuseWeight};
use llmcuda_cuda::kernels::nemo::{NemoKernels, NemoWeight, StackRun, StackWeight};
use llmcuda_gguf::GgmlType;
use llmcuda_kernels::f16::round_through_f16;
use llmcuda_kernels::iq_grids::{IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID};
use llmcuda_kernels::iq2s_grid::IQ2S_GRID;
use llmcuda_kernels::quant::dequantize_tensor;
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
    }
}

/// A matrix of random superblocks, any bits of which are a valid block once
/// the scale is a sane one, and its values.
fn low_bit(format: LowBit, rows: usize, k: usize, rng: &mut Xorshift64Star) -> (Vec<u8>, Vec<f32>) {
    let mut bytes = Vec::new();
    for _ in 0..rows * k / 256 {
        let d = half::f16::from_f32(rng.next_f32_range(1e-4, 1e-2));
        bytes.extend_from_slice(&d.to_le_bytes());
        bytes.extend((2..format.block_bytes()).map(|_| rng.next_u64() as u8));
    }
    let values = dequantize_tensor(ggml(format), &bytes).unwrap();
    (bytes, values)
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
            // Both operands in binary16, each rounded once; the weight's
            // power of two is outside its rounding.
            let unit = format.unit();
            let x16: Vec<f32> = x.iter().map(|&v| round_through_f16(v)).collect();
            let w16: Vec<f32> = values
                .iter()
                .map(|&v| round_through_f16(v / unit) * unit)
                .collect();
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
    let grids = codebooks(&stream);
    let mut rng = Xorshift64Star::new(43);
    // An odd count of superblocks (768) and the model's widths.
    for (n, k) in [(8, 256), (40, 768), (72, 1536), (264, 3072), (48, 12_288)] {
        for rows in 1..=4 {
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
    // Rows by format, every one, with runs shorter than a block and odd
    // ones of the float formats.
    let sizes = [40, 8, 72, 256, 24, 104, 136, 72, 4];
    let low: Vec<_> = LowBit::ALL
        .iter()
        .zip(sizes)
        .map(|(&format, n)| {
            let (bytes, _) = low_bit(format, n, k, &mut rng);
            Cuda::upload(&stream, &format.planes(&bytes, n, k)).unwrap()
        })
        .collect();
    let q: Vec<i8> = (0..sizes[4] * k).map(|_| rng.next_u64() as i8).collect();
    let d: Vec<u16> = (0..sizes[4] * k / 32)
        .map(|_| half::f16::from_f32(rng.next_f32_range(1e-4, 1e-2)).to_bits())
        .collect();
    let (q, d) = (
        Cuda::upload(&stream, &q).unwrap(),
        Cuda::upload(&stream, &d).unwrap(),
    );
    let upload = |bytes: Vec<u8>| Cuda::upload(&stream, &bytes).unwrap();
    let q4 = upload(blocks(sizes[5], k, 144, 2, &mut rng));
    let iq4 = upload(blocks(sizes[6], k, 136, 1, &mut rng));
    let brain: Vec<u8> = rng
        .vec_f32(sizes[7] * k, -0.1, 0.1)
        .iter()
        .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
        .collect();
    let brain = upload(brain);
    let full = Cuda::upload(&stream, &rng.vec_f32(sizes[8] * k, -0.1, 0.1)).unwrap();
    let weight = |i: usize| match i {
        0..4 => StackWeight::Nemo(NemoWeight::LowBit {
            format: LowBit::ALL[i],
            bytes: &low[i],
            codebooks: &grids,
        }),
        4 => StackWeight::Nemo(NemoWeight::Q8_0 { q: &q, scales: &d }),
        5 => StackWeight::Q4K(&q4),
        6 => StackWeight::Iq4Xs(&iq4),
        7 => StackWeight::Bf16(&brain),
        _ => StackWeight::F32(&full),
    };
    for rows in 1..=4 {
        let x = Cuda::upload(&stream, &rng.vec_f32(rows * k, -3.0, 3.0)).unwrap();
        let mut planes = Act22::new(&stream, rows * k).unwrap();
        nemo.quantize(&stream, &x, &mut planes, rows, k).unwrap();
        for picked in [
            &[0, 1, 2, 3, 4, 5][..],
            &[8, 6, 7],
            &[7, 5, 6, 0, 8, 3],
            &[2],
        ] {
            let make = |&i: &usize| Cuda::alloc_zeros::<f32>(&stream, rows * sizes[i]).unwrap();
            let mut outs: Vec<_> = picked.iter().map(make).collect();
            let mut runs: Vec<_> = picked
                .iter()
                .zip(&mut outs)
                .map(|(&i, out)| StackRun {
                    w: weight(i),
                    out,
                    rows: sizes[i],
                })
                .collect();
            nemo.stack(&stream, &planes, &x, &mut runs, rows, k)
                .unwrap();
            for (i, out) in picked.iter().zip(&outs) {
                let n = sizes[*i];
                let mut alone = make(i);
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
                assert!(alone.iter().any(|&b| b != 0), "format {i} made nothing");
                assert!(bits(out) == alone, "{rows} rows, format {i} of {picked:?}");
            }
        }
    }
}
