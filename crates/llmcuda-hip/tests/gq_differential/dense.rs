//! The dense products, quantized and float, and SwiGLU.

use super::*;

/// Every format the dense products read.
fn dense_formats() -> Vec<Format> {
    FORMATS.into_iter().chain(DENSE_ONLY).map(format).collect()
}

#[test]
fn the_source_compiles_for_every_format() {
    let src =
        llmcuda_hip::kernels::gq::source(&dense_formats(), &FORMATS.map(format), WideFormats::All);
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
    for wide in [WideFormats::Usual, WideFormats::All] {
        let kernels = GqKernels::with_wide(&ctx, &dense_formats(), &[], wide).expect("compiles");
        let mut rng = Rng(7);
        // Rows of one superblock and of four take the single-column product's
        // short-row kernel (a group of lanes a row) for the formats whose
        // product is otherwise eight waves a row; rows of 8,192 take that one.
        let shapes: [(usize, usize, &[usize]); 3] = [
            // Every instance's width, one short of the widest, and past it.
            (96, 1024, &[1, 2, 3, 4, 7, 8, 11]),
            (97, 256, &[1]),
            (40, 8192, &[1]),
        ];
        for ty in FORMATS.into_iter().chain(DENSE_ONLY) {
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
                        at: Span::of(&dw, &stream),
                        ty: format(ty),
                        rows,
                        cols,
                    };
                    kernels
                        .quantize(
                            &stream,
                            Span::of(&dx, &stream),
                            cols,
                            cols,
                            ncols,
                            Span::of(&dy, &stream),
                        )
                        .expect("quantize");
                    kernels
                        .matmul_q8(
                            &stream,
                            &m,
                            Span::of(&dy, &stream),
                            ncols,
                            Span::of(&dout, &stream),
                            rows,
                            false,
                        )
                        .expect("product");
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
            for ncols in [1usize, 2, 3, 4, 9] {
                let x: Vec<f32> = (0..ncols * cols).map(|_| rng.uniform()).collect();
                let dx = Hip::upload(&stream, &x).expect("upload");
                let dout = Hip::alloc_zeros::<f32>(&stream, ncols * rows).expect("allocate");
                let m = Matrix {
                    at: Span::of(&dw, &stream),
                    ty: format(ty),
                    rows,
                    cols,
                };
                kernels
                    .matmul_float(
                        &stream,
                        &m,
                        Span::of(&dx, &stream),
                        cols,
                        ncols,
                        Span::of(&dout, &stream),
                        rows,
                        false,
                    )
                    .expect("product");
                let got = Hip::download(&stream, &dout).expect("download");
                let want = reference(&w, &x, rows, cols, ncols);
                compare(&format!("{} x {ncols}", ty.name()), &got, &want);
            }
        }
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
    kernels
        .swiglu(
            &stream,
            Span::of(&dg, &stream),
            Span::of(&du, &stream),
            Span::of(&dg, &stream),
            n,
        )
        .unwrap();
    let got = Hip::download(&stream, &dg).unwrap();
    let want: Vec<f32> = gate.iter().zip(&up).map(|(g, u)| silu(*g) * u).collect();
    compare("swiglu", &got, &want);
}

/// The gate and up of a row in one buffer, the output over the gate and
/// its q8_1 beside it.
#[test]
fn swiglu_over_stacked_rows_matches_the_reference_and_quantizes_it() {
    use llmcuda_kernels::norm::silu;
    if !llmcuda_hip::device::driver_available() {
        println!("SKIPPED: no HIP runtime present");
        return;
    }
    let ctx = Hip::open(0).expect("device 0");
    let stream = Hip::default_stream(&ctx);
    let kernels = GqKernels::new(&ctx, &[], &[]).expect("compiles");
    let mut rng = Rng(31);
    let (rows, k, stride) = (3usize, 352usize, 2 * 352 + 5);
    let x: Vec<f32> = (0..rows * stride).map(|_| 6.0 * rng.uniform()).collect();
    let dx = Hip::upload(&stream, &x).unwrap();
    let bytes = rows * k / 32 * Q8_1_BYTES;
    let dy = Hip::alloc_zeros::<u8>(&stream, bytes).unwrap();
    kernels
        .swiglu_rows(
            &stream,
            Span::of(&dx, &stream),
            k,
            stride,
            rows,
            Some(Span::of(&dy, &stream)),
        )
        .unwrap();
    let got = Hip::download(&stream, &dx).unwrap();
    let mut out = Vec::new();
    for (got, x) in got.chunks(stride).zip(x.chunks(stride)) {
        let want: Vec<f32> = (0..k).map(|i| silu(x[i]) * x[k + i]).collect();
        compare("swiglu, a stacked row", &got[..k], &want);
        assert_eq!(got[k..], x[k..], "the up and past it are left");
        out.extend_from_slice(&got[..k]);
    }
    // The pass that quantizes makes the same blocks of the same floats.
    let dout = Hip::upload(&stream, &out).unwrap();
    let dq = Hip::alloc_zeros::<u8>(&stream, bytes).unwrap();
    kernels
        .quantize(
            &stream,
            Span::of(&dout, &stream),
            k,
            k,
            rows,
            Span::of(&dq, &stream),
        )
        .unwrap();
    assert_eq!(
        Hip::download(&stream, &dy).unwrap(),
        Hip::download(&stream, &dq).unwrap()
    );
}

/// A row's product with a column is the same bits whatever columns are
/// beside it, in the formats the wide product reads, over rows it takes and
/// rows short enough for the short-row kernel (under sixteen superblocks of
/// a K format): what makes a drafted or batched `muse-glimmer` step the
/// plain one, and a `qwen4exp` window the pass it stands for.
#[test]
fn a_wide_product_does_not_depend_on_its_width() {
    if !llmcuda_hip::device::driver_available() {
        println!("SKIPPED: no HIP runtime present");
        return;
    }
    let ctx = Hip::open(0).expect("device 0");
    let stream = Hip::default_stream(&ctx);
    let formats = [
        GgmlType::Q8_0,
        GgmlType::Q2K,
        GgmlType::Q3K,
        GgmlType::Q4K,
        GgmlType::Q5K,
        GgmlType::Iq1S,
        GgmlType::Iq1M,
        GgmlType::Q2_0,
        GgmlType::Iq2Xxs,
        GgmlType::Iq2Xs,
        GgmlType::Iq2S,
        GgmlType::Iq3Xxs,
        GgmlType::Iq3S,
        GgmlType::Iq4Xs,
    ];
    let kernels =
        GqKernels::with_wide(&ctx, &formats.map(format), &[], WideFormats::All).expect("compiles");
    let mut rng = Rng(37);
    let (rows, most) = (97usize, 11usize);
    for cols in [2048usize, 4096] {
        let x: Vec<f32> = (0..most * cols).map(|_| rng.uniform()).collect();
        let dx = Hip::upload(&stream, &x).unwrap();
        let dy = Hip::alloc_zeros::<u8>(&stream, most * cols / 32 * Q8_1_BYTES).unwrap();
        kernels
            .quantize(
                &stream,
                Span::of(&dx, &stream),
                cols,
                cols,
                most,
                Span::of(&dy, &stream),
            )
            .unwrap();
        for ty in formats {
            let dw = Hip::upload(&stream, &random_blocks(ty, rows, cols, &mut rng)).unwrap();
            let product = |ncols: usize| -> Vec<u32> {
                let dout = Hip::alloc_zeros::<f32>(&stream, ncols * rows).unwrap();
                let m = Matrix {
                    at: Span::of(&dw, &stream),
                    ty: format(ty),
                    rows,
                    cols,
                };
                let y = Span::of(&dy, &stream);
                kernels
                    .matmul_q8(&stream, &m, y, ncols, Span::of(&dout, &stream), rows, false)
                    .unwrap();
                let out = Hip::download(&stream, &dout).unwrap();
                out[..rows].iter().map(|v| v.to_bits()).collect()
            };
            let alone = product(1);
            for ncols in [2, 3, 4, 8, most] {
                assert_eq!(
                    product(ncols),
                    alone,
                    "{} of {cols} beside {ncols}",
                    ty.name()
                );
            }
        }
    }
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
        .chain(DENSE_ONLY)
        .filter(|&ty| format(ty).has_mma())
        .collect();
    let all: Vec<Format> = formats.iter().map(|&ty| format(ty)).collect();
    let kernels = GqKernels::new(&ctx, &all, &[]).expect("compiles");
    let mut rng = Rng(29);
    // Neither a whole number of row blocks (128) nor of token tiles (64),
    // past one block of tokens (512), and where the format's block allows
    // it, not a whole number of the kernel's turns (128 `k`).
    let rows = 200;
    for ty in formats {
        let cols = if format(ty).block_size() == 32 {
            480
        } else {
            512
        };
        let bytes = random_blocks(ty, rows, cols, &mut rng);
        let w = llmcuda_kernels::quant::dequantize_tensor(ty, &bytes).expect("decodes");
        let dw = Hip::upload(&stream, &bytes).expect("upload");
        let m = Matrix {
            at: Span::of(&dw, &stream),
            ty: format(ty),
            rows,
            cols,
        };
        assert!(kernels.has_mma(&m));
        for ncols in [9usize, 70, 530] {
            let x: Vec<f32> = (0..ncols * cols).map(|_| rng.uniform()).collect();
            let dx = Hip::upload(&stream, &x).expect("upload");
            // Accumulated into what is there, a column every rows + 3.
            let ldd = rows + 3;
            let prior: Vec<f32> = (0..ncols * ldd).map(|_| rng.uniform()).collect();
            let dout = Hip::upload(&stream, &prior).expect("upload");
            // The activations in binary16, a column every `cols` (the
            // buffer is twice what they take).
            let dh = Hip::alloc_zeros::<f32>(&stream, ncols * cols).expect("room");
            kernels
                .to_half(
                    &stream,
                    Span::of(&dx, &stream),
                    cols,
                    cols,
                    ncols,
                    Span::of(&dh, &stream),
                )
                .expect("conversion");
            // From the fp32 activations themselves, the same floats.
            let dfloat = Hip::upload(&stream, &prior).expect("upload");
            kernels
                .matmul_mma(
                    &stream,
                    &m,
                    Activations::F32 {
                        x: Span::of(&dx, &stream),
                        stride: cols,
                    },
                    ncols,
                    Span::of(&dfloat, &stream),
                    ldd,
                    true,
                )
                .expect("product");
            kernels
                .matmul_mma(
                    &stream,
                    &m,
                    Activations::Half(Span::of(&dh, &stream)),
                    ncols,
                    Span::of(&dout, &stream),
                    ldd,
                    true,
                )
                .expect("product");
            let got = Hip::download(&stream, &dout).expect("download");
            let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            assert_eq!(
                bits(&got),
                bits(&Hip::download(&stream, &dfloat).expect("download")),
                "{} x {ncols}: binary16 activations against fp32 ones",
                ty.name()
            );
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
