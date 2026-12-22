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
use llmcuda_hip::kernels::gq::{
    Activations, Format, GqKernels, Matrix, Mrope, Q8_1_BYTES, Span, SparseRows, WideFormats,
};
use llmcuda_kernels::quant;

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
        if ty == GgmlType::Iq1M {
            // Its scale is the top nibbles of its last four words.
            let v = half::f16::from_f32(0.002 + 0.01 * (rng.uniform() * 0.5 + 0.5)).to_bits();
            for i in 0..4 {
                let high = &mut out[b * bytes + 49 + 2 * i];
                *high = (*high & 0xF) | (((v >> (4 * i)) & 0xF) as u8) << 4;
            }
            continue;
        }
        for &at in half_fields(ty) {
            let v = half::f16::from_f32(0.002 + 0.01 * (rng.uniform() * 0.5 + 0.5));
            out[b * bytes + at..b * bytes + at + 2].copy_from_slice(&v.to_le_bytes());
        }
    }
    out
}

/// The formats of the dense products alone: no expert stack comes in them.
const DENSE_ONLY: [GgmlType; 3] = [GgmlType::Iq1S, GgmlType::Iq1M, GgmlType::Q2_0];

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

mod attention;
mod dense;
mod gdn;
mod index;
mod mixer;
mod moe;
