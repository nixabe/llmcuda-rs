//! Hy4.1-flash's own arithmetic (`hy_v4_flash`): the scalar reference its
//! device kernels are held to.
//!
//! Ported from llama.cpp's graph, `src/models/hy-v4-flash.cpp` at 79513e8;
//! each function names the one it follows. Everything is fp32 over plain
//! slices, one position at a time.

pub mod engram;
pub mod experts;
pub mod streams;

/// `x / sqrt(mean(x^2) + eps)`: ggml's `rms_norm`, which has no weight.
pub(crate) fn rms_unit(x: &[f32], eps: f32) -> Vec<f32> {
    let mean = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let scale = 1.0 / (mean + eps).sqrt();
    x.iter().map(|v| v * scale).collect()
}
