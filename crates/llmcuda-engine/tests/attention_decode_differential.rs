//! The decode half of the generic attention kernel set against the scalar
//! reference: one query row over a cached window, the rotary that prepares
//! a row and the append that stores it.
//!
//! `attention_differential.rs` covers the whole set at the Qwen geometry,
//! prefill included. This file is the part a one-row caller needs and no
//! more, so that a backend with only that part — HIP, where the
//! `inkling2_loop` drafter is the set's one user — is gated by the same
//! references and the same tolerance as the backend with all of it. It
//! names no prefill path and compiles against either.
//!
//! What is compared:
//!
//! - `AttentionKernels::forward` at one row against
//!   `llmcuda_kernels::attention::attention_decode`, a query head at a
//!   time, at the drafter's geometry (24 query heads over 8 KV heads of
//!   128) and at Qwen3.6's (16 over 2 of 256). The depths straddle the split
//!   count (a window shorter than its splits leaves some empty) and the
//!   launcher's depth switch at 16,384 keys, past which it launches the
//!   entry points named for the tensor-core kernel. The cache is longer
//!   than the window and the rows past it hold values that would dominate
//!   any softmax they entered.
//! - `rope` against `llmcuda_kernels::rope::apply_rope`, and `append_kv`
//!   against binary16 rounding, exactly, with the rows around the write
//!   untouched.
//!
//! SKIPS — reporting that it skipped — without a driver.

use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use std::sync::Arc;

use cudarc::driver::CudaContext;
use llmcuda_cuda::device::driver_available;
use llmcuda_cuda::kernels::attention::{AttentionKernels, AttnDecodeScratch};
use llmcuda_kernels::attention::{attention_decode, kv_head_for_query_head};
use llmcuda_kernels::compare::{Tolerance, assert_matches, compare};
use llmcuda_kernels::f16::{round_through_f16, to_f16_bits};
use llmcuda_kernels::rng::Xorshift64Star;
use llmcuda_kernels::rope::apply_rope;

/// `attention_differential.rs`'s gate for an fp32 kernel against the fp32
/// reference, for its reasons: the absolute error and the cosine are the
/// gate, and the relative figure is as wide as the absolute one permits.
const GATE: Tolerance = Tolerance {
    max_abs_error: 1e-5,
    max_rel_error: 1e-5 / 1e-6,
    min_cosine_similarity: 1.0 - 1e-6,
    allow_non_finite: false,
};

/// (query heads, KV heads, head dimension): the DSpark drafter's, then
/// Qwen3.6-35B-A3B's.
const GEOMETRIES: [(usize, usize, usize); 2] = [(24, 8, 128), (16, 2, 256)];

fn device() -> Option<Arc<CudaContext>> {
    if !driver_available() {
        println!("SKIPPED: no device driver present");
        return None;
    }
    match Cuda::open(0) {
        Ok(c) => Some(c),
        Err(e) => {
            println!("SKIPPED: could not open device 0: {e}");
            None
        }
    }
}

fn head_rows(
    flat: &[f32],
    rows: usize,
    heads: usize,
    head_dim: usize,
    head: usize,
) -> Vec<Vec<f32>> {
    (0..rows)
        .map(|t| {
            let base = (t * heads + head) * head_dim;
            flat[base..base + head_dim].to_vec()
        })
        .collect()
}

#[test]
fn one_row_matches_the_reference_on_either_side_of_the_depth_switch() {
    let Some(ctx) = device() else { return };
    let stream = Cuda::default_stream(&ctx);
    // Rows the cache holds past the window, which no call may read.
    const SLACK: usize = 5;
    for (q_heads, kv_heads, head_dim) in GEOMETRIES {
        let kernels = AttentionKernels::new(&ctx, q_heads, kv_heads, head_dim).expect("compiles");
        let mut dec = AttnDecodeScratch::new(&stream, q_heads, head_dim).expect("scratch");
        let row = kv_heads * head_dim;
        for depth in [1usize, 2, 31, 96, 97, 1_000, 1_025, 4_097, 16_384, 20_001] {
            let mut rng = Xorshift64Star::new(0xDEC0_DE00 ^ (depth * q_heads) as u64);
            // A query wide enough that the softmax is not flat.
            let q: Vec<f32> = rng.vec_f32(q_heads * head_dim, -4.0, 4.0);
            let cached =
                |v: Vec<f32>| -> Vec<f32> { v.into_iter().map(round_through_f16).collect() };
            let k = cached(rng.vec_f32(depth * row, -1.0, 1.0));
            let v = cached(rng.vec_f32(depth * row, -1.0, 1.0));
            let mut k16: Vec<u16> = k.iter().copied().map(to_f16_bits).collect();
            let mut v16: Vec<u16> = v.iter().copied().map(to_f16_bits).collect();
            // Past the window: keys aligned with nothing in particular but
            // large, and values that would be unmistakable.
            k16.extend(std::iter::repeat_n(to_f16_bits(64.0), SLACK * row));
            v16.extend(std::iter::repeat_n(to_f16_bits(1000.0), SLACK * row));

            let d_q = Cuda::upload(&stream, &q).expect("upload q");
            let d_k = Cuda::upload(&stream, &k16).expect("upload k");
            let d_v = Cuda::upload(&stream, &v16).expect("upload v");
            let d_pos = Cuda::upload(&stream, &[(depth - 1) as i32]).expect("upload position");
            let mut d_out =
                Cuda::alloc_zeros::<f32>(&stream, q_heads * head_dim).expect("allocate output");
            kernels
                .forward(
                    &stream,
                    &mut dec,
                    &d_q,
                    &d_k,
                    &d_v,
                    &mut d_out,
                    1,
                    depth + SLACK,
                    depth,
                    &d_pos,
                )
                .expect("decode launches");
            let got = Cuda::download(&stream, &d_out).expect("read back");
            Cuda::synchronize(&stream).expect("sync");

            let mut worst = 0.0f32;
            for h in 0..q_heads {
                let kvh =
                    kv_head_for_query_head(h as u32, q_heads as u32, kv_heads as u32) as usize;
                let want = attention_decode(
                    &q[h * head_dim..(h + 1) * head_dim],
                    &head_rows(&k, depth, kv_heads, head_dim, kvh),
                    &head_rows(&v, depth, kv_heads, head_dim, kvh),
                );
                let candidate = &got[h * head_dim..(h + 1) * head_dim];
                worst = worst.max(compare(candidate, &want).max_abs_error);
                assert_matches(candidate, &want, &GATE);
            }
            println!(
                "decode {q_heads}/{kv_heads}x{head_dim} over {depth:6} keys: max_abs={worst:.3e}"
            );
        }
    }
}

#[test]
fn rotary_matches_the_reference_for_both_streams_and_a_ragged_token_count() {
    let Some(ctx) = device() else { return };
    let stream = Cuda::default_stream(&ctx);
    const THETA: f32 = 1_000_000.0;
    for (q_heads, kv_heads, head_dim) in GEOMETRIES {
        let kernels = AttentionKernels::new(&ctx, q_heads, kv_heads, head_dim).expect("compiles");
        // The whole head rotates, as the drafter's does, and a leading part
        // of it with the rest copied through.
        for rope_dim in [head_dim, head_dim / 4] {
            // One token, a block of the drafter's eight, and a count that
            // is not a multiple of the kernel's sixteen-token band.
            for n_tokens in [1usize, 8, 37] {
                for (n_heads, position) in [(q_heads, 0usize), (kv_heads, 200_003)] {
                    let mut rng =
                        Xorshift64Star::new(0x0005_20FE ^ (n_tokens * n_heads + rope_dim) as u64);
                    let input: Vec<f32> = rng.vec_f32(n_tokens * n_heads * head_dim, -1.0, 1.0);
                    let d_in = Cuda::upload(&stream, &input).expect("upload");
                    let mut d_out =
                        Cuda::alloc_zeros::<f32>(&stream, input.len()).expect("allocate");
                    let d_pos = Cuda::upload(&stream, &[position as i32]).expect("upload position");
                    kernels
                        .rope(
                            &stream, &d_in, &mut d_out, n_tokens, n_heads, rope_dim, &d_pos, THETA,
                        )
                        .expect("rope launches");
                    let got = Cuda::download(&stream, &d_out).expect("read back");
                    Cuda::synchronize(&stream).expect("sync");
                    for t in 0..n_tokens {
                        for h in 0..n_heads {
                            let b = (t * n_heads + h) * head_dim;
                            let want = apply_rope(
                                &input[b..b + head_dim],
                                (position + t) as u32,
                                rope_dim as u32,
                                THETA,
                            );
                            let r = compare(&got[b..b + rope_dim], &want[..rope_dim]);
                            assert!(
                                r.max_abs_error < 1e-5 && r.cosine_similarity > 1.0 - 1e-6,
                                "{n_heads} heads of {head_dim}, {rope_dim} rotated, token {t}: {r}"
                            );
                            // A copy, with no arithmetic in it.
                            if rope_dim < head_dim {
                                assert_matches(
                                    &got[b + rope_dim..b + head_dim],
                                    &want[rope_dim..],
                                    &Tolerance::exact(),
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn an_append_rounds_its_rows_into_the_cache_at_the_device_position_and_nowhere_else() {
    let Some(ctx) = device() else { return };
    let stream = Cuda::default_stream(&ctx);
    const SENTINEL: u16 = 0x7e00;
    for (q_heads, kv_heads, head_dim) in GEOMETRIES {
        let kernels = AttentionKernels::new(&ctx, q_heads, kv_heads, head_dim).expect("compiles");
        let row = kv_heads * head_dim;
        let capacity = 40;
        for (position, n_tokens) in [(0usize, 1usize), (3, 8), (11, 29)] {
            let mut rng = Xorshift64Star::new(0x0A99_E7D0 ^ (position * row) as u64);
            // Wide enough that rounding to binary16 changes most of them.
            let key: Vec<f32> = rng.vec_f32(n_tokens * row, -3.0, 3.0);
            let value: Vec<f32> = rng.vec_f32(n_tokens * row, -3.0, 3.0);
            let d_key = Cuda::upload(&stream, &key).expect("upload");
            let d_value = Cuda::upload(&stream, &value).expect("upload");
            let mut d_k = Cuda::upload(&stream, &vec![SENTINEL; capacity * row]).expect("upload");
            let mut d_v = Cuda::upload(&stream, &vec![SENTINEL; capacity * row]).expect("upload");
            let d_pos = Cuda::upload(&stream, &[position as i32]).expect("upload position");
            kernels
                .append_kv(
                    &stream, &d_key, &d_value, &mut d_k, &mut d_v, n_tokens, capacity, &d_pos,
                )
                .expect("append launches");
            let got_k = Cuda::download(&stream, &d_k).expect("read back");
            let got_v = Cuda::download(&stream, &d_v).expect("read back");
            Cuda::synchronize(&stream).expect("sync");
            for (got, src, what) in [(&got_k, &key, "key"), (&got_v, &value, "value")] {
                let (before, rest) = got.split_at(position * row);
                let (written, after) = rest.split_at(n_tokens * row);
                assert!(
                    before.iter().chain(after).all(|w| *w == SENTINEL),
                    "{what} cache rows outside [{position}, {}) were written",
                    position + n_tokens
                );
                let want: Vec<u16> = src.iter().copied().map(to_f16_bits).collect();
                assert!(
                    written == want.as_slice(),
                    "{what} cache rows at {position} are not the rows, rounded"
                );
            }
        }
    }
}
