//! Differential test: device Gated Attention against the scalar reference, at
//! the real Qwen3.6 geometry — 16 query heads, 2 KV heads (GQA 8:1), head
//! dimension 256, partial rotary over 64 of those 256 dimensions.
//!
//! This is the G004 gate. Gated Attention covers 10 of Qwen3.6's 40 layers
//! plus the MTP head at block 40, and unlike Gated DeltaNet it has a
//! Turing-validated codebase to port the *algorithm* from
//! (`fattn-mma-f16.cuh`) — which means a wrong answer here has no excuse.
//!
//! ## What is compared, and against what
//!
//! `llmcuda_kernels::attention::causal_attention_streaming` — the online-softmax
//! form the kernel implements — run on the host, one query head at a time
//! through `kv_head_for_query_head`. That reference is itself cross-checked
//! here against `causal_attention_naive`, which materializes the full score
//! row and shares no code with it, so the oracle is not one implementation
//! vouching for itself.
//!
//! ## Why the two cannot be bit-identical
//!
//! Two differences are inherent:
//!
//! - The reference sums each `q . k` dot product sequentially over 256 terms;
//!   the kernel reduces it in a warp-shuffle tree. fp32 addition is not
//!   associative.
//! - The kernel applies the online-softmax rescale once per 8-key tile rather
//!   than once per key, and `expf` on the device and `f32::exp` on the host
//!   agree to within an ulp rather than exactly.
//!
//! Both are unbiased and bounded, so the gate is a tolerance — but a tight
//! one. The kernel accumulates in fp32 throughout, so anything near
//! `Tolerance::reduced_precision_gpu()` (5e-2, declared for fp16 accumulation)
//! would be a formulation error hiding behind a loose threshold.
//!
//! Exact invariants additionally cover the partial-rotary tail, the packed
//! query/gate deinterleave, the causal mask (perturbing a future key must
//! leave earlier rows bit-identical), and equivalent rows across attention
//! fragments. Moving a row between MMA fragments must not change its rounding.
//!
//! ## The 128K claim, stated precisely
//!
//! The G004 objective asks for agreement "at 128K context". The device is run
//! at a genuine 131,072-key window here, twice. The scalar reference is
//! **not** — it is O(n^2 * head_dim), about 4.4e12 FLOP per head at that
//! length, which is tens of minutes per head single-threaded, and it computes
//! every query row when only the deep ones are interesting.
//!
//! So the deep coverage is split:
//!
//! - `device_attention_matches_the_reference_at_a_128k_window` runs the device
//!   over 131,072 keys and compares against the real CPU reference, by
//!   arranging for all but 1,280 of those keys to carry a zero key vector.
//!   Zero keys score exactly 0 while the live keys score around 64, so their
//!   softmax weight is `exp(-64)` and their contribution to the numerator is
//!   exactly zero (their value vector is zero too). The residual is bounded
//!   and the bound is asserted, not asserted-in-prose. The compacted problem
//!   is causally order-isomorphic to the full one, so the reference sees the
//!   identical attention problem at 1,280 rows.
//! - `device_attention_holds_the_softmax_normalizer_over_128k_dense_keys` runs
//!   the device over 131,072 *dense* random keys and checks it against an
//!   analytic oracle that is exact at any depth: when every value vector is
//!   the same, the output is that vector, because softmax weights are a
//!   partition of unity. That exercises 16,384 online-softmax rescales over
//!   real scores, which is the thing that drifts at depth.
//!
//! What is therefore **not** checked: a dense 131,072-key softmax against the
//! scalar reference element by element. Nothing in this file claims it is.
//!
//! SKIPS — reporting that it skipped — without a driver or a supported device.
//! It needs no model file: the geometry comes from `ModelConfig` and the
//! activations are synthetic, because there is no captured Qwen3.6 activation
//! to compare against.

// The engine these tests drive is the `cuda` feature.
#![cfg(feature = "cuda")]

use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaStream};
use llmcuda_cuda::device::{DeviceInfo, driver_available};
use llmcuda_cuda::kernels::attention::{
    AttentionKernels, AttnDecodeScratch, attn_packed_gate_offset, attn_packed_query_offset,
};
use llmcuda_kernels::attention::{
    causal_attention_naive, causal_attention_streaming, kv_head_for_query_head,
};
use llmcuda_kernels::compare::{Tolerance, assert_matches, compare};
use llmcuda_kernels::f16::{round_through_f16, to_f16_bits};
use llmcuda_kernels::rng::Xorshift64Star;
use llmcuda_kernels::rope::apply_rope;
use llmcuda_model::config::ModelConfig;

/// Tolerance for an fp32 device kernel against an fp32 scalar reference
/// differing only in reduction order, tile-wise rather than key-wise softmax
/// rescaling, and one `exp`.
///
/// **`max_abs_error` and `min_cosine_similarity` are the gate;
/// `max_rel_error` is not, and deliberately so.**
///
/// `compare()` computes relative error as `|c - r| / max(|r|, 1e-6)`.
/// Attention output is a convex combination of value vectors, so at depth the
/// components are averages of hundreds of zero-mean values and land close to
/// zero — far below that 1e-6 floor for many elements. For those the
/// denominator *is* the floor, and the ratio reports `abs_error / 1e-6`
/// instead of anything about accuracy. `max_rel_error` is therefore bounded
/// above by `max_abs_error / 1e-6` no matter how correct the kernel is.
///
/// Gating on `max_abs_error` loses nothing: any element large enough for a
/// relative error to mean something is also large enough that a relative error
/// implies an absolute one. An output component of magnitude 0.1 wrong by 1%
/// is off by 1e-3, a hundred times the bound below.
///
/// Every test that gates on this also asserts that the element driving
/// `max_rel_error` really is near zero, so the justification fails loudly if
/// it stops holding.
///
/// `max_rel_error` is therefore set to exactly `max_abs_error / REL_EPS` —
/// the largest value the absolute gate can possibly permit. It is not an
/// independent constraint and is not pretending to be one; writing a smaller
/// number there would be a bound on `compare()`'s floor rather than on the
/// kernel. That is not a hypothetical: the 128K window test measures
/// `max_rel = 7.4e-1` on an element whose reference value is below 1e-6 and
/// whose absolute error is 7.4e-7.
///
/// `max_abs_error` at 1e-5 is about 6x the worst case measured anywhere it is
/// applied (1.60e-6, on the 128K window test) — enough for driver and
/// hardware variation, and two to three orders of magnitude below what any
/// real formulation error in an fp32 kernel would produce.
const GATE: Tolerance = Tolerance {
    max_abs_error: 1e-5,
    max_rel_error: 1e-5 / 1e-6,
    min_cosine_similarity: 1.0 - 1e-6,
    allow_non_finite: false,
};

/// Half an ulp of fp16, relative. fp16 carries an 11-bit significand, so
/// round-to-nearest costs at most `2^-11 / 2` — but the operands here are
/// rounded, not the result, so the useful figure is the full `2^-11`.
const F16_HALF_ULP: f32 = 1.0 / 2048.0;

/// Tolerance for the tensor-core path, which is what `forward` takes at any
/// query count from [`MMA_QUERY_TILE`] up.
///
/// `mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32` accumulates in fp32; only
/// its **operands** are fp16. Four of them are rounded on the way in — Q and K
/// before `Q K^T`, then P and V before `P V` — and attention's output is a
/// convex combination of V, so with `|v| <= 1` in every case here the absolute
/// error is bounded by a small multiple of `4 * 2^-11`. The gate is `8 *
/// 2^-11 = 3.9e-3`, which is 2.1x the worst measured (1.88e-3, on the dense
/// 128K normalizer test) and derived rather than invented.
///
/// **This is a wider gate than [`GATE`] and that is the point, not a
/// concession.** The scalar kernels stay on `GATE`; this applies only where the
/// arithmetic genuinely differs. It is not a quality regression: llama.cpp runs
/// the same fp16 tensor-core attention on this card, so matching its arithmetic
/// brings this engine's *model output* closer to llama.cpp's, not further, even
/// though the error against a scalar fp32 host reference is larger.
const MMA_GATE: Tolerance = Tolerance {
    max_abs_error: 8.0 * F16_HALF_ULP,
    max_rel_error: 8.0 * F16_HALF_ULP / 1e-6,
    min_cosine_similarity: 1.0 - 1e-6,
    allow_non_finite: false,
};

/// The gate the device path at `n_query` actually warrants.
///
/// Asks the kernels which arithmetic they will use rather than hardcoding the
/// dispatch rule, so this cannot drift away from it.
fn gate_for(kernels: &AttentionKernels, n_query: usize) -> &'static Tolerance {
    if kernels.uses_tensor_cores(n_query) {
        &MMA_GATE
    } else {
        &GATE
    }
}

fn setup() -> Option<Arc<CudaContext>> {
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

/// The real geometry, in the shape the tests want it.
struct Geometry {
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    rope_dim: usize,
}

fn geometry() -> Geometry {
    let a = ModelConfig::qwen3_6_35b_a3b().attention;
    Geometry {
        q_heads: a.q_heads as usize,
        kv_heads: a.kv_heads as usize,
        head_dim: a.head_dim as usize,
        rope_dim: a.rope_dim as usize,
    }
}

/// Extract one head's `[rows][head_dim]` view out of a flat
/// `[rows][heads][head_dim]` tensor, in the `Vec<Vec<f32>>` shape the
/// reference takes.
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

/// Round a whole tensor through binary16, which is what storing it in the KV
/// cache does to it.
///
/// Applied to K and V where they are generated, so the device and the scalar
/// reference are fed the **same** values and the comparison measures the kernel
/// rather than the cache's dtype. Without it the two differ by an operand
/// rounding before the kernel does anything, and the only way to pass would be
/// a tolerance wide enough to stop measuring.
fn as_cached(v: &[f32]) -> Vec<f32> {
    v.iter().copied().map(round_through_f16).collect()
}

/// Run the device kernel over a whole window and bring the output back.
#[allow(clippy::too_many_arguments)]
fn run_device(
    stream: &Arc<CudaStream>,
    kernels: &AttentionKernels,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    n_query: usize,
    n_keys: usize,
    key_offset: usize,
    q_heads: usize,
    head_dim: usize,
) -> Vec<f32> {
    let d_q = Cuda::upload(stream, q).expect("upload q");
    // The cache is binary16. `k` and `v` have already been rounded to it by
    // `as_cached`, so this conversion is exact and loses nothing further.
    let k16: Vec<u16> = k.iter().copied().map(to_f16_bits).collect();
    let v16: Vec<u16> = v.iter().copied().map(to_f16_bits).collect();
    let d_k = Cuda::upload(stream, &k16).expect("upload k");
    let d_v = Cuda::upload(stream, &v16).expect("upload v");
    let mut d_out =
        Cuda::alloc_zeros::<f32>(stream, n_query * q_heads * head_dim).expect("allocate output");
    // The causal bound is read from device memory, so the offset this
    // test varies has to be uploaded rather than passed.
    let d_pos = Cuda::upload(stream, &[key_offset as i32]).expect("upload key offset");
    let mut dec = AttnDecodeScratch::new(stream, q_heads, head_dim).expect("decode scratch");
    kernels
        .forward(
            stream,
            &mut dec,
            &d_q,
            &d_k,
            &d_v,
            &mut d_out,
            n_query,
            n_keys,
            key_offset + n_query,
            &d_pos,
        )
        .expect("attention launches");
    let out = Cuda::download(stream, &d_out).expect("read output");
    Cuda::synchronize(stream).expect("sync");
    out
}

/// The `max_rel_error` justification from [`GATE`]'s doc comment, asserted.
///
/// A relative error at fp32 rounding scale needs no explanation — 1e-4 is
/// three orders of magnitude above fp32 epsilon, so anything below it is
/// consistent with a correct kernel on a well-scaled element. Above it, the
/// only acceptable explanation is `compare()`'s 1e-6 relative floor, which
/// requires the driving reference element to be near zero. If it is not, the
/// relative error is a real measurement and gating on `max_abs_error` alone
/// has stopped being sufficient.
fn assert_relative_error_is_a_floor_artefact(
    result: &llmcuda_kernels::compare::ComparisonResult,
    reference: &[f32],
    context: &str,
) {
    if result.max_rel_error <= 1e-4 {
        return;
    }
    let driving = reference[result.max_rel_error_index].abs();
    assert!(
        driving < 1e-3,
        "{context}: max_rel_error {:.3e} is on a reference value of {driving:.3e}, \
         which is large enough for the ratio to be meaningful — max_abs_error \
         alone is no longer a sufficient gate",
        result.max_rel_error,
    );
}

// --------------------------------------------------------------------------
// (a) + (b) + (c): device vs CPU reference at several depths, one of them
// deliberately not a multiple of the kernel's key tile.
// --------------------------------------------------------------------------

#[test]
fn device_attention_matches_the_reference_across_sequence_depths() {
    let Some(ctx) = setup() else { return };
    let g = geometry();
    let stream = Cuda::default_stream(&ctx);
    let kernels = AttentionKernels::new(&ctx, g.q_heads, g.kv_heads, g.head_dim)
        .expect("kernels must compile for the real geometry");

    let tile = kernels.keys_per_tile();
    // head_dim 256 is 8 warps and each warp scores 4 keys between barriers.
    // The depths below are chosen relative to this, so it is asserted rather
    // than assumed: if the tile changes, "exactly one tile" and "one past a
    // tile boundary" stop meaning what the comments below say they mean.
    assert_eq!(
        tile, 32,
        "head_dim 256 gives 8 warps and 4 keys per warp, so a 32-key tile",
    );
    println!(
        "geometry: q_heads={}, kv_heads={} (GQA {}:1), head_dim={}, key tile={tile}, \
         shared={} B/block",
        g.q_heads,
        g.kv_heads,
        kernels.gqa_ratio(),
        g.head_dim,
        kernels.shared_bytes(),
    );

    // 1 is the degenerate single-token case; 32 is exactly one tile; 9, 129,
    // 511 and 1003 are all ragged against it, so the partial final tile is
    // exercised at four different remainders (9, 1, 31, 11) -- and 9 and 511
    // additionally straddle the per-warp inner unroll, which is where a key
    // past `n_visible` would leak if its guard were dropped.
    const DEPTHS: [usize; 6] = [1, 32, 9, 129, 511, 1003];
    for d in DEPTHS {
        assert!(
            d == tile || !d.is_multiple_of(tile),
            "depth {d} was meant to be ragged against the {tile}-key tile",
        );
    }

    let mut rng = Xorshift64Star::new(0x0A77_3E47);
    for seq in DEPTHS {
        let q: Vec<f32> = rng.vec_f32(seq * g.q_heads * g.head_dim, -1.0, 1.0);
        let k = as_cached(&rng.vec_f32(seq * g.kv_heads * g.head_dim, -1.0, 1.0));
        let v = as_cached(&rng.vec_f32(seq * g.kv_heads * g.head_dim, -1.0, 1.0));

        let device = run_device(
            &stream, &kernels, &q, &k, &v, seq, seq, 0, g.q_heads, g.head_dim,
        );

        let mut worst_abs = 0.0f32;
        let mut worst_cos = 1.0f32;
        let mut worst_rel = 0.0f32;
        for h in 0..g.q_heads {
            let kvh =
                kv_head_for_query_head(h as u32, g.q_heads as u32, g.kv_heads as u32) as usize;
            let q_h = head_rows(&q, seq, g.q_heads, g.head_dim, h);
            let k_h = head_rows(&k, seq, g.kv_heads, g.head_dim, kvh);
            let v_h = head_rows(&v, seq, g.kv_heads, g.head_dim, kvh);

            let reference: Vec<f32> = causal_attention_streaming(&q_h, &k_h, &v_h)
                .into_iter()
                .flatten()
                .collect();
            let candidate: Vec<f32> = (0..seq)
                .flat_map(|t| {
                    let base = (t * g.q_heads + h) * g.head_dim;
                    device[base..base + g.head_dim].to_vec()
                })
                .collect();

            let result = compare(&candidate, &reference);
            worst_abs = worst_abs.max(result.max_abs_error);
            worst_cos = worst_cos.min(result.cosine_similarity);
            worst_rel = worst_rel.max(result.max_rel_error);
            assert_relative_error_is_a_floor_artefact(
                &result,
                &reference,
                &format!("seq {seq} head {h}"),
            );
            assert_matches(&candidate, &reference, gate_for(&kernels, seq));
        }
        println!(
            "seq={seq:5} x {} heads: max_abs={worst_abs:.3e} max_rel={worst_rel:.3e} \
             cosine={worst_cos:.9}",
            g.q_heads,
        );
    }
}

#[test]
fn equivalent_query_rows_preserve_the_same_softmax_rounding() {
    let Some(ctx) = setup() else { return };
    let g = geometry();
    let stream = Cuda::default_stream(&ctx);
    let kernels =
        AttentionKernels::new(&ctx, g.q_heads, g.kv_heads, g.head_dim).expect("kernels compile");

    const N_QUERY: usize = 32;
    const KEY_OFFSET: usize = 256;
    const N_KEYS: usize = KEY_OFFSET + N_QUERY;
    assert!(kernels.uses_tensor_cores(N_QUERY));

    // Within each head, every query sees the same live prefix. Appended keys
    // score below -1000, so their probabilities underflow to zero regardless of
    // the causal mask. This makes all query rows numerically equivalent,
    // including rows owned by different halves of an MMA fragment.
    let query_scale = |head: usize| 1.0 + head as f32 / g.q_heads as f32;
    let mut q = vec![0.0; N_QUERY * g.q_heads * g.head_dim];
    for row in q.chunks_mut(g.q_heads * g.head_dim) {
        for (head, values) in row.chunks_mut(g.head_dim).enumerate() {
            values.fill(query_scale(head));
        }
    }
    let mut k = vec![-64.0; N_KEYS * g.kv_heads * g.head_dim];
    let mut v = vec![0.0; k.len()];
    let mut rng = Xorshift64Star::new(0x5A17_2026);
    for key in 0..KEY_OFFSET {
        let base = key * g.kv_heads * g.head_dim;
        let width = g.kv_heads * g.head_dim;
        // A rising score makes the running maximum move repeatedly. A
        // constant maximum would reduce every normalizer correction to one
        // and hide the difference between FMA and separate multiply/add.
        let bias = key as f32 / 512.0;
        for (dst, noise) in k[base..base + width]
            .iter_mut()
            .zip(rng.vec_f32(width, -0.125, 0.125))
        {
            *dst = bias + noise;
        }
        v[base..base + width].copy_from_slice(&rng.vec_f32(width, -1.0, 1.0));
    }
    let k = as_cached(&k);
    let v = as_cached(&v);
    let score_scale = (g.head_dim as f32).sqrt();
    let future_score = -64.0 * score_scale;
    let prefix_score_lower_bound = -0.125 * score_scale;
    assert_eq!((future_score - prefix_score_lower_bound).exp(), 0.0);

    let device = run_device(
        &stream, &kernels, &q, &k, &v, N_QUERY, N_KEYS, KEY_OFFSET, g.q_heads, g.head_dim,
    );

    // The existing scalar oracle also checks the value of those equivalent
    // rows, so a kernel returning the same wrong value everywhere cannot pass.
    let reference: Vec<Vec<f32>> = (0..g.q_heads)
        .map(|head| {
            let kv_head =
                kv_head_for_query_head(head as u32, g.q_heads as u32, g.kv_heads as u32) as usize;
            causal_attention_streaming(
                &vec![vec![query_scale(head); g.head_dim]; N_KEYS],
                &head_rows(&k, N_KEYS, g.kv_heads, g.head_dim, kv_head),
                &head_rows(&v, N_KEYS, g.kv_heads, g.head_dim, kv_head),
            )
            .pop()
            .expect("nonempty reference")
        })
        .collect();
    for (head, reference) in reference.iter().enumerate() {
        let first = head * g.head_dim;
        assert_matches(&device[first..first + g.head_dim], reference, &MMA_GATE);
        for row in 1..N_QUERY {
            let base = (row * g.q_heads + head) * g.head_dim;
            for dim in 0..g.head_dim {
                assert_eq!(
                    device[base + dim].to_bits(),
                    device[first + dim].to_bits(),
                    "equivalent row {row}, head {head}, dimension {dim} changed rounding",
                );
            }
        }
    }
    println!("{N_QUERY} equivalent query rows: bit-identical across MMA fragments");
}

#[test]
fn the_streaming_oracle_agrees_with_the_naive_one_at_the_deepest_swept_depth() {
    // The reference the kernel is checked against is the online-softmax form.
    // If that form were itself wrong, every comparison above would agree on a
    // wrong answer. The naive form materializes the full score row and shares
    // no code with it. This needs no device.
    let g = geometry();
    let seq = 1003;
    let mut rng = Xorshift64Star::new(0x11_2233);
    let q: Vec<Vec<f32>> = (0..seq)
        .map(|_| rng.vec_f32(g.head_dim, -1.0, 1.0))
        .collect();
    let k: Vec<Vec<f32>> = (0..seq)
        .map(|_| rng.vec_f32(g.head_dim, -1.0, 1.0))
        .collect();
    let v: Vec<Vec<f32>> = (0..seq)
        .map(|_| rng.vec_f32(g.head_dim, -1.0, 1.0))
        .collect();

    let naive: Vec<f32> = causal_attention_naive(&q, &k, &v)
        .into_iter()
        .flatten()
        .collect();
    let streaming: Vec<f32> = causal_attention_streaming(&q, &k, &v)
        .into_iter()
        .flatten()
        .collect();
    let result = compare(&streaming, &naive);
    println!("oracle cross-check at seq={seq}: {result}");
    assert!(
        result.max_abs_error < 1e-5 && result.cosine_similarity > 1.0 - 1e-7,
        "the two reference forms disagree beyond fp32 rounding: {result}",
    );
}

// --------------------------------------------------------------------------
// Chunked prefill / decode: a query block that does not start at position 0.
// --------------------------------------------------------------------------

#[test]
fn device_attention_matches_the_reference_for_a_mid_sequence_query_block() {
    // `key_offset` is what makes chunked prefill and decode the same kernel.
    // Getting it wrong shifts every query's causal window and is invisible in
    // a test that always starts at position 0.
    let Some(ctx) = setup() else { return };
    let g = geometry();
    let stream = Cuda::default_stream(&ctx);
    let kernels = AttentionKernels::new(&ctx, g.q_heads, g.kv_heads, g.head_dim).expect("compiles");

    const N_KEYS: usize = 1003;
    const KEY_OFFSET: usize = 501;
    let n_query = N_KEYS - KEY_OFFSET;

    let mut rng = Xorshift64Star::new(0x0FF5_E700);
    let q_full: Vec<f32> = rng.vec_f32(N_KEYS * g.q_heads * g.head_dim, -1.0, 1.0);
    let k = as_cached(&rng.vec_f32(N_KEYS * g.kv_heads * g.head_dim, -1.0, 1.0));
    let v = as_cached(&rng.vec_f32(N_KEYS * g.kv_heads * g.head_dim, -1.0, 1.0));
    // Only the tail rows are launched, but the reference needs the whole
    // sequence, so the query block is a slice of the same buffer.
    let q_block = &q_full[KEY_OFFSET * g.q_heads * g.head_dim..];

    let device = run_device(
        &stream, &kernels, q_block, &k, &v, n_query, N_KEYS, KEY_OFFSET, g.q_heads, g.head_dim,
    );

    let mut worst_abs = 0.0f32;
    let mut worst_cos = 1.0f32;
    for h in 0..g.q_heads {
        let kvh = kv_head_for_query_head(h as u32, g.q_heads as u32, g.kv_heads as u32) as usize;
        let q_h = head_rows(&q_full, N_KEYS, g.q_heads, g.head_dim, h);
        let k_h = head_rows(&k, N_KEYS, g.kv_heads, g.head_dim, kvh);
        let v_h = head_rows(&v, N_KEYS, g.kv_heads, g.head_dim, kvh);
        let full = causal_attention_streaming(&q_h, &k_h, &v_h);

        let reference: Vec<f32> = full[KEY_OFFSET..].iter().flatten().copied().collect();
        let candidate: Vec<f32> = (0..n_query)
            .flat_map(|i| {
                let base = (i * g.q_heads + h) * g.head_dim;
                device[base..base + g.head_dim].to_vec()
            })
            .collect();
        let result = compare(&candidate, &reference);
        worst_abs = worst_abs.max(result.max_abs_error);
        worst_cos = worst_cos.min(result.cosine_similarity);
        assert_relative_error_is_a_floor_artefact(&result, &reference, &format!("head {h}"));
        assert_matches(&candidate, &reference, gate_for(&kernels, n_query));
    }
    println!(
        "key_offset={KEY_OFFSET} n_query={n_query} n_keys={N_KEYS} x {} heads: \
         max_abs={worst_abs:.3e} cosine={worst_cos:.9}",
        g.q_heads,
    );
}

/// One query row over a deep window — the shape decode actually runs, and the
/// only shape that reaches the split/combine pair.
///
/// `DEPTHS` above includes `n_query == 1`, but only at `key_offset == 0`, where
/// the window is a single key: every slice but one is empty and the merge has
/// nothing to merge. This runs 4,096 keys, so every slice carries keys and
/// the combine folds one genuine `(m, l, acc)` triple per slice.
///
/// The three lengths are deliberate. 4,096 and 4,097 leave the final slice at
/// two different ragged lengths; and 61 is shorter than
/// `DECODE_SPLITS * DEC_KT`, so many slices are empty and the
/// identity partial (`m = -inf`, `l = 0`) has to fold in as exactly zero rather
/// than as a NaN out of `exp(-inf - -inf)`.
///
/// Run three times over the same depths: once at the `Auto` default (which,
/// below `DECODE_MMA_DEPTH_THRESHOLD`, takes `attn_flash_decode_warp` for all
/// three. The single-query reference visits only the visible keys;
/// this suite stays at depths cheap enough to run in a test rather than at
/// the threshold's own 16,384+), then again with the tensor-core kernel
/// forced on at each occupancy width. Forcing is what keeps
/// `attn_flash_decode_mma_wpo{2,4}` under this gate at all, since `Auto`
/// never selects it at these depths.
#[test]
fn device_decode_matches_the_reference_over_a_deep_window() {
    let Some(ctx) = setup() else { return };
    let g = geometry();
    let stream = Cuda::default_stream(&ctx);
    let kernels = AttentionKernels::new(&ctx, g.q_heads, g.kv_heads, g.head_dim).expect("compiles");

    for lever in ["auto", "mma wpo=2", "mma wpo=4"] {
        match lever {
            "mma wpo=2" => kernels.set_decode_mma_wpo(2),
            "mma wpo=4" => kernels.set_decode_mma_wpo(4),
            _ => {}
        }
        for n_keys in [4096usize, 4097, 61] {
            let key_offset = n_keys - 1;
            let mut rng = Xorshift64Star::new(0x0DEC_0DE0 ^ n_keys as u64);
            let q_full: Vec<f32> = rng.vec_f32(n_keys * g.q_heads * g.head_dim, -1.0, 1.0);
            let k = as_cached(&rng.vec_f32(n_keys * g.kv_heads * g.head_dim, -1.0, 1.0));
            let v = as_cached(&rng.vec_f32(n_keys * g.kv_heads * g.head_dim, -1.0, 1.0));
            let q_row = &q_full[key_offset * g.q_heads * g.head_dim..];

            let device = run_device(
                &stream, &kernels, q_row, &k, &v, 1, n_keys, key_offset, g.q_heads, g.head_dim,
            );

            let mut worst_abs = 0.0f32;
            let mut worst_cos = 1.0f32;
            for h in 0..g.q_heads {
                let kvh =
                    kv_head_for_query_head(h as u32, g.q_heads as u32, g.kv_heads as u32) as usize;
                let q_h = head_rows(&q_full, n_keys, g.q_heads, g.head_dim, h);
                let k_h = head_rows(&k, n_keys, g.kv_heads, g.head_dim, kvh);
                let v_h = head_rows(&v, n_keys, g.kv_heads, g.head_dim, kvh);
                let decoded =
                    llmcuda_kernels::attention::attention_decode(&q_h[key_offset], &k_h, &v_h);
                let reference = &decoded;
                let base = h * g.head_dim;
                let candidate = &device[base..base + g.head_dim];
                let result = compare(candidate, reference);
                worst_abs = worst_abs.max(result.max_abs_error);
                worst_cos = worst_cos.min(result.cosine_similarity);
                assert!(
                    candidate.iter().all(|x| x.is_finite()),
                    "{lever}: head {h} at {n_keys} keys produced a non-finite output; \
                     an empty slice's identity partial reached the merge as something \
                     other than zero",
                );
                assert_relative_error_is_a_floor_artefact(
                    &result,
                    reference,
                    &format!("{lever}: head {h}"),
                );
                assert_matches(candidate, reference, &GATE);
            }
            println!(
                "decode ({lever}) over {n_keys} keys x {} heads: max_abs={worst_abs:.3e} \
                 cosine={worst_cos:.9}",
                g.q_heads,
            );
        }
    }
}

/// The tensor-core decode kernel where a KV head has an odd number of query
/// heads.
///
/// At two warps a block (`wpo = 2`) a warp's softmax covers two of the eight
/// head rows at once, sixteen lanes each. With three or five real heads a
/// warp holds a real row beside a dead one, and the kernel used to branch
/// its full-mask shuffles on the row: half a warp waited in them for the
/// other half and the launch never returned. That is how it was found — the
/// DSpark drafter's 24 query heads on 8, the first time its full-attention
/// layer read more than `DECODE_MMA_DEPTH_THRESHOLD` keys. Every model
/// before it had four or eight heads a KV head, which fill whole warps.
///
/// Forced at both occupancy widths over ragged and nearly empty slices, and
/// once at the default dispatch past the threshold, where nothing forces it.
/// A regression here does not fail: it hangs.
#[test]
fn tensor_core_decode_matches_the_reference_with_an_odd_number_of_heads_a_kv_head() {
    let Some(ctx) = setup() else { return };
    let stream = Cuda::default_stream(&ctx);
    // (query heads, KV heads, head_dim): three and five a KV head at 128,
    // and three at this file's usual 256. (One a KV head never reaches this
    // kernel: a single row then takes the scalar path.)
    for (q_heads, kv_heads, head_dim) in [(24usize, 8usize, 128usize), (10, 2, 128), (6, 2, 256)] {
        let cases: &[(&str, usize)] = if (q_heads, kv_heads) == (24, 8) {
            &[
                ("mma wpo=2", 4097),
                ("mma wpo=2", 61),
                ("mma wpo=4", 4097),
                ("auto", 16_640),
            ]
        } else {
            &[("mma wpo=2", 4097), ("mma wpo=2", 61), ("mma wpo=4", 4097)]
        };
        for &(lever, n_keys) in cases {
            let kernels =
                AttentionKernels::new(&ctx, q_heads, kv_heads, head_dim).expect("compiles");
            match lever {
                "mma wpo=2" => kernels.set_decode_mma_wpo(2),
                "mma wpo=4" => kernels.set_decode_mma_wpo(4),
                _ => {}
            }
            let key_offset = n_keys - 1;
            let mut rng = Xorshift64Star::new(0x0DD_6A00 ^ (n_keys * q_heads) as u64);
            let q_row: Vec<f32> = rng.vec_f32(q_heads * head_dim, -1.0, 1.0);
            let k = as_cached(&rng.vec_f32(n_keys * kv_heads * head_dim, -1.0, 1.0));
            let v = as_cached(&rng.vec_f32(n_keys * kv_heads * head_dim, -1.0, 1.0));

            let device = run_device(
                &stream, &kernels, &q_row, &k, &v, 1, n_keys, key_offset, q_heads, head_dim,
            );

            let mut worst_abs = 0.0f32;
            for h in 0..q_heads {
                let kvh =
                    kv_head_for_query_head(h as u32, q_heads as u32, kv_heads as u32) as usize;
                let k_h = head_rows(&k, n_keys, kv_heads, head_dim, kvh);
                let v_h = head_rows(&v, n_keys, kv_heads, head_dim, kvh);
                let reference = llmcuda_kernels::attention::attention_decode(
                    &q_row[h * head_dim..(h + 1) * head_dim],
                    &k_h,
                    &v_h,
                );
                let candidate = &device[h * head_dim..(h + 1) * head_dim];
                assert!(
                    candidate.iter().all(|x| x.is_finite()),
                    "{q_heads}/{kv_heads}x{head_dim} {lever}: head {h} at {n_keys} keys is not finite",
                );
                // The absolute gate only. This kernel rounds the softmax
                // weights to binary16 before `P V`, about 5e-6 absolute over
                // 4,097 keys whatever the element, and with two KV heads an
                // output element of 1.5e-3 is ordinary: the relative figure
                // says nothing the absolute one has not.
                worst_abs = worst_abs.max(compare(candidate, &reference).max_abs_error);
                assert_matches(candidate, &reference, &GATE);
            }
            println!(
                "decode {q_heads}/{kv_heads}x{head_dim} ({lever}) over {n_keys} keys: max_abs={worst_abs:.3e}"
            );
        }
    }
}

// --------------------------------------------------------------------------
// (d) The causal mask, tested directly and structurally.
// --------------------------------------------------------------------------

#[test]
fn a_future_key_cannot_change_an_earlier_output_by_a_single_bit() {
    // An off-by-one in the causal bound leaks exactly one future token per
    // row. That moves max_abs_error by a few parts in a thousand at short
    // depth and by almost nothing at long depth — it would pass every
    // tolerance in this file. So it is tested by construction instead:
    // perturb one key/value pair enormously, and require every output row
    // that must not see it to come back *bit-identical*, not merely close.
    let Some(ctx) = setup() else { return };
    let g = geometry();
    let stream = Cuda::default_stream(&ctx);
    let kernels = AttentionKernels::new(&ctx, g.q_heads, g.kv_heads, g.head_dim).expect("compiles");

    // A mid-sequence query block, so the mask is tested against `key_offset`
    // arithmetic rather than only against `qi`.
    const N_KEYS: usize = 1000;
    const KEY_OFFSET: usize = 900;
    const N_QUERY: usize = 100;
    // Absolute position of the key that gets perturbed. Query row i sits at
    // 900 + i, so rows 0..=49 must not see it and rows 50.. must.
    const PERTURBED: usize = 950;
    let first_affected = PERTURBED - KEY_OFFSET;

    let mut rng = Xorshift64Star::new(0xC0DE_1A5C);
    let q: Vec<f32> = rng.vec_f32(N_QUERY * g.q_heads * g.head_dim, -1.0, 1.0);
    let k = as_cached(&rng.vec_f32(N_KEYS * g.kv_heads * g.head_dim, -1.0, 1.0));
    let v = as_cached(&rng.vec_f32(N_KEYS * g.kv_heads * g.head_dim, -1.0, 1.0));

    let base = run_device(
        &stream, &kernels, &q, &k, &v, N_QUERY, N_KEYS, KEY_OFFSET, g.q_heads, g.head_dim,
    );

    let mut k2 = k.clone();
    let mut v2 = v.clone();
    for kvh in 0..g.kv_heads {
        for d in 0..g.head_dim {
            let i = (PERTURBED * g.kv_heads + kvh) * g.head_dim + d;
            // Large enough to dominate the softmax outright wherever it is
            // visible, so "unchanged" cannot be luck.
            k2[i] = 20.0;
            v2[i] = 500.0;
        }
    }
    let perturbed = run_device(
        &stream, &kernels, &q, &k2, &v2, N_QUERY, N_KEYS, KEY_OFFSET, g.q_heads, g.head_dim,
    );

    let row = |buf: &[f32], i: usize| {
        let w = g.q_heads * g.head_dim;
        buf[i * w..(i + 1) * w].to_vec()
    };
    for i in 0..first_affected {
        let a = row(&base, i);
        let b = row(&perturbed, i);
        assert_eq!(
            a,
            b,
            "query row {i} (absolute position {}) changed when key {PERTURBED} was \
             perturbed — the causal mask leaks a future token",
            KEY_OFFSET + i,
        );
    }
    // And the perturbation was real: the first row that *should* see the key
    // must have moved, or the test above proves nothing.
    let a = row(&base, first_affected);
    let b = row(&perturbed, first_affected);
    let moved = compare(&b, &a).max_abs_error;
    assert!(
        moved > 1.0,
        "query row {first_affected} (absolute position {PERTURBED}) did not move when \
         the key it attends to was perturbed: max_abs={moved:.3e}",
    );
    println!(
        "causal mask: rows 0..{first_affected} bit-identical under a perturbation of key \
         {PERTURBED}; row {first_affected} moved by {moved:.3e}",
    );
}

// --------------------------------------------------------------------------
// The 128K gate.
// --------------------------------------------------------------------------

/// Keys in the full window.
const DEEP_KEYS: usize = 131_072;
/// Live keys scattered below the query block in the sparse-support test.
const DEEP_SPREAD: usize = 1024;
/// Contiguous query rows at the deep end.
const DEEP_QUERY: usize = 256;

#[test]
fn device_attention_matches_the_reference_at_a_128k_window() {
    let Some(ctx) = setup() else { return };
    let g = geometry();
    let stream = Cuda::default_stream(&ctx);
    let kernels = AttentionKernels::new(&ctx, g.q_heads, g.kv_heads, g.head_dim).expect("compiles");

    let key_offset = DEEP_KEYS - DEEP_QUERY;

    // Live key positions: DEEP_SPREAD scattered across [0, key_offset), then
    // the DEEP_QUERY positions the queries themselves sit at. Every other key
    // carries a zero key vector and a zero value vector.
    //
    // Stride 127 is deliberately coprime with the 8-key tile, so the live keys
    // land at every remainder rather than always at tile boundaries.
    let mut live: Vec<usize> = (0..DEEP_SPREAD).map(|j| j * 127 + 3).collect();
    assert!(
        *live.last().unwrap() < key_offset,
        "the scattered keys must all sit below the query block",
    );
    live.extend(key_offset..DEEP_KEYS);
    let n_live = live.len();

    // Scale so that a live key scores around 64 while a zero key scores
    // exactly 0. exp(-64) is 1.6e-28, so the ~130k zero keys move the softmax
    // normalizer by ~2e-23 — bounded and asserted below.
    const K_SCALE: f32 = 4.0;
    const SPREAD: f32 = 0.3;

    let mut rng = Xorshift64Star::new(0x1280_0001);
    // Queries: 1 + noise, so every live key's dot product is dominated by the
    // constant component and lands in a tight band well above zero.
    let q: Vec<f32> = (0..DEEP_QUERY * g.q_heads * g.head_dim)
        .map(|_| 1.0 + SPREAD * rng.next_f32_range(-1.0, 1.0))
        .collect();

    let mut k = vec![0.0f32; DEEP_KEYS * g.kv_heads * g.head_dim];
    let mut v = vec![0.0f32; DEEP_KEYS * g.kv_heads * g.head_dim];
    for &p in &live {
        for kvh in 0..g.kv_heads {
            let base = (p * g.kv_heads + kvh) * g.head_dim;
            for d in 0..g.head_dim {
                k[base + d] = K_SCALE * (1.0 + SPREAD * rng.next_f32_range(-1.0, 1.0));
                v[base + d] = rng.next_f32_range(-1.0, 1.0);
            }
        }
    }

    let device = run_device(
        &stream, &kernels, &q, &k, &v, DEEP_QUERY, DEEP_KEYS, key_offset, g.q_heads, g.head_dim,
    );

    // --- the compacted problem the reference actually solves ---------------
    //
    // Compact row j holds absolute position live[j]. The live positions are
    // ascending and the query block is the tail of them, so query row i is
    // compact row n_live - DEEP_QUERY + i, and its compact causal window
    // [0, that row] is exactly the set of live keys visible at absolute
    // position key_offset + i. The two problems are causally isomorphic.
    let first_query_row = n_live - DEEP_QUERY;
    let mut worst_abs = 0.0f32;
    let mut worst_cos = 1.0f32;
    let mut worst_rel = 0.0f32;
    let mut worst_leak = 0.0f64;

    for h in 0..g.q_heads {
        let kvh = kv_head_for_query_head(h as u32, g.q_heads as u32, g.kv_heads as u32) as usize;
        let k_c: Vec<Vec<f32>> = live
            .iter()
            .map(|&p| {
                let b = (p * g.kv_heads + kvh) * g.head_dim;
                k[b..b + g.head_dim].to_vec()
            })
            .collect();
        let v_c: Vec<Vec<f32>> = live
            .iter()
            .map(|&p| {
                let b = (p * g.kv_heads + kvh) * g.head_dim;
                v[b..b + g.head_dim].to_vec()
            })
            .collect();
        // Rows below the query block are never compared; zeros keep them
        // finite and cheap.
        let mut q_c: Vec<Vec<f32>> = vec![vec![0.0f32; g.head_dim]; first_query_row];
        for i in 0..DEEP_QUERY {
            let b = (i * g.q_heads + h) * g.head_dim;
            q_c.push(q[b..b + g.head_dim].to_vec());
        }

        // Bound the residual the dropped zero keys leave behind, using a
        // lower bound on each query's maximum score: the score of compact key
        // 0, which every query row can see. Their value vectors are exactly
        // zero, so they perturb only the normalizer, by at most
        // n_zero * exp(-m_lower) relative.
        let scale = 1.0f64 / (g.head_dim as f64).sqrt();
        for i in 0..DEEP_QUERY {
            let dot: f64 = q_c[first_query_row + i]
                .iter()
                .zip(k_c[0].iter())
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum();
            let m_lower = dot * scale;
            let n_zero = (key_offset + i + 1 - n_live) as f64;
            worst_leak = worst_leak.max(n_zero * (-m_lower).exp());
        }

        let full = causal_attention_streaming(&q_c, &k_c, &v_c);
        let reference: Vec<f32> = full[first_query_row..].iter().flatten().copied().collect();
        let candidate: Vec<f32> = (0..DEEP_QUERY)
            .flat_map(|i| {
                let b = (i * g.q_heads + h) * g.head_dim;
                device[b..b + g.head_dim].to_vec()
            })
            .collect();

        let result = compare(&candidate, &reference);
        worst_abs = worst_abs.max(result.max_abs_error);
        worst_cos = worst_cos.min(result.cosine_similarity);
        worst_rel = worst_rel.max(result.max_rel_error);
        assert_relative_error_is_a_floor_artefact(&result, &reference, &format!("head {h}"));
        assert_matches(&candidate, &reference, gate_for(&kernels, DEEP_QUERY));
    }

    // The justification for comparing against a 1,280-row problem, asserted
    // rather than argued: if the score separation ever stops holding, this
    // fails instead of quietly turning into a loose comparison.
    assert!(
        worst_leak < 1e-12,
        "the {} zero-key rows perturb the softmax normalizer by up to {worst_leak:.3e} \
         relative — too much for the compacted reference to be equivalent",
        DEEP_KEYS - n_live,
    );

    println!(
        "128K window: {DEEP_KEYS} keys ({n_live} live, {} zero), {DEEP_QUERY} queries at \
         positions {key_offset}..{DEEP_KEYS}, {} heads: max_abs={worst_abs:.3e} \
         max_rel={worst_rel:.3e} cosine={worst_cos:.9}; zero-key normalizer residual \
         <= {worst_leak:.3e}",
        DEEP_KEYS - n_live,
        g.q_heads,
    );
}

#[test]
fn device_attention_holds_the_softmax_normalizer_over_128k_dense_keys() {
    // 131,072 dense random keys, so all 16,384 online-softmax tiles carry real
    // scores and every one of them can trigger a running-max rescale. The
    // oracle is analytic and exact at any depth: softmax weights are
    // non-negative and sum to one, so if every value vector in the window is
    // the same vector c, the output is c. A kernel that rescales the
    // accumulator but not the normalizer (or the reverse) fails this outright
    // while still producing plausible attention on random values.
    let Some(ctx) = setup() else { return };
    let g = geometry();
    let stream = Cuda::default_stream(&ctx);
    let kernels = AttentionKernels::new(&ctx, g.q_heads, g.kv_heads, g.head_dim).expect("compiles");

    const N_QUERY: usize = 64;
    let key_offset = DEEP_KEYS - N_QUERY;

    let mut rng = Xorshift64Star::new(0x0DE5_5E00);
    let q: Vec<f32> = rng.vec_f32(N_QUERY * g.q_heads * g.head_dim, -1.0, 1.0);
    let k = as_cached(&rng.vec_f32(DEEP_KEYS * g.kv_heads * g.head_dim, -1.0, 1.0));

    let c = as_cached(&rng.vec_f32(g.kv_heads * g.head_dim, -1.0, 1.0));
    let mut v = vec![0.0f32; DEEP_KEYS * g.kv_heads * g.head_dim];
    for chunk in v.chunks_mut(g.kv_heads * g.head_dim) {
        chunk.copy_from_slice(&c);
    }

    let device = run_device(
        &stream, &kernels, &q, &k, &v, N_QUERY, DEEP_KEYS, key_offset, g.q_heads, g.head_dim,
    );

    let reference: Vec<f32> = (0..N_QUERY)
        .flat_map(|_| {
            (0..g.q_heads).flat_map(|h| {
                let kvh =
                    kv_head_for_query_head(h as u32, g.q_heads as u32, g.kv_heads as u32) as usize;
                c[kvh * g.head_dim..(kvh + 1) * g.head_dim].to_vec()
            })
        })
        .collect();

    let result = compare(&device, &reference);

    // This test does NOT gate on [`GATE`], and the reason is arithmetic, not
    // convenience.
    //
    // Everywhere else in this file the candidate and the reference perform the
    // *same* accumulation and differ only in its order, so their errors
    // largely cancel. Here the reference is exact closed-form arithmetic — the
    // vector `c` itself — while the kernel reaches it by summing 131,072
    // rescaled fp32 terms into the accumulator and the normalizer separately.
    // The disagreement is therefore the kernel's own accumulation noise
    // against exact math, and its expected scale is the standard random-walk
    // model `sqrt(n) * eps`:
    //
    //     sqrt(131072) * f32::EPSILON = 362 * 1.19e-7 = 4.3e-5
    //
    // which is above GATE's 1e-5. Gating this comparison at 1e-5 would be
    // gating below the arithmetic floor of the computation being tested.
    //
    // The bound is that model with 4x headroom, so it is derived rather than
    // invented, and it is still two orders of magnitude below the worst-case
    // *linear* error bound `n * eps = 1.6e-2` that a systematically biased
    // accumulation would approach. A kernel that rescaled the accumulator but
    // not the normalizer misses by O(1) and fails this by five orders.
    //
    // On the tensor-core path there is a second, larger term that has nothing
    // to do with depth: P and V are rounded to fp16 before `P V`, and this
    // oracle divides an fp16-weighted numerator by an fp32 normalizer, so the
    // roundings do not cancel the way the score error does. That term is
    // `O(2^-11)` and swamps `sqrt(n) * f32::EPSILON` at every depth, which is
    // why the model below is a sum and not a max: both are real, and reporting
    // their ratio is what keeps the accumulation claim checkable.
    let random_walk_bound = (DEEP_KEYS as f32).sqrt() * f32::EPSILON;
    let operand_bound = if kernels.uses_tensor_cores(N_QUERY) {
        MMA_GATE.max_abs_error
    } else {
        0.0
    };
    let deep_gate = Tolerance {
        max_abs_error: 4.0 * random_walk_bound + operand_bound,
        max_rel_error: (4.0 * random_walk_bound + operand_bound) / 1e-6,
        min_cosine_similarity: 1.0 - 1e-6,
        allow_non_finite: false,
    };
    println!(
        "128K dense: {DEEP_KEYS} keys, {N_QUERY} queries at positions {key_offset}.., \
         {} heads, {} online-softmax tiles per block: {result}",
        g.q_heads,
        DEEP_KEYS.div_ceil(kernels.keys_per_tile()),
    );
    println!(
        "  sqrt(n)*eps accumulation model = {random_walk_bound:.3e}, measured/model = {:.3}, \
         gate = {:.3e}",
        result.max_abs_error / random_walk_bound,
        deep_gate.max_abs_error,
    );
    assert_eq!(
        result.non_finite_count, 0,
        "the deep softmax produced NaN/Inf"
    );
    // The justification above, asserted: if the measured error ever climbs
    // meaningfully past the random-walk model, the model has stopped
    // describing the kernel and the loosening is no longer justified.
    assert!(
        result.max_abs_error < 4.0 * random_walk_bound + operand_bound,
        "measured error {:.3e} is {:.1}x the sqrt(n)*eps accumulation model \
         ({random_walk_bound:.3e}) — that is no longer accumulation noise",
        result.max_abs_error,
        result.max_abs_error / random_walk_bound,
    );
    assert_matches(&device, &reference, &deep_gate);
}

// --------------------------------------------------------------------------
// (e) Partial rotary: the tail passes through bit-exactly.
// --------------------------------------------------------------------------

#[test]
fn partial_rotary_rotates_64_dimensions_and_copies_the_other_192_bit_exactly() {
    let Some(ctx) = setup() else { return };
    let g = geometry();
    let stream = Cuda::default_stream(&ctx);
    let kernels = AttentionKernels::new(&ctx, g.q_heads, g.kv_heads, g.head_dim).expect("compiles");

    const THETA_BASE: f32 = 10_000.0;
    const N_TOKENS: usize = 32;
    assert_eq!(g.rope_dim, 64);
    assert_eq!(g.head_dim, 256);

    // Position 0 (the identity rotation), a short-context position, and the
    // top of the natively trained 262,144-token context — where a float angle
    // would have lost about five significant digits.
    let native_context = ModelConfig::qwen3_6_35b_a3b().native_context as usize;
    for pos_offset in [0usize, 1_337, native_context - N_TOKENS] {
        // Both streams: q is 16 heads wide, k is 2. RoPE runs before the GQA
        // broadcast, so the kernel must handle both head counts.
        for n_heads in [g.q_heads, g.kv_heads] {
            let mut rng = Xorshift64Star::new(0x5200_E000u64 ^ pos_offset as u64);
            let input: Vec<f32> = rng.vec_f32(N_TOKENS * n_heads * g.head_dim, -1.0, 1.0);
            let d_in = Cuda::upload(&stream, &input).expect("upload");
            let mut d_out =
                Cuda::alloc_zeros::<f32>(&stream, input.len()).expect("allocate output");
            let d_pos = Cuda::upload(&stream, &[pos_offset as i32]).expect("upload rope position");
            kernels
                .rope(
                    &stream, &d_in, &mut d_out, N_TOKENS, n_heads, g.rope_dim, &d_pos, THETA_BASE,
                )
                .expect("rope launches");
            let device = Cuda::download(&stream, &d_out).expect("read back");
            Cuda::synchronize(&stream).expect("sync");

            let mut rotated_c = Vec::new();
            let mut rotated_r = Vec::new();
            let mut tail_c = Vec::new();
            let mut tail_r = Vec::new();
            for t in 0..N_TOKENS {
                for h in 0..n_heads {
                    let b = (t * n_heads + h) * g.head_dim;
                    let head = &input[b..b + g.head_dim];
                    let expected =
                        apply_rope(head, (pos_offset + t) as u32, g.rope_dim as u32, THETA_BASE);
                    rotated_c.extend_from_slice(&device[b..b + g.rope_dim]);
                    rotated_r.extend_from_slice(&expected[..g.rope_dim]);
                    tail_c.extend_from_slice(&device[b + g.rope_dim..b + g.head_dim]);
                    tail_r.extend_from_slice(&expected[g.rope_dim..]);
                }
            }

            // The tail is a copy on both sides, with no arithmetic anywhere in
            // it, so "close" is the wrong bar — it must be identical.
            assert_matches(&tail_c, &tail_r, &Tolerance::exact());
            let rot = compare(&rotated_c, &rotated_r);
            println!(
                "rope pos_offset={pos_offset:6} n_heads={n_heads:2}: \
                 tail dims {}..{} ({} elements) bit-identical; rotated span {rot}",
                g.rope_dim,
                g.head_dim,
                tail_c.len(),
            );
            assert!(
                rot.max_abs_error < 1e-5 && rot.cosine_similarity > 1.0 - 1e-7,
                "rotated span diverged beyond fp32 rounding: {rot}",
            );
        }
    }
}

// --------------------------------------------------------------------------
// The packed query/gate tensor.
// --------------------------------------------------------------------------

#[test]
fn the_packed_query_tensor_is_deinterleaved_per_head_not_split_in_half() {
    // `attn_q.weight` is [2048, 8192] and packs the query and its output gate
    // interleaved per head: [q_h0, gate_h0, q_h1, gate_h1, ...]. Confirmed
    // against llama.cpp's src/models/qwen35moe.cpp, which views it with
    // stride = head_dim*2 — not inferred from the dimensions.
    //
    // A halves split is arithmetically valid, finite, plausible, and a
    // different model. So this test does two things: it checks the kernel
    // against the interleaved layout at exact equality, and it separately
    // builds what a halves split would have produced and requires the kernel
    // *not* to have produced that.
    let Some(ctx) = setup() else { return };
    let g = geometry();
    let stream = Cuda::default_stream(&ctx);
    let kernels = AttentionKernels::new(&ctx, g.q_heads, g.kv_heads, g.head_dim).expect("compiles");

    const N_TOKENS: usize = 4;
    let packed_width = g.q_heads * 2 * g.head_dim;
    assert_eq!(packed_width, 8192, "the real attn_q output width");

    // Values that identify their own head and slice, so a misread is visible
    // in the value rather than only in an aggregate metric.
    let mut packed = vec![0.0f32; N_TOKENS * packed_width];
    for t in 0..N_TOKENS {
        for h in 0..g.q_heads {
            for d in 0..g.head_dim {
                let row = t * packed_width;
                packed[row + attn_packed_query_offset(h, g.head_dim) + d] =
                    1000.0 * t as f32 + h as f32 + 0.001 * d as f32;
                packed[row + attn_packed_gate_offset(h, g.head_dim) + d] =
                    -(1000.0 * t as f32 + h as f32 + 0.001 * d as f32);
            }
        }
    }

    let d_packed = Cuda::upload(&stream, &packed).expect("upload");
    let n = N_TOKENS * g.q_heads * g.head_dim;
    let mut d_q = Cuda::alloc_zeros::<f32>(&stream, n).expect("allocate q");
    let mut d_gate = Cuda::alloc_zeros::<f32>(&stream, n).expect("allocate gate");
    kernels
        .split_query_and_gate(&stream, &d_packed, &mut d_q, &mut d_gate, N_TOKENS)
        .expect("split launches");
    let device_q = Cuda::download(&stream, &d_q).expect("read q");
    let device_gate = Cuda::download(&stream, &d_gate).expect("read gate");
    Cuda::synchronize(&stream).expect("sync");

    let mut expect_q = vec![0.0f32; n];
    let mut expect_gate = vec![0.0f32; n];
    // What a loader that split the tensor down the middle would have read.
    let mut halves_q = vec![0.0f32; n];
    for t in 0..N_TOKENS {
        for h in 0..g.q_heads {
            for d in 0..g.head_dim {
                let dst = (t * g.q_heads + h) * g.head_dim + d;
                let row = t * packed_width;
                expect_q[dst] = packed[row + attn_packed_query_offset(h, g.head_dim) + d];
                expect_gate[dst] = packed[row + attn_packed_gate_offset(h, g.head_dim) + d];
                halves_q[dst] = packed[row + h * g.head_dim + d];
            }
        }
    }

    assert_matches(&device_q, &expect_q, &Tolerance::exact());
    assert_matches(&device_gate, &expect_gate, &Tolerance::exact());

    // The two layouts agree on head 0 and on nothing else, which is exactly
    // why a spot check on head 0 passes while the model is broken.
    let wrong = compare(&halves_q, &expect_q);
    assert!(
        wrong.max_abs_error > 1.0,
        "the halves-split layout is indistinguishable from the interleaved one \
         on this input, so this test proves nothing: {wrong}",
    );
    let against_wrong = compare(&device_q, &halves_q);
    assert!(
        against_wrong.max_abs_error > 1.0,
        "the kernel reproduced the halves-split layout: {against_wrong}",
    );
    println!(
        "packed attn_q [{}, {packed_width}]: interleaved deinterleave is bit-exact; \
         a halves split would differ by max_abs={:.3e}",
        ModelConfig::qwen3_6_35b_a3b().hidden_size,
        wrong.max_abs_error,
    );
}

/// `rope_append_batch_raw` — rope q, rope k and the cache append for every
/// sequence of a decode step under one grid — against the three separate
/// launches, at every batch width the slot count admits, with distinct
/// positions per sequence.
///
/// Exact, with no tolerance: the batched kernel runs the rotary body with
/// `t = 0`, copies the tail, and writes `f2h` of the same float the
/// separate append read back, so the roped buffers and both caches must be
/// identical bit for bit. A difference means a pointer slot or a head seam
/// is wrong.
#[test]
fn batched_rope_append_agrees_with_the_separate_launches() {
    let Some(ctx) = setup() else {
        return;
    };
    let stream = Cuda::default_stream(&ctx);
    let g = geometry();
    let kernels = AttentionKernels::new(&ctx, g.q_heads, g.kv_heads, g.head_dim).expect("compiles");
    let q_dim = g.q_heads * g.head_dim;
    let kv_dim = g.kv_heads * g.head_dim;
    const MAX_SEQ: usize = 64;
    const THETA_BASE: f32 = 10_000.0;
    let mut rng = Xorshift64Star::new(0x_5EED_A77E);

    for n in [1usize, 2, 3, 4, 8] {
        let q = rng.vec_f32(n * q_dim, -2.0, 2.0);
        let k = rng.vec_f32(n * kv_dim, -2.0, 2.0);
        let v = rng.vec_f32(n * kv_dim, -2.0, 2.0);
        // Distinct rotary and cache positions per sequence, so a slot
        // mix-up shows.
        let rope_pos: Vec<i32> = (0..n).map(|i| 1000 + 37 * i as i32).collect();
        let cache_pos: Vec<i32> = (0..n).map(|i| 3 + 7 * i as i32).collect();
        let d_q = Cuda::upload(&stream, &q).expect("upload q");
        let d_k = Cuda::upload(&stream, &k).expect("upload k");
        let d_v = Cuda::upload(&stream, &v).expect("upload v");
        let d_rope_pos: Vec<_> = rope_pos
            .iter()
            .map(|&p| Cuda::upload(&stream, &[p]).expect("upload pos"))
            .collect();
        let d_cache_pos: Vec<_> = cache_pos
            .iter()
            .map(|&p| Cuda::upload(&stream, &[p]).expect("upload pos"))
            .collect();

        // --- separate launches, one sequence's buffers at a time ---------
        let mut qs: Vec<f32> = Vec::with_capacity(n * q_dim);
        let mut ks: Vec<f32> = Vec::with_capacity(n * kv_dim);
        let mut kc_sep: Vec<_> = (0..n)
            .map(|_| Cuda::alloc_zeros::<u16>(&stream, MAX_SEQ * kv_dim).expect("alloc"))
            .collect();
        let mut vc_sep: Vec<_> = (0..n)
            .map(|_| Cuda::alloc_zeros::<u16>(&stream, MAX_SEQ * kv_dim).expect("alloc"))
            .collect();
        for i in 0..n {
            let q_i = Cuda::upload(&stream, &q[i * q_dim..(i + 1) * q_dim]).expect("upload");
            let mut qo_i = Cuda::alloc_zeros::<f32>(&stream, q_dim).expect("alloc");
            kernels
                .rope(
                    &stream,
                    &q_i,
                    &mut qo_i,
                    1,
                    g.q_heads,
                    g.rope_dim,
                    &d_rope_pos[i],
                    THETA_BASE,
                )
                .expect("rope q");
            let k_i = Cuda::upload(&stream, &k[i * kv_dim..(i + 1) * kv_dim]).expect("upload");
            let mut ko_i = Cuda::alloc_zeros::<f32>(&stream, kv_dim).expect("alloc");
            kernels
                .rope(
                    &stream,
                    &k_i,
                    &mut ko_i,
                    1,
                    g.kv_heads,
                    g.rope_dim,
                    &d_rope_pos[i],
                    THETA_BASE,
                )
                .expect("rope k");
            let v_i = Cuda::upload(&stream, &v[i * kv_dim..(i + 1) * kv_dim]).expect("upload");
            kernels
                .append_kv(
                    &stream,
                    &ko_i,
                    &v_i,
                    &mut kc_sep[i],
                    &mut vc_sep[i],
                    1,
                    MAX_SEQ,
                    &d_cache_pos[i],
                )
                .expect("append");
            Cuda::synchronize(&stream).expect("sync");
            qs.extend_from_slice(&Cuda::download(&stream, &qo_i).expect("read"));
            ks.extend_from_slice(&Cuda::download(&stream, &ko_i).expect("read"));
        }

        // --- one launch ----------------------------------------------------
        let mut q_bat = Cuda::alloc_zeros::<f32>(&stream, n * q_dim).expect("alloc");
        let mut k_bat = Cuda::alloc_zeros::<f32>(&stream, n * kv_dim).expect("alloc");
        let kc_bat: Vec<_> = (0..n)
            .map(|_| Cuda::alloc_zeros::<u16>(&stream, MAX_SEQ * kv_dim).expect("alloc"))
            .collect();
        let vc_bat: Vec<_> = (0..n)
            .map(|_| Cuda::alloc_zeros::<u16>(&stream, MAX_SEQ * kv_dim).expect("alloc"))
            .collect();
        let ptrs = |v: &[cudarc::driver::CudaSlice<i32>]| -> Vec<u64> {
            v.iter().map(|s| Cuda::address(s, &stream).raw()).collect()
        };
        let cptrs = |v: &[cudarc::driver::CudaSlice<u16>]| -> Vec<u64> {
            v.iter().map(|s| Cuda::address(s, &stream).raw()).collect()
        };
        // SAFETY: every slot is a live buffer allocated above, distinct per
        // sequence, sized `MAX_SEQ * kv_dim` with positions under `MAX_SEQ`.
        unsafe {
            kernels
                .rope_append_batch_raw(
                    &stream,
                    &d_q,
                    &mut q_bat,
                    &d_k,
                    &mut k_bat,
                    &d_v,
                    &ptrs(&d_rope_pos),
                    &ptrs(&d_cache_pos),
                    &cptrs(&kc_bat),
                    &cptrs(&vc_bat),
                    g.rope_dim,
                    THETA_BASE,
                )
                .expect("batched rope/append");
        }
        Cuda::synchronize(&stream).expect("sync");

        let back = |b: &cudarc::driver::CudaSlice<f32>| Cuda::download(&stream, b).expect("read");
        let back16 = |b: &cudarc::driver::CudaSlice<u16>| Cuda::download(&stream, b).expect("read");
        let (qb, kb) = (back(&q_bat), back(&k_bat));
        Cuda::synchronize(&stream).expect("sync");
        assert!(
            qs.iter().all(|x| x.is_finite()),
            "n {n}: separate rope produced a non-finite value"
        );
        assert_eq!(
            qs, qb,
            "n {n}: roped query differs under the batched launch"
        );
        assert_eq!(ks, kb, "n {n}: roped key differs under the batched launch");
        for i in 0..n {
            let (a, b) = (back16(&kc_sep[i]), back16(&kc_bat[i]));
            let (c, d) = (back16(&vc_sep[i]), back16(&vc_bat[i]));
            Cuda::synchronize(&stream).expect("sync");
            let written = a.iter().filter(|&&x| x != 0).count();
            assert!(
                written > 0,
                "n {n}, seq {i}: the separate append wrote nothing"
            );
            assert_eq!(
                a, b,
                "n {n}, seq {i}: key cache differs under the batched launch"
            );
            assert_eq!(
                c, d,
                "n {n}, seq {i}: value cache differs under the batched launch"
            );
        }
        println!("n {n}: roped q/k and {n} key/value caches bit-identical");
    }
}

#[test]
fn k2_compensated_attention_matches_cpu_at_prefill_and_decode_shapes() {
    let Some(ctx) = setup() else { return };
    let stream = Cuda::default_stream(&ctx);
    let (heads, kv_heads, hd) = (32, 8, 128);
    let kernels = AttentionKernels::new(&ctx, heads, kv_heads, hd).unwrap();
    for (queries, offset) in [(16, 0), (19, 33), (65, 47), (1, 60), (1, 128)] {
        let keys = offset + queries + 7;
        let mut rng = Xorshift64Star::new(0x4B32_1280 + keys as u64);
        let q = rng.vec_f32(keys * heads * hd, -1.0, 1.0);
        let k = as_cached(&rng.vec_f32(keys * kv_heads * hd, -1.0, 1.0));
        let v = as_cached(&rng.vec_f32(keys * kv_heads * hd, -1.0, 1.0));
        let dq = Cuda::upload(
            &stream,
            &q[offset * heads * hd..(offset + queries) * heads * hd],
        )
        .unwrap();
        let dk = Cuda::upload(
            &stream,
            &k.iter().copied().map(to_f16_bits).collect::<Vec<_>>(),
        )
        .unwrap();
        let dv = Cuda::upload(
            &stream,
            &v.iter().copied().map(to_f16_bits).collect::<Vec<_>>(),
        )
        .unwrap();
        let dp = Cuda::upload(&stream, &[offset as i32]).unwrap();
        let mut out = Cuda::alloc_zeros::<f32>(&stream, queries * heads * hd).unwrap();
        let mut dec = AttnDecodeScratch::new(&stream, heads, hd).unwrap();
        for lever in [0, 2, 4] {
            if queries > 1 && lever != 0 {
                continue;
            }
            if lever == 0 {
                kernels.disable_decode_mma();
            } else {
                kernels.set_decode_mma_wpo(lever);
            }
            kernels
                .forward_k2(
                    &stream,
                    &mut dec,
                    &dq,
                    &dk,
                    &dv,
                    &mut out,
                    queries,
                    keys,
                    offset + queries,
                    &dp,
                )
                .unwrap();
            let device = Cuda::download(&stream, &out).unwrap();
            let mut worst = 0.0f32;
            for h in 0..heads {
                let kh = h / 4;
                let reference = causal_attention_streaming(
                    &head_rows(&q, keys, heads, hd, h),
                    &head_rows(&k, keys, kv_heads, hd, kh),
                    &head_rows(&v, keys, kv_heads, hd, kh),
                );
                let expected = reference[offset..offset + queries]
                    .iter()
                    .flatten()
                    .copied()
                    .collect::<Vec<_>>();
                let actual = (0..queries)
                    .flat_map(|t| {
                        device[(t * heads + h) * hd..(t * heads + h + 1) * hd]
                            .iter()
                            .copied()
                    })
                    .collect::<Vec<_>>();
                assert_matches(&actual, &expected, &GATE);
                worst = worst.max(compare(&actual, &expected).max_abs_error);
            }
            println!(
                "K2 attention queries={queries} offset={offset} decode lever={lever}: max_abs={worst}"
            );
        }
    }
}

#[test]
fn k2_staged_prefill_attention_matches_the_single_tile_kernel_bit_for_bit() {
    let Some(ctx) = setup() else { return };
    let stream = Cuda::default_stream(&ctx);
    let (heads, kv_heads, hd) = (32, 8, 128);
    let kernels = AttentionKernels::new(&ctx, heads, kv_heads, hd).unwrap();
    // Widths below, at and across the 32-query block; offsets that do and do
    // not align key steps, stages and tiles, including a deep window.
    for (queries, offset) in [
        (1, 0),
        (7, 3),
        (16, 0),
        (19, 33),
        (32, 5),
        (47, 0),
        (65, 47),
        (100, 31),
        (257, 1000),
    ] {
        let keys = offset + queries;
        let mut rng = Xorshift64Star::new(0x5354_4147 + keys as u64 * 131 + queries as u64);
        let q = rng.vec_f32(queries * heads * hd, -2.0, 2.0);
        let k = rng.vec_f32(keys * kv_heads * hd, -2.0, 2.0);
        let v = rng.vec_f32(keys * kv_heads * hd, -2.0, 2.0);
        let dq = Cuda::upload(&stream, &q).unwrap();
        let dk = Cuda::upload(
            &stream,
            &k.iter().copied().map(to_f16_bits).collect::<Vec<_>>(),
        )
        .unwrap();
        let dv = Cuda::upload(
            &stream,
            &v.iter().copied().map(to_f16_bits).collect::<Vec<_>>(),
        )
        .unwrap();
        let dp = Cuda::upload(&stream, &[offset as i32]).unwrap();
        let mut dec = AttnDecodeScratch::new(&stream, heads, hd).unwrap();
        let mut outputs = Vec::new();
        for single in [true, false] {
            kernels.use_k2_single_tile_prefill(single);
            let mut out = Cuda::alloc_zeros::<f32>(&stream, queries * heads * hd).unwrap();
            kernels
                .forward_k2(
                    &stream, &mut dec, &dq, &dk, &dv, &mut out, queries, keys, keys, &dp,
                )
                .unwrap();
            outputs.push(Cuda::download(&stream, &out).unwrap());
        }
        kernels.use_k2_single_tile_prefill(false);
        let mismatches = outputs[0]
            .iter()
            .zip(&outputs[1])
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        assert_eq!(
            mismatches, 0,
            "queries={queries} offset={offset}: staged kernel differs from the one-tile kernel"
        );
        println!("K2 staged prefill queries={queries} offset={offset}: bit-identical");
    }
}

#[test]
fn k2_batch_decode_keeps_each_sequences_window_and_split_order() {
    let Some(ctx) = setup() else { return };
    let stream = Cuda::default_stream(&ctx);
    let (heads, kv_heads, hd) = (32, 8, 128);
    let kernels = AttentionKernels::new(&ctx, heads, kv_heads, hd).unwrap();
    kernels.disable_decode_mma();
    let mut rng = Xorshift64Star::new(0x4b32_0396);
    for positions in [
        vec![511],
        vec![33, 61, 511],
        vec![2047, 8191, 32767],
        vec![33, 61, 127, 255, 511, 1023, 1535, 2047],
    ] {
        kernels.disable_decode_mma();
        let n = positions.len();
        let queries = rng.vec_f32(n * heads * hd, -1.0, 1.0);
        let dq = Cuda::upload(&stream, &queries).unwrap();
        let mut dk = Vec::new();
        let mut dv = Vec::new();
        let mut dp = Vec::new();
        let mut expected = Vec::new();
        let mut serial = Vec::new();
        for (i, &position) in positions.iter().enumerate() {
            let keys = position + 7;
            let k = as_cached(&rng.vec_f32(keys * kv_heads * hd, -1.0, 1.0));
            let v = as_cached(&rng.vec_f32(keys * kv_heads * hd, -1.0, 1.0));
            dk.push(
                Cuda::upload(
                    &stream,
                    &k.iter().copied().map(to_f16_bits).collect::<Vec<_>>(),
                )
                .unwrap(),
            );
            dv.push(
                Cuda::upload(
                    &stream,
                    &v.iter().copied().map(to_f16_bits).collect::<Vec<_>>(),
                )
                .unwrap(),
            );
            dp.push(Cuda::upload(&stream, &[position as i32]).unwrap());
            let q = &queries[i * heads * hd..(i + 1) * heads * hd];
            let mut reference = vec![0.0; heads * hd];
            for h in 0..heads {
                let qh = q[h * hd..(h + 1) * hd].to_vec();
                let result = llmcuda_kernels::attention::attention_decode(
                    &qh,
                    &head_rows(&k, keys, kv_heads, hd, h / 4)[..=position],
                    &head_rows(&v, keys, kv_heads, hd, h / 4)[..=position],
                );
                reference[h * hd..(h + 1) * hd].copy_from_slice(&result);
            }
            expected.extend(reference);
            let single_q = Cuda::upload(&stream, q).unwrap();
            let mut output = Cuda::alloc_zeros::<f32>(&stream, heads * hd).unwrap();
            let mut dec = AttnDecodeScratch::new(&stream, heads, hd).unwrap();
            kernels
                .forward_k2(
                    &stream,
                    &mut dec,
                    &single_q,
                    &dk[i],
                    &dv[i],
                    &mut output,
                    1,
                    keys,
                    position + 1,
                    &dp[i],
                )
                .unwrap();
            serial.extend(Cuda::download(&stream, &output).unwrap());
        }
        let p = dp
            .iter()
            .map(|x| Cuda::address(x, &stream).raw())
            .collect::<Vec<_>>();
        let k = dk
            .iter()
            .map(|x| Cuda::address(x, &stream).raw())
            .collect::<Vec<_>>();
        let v = dv
            .iter()
            .map(|x| Cuda::address(x, &stream).raw())
            .collect::<Vec<_>>();
        let mut output = Cuda::alloc_zeros::<f32>(&stream, n * heads * hd).unwrap();
        let mut dec = AttnDecodeScratch::new_batch(&stream, heads, hd, n).unwrap();
        // SAFETY: distinct caches hold every visible position and seven future
        // keys; all scalar and cache allocations live through the readback.
        unsafe { kernels.decode_batch_k2_raw(&stream, &mut dec, &dq, &mut output, &p, &k, &v) }
            .unwrap();
        let actual = Cuda::download(&stream, &output).unwrap();
        assert_matches(&actual, &expected, &GATE);
        assert!(
            actual
                .iter()
                .zip(&serial)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "batch split arithmetic changed"
        );
        for wpo in [2, 4] {
            kernels.set_decode_mma_wpo(wpo);
            let mut serial_mma = Vec::new();
            for (i, &position) in positions.iter().enumerate() {
                let single_q =
                    Cuda::upload(&stream, &queries[i * heads * hd..(i + 1) * heads * hd]).unwrap();
                let mut single_out = Cuda::alloc_zeros::<f32>(&stream, heads * hd).unwrap();
                let mut single_dec = AttnDecodeScratch::new(&stream, heads, hd).unwrap();
                kernels
                    .forward_k2(
                        &stream,
                        &mut single_dec,
                        &single_q,
                        &dk[i],
                        &dv[i],
                        &mut single_out,
                        1,
                        position + 7,
                        position + 1,
                        &dp[i],
                    )
                    .unwrap();
                serial_mma.extend(Cuda::download(&stream, &single_out).unwrap());
            }
            // SAFETY: the independent cache slots remain live and initialized.
            unsafe {
                kernels.decode_batch_k2_mma_raw(
                    &stream,
                    &mut dec,
                    &dq,
                    &mut output,
                    &p,
                    &k,
                    &v,
                    wpo,
                )
            }
            .unwrap();
            let actual = Cuda::download(&stream, &output).unwrap();
            assert_matches(&actual, &expected, &GATE);
            assert!(
                actual
                    .iter()
                    .zip(&serial_mma)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "batch MMA wpo={wpo} changed serial arithmetic at {positions:?}"
            );
        }
    }
}

// --------------------------------------------------------------------------
// Four query heads a KV head at head_dim 256 (Qwen3.5-9B and Clef): the
// tensor-core body in a four-warp block.
// --------------------------------------------------------------------------

/// The four-head block against the CPU reference, at prefill depths ragged
/// against its 8-key tile and its 16-query tile, from an empty cache and on
/// top of a cached prefix.
///
/// A block is four warps here, half the eight-head block, so each thread
/// stages two key requests and two value columns a tile. A missed column or
/// request leaves part of a staged tile stale, which shows as an error far
/// outside the fp16 operand gate on the heads and dimensions that read it,
/// so every head is compared at every depth.
#[test]
fn four_heads_a_kv_head_take_the_tensor_cores_and_match_the_reference() {
    let Some(ctx) = setup() else { return };
    let (q_heads, kv_heads, head_dim) = (16usize, 4usize, 256usize);
    let stream = Cuda::default_stream(&ctx);
    let kernels =
        AttentionKernels::new(&ctx, q_heads, kv_heads, head_dim).expect("kernels compile");
    if std::env::var("LLMCUDA_ATTN_MMA_H4").as_deref() == Ok("0") {
        println!("SKIPPED: LLMCUDA_ATTN_MMA_H4=0 turns the four-head block off");
        return;
    }
    assert!(
        kernels.uses_tensor_cores(16),
        "16 query heads over 4 KV heads at head_dim 256 must take the tensor cores"
    );
    assert_eq!(
        kernels.blocks_per_launch(64),
        4 * 4,
        "four 16-query tiles by four head groups"
    );

    let mut rng = Xorshift64Star::new(0x0A77_4EAD);
    // (cached keys, queries): 16 is one query tile, the rest are ragged.
    const CASES: [(usize, usize); 6] = [(0, 16), (0, 33), (0, 129), (0, 511), (0, 1003), (300, 77)];
    for (offset, n_query) in CASES {
        let n_keys = offset + n_query;
        // The reference needs the whole sequence; only the tail is launched.
        let q_full: Vec<f32> = rng.vec_f32(n_keys * q_heads * head_dim, -1.0, 1.0);
        let k = as_cached(&rng.vec_f32(n_keys * kv_heads * head_dim, -1.0, 1.0));
        let v = as_cached(&rng.vec_f32(n_keys * kv_heads * head_dim, -1.0, 1.0));
        let q_block = &q_full[offset * q_heads * head_dim..];
        let device = run_device(
            &stream, &kernels, q_block, &k, &v, n_query, n_keys, offset, q_heads, head_dim,
        );

        let mut worst_abs = 0.0f32;
        let mut worst_cos = 1.0f32;
        for h in 0..q_heads {
            let kvh = kv_head_for_query_head(h as u32, q_heads as u32, kv_heads as u32) as usize;
            let q_h = head_rows(&q_full, n_keys, q_heads, head_dim, h);
            let k_h = head_rows(&k, n_keys, kv_heads, head_dim, kvh);
            let v_h = head_rows(&v, n_keys, kv_heads, head_dim, kvh);
            let full = causal_attention_streaming(&q_h, &k_h, &v_h);
            let reference: Vec<f32> = full[offset..].iter().flatten().copied().collect();
            let candidate: Vec<f32> = (0..n_query)
                .flat_map(|t| {
                    let base = (t * q_heads + h) * head_dim;
                    device[base..base + head_dim].to_vec()
                })
                .collect();
            let result = compare(&candidate, &reference);
            worst_abs = worst_abs.max(result.max_abs_error);
            worst_cos = worst_cos.min(result.cosine_similarity);
            assert_matches(&candidate, &reference, &MMA_GATE);
        }
        println!(
            "cached {offset:4} + {n_query:4} queries x {q_heads} heads: max_abs={worst_abs:.3e} \
             cosine={worst_cos:.9}"
        );
    }
}

/// One query head a KV head has no group to share and no tensor-core block,
/// so it takes `attn_flash_causal`, the one prefill kernel the real geometry
/// never launches. Its values come from the same binary16 cache as its keys.
#[test]
fn one_query_head_a_kv_head_takes_the_scalar_kernel_and_matches_the_reference() {
    let Some(ctx) = setup() else { return };
    let (q_heads, kv_heads, head_dim) = (4usize, 4usize, 128usize);
    let stream = Cuda::default_stream(&ctx);
    let kernels =
        AttentionKernels::new(&ctx, q_heads, kv_heads, head_dim).expect("kernels compile");
    assert!(
        !kernels.uses_tensor_cores(64),
        "one query head a KV head must not take the tensor cores"
    );

    let mut rng = Xorshift64Star::new(0x5CA1_A12D);
    // (cached keys, queries): a whole query tile, ragged ones, and a block
    // that starts mid-sequence.
    const CASES: [(usize, usize); 5] = [(0, 8), (0, 33), (0, 129), (0, 515), (300, 77)];
    for (offset, n_query) in CASES {
        let n_keys = offset + n_query;
        let q_full: Vec<f32> = rng.vec_f32(n_keys * q_heads * head_dim, -1.0, 1.0);
        let k = as_cached(&rng.vec_f32(n_keys * kv_heads * head_dim, -1.0, 1.0));
        let v = as_cached(&rng.vec_f32(n_keys * kv_heads * head_dim, -1.0, 1.0));
        let q_block = &q_full[offset * q_heads * head_dim..];
        let device = run_device(
            &stream, &kernels, q_block, &k, &v, n_query, n_keys, offset, q_heads, head_dim,
        );

        let mut worst_abs = 0.0f32;
        for h in 0..q_heads {
            let q_h = head_rows(&q_full, n_keys, q_heads, head_dim, h);
            let k_h = head_rows(&k, n_keys, kv_heads, head_dim, h);
            let v_h = head_rows(&v, n_keys, kv_heads, head_dim, h);
            let full = causal_attention_streaming(&q_h, &k_h, &v_h);
            let reference: Vec<f32> = full[offset..].iter().flatten().copied().collect();
            let candidate: Vec<f32> = (0..n_query)
                .flat_map(|t| {
                    let base = (t * q_heads + h) * head_dim;
                    device[base..base + head_dim].to_vec()
                })
                .collect();
            worst_abs = worst_abs.max(compare(&candidate, &reference).max_abs_error);
            assert_matches(&candidate, &reference, &GATE);
        }
        println!(
            "cached {offset:4} + {n_query:4} queries x {q_heads} heads: max_abs={worst_abs:.3e}"
        );
    }
}
