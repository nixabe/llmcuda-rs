//! The Gated DeltaNet kernels the shared differential tests do not reach,
//! on the HIP backend.
//!
//! `gdn_differential.rs` and `gdn_chunked_differential.rs` (the engine's
//! files, shared) cover the decode step, the normalizers, the folded scan and
//! the chunked form. What they leave out is what the engine's Gated DeltaNet
//! block loads for itself — its tests need the block, which is the engine's,
//! or a model file — and the two kernels that block reaches through
//! `GdnChunkedKernels`: the fused prelude and the unfolded scan.
//!
//! Each is held to what it claims to be:
//!
//! - **The fused prelude and the folded scan** to the separate launches they
//!   replace (the convolution, `gdn_silu_split_qkv`, the normalization and
//!   `gdn_scan_prefill`), **bit for bit** — `v`, the normalized `q` and `k`,
//!   the outputs and the advanced states. That is the engine's
//!   `gdn_prelude_differential.rs`, with the convolution on the host, where
//!   ascending taps of rounded products are the device convolution's bits.
//! - **The fused gate prelude** (`gdn_norm_alpha_beta_gates`) to
//!   `gdn_proj_f32` and `gdn_gates` run on its own normalized row, bit for
//!   bit, and its norm, projections and gates to the host.
//! - **The decode step's fused convolution** (`gdn_conv_silu_split_step_batch`)
//!   to the host's convolution step exactly, and its activation and split to
//!   `gdn_silu`, `gdn_silu_split_qkv` and `gdn_split_qkv`, which are held
//!   bitwise to each other and to the host's SiLU within an ulp of `expf`.
//!
//! Skips, and says so, with no HIP runtime.

use std::sync::Arc;

use llmcuda_backend::{Backend, KernelLaunch, LaunchDims, PushArg};
use llmcuda_hip::kernels::gdn_chunked::GdnChunkedKernels;
use llmcuda_hip::{Hip, HipBuffer, HipDevice, HipKernel, HipStream};
use llmcuda_kernels::compare::{Tolerance, assert_matches, compare};
use llmcuda_kernels::norm::{rms_norm, sigmoid, silu, softplus};
use llmcuda_kernels::rng::Xorshift64Star;

const HEAD_DIM: usize = 128;
const QK_HEADS: usize = 2;
const VALUE_HEADS: usize = 4;
const CONV_DIM: usize = (2 * QK_HEADS + VALUE_HEADS) * HEAD_DIM;
const CONV_KERNEL: usize = 4;
const CARRY: usize = CONV_KERNEL - 1;

/// One ulp or two of `expf` against `f32::exp`, and a reduction's order.
const NEAR: Tolerance = Tolerance {
    max_abs_error: 2e-5,
    max_rel_error: 2e-4,
    min_cosine_similarity: 1.0 - 1e-6,
    allow_non_finite: false,
};

/// The same for a contraction's output, which passes through zero, where
/// the relative error says nothing.
const THROUGH_ZERO: Tolerance = Tolerance {
    max_abs_error: 2e-5,
    max_rel_error: f32::INFINITY,
    min_cosine_similarity: 1.0 - 1e-6,
    allow_non_finite: false,
};

fn setup() -> Option<Arc<HipDevice>> {
    if let Some(why) = llmcuda_hip::runtime_unavailable_reason() {
        println!("SKIPPED: no HIP runtime in this environment ({why})");
        return None;
    }
    if Hip::device_count().expect("the runtime counts its devices") == 0 {
        println!("SKIPPED: the HIP runtime sees no device");
        return None;
    }
    Some(Hip::open(0).expect("device 0 opens"))
}

fn kernel(ctx: &Arc<HipDevice>, name: &str) -> HipKernel {
    let module = llmcuda_hip::kernels::load_rust_kernels(ctx).expect("the ported kernels load");
    Hip::kernel(&module, name).expect("the entry point exists")
}

fn up(stream: &Arc<HipStream>, data: &[f32]) -> HipBuffer<f32> {
    Hip::upload(stream, data).expect("upload")
}

fn zeros(stream: &Arc<HipStream>, n: usize) -> HipBuffer<f32> {
    Hip::alloc_zeros::<f32>(stream, n).expect("alloc")
}

fn down(stream: &Arc<HipStream>, buf: &HipBuffer<f32>) -> Vec<f32> {
    Hip::download(stream, buf).expect("download")
}

fn dims(grid: (u32, u32, u32), block: (u32, u32, u32), shared: usize) -> LaunchDims {
    LaunchDims {
        grid_dim: grid,
        block_dim: block,
        shared_mem_bytes: shared as u32,
    }
}

/// Elements of `a` and `b` whose bits differ.
fn differing(a: &[f32], b: &[f32]) -> usize {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .filter(|(x, y)| x.to_bits() != y.to_bits())
        .count()
}

fn same_bits(what: &str, got: &[f32], want: &[f32]) {
    let n = differing(got, want);
    println!("{what}: {n} of {} elements differ in their bits", got.len());
    assert_eq!(n, 0, "{what} is not bit-identical");
}

fn report(what: &str, got: &[f32], want: &[f32], tolerance: &Tolerance) {
    println!("{what}: {}", compare(got, want));
    assert_matches(got, want, tolerance);
}

/// The causal depthwise convolution of one sequence, its carried cache
/// standing in for negative positions: ascending taps, each product rounded
/// before it is added, which is `conv1d_causal_depthwise`'s arithmetic.
fn host_conv(x: &[f32], weight: &[f32], cache: &[f32], seq_len: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; seq_len * CONV_DIM];
    for t in 0..seq_len {
        for ch in 0..CONV_DIM {
            let mut acc = 0.0f32;
            for i in 0..CONV_KERNEL {
                let u = t as isize - CARRY as isize + i as isize;
                let xv = if u >= 0 {
                    x[u as usize * CONV_DIM + ch]
                } else {
                    cache[ch * CARRY + (u + CARRY as isize) as usize]
                };
                acc += xv * weight[ch * CONV_KERNEL + i];
            }
            out[t * CONV_DIM + ch] = acc;
        }
    }
    out
}

/// `gdn_silu_split_qkv` over `tokens` rows of `conv`, into fresh buffers:
/// (silu, q, k, v).
fn silu_split(
    ctx: &Arc<HipDevice>,
    stream: &Arc<HipStream>,
    conv: &HipBuffer<f32>,
    tokens: usize,
) -> [HipBuffer<f32>; 4] {
    let k_silu_split = kernel(ctx, "gdn_silu_split_qkv");
    let mut silu = zeros(stream, tokens * CONV_DIM);
    let mut q = zeros(stream, tokens * QK_HEADS * HEAD_DIM);
    let mut k = zeros(stream, tokens * QK_HEADS * HEAD_DIM);
    let mut v = zeros(stream, tokens * VALUE_HEADS * HEAD_DIM);
    let (hd, qh, vh) = (HEAD_DIM as i32, QK_HEADS as i32, VALUE_HEADS as i32);
    let mut b = Hip::launch(stream, &k_silu_split);
    b.arg(conv)
        .arg(&mut silu)
        .arg(&mut q)
        .arg(&mut k)
        .arg(&mut v)
        .arg(&hd)
        .arg(&qh)
        .arg(&vh);
    // SAFETY: grid (value_heads, tokens), a thread per head element, over
    // buffers of exactly the extents the kernel indexes.
    unsafe {
        b.launch(dims(
            (VALUE_HEADS as u32, tokens as u32, 1),
            (HEAD_DIM as u32, 1, 1),
            0,
        ))
    }
    .expect("launch");
    drop(b);
    [silu, q, k, v]
}

fn prelude_case(seed: u64, n: usize, seq_len: usize) {
    let Some(ctx) = setup() else { return };
    let stream = Hip::default_stream(&ctx);
    let mut rng = Xorshift64Star::new(seed);
    let total = n * seq_len;
    println!("{n} sequence(s) of {seq_len} tokens");

    let x = rng.vec_f32(total * CONV_DIM, -1.0, 1.0);
    let weight = rng.vec_f32(CONV_DIM * CONV_KERNEL, -0.5, 0.5);
    let caches: Vec<Vec<f32>> = (0..n)
        .map(|_| rng.vec_f32(CONV_DIM * CARRY, -1.0, 1.0))
        .collect();
    let state_len = VALUE_HEADS * HEAD_DIM * HEAD_DIM;
    let states: Vec<Vec<f32>> = (0..n)
        .map(|_| rng.vec_f32(state_len, -0.05, 0.05))
        .collect();
    let log_decay = rng.vec_f32(total * VALUE_HEADS, -2.0, -0.01);
    let beta = rng.vec_f32(total * VALUE_HEADS, 0.05, 0.95);

    let mut kernels =
        GdnChunkedKernels::new(&ctx, HEAD_DIM, VALUE_HEADS, QK_HEADS, 64).expect("kernels compile");
    let d_log_decay = up(&stream, &log_decay);
    let d_beta = up(&stream, &beta);

    // The separate form: the convolution (on the host), the activation and
    // split, then the unfolded scan, which normalizes q and k itself.
    let conv: Vec<f32> = (0..n)
        .flat_map(|z| {
            let xs = &x[z * seq_len * CONV_DIM..(z + 1) * seq_len * CONV_DIM];
            host_conv(xs, &weight, &caches[z], seq_len)
        })
        .collect();
    let d_conv = up(&stream, &conv);
    let [_, q_a, k_a, v_a] = silu_split(&ctx, &stream, &d_conv, total);
    let mut states_a: Vec<_> = states.iter().map(|s| up(&stream, s)).collect();
    let ptrs_a: Vec<u64> = states_a
        .iter_mut()
        .map(|s| Hip::address(s, &stream).raw())
        .collect();
    let mut out_a = zeros(&stream, total * VALUE_HEADS * HEAD_DIM);
    let mut scratch_a = kernels.scratch(&stream, total).expect("scratch");
    kernels.set_scan_fold(false);
    // SAFETY: each pointer is one live state of this test's, held for the
    // call, all distinct.
    unsafe {
        kernels.scan_batch_raw(
            &stream,
            &mut scratch_a,
            &ptrs_a,
            &q_a,
            &k_a,
            &v_a,
            &d_log_decay,
            &d_beta,
            &mut out_a,
            seq_len,
        )
    }
    .expect("separate scan");

    // The fused form: the prelude, then the folded scan.
    let d_x = up(&stream, &x);
    let d_weight = up(&stream, &weight);
    let d_caches: Vec<_> = caches.iter().map(|c| up(&stream, c)).collect();
    let cache_ptrs: Vec<u64> = d_caches
        .iter()
        .map(|c| Hip::address(c, &stream).raw())
        .collect();
    let mut states_b: Vec<_> = states.iter().map(|s| up(&stream, s)).collect();
    let ptrs_b: Vec<u64> = states_b
        .iter_mut()
        .map(|s| Hip::address(s, &stream).raw())
        .collect();
    let mut v_b = zeros(&stream, total * VALUE_HEADS * HEAD_DIM);
    let mut out_b = zeros(&stream, total * VALUE_HEADS * HEAD_DIM);
    let mut scratch_b = kernels.scratch(&stream, total).expect("scratch");
    kernels.set_scan_fold(true);
    // SAFETY: as above; each cache pointer is a live `[conv_dim][carry]`
    // buffer of this test's, only read.
    unsafe {
        kernels.prelude_scan_batch_raw(
            &stream,
            &mut scratch_b,
            &ptrs_b,
            &cache_ptrs,
            &d_x,
            &d_weight,
            CONV_KERNEL,
            &mut v_b,
            &d_log_decay,
            &d_beta,
            &mut out_b,
            seq_len,
        )
    }
    .expect("fused scan");

    let qk = total * QK_HEADS * HEAD_DIM;
    let (qa, ka) = scratch_a.normalized();
    let (qb, kb) = scratch_b.normalized();
    same_bits("activated v", &down(&stream, &v_b), &down(&stream, &v_a));
    same_bits(
        "normalized q",
        &down(&stream, qb)[..qk],
        &down(&stream, qa)[..qk],
    );
    same_bits(
        "normalized k",
        &down(&stream, kb)[..qk],
        &down(&stream, ka)[..qk],
    );
    same_bits(
        "scan output",
        &down(&stream, &out_b),
        &down(&stream, &out_a),
    );
    for (z, (a, b)) in states_a.iter().zip(&states_b).enumerate() {
        same_bits(
            &format!("state of sequence {z}"),
            &down(&stream, b),
            &down(&stream, a),
        );
    }
    let decay: Vec<f32> = log_decay.iter().map(|v| v.exp()).collect();
    report(
        "prelude decay",
        &down(&stream, scratch_b.decay())[..total * VALUE_HEADS],
        &decay,
        &NEAR,
    );

    // And the activated value stream against the host's SiLU.
    let want_v: Vec<f32> = (0..total)
        .flat_map(|t| {
            let row = &conv[t * CONV_DIM..(t + 1) * CONV_DIM];
            row[2 * QK_HEADS * HEAD_DIM..].iter().map(|&c| silu(c))
        })
        .collect();
    report("activated v", &down(&stream, &v_a), &want_v, &NEAR);
}

#[test]
fn a_chunk_shorter_than_the_convolutions_carry_is_the_separate_launches() {
    prelude_case(0x6D2E_0001, 1, 2);
}

#[test]
fn three_ragged_sequences_are_the_separate_launches() {
    prelude_case(0x6D2E_0002, 3, 37);
}

#[test]
fn eight_sequences_fill_every_pointer_slot() {
    prelude_case(0x6D2E_0003, 8, 9);
}

#[test]
fn the_fused_gate_prelude_is_its_projections_and_gates() {
    let Some(ctx) = setup() else { return };
    let stream = Hip::default_stream(&ctx);
    let mut rng = Xorshift64Star::new(0x6A7E_0001);
    // Past 2,048 so both the eight-wide and the single-step walks run, and
    // the projection's sixteen-wide and single-step chains with them.
    let (k_dim, heads, tokens) = (2304usize, 4usize, 3usize);
    let eps = 1e-6f32;

    let x = rng.vec_f32(tokens * k_dim, -1.0, 1.0);
    let norm_weight = rng.vec_f32(k_dim, 0.5, 1.5);
    let w_alpha = rng.vec_f32(heads * k_dim, -0.05, 0.05);
    let w_beta = rng.vec_f32(heads * k_dim, -0.05, 0.05);
    // One head's bias pushes softplus past its passthrough at 20.
    let dt_bias = vec![-1.0f32, 0.5, 25.0, 3.0];
    let ssm_a = rng.vec_f32(heads, -8.0, -0.5);

    let (d_x, d_nw) = (up(&stream, &x), up(&stream, &norm_weight));
    let (d_wa, d_wb) = (up(&stream, &w_alpha), up(&stream, &w_beta));
    let (d_dt, d_a) = (up(&stream, &dt_bias), up(&stream, &ssm_a));
    let per_head = tokens * heads;
    let mut alpha = zeros(&stream, per_head);
    let mut beta_raw = zeros(&stream, per_head);
    let mut a_softplus = zeros(&stream, per_head);
    let mut log_decay = zeros(&stream, per_head);
    let mut beta = zeros(&stream, per_head);
    let mut normed = zeros(&stream, tokens * k_dim);

    let fused = kernel(&ctx, "gdn_norm_alpha_beta_gates");
    let (kd, nh, nt) = (k_dim as i32, heads as i32, tokens as i32);
    let mut b = Hip::launch(&stream, &fused);
    b.arg(&d_wa)
        .arg(&d_wb)
        .arg(&d_x)
        .arg(&d_dt)
        .arg(&d_a)
        .arg(&mut alpha)
        .arg(&mut beta_raw)
        .arg(&mut a_softplus)
        .arg(&mut log_decay)
        .arg(&mut beta)
        .arg(&kd)
        .arg(&nh)
        .arg(&nt)
        .arg(&d_nw)
        .arg(&mut normed)
        .arg(&eps);
    // SAFETY: grid (heads, tokens) of 256 threads with k_dim + 32 floats of
    // shared memory, k_dim at most 4,096; every buffer is the kernel's
    // documented extent.
    unsafe {
        b.launch(dims(
            (heads as u32, tokens as u32, 1),
            (256, 1, 1),
            (k_dim + 32) * 4,
        ))
    }
    .expect("launch");
    drop(b);
    let normed_h = down(&stream, &normed);
    let alpha_h = down(&stream, &alpha);
    let beta_raw_h = down(&stream, &beta_raw);

    // The norm against the host's.
    let want_normed: Vec<f32> = x
        .chunks(k_dim)
        .flat_map(|row| rms_norm(row, &norm_weight, eps))
        .collect();
    report("normalized row", &normed_h, &want_normed, &NEAR);

    // The projections against `gdn_proj_f32` on the row it wrote, bitwise,
    // and against the host's.
    let proj = kernel(&ctx, "gdn_proj_f32");
    let rows_per_block = 4u32;
    let project = |w: &HipBuffer<f32>| {
        let mut out = zeros(&stream, per_head);
        let mut b = Hip::launch(&stream, &proj);
        b.arg(w).arg(&normed).arg(&mut out).arg(&kd).arg(&nh);
        // SAFETY: a warp per output row, (ceil(rows / 4), tokens) blocks of
        // (32, 4); the weight holds heads rows of k_dim and the input
        // tokens rows of k_dim.
        unsafe {
            b.launch(dims(
                ((heads as u32).div_ceil(rows_per_block), tokens as u32, 1),
                (32, rows_per_block, 1),
                0,
            ))
        }
        .expect("launch");
        drop(b);
        down(&stream, &out)
    };
    same_bits("alpha against gdn_proj_f32", &alpha_h, &project(&d_wa));
    same_bits("beta against gdn_proj_f32", &beta_raw_h, &project(&d_wb));
    let host_proj = |w: &[f32]| -> Vec<f32> {
        (0..tokens)
            .flat_map(|t| {
                let row = &normed_h[t * k_dim..(t + 1) * k_dim];
                (0..heads).map(move |h| {
                    let wr = &w[h * k_dim..(h + 1) * k_dim];
                    wr.iter()
                        .zip(row)
                        .map(|(&a, &b)| a as f64 * b as f64)
                        .sum::<f64>() as f32
                })
            })
            .collect()
    };
    report("alpha", &alpha_h, &host_proj(&w_alpha), &THROUGH_ZERO);
    report("beta_raw", &beta_raw_h, &host_proj(&w_beta), &THROUGH_ZERO);

    // The gates against `gdn_gates` on its own projections, bitwise, and
    // against the host's.
    let gates = kernel(&ctx, "gdn_gates");
    let mut sp2 = zeros(&stream, per_head);
    let mut ld2 = zeros(&stream, per_head);
    let mut beta2 = zeros(&stream, per_head);
    let n = per_head as i64;
    let mut b = Hip::launch(&stream, &gates);
    b.arg(&alpha)
        .arg(&beta_raw)
        .arg(&d_dt)
        .arg(&d_a)
        .arg(&mut sp2)
        .arg(&mut ld2)
        .arg(&mut beta2)
        .arg(&nh)
        .arg(&n);
    // SAFETY: a grid-stride loop over n elements of buffers that hold n;
    // the per-head inputs hold heads.
    unsafe { b.launch(dims((1, 1, 1), (256, 1, 1), 0)) }.expect("launch");
    drop(b);
    let (sp_h, ld_h, beta_h) = (
        down(&stream, &a_softplus),
        down(&stream, &log_decay),
        down(&stream, &beta),
    );
    same_bits("softplus against gdn_gates", &sp_h, &down(&stream, &sp2));
    same_bits("log-decay against gdn_gates", &ld_h, &down(&stream, &ld2));
    same_bits("beta against gdn_gates", &beta_h, &down(&stream, &beta2));
    let at = |i: usize| i % heads;
    let want_sp: Vec<f32> = (0..per_head)
        .map(|i| softplus(alpha_h[i] + dt_bias[at(i)]))
        .collect();
    let want_ld: Vec<f32> = (0..per_head).map(|i| want_sp[i] * ssm_a[at(i)]).collect();
    let want_beta: Vec<f32> = beta_raw_h.iter().map(|&v| sigmoid(v)).collect();
    report("softplus", &sp_h, &want_sp, &NEAR);
    report("log-decay", &ld_h, &want_ld, &NEAR);
    report("beta", &beta_h, &want_beta, &NEAR);
    assert_eq!(
        sp_h[2], want_sp[2],
        "softplus at alpha + 25 passes its input through"
    );
}

#[test]
fn the_activation_and_split_kernels_agree_with_each_other_and_the_host() {
    let Some(ctx) = setup() else { return };
    let stream = Hip::default_stream(&ctx);
    let mut rng = Xorshift64Star::new(0x5115_0001);
    let tokens = 5;
    let conv = rng.vec_f32(tokens * CONV_DIM, -6.0, 6.0);
    let d_conv = up(&stream, &conv);

    // gdn_silu alone, against the host and against the fused split's row.
    let silu_k = kernel(&ctx, "gdn_silu");
    let mut alone = zeros(&stream, tokens * CONV_DIM);
    let n = (tokens * CONV_DIM) as i64;
    let mut b = Hip::launch(&stream, &silu_k);
    b.arg(&d_conv).arg(&mut alone).arg(&n);
    // SAFETY: a grid-stride loop over n elements of buffers that hold n.
    unsafe { b.launch(dims((4, 1, 1), (256, 1, 1), 0)) }.expect("launch");
    drop(b);
    let alone = down(&stream, &alone);
    let want: Vec<f32> = conv.iter().map(|&v| silu(v)).collect();
    report("gdn_silu", &alone, &want, &NEAR);

    let [silu_row, q, k, v] = silu_split(&ctx, &stream, &d_conv, tokens);
    same_bits(
        "gdn_silu_split_qkv's row against gdn_silu",
        &down(&stream, &silu_row),
        &alone,
    );

    // gdn_split_qkv of the activated row is the fused split's q, k and v.
    let split = kernel(&ctx, "gdn_split_qkv");
    let mut q2 = zeros(&stream, tokens * QK_HEADS * HEAD_DIM);
    let mut k2 = zeros(&stream, tokens * QK_HEADS * HEAD_DIM);
    let mut v2 = zeros(&stream, tokens * VALUE_HEADS * HEAD_DIM);
    let (hd, qh, vh) = (HEAD_DIM as i32, QK_HEADS as i32, VALUE_HEADS as i32);
    let mut b = Hip::launch(&stream, &split);
    b.arg(&silu_row)
        .arg(&mut q2)
        .arg(&mut k2)
        .arg(&mut v2)
        .arg(&hd)
        .arg(&qh)
        .arg(&vh);
    // SAFETY: grid (value_heads, tokens), a thread per head element.
    unsafe {
        b.launch(dims(
            (VALUE_HEADS as u32, tokens as u32, 1),
            (HEAD_DIM as u32, 1, 1),
            0,
        ))
    }
    .expect("launch");
    drop(b);
    same_bits("q", &down(&stream, &q2), &down(&stream, &q));
    same_bits("k", &down(&stream, &k2), &down(&stream, &k));
    same_bits("v", &down(&stream, &v2), &down(&stream, &v));

    // And the split lands each slice where the layout says.
    let key_dim = QK_HEADS * HEAD_DIM;
    let want_q: Vec<f32> = (0..tokens)
        .flat_map(|t| alone[t * CONV_DIM..t * CONV_DIM + key_dim].to_vec())
        .collect();
    let want_k: Vec<f32> = (0..tokens)
        .flat_map(|t| alone[t * CONV_DIM + key_dim..t * CONV_DIM + 2 * key_dim].to_vec())
        .collect();
    let want_v: Vec<f32> = (0..tokens)
        .flat_map(|t| alone[t * CONV_DIM + 2 * key_dim..(t + 1) * CONV_DIM].to_vec())
        .collect();
    same_bits("q slice", &down(&stream, &q), &want_q);
    same_bits("k slice", &down(&stream, &k), &want_k);
    same_bits("v slice", &down(&stream, &v), &want_v);
}

#[test]
fn the_decode_steps_fused_convolution_is_the_hosts_step() {
    let Some(ctx) = setup() else { return };
    let stream = Hip::default_stream(&ctx);
    let mut rng = Xorshift64Star::new(0xC0DE_0001);
    let seqs = 3;
    let x = rng.vec_f32(seqs * CONV_DIM, -1.0, 1.0);
    let weight = rng.vec_f32(CONV_DIM * CONV_KERNEL, -0.5, 0.5);
    let states: Vec<Vec<f32>> = (0..seqs)
        .map(|_| rng.vec_f32(CONV_DIM * CARRY, -1.0, 1.0))
        .collect();

    // The host step: output, then each cache shifted with the token appended.
    let mut want_states = states.clone();
    let mut want_raw = vec![0.0f32; seqs * CONV_DIM];
    for z in 0..seqs {
        for ch in 0..CONV_DIM {
            let s = &mut want_states[z][ch * CARRY..(ch + 1) * CARRY];
            let w = &weight[ch * CONV_KERNEL..(ch + 1) * CONV_KERNEL];
            let xv = x[z * CONV_DIM + ch];
            let mut acc = 0.0f32;
            for i in 0..CARRY {
                acc += s[i] * w[i];
            }
            acc += xv * w[CARRY];
            s.rotate_left(1);
            s[CARRY - 1] = xv;
            want_raw[z * CONV_DIM + ch] = acc;
        }
    }

    let d_x = up(&stream, &x);
    let d_w = up(&stream, &weight);
    let mut d_states: Vec<_> = states.iter().map(|s| up(&stream, s)).collect();
    let ptrs: Vec<u64> = d_states
        .iter_mut()
        .map(|s| Hip::address(s, &stream).raw())
        .collect();
    let mut slots = [ptrs[0]; 8];
    slots[..seqs].copy_from_slice(&ptrs);
    let mut raw = zeros(&stream, seqs * CONV_DIM);
    let mut silu_row = zeros(&stream, seqs * CONV_DIM);
    let mut q = zeros(&stream, seqs * QK_HEADS * HEAD_DIM);
    let mut k = zeros(&stream, seqs * QK_HEADS * HEAD_DIM);
    let mut v = zeros(&stream, seqs * VALUE_HEADS * HEAD_DIM);
    let step = kernel(&ctx, "gdn_conv_silu_split_step_batch");
    let (hd, qh, vh, ck) = (
        HEAD_DIM as i32,
        QK_HEADS as i32,
        VALUE_HEADS as i32,
        CONV_KERNEL as i32,
    );
    let mut b = Hip::launch(&stream, &step);
    b.arg(&d_x).arg(&d_w);
    for slot in &slots {
        b.arg(slot);
    }
    b.arg(&mut raw)
        .arg(&mut silu_row)
        .arg(&mut q)
        .arg(&mut k)
        .arg(&mut v)
        .arg(&hd)
        .arg(&qh)
        .arg(&vh)
        .arg(&ck);
    // SAFETY: grid (value_heads, sequences), a thread per head element; the
    // used slots are this test's distinct live caches of conv_dim * carry.
    unsafe {
        b.launch(dims(
            (VALUE_HEADS as u32, seqs as u32, 1),
            (HEAD_DIM as u32, 1, 1),
            0,
        ))
    }
    .expect("launch");
    drop(b);

    same_bits("raw convolution", &down(&stream, &raw), &want_raw);
    for (z, (got, want)) in d_states.iter().zip(&want_states).enumerate() {
        same_bits(
            &format!("advanced cache of sequence {z}"),
            &down(&stream, got),
            want,
        );
    }
    // The activation and split are `gdn_silu_split_qkv`'s on the raw row.
    let [s2, q2, k2, v2] = silu_split(&ctx, &stream, &raw, seqs);
    same_bits(
        "activated row",
        &down(&stream, &silu_row),
        &down(&stream, &s2),
    );
    same_bits("q", &down(&stream, &q), &down(&stream, &q2));
    same_bits("k", &down(&stream, &k), &down(&stream, &k2));
    same_bits("v", &down(&stream, &v), &down(&stream, &v2));
    let want_silu: Vec<f32> = want_raw.iter().map(|&c| silu(c)).collect();
    report(
        "activated row",
        &down(&stream, &silu_row),
        &want_silu,
        &NEAR,
    );
}
