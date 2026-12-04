//! Differential test: the `qwen4exp` kernels against the scalar reference in
//! `llmcuda_kernels::qwen4`.
//!
//! These are the operations Qwen4 adds to the layers Qwen3.6 already runs:
//! the stream mixer and its combine, the Gated DeltaNet's sigmoid output
//! gate, and the n-gram hash embedding's gather, gate and convolution.
//!
//! ## What is compared
//!
//! Each kernel alone, on synthetic activations at the model's real widths
//! (four streams of 2,048, a 256-wide bottleneck, sixteen 128-wide table
//! rows). The mixer's two projections are not under test here — the engine
//! launches them through kernels with their own differentials — so the test
//! runs them on the host and hands the device their outputs.
//!
//! The n-gram convolution carries nine positions of history between launches.
//! It is run over one sequence in uneven pieces, including pieces shorter
//! than the history and a single position, and held to the reference's one
//! pass over the whole sequence: a history that advanced wrongly would
//! disagree at the first position after a boundary.
//!
//! ## Gates
//!
//! The table gather is one multiply per element and is gated at exact
//! equality. Everything else differs from the reference by a reduction's
//! order (a shuffle tree against a sequential sum) and by `expf` against
//! `f32::exp`; the tolerance is the one `layer_ops_differential.rs` measured
//! for RMSNorm and its fused forms, which these are built from.
//!
//! SKIPS — reporting that it skipped — without a driver or a supported
//! device. It needs no model file.

use std::sync::Arc;

use cudarc::driver::CudaContext;
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_cuda::device::{DeviceInfo, driver_available};
use llmcuda_cuda::kernels::qwen4::{EngramShape, Qwen4Kernels, Streams};
use llmcuda_kernels::compare::{Tolerance, assert_matches, compare};
use llmcuda_kernels::norm::sigmoid;
use llmcuda_kernels::quant::{BLOCK_IQ4_NL_BYTES, dequantize_row_iq4_nl};
use llmcuda_kernels::qwen4::{EngramWeights, engram, project, stream_combine, stream_mix};
use llmcuda_kernels::rng::Xorshift64Star;
use llmcuda_model::EngramConfig;
use llmcuda_model::config::{ENGRAM_MAX_HEADS, ENGRAM_MAX_NGRAM};

const EPS: f32 = 1e-6;

/// The model's own residual geometry.
const G: Streams = Streams {
    hidden: 2048,
    streams: 4,
    rank: 256,
};

/// A reduction's order and one ulp of `expf`, through at most two of each.
///
/// Measured worst cases on the tensors this gates: `max_abs = 1.9e-6`,
/// `max_rel = 1.5e-6` (the grouped norm, the gated value), cosine 1.
const GATE: Tolerance = Tolerance {
    max_abs_error: 2e-5,
    max_rel_error: 2e-4,
    min_cosine_similarity: 1.0 - 1e-6,
    allow_non_finite: false,
};

/// The same, for tensors whose elements pass through zero: a projection's
/// output, a convolution's, a residual sum. `compare` floors the relative
/// error's denominator, so an element near zero reports the absolute error
/// over that floor and says nothing — measured `max_rel = 0.24` at an element
/// of magnitude 1e-5 beside `max_abs = 3.3e-6` over the whole tensor. Those
/// are gated on the absolute error and the cosine alone.
const THROUGH_ZERO: Tolerance = Tolerance {
    max_abs_error: 2e-5,
    max_rel_error: f32::INFINITY,
    min_cosine_similarity: 1.0 - 1e-6,
    allow_non_finite: false,
};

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

fn report(what: &str, got: &[f32], want: &[f32], tolerance: &Tolerance) {
    println!("{what}: {}", compare(got, want));
    assert_matches(got, want, tolerance);
}

#[test]
fn the_stream_mixer_and_combine_match_the_reference() {
    let Some(ctx) = setup() else { return };
    let stream = ctx.default_stream();
    let kernels = Qwen4Kernels::new(&ctx).expect("kernels load");
    let mut rng = Xorshift64Star::new(0x0514_4E44);
    let positions = 5;
    let (n, wide, row) = (G.hidden, G.wide(), G.bottleneck_row());

    // Streams of different scales, so a gain row applied to the wrong stream
    // or a norm reduced over the wrong span cannot pass.
    let mut residual = rng.vec_f32(positions * wide, -1.0, 1.0);
    for (i, v) in residual.iter_mut().enumerate() {
        *v *= 0.5 + (i / n % G.streams) as f32;
    }
    let norm = rng.vec_f32(wide, 0.5, 1.5);
    let down = rng.vec_f32(row * wide, -0.05, 0.05);
    let up = rng.vec_f32(wide * G.rank, -0.2, 0.2);
    let output = rng.vec_f32(positions * n, -1.0, 1.0);

    let want: Vec<_> = residual
        .chunks(wide)
        .map(|r| stream_mix(r, &norm, &down, &up, n, EPS))
        .collect();
    let flat = |f: fn(&llmcuda_kernels::qwen4::Mixed) -> &Vec<f32>| -> Vec<f32> {
        want.iter().flat_map(|m| f(m).iter().copied()).collect()
    };

    // 1. the grouped norm.
    let d_residual = Cuda::upload(&stream, &residual).expect("upload");
    let d_norm = Cuda::upload(&stream, &norm).expect("upload");
    let mut d_xn = Cuda::alloc_zeros::<f32>(&stream, positions * wide).expect("alloc");
    kernels
        .stream_norm(&stream, G, &d_residual, &d_norm, &mut d_xn, positions, EPS)
        .expect("stream norm");
    let xn = Cuda::download(&stream, &d_xn).expect("read back");
    report("normalized", &xn, &flat(|m| &m.normalized), &GATE);

    // 2. the bottleneck, from the host's projection of the device's norm.
    let lo = project(&down, wide, &xn);
    let mut d_lo = Cuda::upload(&stream, &lo).expect("upload");
    kernels
        .mix_bottleneck(&stream, G, &mut d_lo, positions, row)
        .expect("bottleneck");
    let lo = Cuda::download(&stream, &d_lo).expect("read back");
    let inject: Vec<f32> = lo.chunks(row).flat_map(|r| r[G.rank..].to_vec()).collect();
    report("inject", &inject, &flat(|m| &m.inject), &GATE);

    // 3. the gated mean, from the host's projection of the device's bottleneck.
    let bottleneck: Vec<f32> = lo.chunks(row).flat_map(|r| r[..G.rank].to_vec()).collect();
    let gate = project(&up, G.rank, &bottleneck);
    report("gate", &gate, &flat(|m| &m.gate), &THROUGH_ZERO);
    let d_gate = Cuda::upload(&stream, &gate).expect("upload");
    let mut d_mixed = Cuda::alloc_zeros::<f32>(&stream, positions * n).expect("alloc");
    kernels
        .mix_gate(&stream, G, &d_xn, &d_gate, &mut d_mixed, positions)
        .expect("mix gate");
    let mixed = Cuda::download(&stream, &d_mixed).expect("read back");
    report("mixed", &mixed, &flat(|m| &m.input), &THROUGH_ZERO);

    // 4. the combine, reading its weights from the bottleneck rows' tails.
    let mut want_residual = residual.clone();
    for ((r, o), m) in want_residual
        .chunks_mut(wide)
        .zip(output.chunks(n))
        .zip(&want)
    {
        stream_combine(r, o, &m.inject);
    }
    let mut d_residual = d_residual;
    let d_output = Cuda::upload(&stream, &output).expect("upload");
    kernels
        .combine(&stream, G, &mut d_residual, &d_output, &d_lo, positions)
        .expect("combine");
    let combined = Cuda::download(&stream, &d_residual).expect("read back");
    report("combined", &combined, &want_residual, &THROUGH_ZERO);
}

#[test]
fn the_head_mixer_has_no_injection_rows() {
    let Some(ctx) = setup() else { return };
    let stream = ctx.default_stream();
    let kernels = Qwen4Kernels::new(&ctx).expect("kernels load");
    let mut rng = Xorshift64Star::new(0x0514_4EAD);
    let positions = 3;
    let lo = rng.vec_f32(positions * G.rank, -8.0, 8.0);
    let mut d_lo = Cuda::upload(&stream, &lo).expect("upload");
    kernels
        .mix_bottleneck(&stream, G, &mut d_lo, positions, G.rank)
        .expect("bottleneck");
    let got = Cuda::download(&stream, &d_lo).expect("read back");
    let want: Vec<f32> = lo
        .iter()
        .map(|v| llmcuda_kernels::norm::silu(v / G.streams as f32))
        .collect();
    report("head bottleneck", &got, &want, &GATE);
}

#[test]
fn the_delta_net_tail_gates_with_a_sigmoid() {
    let Some(ctx) = setup() else { return };
    let stream = ctx.default_stream();
    let kernels = Qwen4Kernels::new(&ctx).expect("kernels load");
    let mut rng = Xorshift64Star::new(0x0514_7A11);
    // 32 value heads of 128, three positions.
    let (rows, width) = (3 * 32, 128);
    let x = rng.vec_f32(rows * width, -3.0, 3.0);
    let weight = rng.vec_f32(width, 0.5, 1.5);
    let gate = rng.vec_f32(rows * width, -12.0, 12.0);

    let d_x = Cuda::upload(&stream, &x).expect("upload");
    let d_w = Cuda::upload(&stream, &weight).expect("upload");
    let d_gate = Cuda::upload(&stream, &gate).expect("upload");
    let mut d_normed = Cuda::alloc_zeros::<f32>(&stream, rows * width).expect("alloc");
    let mut d_out = Cuda::alloc_zeros::<f32>(&stream, rows * width).expect("alloc");
    kernels
        .rms_norm_sigmoid(
            &stream,
            &d_x,
            &d_w,
            &d_gate,
            &mut d_normed,
            &mut d_out,
            rows,
            width,
            EPS,
        )
        .expect("tail");
    let got = Cuda::download(&stream, &d_out).expect("read back");
    let want: Vec<f32> = x
        .chunks(width)
        .zip(gate.chunks(width))
        .flat_map(|(x, g)| {
            llmcuda_kernels::norm::rms_norm(x, &weight, EPS)
                .into_iter()
                .zip(g)
                .map(|(n, g)| n * sigmoid(*g))
                .collect::<Vec<_>>()
        })
        .collect();
    report("gated tail", &got, &want, &GATE);
    // A SiLU gate here would differ by the factor `gate`, which spans +-12.
}

#[test]
fn the_table_gather_dequantizes_iq4_nl_rows_exactly() {
    let Some(ctx) = setup() else { return };
    let stream = ctx.default_stream();
    let kernels = Qwen4Kernels::new(&ctx).expect("kernels load");
    let e = EngramShape {
        row_dim: 128,
        heads: 16,
        kernel: 4,
        dilation: 3,
    };
    // A table of arbitrary bytes: every nibble value and every scale bit
    // pattern short of the binary16 specials, which a quantizer never emits.
    let table_rows = 4096usize;
    let mut rng = Xorshift64Star::new(0x0514_6A74);
    let mut table = vec![0u8; table_rows * e.row_bytes()];
    for block in table.chunks_mut(BLOCK_IQ4_NL_BYTES) {
        let scale = half::f16::from_f32(rng.vec_f32(1, -0.02, 0.02)[0]);
        block[..2].copy_from_slice(&scale.to_bits().to_le_bytes());
        for b in &mut block[2..] {
            *b = (rng.vec_f32(1, 0.0, 256.0)[0] as u32).min(255) as u8;
        }
    }
    let rows: Vec<i32> = (0..3 * e.heads)
        .map(|i| ((i * 2654435761usize) % table_rows) as i32)
        .chain([0, table_rows as i32 - 1])
        .collect();

    let d_table = Cuda::upload(&stream, &table).expect("upload");
    let d_rows = Cuda::upload(&stream, &rows).expect("upload");
    let mut d_out = Cuda::alloc_zeros::<f32>(&stream, rows.len() * e.row_dim).expect("alloc");
    kernels
        .engram_gather(&stream, e, &d_table, &d_rows, &mut d_out, rows.len())
        .expect("gather");
    let got = Cuda::download(&stream, &d_out).expect("read back");
    let want: Vec<f32> = rows
        .iter()
        .flat_map(|&r| {
            dequantize_row_iq4_nl(&table[r as usize * e.row_bytes()..][..e.row_bytes()])
                .expect("whole blocks")
        })
        .collect();
    report("gathered rows", &got, &want, &Tolerance::exact());
}

#[test]
fn the_ngram_embedding_matches_the_reference_across_uneven_pieces() {
    let Some(ctx) = setup() else { return };
    let stream = ctx.default_stream();
    let kernels = Qwen4Kernels::new(&ctx).expect("kernels load");
    let shape = EngramShape {
        row_dim: 128,
        heads: 16,
        kernel: 4,
        dilation: 3,
    };
    let config = EngramConfig {
        layer: 1,
        ngram: shape.dilation as u32,
        heads_per_ngram: 8,
        conv_kernel: shape.kernel as u32,
        eos_token: 0,
        image_token: 0,
        row_dim: shape.row_dim as u32,
        table_rows: 0,
        multipliers: [0; ENGRAM_MAX_NGRAM],
        head_offsets: [0; ENGRAM_MAX_HEADS],
        head_rows: [0; ENGRAM_MAX_HEADS],
    };
    let (n, wide, emb) = (G.hidden, G.wide(), shape.embedding());
    let positions = 31;
    let mut rng = Xorshift64Star::new(0x0514_E46A);

    let embeddings = rng.vec_f32(positions * emb, -0.1, 0.1);
    let residual = rng.vec_f32(positions * wide, -1.0, 1.0);
    let key = rng.vec_f32(wide * emb, -0.5, 0.5);
    let value = rng.vec_f32(n * emb, -0.5, 0.5);
    let norm_key = rng.vec_f32(wide, 0.5, 1.5);
    let norm_query = rng.vec_f32(wide, 0.5, 1.5);
    let norm_conv = rng.vec_f32(wide, 0.5, 1.5);
    let conv = rng.vec_f32(wide * shape.kernel, -0.5, 0.5);

    // The reference: one pass over the whole sequence.
    let mut want_residual = residual.clone();
    let (want_gate, want_gated, want_conv) = engram(
        &config,
        &EngramWeights {
            key: &key,
            value: &value,
            norm_key: &norm_key,
            norm_query: &norm_query,
            norm_conv: &norm_conv,
            conv: &conv,
        },
        &embeddings,
        &mut want_residual,
        n,
        EPS,
    );

    // The device: the same sequence in pieces, carrying the history. The
    // projections are the host's.
    let d_norm_key = Cuda::upload(&stream, &norm_key).expect("upload");
    let d_norm_query = Cuda::upload(&stream, &norm_query).expect("upload");
    let d_norm_conv = Cuda::upload(&stream, &norm_conv).expect("upload");
    let d_conv = Cuda::upload(&stream, &conv).expect("upload");
    let mut d_history = Cuda::alloc_zeros::<f32>(&stream, shape.history() * wide).expect("alloc");
    let (mut got_gate, mut got_gated, mut got_conv, mut got_residual) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut at = 0;
    // Shorter than the nine-position history, a single position, exactly the
    // history, and longer than it.
    for piece in [2usize, 1, 9, 5, 14] {
        let emb_piece = &embeddings[at * emb..(at + piece) * emb];
        let d_key = Cuda::upload(&stream, &project(&key, emb, emb_piece)).expect("upload");
        let d_value = Cuda::upload(&stream, &project(&value, emb, emb_piece)).expect("upload");
        let mut d_residual =
            Cuda::upload(&stream, &residual[at * wide..(at + piece) * wide]).expect("upload");
        let mut d_gate = Cuda::alloc_zeros::<f32>(&stream, piece * G.streams).expect("alloc");
        let mut d_gated = Cuda::alloc_zeros::<f32>(&stream, piece * wide).expect("alloc");
        let mut d_normalized = Cuda::alloc_zeros::<f32>(&stream, piece * wide).expect("alloc");
        let mut d_conv_out = Cuda::alloc_zeros::<f32>(&stream, piece * wide).expect("alloc");
        kernels
            .engram_gate(
                &stream,
                G,
                &d_key,
                &d_value,
                &d_residual,
                &d_norm_key,
                &d_norm_query,
                &d_norm_conv,
                &mut d_gate,
                &mut d_gated,
                &mut d_normalized,
                piece,
                EPS,
            )
            .expect("gate");
        kernels
            .engram_conv(
                &stream,
                G,
                shape,
                &d_normalized,
                &d_history,
                &d_conv,
                &d_gated,
                &mut d_residual,
                &mut d_conv_out,
                piece,
            )
            .expect("conv");
        kernels
            .engram_advance(&stream, G, shape, &mut d_history, &d_normalized, piece)
            .expect("advance");
        got_gate.extend(Cuda::download(&stream, &d_gate).expect("read back"));
        got_gated.extend(Cuda::download(&stream, &d_gated).expect("read back"));
        got_conv.extend(Cuda::download(&stream, &d_conv_out).expect("read back"));
        got_residual.extend(Cuda::download(&stream, &d_residual).expect("read back"));
        at += piece;
    }
    assert_eq!(at, positions);

    report("gate", &got_gate, &want_gate, &GATE);
    report("gated value", &got_gated, &want_gated, &GATE);
    report("convolution", &got_conv, &want_conv, &THROUGH_ZERO);
    report("residual", &got_residual, &want_residual, &THROUGH_ZERO);
}
