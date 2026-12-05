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

use cudarc::driver::{CudaContext, CudaSlice};
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_cuda::device::{DeviceInfo, driver_available};
use llmcuda_cuda::kernels::qwen4::{EngramShape, Indexer, Qwen4Kernels, Streams};
use llmcuda_kernels::compare::{Tolerance, assert_matches, compare};
use llmcuda_kernels::mrope::{MropePos, apply_imrope};
use llmcuda_kernels::norm::sigmoid;
use llmcuda_kernels::quant::{BLOCK_IQ4_NL_BYTES, dequantize_row_iq4_nl};
use llmcuda_kernels::qwen4::{
    EngramWeights, engram, project, sparse_selection, stream_combine, stream_mix,
};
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
    let stream = Cuda::default_stream(&ctx);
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

    // 5. the combine and the norm of what it leaves, in one launch: the two
    //    launches' bits, in the residual and in the norm.
    let mut d_two = Cuda::alloc_zeros::<f32>(&stream, positions * wide).expect("alloc");
    kernels
        .stream_norm(&stream, G, &d_residual, &d_norm, &mut d_two, positions, EPS)
        .expect("stream norm");
    let mut d_fused = Cuda::upload(&stream, &residual).expect("upload");
    let mut d_one = Cuda::alloc_zeros::<f32>(&stream, positions * wide).expect("alloc");
    kernels
        .combine_norm(
            &stream,
            G,
            &mut d_fused,
            &d_output,
            &d_lo,
            &d_norm,
            &mut d_one,
            positions,
            EPS,
        )
        .expect("combine and norm");
    let bits = |b: &CudaSlice<f32>| -> Vec<u32> {
        Cuda::download(&stream, b)
            .expect("read back")
            .iter()
            .map(|v| v.to_bits())
            .collect()
    };
    assert_eq!(
        bits(&d_fused),
        bits(&d_residual),
        "combine_norm leaves a different residual than combine"
    );
    assert_eq!(
        bits(&d_one),
        bits(&d_two),
        "combine_norm normalizes to different bits than stream_norm after combine"
    );
}

#[test]
fn the_head_mixer_has_no_injection_rows() {
    let Some(ctx) = setup() else { return };
    let stream = Cuda::default_stream(&ctx);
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
    let stream = Cuda::default_stream(&ctx);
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
    let stream = Cuda::default_stream(&ctx);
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
    let stream = Cuda::default_stream(&ctx);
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

/// The indexer at the model's head geometry, keeping few enough blocks that
/// a hundred positions exercise the selection.
const IX: Indexer = Indexer {
    heads: 4,
    dim: 128,
    block: 4,
    keep: 5,
    rope_dim: 64,
    theta: 1e7,
    eps: EPS,
};

fn rms(x: &[f32], weight: &[f32]) -> Vec<f32> {
    let mean = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let scale = 1.0 / (mean + EPS).sqrt();
    x.iter().zip(weight).map(|(v, w)| v * scale * w).collect()
}

fn rotate(ix: Indexer, v: &[f32], position: usize) -> Vec<f32> {
    if ix.rope_dim == 0 {
        return v.to_vec();
    }
    apply_imrope(
        v,
        MropePos::text(position as u32),
        ix.rope_dim as u32,
        [11, 11, 10],
        ix.theta,
    )
}

/// Run a sequence through the indexer kernels in `pieces`; the block keys
/// and every position's selected blocks.
fn run_indexer(
    ctx: &Arc<CudaContext>,
    ix: Indexer,
    raw: &[f32],
    queries: &[f32],
    k_norm: &[f32],
    q_norm: &[f32],
    pieces: &[usize],
) -> (Vec<f32>, Vec<Vec<i32>>) {
    let stream = Cuda::default_stream(ctx);
    let kernels = Qwen4Kernels::new(ctx).expect("kernels load");
    let total: usize = pieces.iter().sum();
    let stride = total / ix.block;
    let d_k_norm = Cuda::upload(&stream, k_norm).unwrap();
    let d_q_norm = Cuda::upload(&stream, q_norm).unwrap();
    let mut partial = Cuda::alloc_zeros::<f32>(&stream, ix.dim).unwrap();
    let mut pooled = Cuda::alloc_zeros::<f32>(&stream, stride * ix.dim).unwrap();
    let mut selected = Vec::new();
    let mut at = 0;
    for &t in pieces {
        let position = Cuda::upload(&stream, &[at as i32]).unwrap();
        let d_raw = Cuda::upload(&stream, &raw[at * ix.dim..][..t * ix.dim]).unwrap();
        kernels
            .index_pool(
                &stream,
                ix,
                &d_raw,
                &mut partial,
                &mut pooled,
                &d_k_norm,
                &position,
                at,
                t,
            )
            .expect("pool");
        let width = ix.heads * ix.dim;
        let mut q = Cuda::upload(&stream, &queries[at * width..][..t * width]).unwrap();
        kernels
            .index_query(&stream, ix, &mut q, &d_q_norm, &position, t)
            .expect("query");
        let mut scores = Cuda::alloc_zeros::<f32>(&stream, t * stride).unwrap();
        let mut out = Cuda::upload(&stream, &vec![-1i32; t * ix.keep]).unwrap();
        kernels
            .index_select(
                &stream,
                ix,
                &q,
                &pooled,
                &mut scores,
                &mut out,
                &position,
                at,
                t,
                stride,
            )
            .expect("select");
        let out = Cuda::download(&stream, &out).unwrap();
        for (r, row) in out.chunks(ix.keep).enumerate() {
            selected.push(row[..ix.blocks_read(at + r)].to_vec());
        }
        at += t;
    }
    (Cuda::download(&stream, &pooled).unwrap(), selected)
}

/// The indexer's block keys, queries and selection against the reference's
/// arithmetic, a sequence fed in uneven pieces: pieces that end inside a
/// block, a piece shorter than a block, and pieces that complete many.
#[test]
fn the_indexer_selects_the_reference_blocks_across_uneven_pieces() {
    let Some(ctx) = setup() else { return };
    let ix = IX;
    let mut rng = Xorshift64Star::new(0x1DE5_E1EC);
    let pieces = [7usize, 1, 2, 30, 63];
    let total: usize = pieces.iter().sum();
    let raw = rng.vec_f32(total * ix.dim, -1.0, 1.0);
    let queries = rng.vec_f32(total * ix.heads * ix.dim, -1.0, 1.0);
    let k_norm = rng.vec_f32(ix.dim, 0.5, 1.5);
    let q_norm = rng.vec_f32(ix.dim, 0.5, 1.5);

    let want_pooled: Vec<Vec<f32>> = (0..total / ix.block)
        .map(|b| {
            let mut mean = vec![0.0f32; ix.dim];
            for m in 0..ix.block {
                for (acc, v) in mean.iter_mut().zip(&raw[(b * ix.block + m) * ix.dim..]) {
                    *acc += v;
                }
            }
            for v in &mut mean {
                *v /= ix.block as f32;
            }
            rotate(ix, &rms(&mean, &k_norm), b * ix.block)
        })
        .collect();
    let scale = 1.0 / (ix.dim as f32).sqrt();
    let want: Vec<Vec<i32>> = (0..total)
        .map(|p| {
            let heads: Vec<Vec<f32>> = (0..ix.heads)
                .map(|h| {
                    let q = &queries[(p * ix.heads + h) * ix.dim..][..ix.dim];
                    rotate(ix, &rms(q, &q_norm), p)
                })
                .collect();
            let read = sparse_selection(p, ix.block, ix.keep * ix.block, |b| {
                heads
                    .iter()
                    .map(|q| {
                        let dot: f32 = q.iter().zip(&want_pooled[b]).map(|(a, b)| a * b).sum();
                        dot.max(0.0) * scale
                    })
                    .sum()
            });
            assert_eq!(read.len(), ix.rows_read(p), "position {p}");
            // The whole blocks, by their first member.
            read[..ix.blocks_read(p) * ix.block]
                .chunks(ix.block)
                .map(|members| (members[0] / ix.block) as i32)
                .collect()
        })
        .collect();

    let (pooled, got) = run_indexer(&ctx, ix, &raw, &queries, &k_norm, &q_norm, &pieces);
    report("block keys", &pooled, &want_pooled.concat(), &THROUGH_ZERO);
    let differing = got.iter().zip(&want).filter(|(a, b)| a != b).count();
    println!(
        "{total} positions, {} of them choosing among more blocks than they keep: {differing} \
         selections differ",
        (0..total).filter(|&p| !ix.is_dense(p)).count()
    );
    assert_eq!(got, want);
}

/// Equal scores go to the earlier block: with nothing rotated and every key
/// alike, every block scores the same and a query reads the first `keep`.
#[test]
fn the_indexer_breaks_ties_toward_the_earlier_block() {
    let Some(ctx) = setup() else { return };
    let ix = Indexer { rope_dim: 0, ..IX };
    let total = 64;
    let mut rng = Xorshift64Star::new(0x7135);
    let one_key = rng.vec_f32(ix.dim, -1.0, 1.0);
    let one_query = rng.vec_f32(ix.heads * ix.dim, -1.0, 1.0);
    let raw: Vec<f32> = (0..total).flat_map(|_| one_key.clone()).collect();
    let ones = vec![1.0f32; ix.dim];
    for queries in [
        (0..total)
            .flat_map(|_| one_query.clone())
            .collect::<Vec<_>>(),
        // Every score zero.
        vec![0.0f32; total * ix.heads * ix.dim],
    ] {
        let (_, got) = run_indexer(&ctx, ix, &raw, &queries, &ones, &ones, &[total]);
        for (p, blocks) in got.iter().enumerate() {
            let want: Vec<i32> = (0..ix.blocks_read(p) as i32).collect();
            assert_eq!(blocks, &want, "position {p}");
        }
    }
}

/// The gather lays the selected blocks' rows and then the open block's out
/// as one dense run.
#[test]
fn the_cache_gather_copies_selected_blocks_then_the_tail() {
    let Some(ctx) = setup() else { return };
    let stream = Cuda::default_stream(&ctx);
    let kernels = Qwen4Kernels::new(&ctx).expect("kernels load");
    let (row_words, block, rows_in_cache) = (530usize, 4usize, 40usize);
    let src: Vec<u16> = (0..rows_in_cache * row_words)
        .map(|i| ((i / row_words) * 1000 + i % row_words) as u16)
        .collect();
    let blocks = [1i32, 4, 7];
    let (tail_start, tail) = (36usize, 3usize);
    let rows = blocks.len() * block + tail;
    let d_src = Cuda::upload(&stream, &src).unwrap();
    let d_blocks = Cuda::upload(&stream, &blocks).unwrap();
    let mut dst = Cuda::alloc_zeros::<u16>(&stream, rows * row_words).unwrap();
    kernels
        .gather_rows(
            &stream,
            &d_src,
            &mut dst,
            &d_blocks,
            row_words,
            blocks.len(),
            block,
            tail_start,
            rows,
        )
        .expect("gather");
    let got = Cuda::download(&stream, &dst).unwrap();
    let from: Vec<usize> = blocks
        .iter()
        .flat_map(|&b| (0..block).map(move |m| b as usize * block + m))
        .chain(tail_start..tail_start + tail)
        .collect();
    let want: Vec<u16> = from
        .iter()
        .flat_map(|&r| src[r * row_words..][..row_words].iter().copied())
        .collect();
    assert_eq!(got, want);
}

/// The one-launch sparse read (`kernels::qwen4_attn`): each query row attends
/// over the blocks its selection names and its own open block, and nothing
/// else — against that sum written out on the host.
///
/// Three query tiles, the last ragged, over a window that starts well before
/// the pass; every row past the budget chooses a different subset, so a row
/// that read its neighbour's bitmap, a block outside its own, or a tail from
/// the wrong block start cannot pass. A second run names every visible block
/// for every row, which is the dense read.
#[test]
fn the_masked_read_attends_over_each_rows_own_blocks() {
    use llmcuda_cuda::kernels::qwen4_attn::MaskedAttention;
    use llmcuda_kernels::f16::{round_through_f16, to_f16_bits};

    let Some(ctx) = setup() else { return };
    let stream = ctx.default_stream();
    let (q_heads, kv_heads, head_dim) = (16usize, 2usize, 256usize);
    let Some(masked) = MaskedAttention::new(&ctx, q_heads, kv_heads, head_dim).expect("compiles")
    else {
        panic!("the shipped geometry is one the masked kernel serves");
    };
    let (first, rows) = (203usize, 37usize);
    let n_keys = first + rows;
    let scale = 1.0 / (head_dim as f32).sqrt();

    let mut rng = Xorshift64Star::new(0x005B_A5E0);
    let q = rng.vec_f32(rows * q_heads * head_dim, -1.0, 1.0);
    let cache = |rng: &mut Xorshift64Star| -> Vec<f32> {
        rng.vec_f32(n_keys * kv_heads * head_dim, -1.0, 1.0)
            .into_iter()
            .map(round_through_f16)
            .collect()
    };
    let (k, v) = (cache(&mut rng), cache(&mut rng));
    let bits = |x: &[f32]| -> Vec<u16> { x.iter().map(|&f| to_f16_bits(f)).collect() };
    let d_q = Cuda::upload(&stream, &q).unwrap();
    let d_k = Cuda::upload(&stream, &bits(&k)).unwrap();
    let d_v = Cuda::upload(&stream, &bits(&v)).unwrap();
    let d_first = Cuda::upload(&stream, &[first as i32]).unwrap();

    // Two blocks a row leaves about a quarter of the key tiles unread by
    // every row of a query tile, which is what the skip steps over.
    for (label, keep) in [
        ("a narrow budget", 9usize),
        ("two blocks a row", 2),
        ("every block", 4096),
    ] {
        let ix = Indexer { keep, ..IX };
        assert!(MaskedAttention::serves(ix));
        let words = MaskedAttention::mask_words(ix, n_keys);
        // Each row's blocks: a pseudo-random subset of the visible ones, as
        // many as it reads, ascending.
        let chosen: Vec<Vec<usize>> = (0..rows)
            .map(|r| {
                let p = first + r;
                let mut visible: Vec<usize> = (0..ix.visible(p)).collect();
                let mut pick = Vec::new();
                for _ in 0..ix.blocks_read(p) {
                    let at = (rng.vec_f32(1, 0.0, 1.0)[0] * visible.len() as f32) as usize;
                    pick.push(visible.remove(at.min(visible.len() - 1)));
                }
                pick.sort_unstable();
                pick
            })
            .collect();
        let mut flat = vec![0i32; rows * ix.keep.min(n_keys)];
        let stride = ix.keep.min(n_keys);
        for (r, pick) in chosen.iter().enumerate() {
            for (i, &b) in pick.iter().enumerate() {
                flat[r * stride + i] = b as i32;
            }
        }
        // The kernel strides the selection by `keep`.
        let ix = Indexer { keep: stride, ..ix };
        let d_blocks = Cuda::upload(&stream, &flat).unwrap();
        let mut d_mask =
            Cuda::alloc_zeros::<u32>(&stream, MaskedAttention::mask_len(rows, words)).unwrap();
        masked
            .build_mask(&stream, ix, &d_blocks, &mut d_mask, &d_first, rows, words)
            .expect("mask");
        // Scanning every key tile, and stepping over the ones no row of a
        // query tile reads: the same bits.
        let read = |skip: bool| {
            let mut d_out = Cuda::alloc_zeros::<f32>(&stream, q.len()).unwrap();
            masked
                .forward(
                    &stream, ix, &d_q, &d_k, &d_v, &mut d_out, &d_mask, words, rows, n_keys,
                    &d_first, skip,
                )
                .expect("masked read");
            Cuda::download(&stream, &d_out).unwrap()
        };
        let (scanned, got) = (read(false), read(true));
        let differing = scanned
            .iter()
            .zip(&got)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        assert_eq!(differing, 0, "skipping unread key tiles changed the read");

        let mut want = vec![0f32; q.len()];
        for r in 0..rows {
            let p = first + r;
            let keys: Vec<usize> = chosen[r]
                .iter()
                .flat_map(|&b| b * ix.block..(b + 1) * ix.block)
                .chain(ix.tail_start(p)..=p)
                .collect();
            assert_eq!(keys.len(), ix.rows_read(p));
            for h in 0..q_heads {
                let kvh = h / (q_heads / kv_heads);
                let qv = &q[(r * q_heads + h) * head_dim..][..head_dim];
                let scores: Vec<f32> = keys
                    .iter()
                    .map(|&j| {
                        let kv = &k[(j * kv_heads + kvh) * head_dim..][..head_dim];
                        qv.iter().zip(kv).map(|(a, b)| a * b).sum::<f32>() * scale
                    })
                    .collect();
                let top = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let weights: Vec<f32> = scores.iter().map(|s| (s - top).exp()).collect();
                let total: f32 = weights.iter().sum();
                let out = &mut want[(r * q_heads + h) * head_dim..][..head_dim];
                for (&j, w) in keys.iter().zip(&weights) {
                    let vv = &v[(j * kv_heads + kvh) * head_dim..][..head_dim];
                    for (o, x) in out.iter_mut().zip(vv) {
                        *o += x * w / total;
                    }
                }
            }
        }
        // The query and the softmax weights are rounded to binary16 on the
        // way into the tensor cores, as the dense kernel rounds them.
        report(
            &format!("masked read, {label}"),
            &got,
            &want,
            &Tolerance {
                max_abs_error: 5e-4,
                max_rel_error: f32::INFINITY,
                min_cosine_similarity: 1.0 - 1e-5,
                allow_non_finite: false,
            },
        );
    }
}

/// A Q8_0 matrix from `values`: the bytes of the file's layout, and what the
/// reference reads back out of them.
fn q8_0(values: &[f32]) -> (Vec<u8>, Vec<f32>) {
    use llmcuda_kernels::quant::{dequantize_q8_0, quantize_q8_0};
    let (mut bytes, mut back) = (Vec::new(), Vec::with_capacity(values.len()));
    for block in values.as_chunks::<32>().0 {
        let q = quantize_q8_0(block);
        bytes.extend_from_slice(&q.to_bytes());
        back.extend_from_slice(&dequantize_q8_0(&q));
    }
    (bytes, back)
}

/// The narrow pass's mixer (`kernels::qwen4_step`), two launches after the
/// norm, against the reference over the same Q8_0 weights: the injection
/// weights and the mixed output, for a layer's mixer and for the head's,
/// which has no injection rows.
#[test]
fn the_step_mixer_matches_the_reference_in_two_launches() {
    use llmcuda_cuda::kernels::mma::MmaKernels;
    use llmcuda_cuda::kernels::qwen4_step::{Qwen4StepKernels, SplitMatrix};

    let Some(ctx) = setup() else { return };
    let stream = ctx.default_stream();
    let kernels = Qwen4Kernels::new(&ctx).expect("kernels load");
    let step = Qwen4StepKernels::new(&ctx).expect("step kernels compile");
    let mma = MmaKernels::new(&ctx).expect("repacker");
    assert!(Qwen4StepKernels::serves(G));
    let mut rng = Xorshift64Star::new(0x0514_57E9);
    let positions = 6;
    let (n, wide, row) = (G.hidden, G.wide(), G.bottleneck_row());

    let mut residual = rng.vec_f32(positions * wide, -1.0, 1.0);
    for (i, v) in residual.iter_mut().enumerate() {
        *v *= 0.5 + (i / n % G.streams) as f32;
    }
    let norm = rng.vec_f32(wide, 0.5, 1.5);
    let (down_bytes, down) = q8_0(&rng.vec_f32(row * wide, -0.05, 0.05));
    let (up_bytes, up) = q8_0(&rng.vec_f32(wide * G.rank, -0.2, 0.2));

    let split = |bytes: &[u8], elements: usize| {
        let src = Cuda::upload(&stream, bytes).expect("upload");
        let mut q = Cuda::alloc_zeros::<i8>(&stream, elements).expect("alloc");
        let mut s = Cuda::alloc_zeros::<u16>(&stream, elements / 32).expect("alloc");
        mma.repack_q8_0_half(&stream, &src, &mut q, &mut s, elements)
            .expect("repack");
        (q, s)
    };
    // The bottleneck rows, then the injection rows: a row is whole blocks.
    let row_bytes = wide / 32 * 34;
    let (dq, ds) = split(&down_bytes[..G.rank * row_bytes], G.rank * wide);
    let (jq, js) = split(&down_bytes[G.rank * row_bytes..], G.streams * wide);
    let (uq, us) = split(&up_bytes, wide * G.rank);

    let d_residual = Cuda::upload(&stream, &residual).expect("upload");
    let d_norm = Cuda::upload(&stream, &norm).expect("upload");
    let mut d_xn = Cuda::alloc_zeros::<f32>(&stream, positions * wide).expect("alloc");
    kernels
        .stream_norm(&stream, G, &d_residual, &d_norm, &mut d_xn, positions, EPS)
        .expect("stream norm");

    for with_inject in [true, false] {
        let want: Vec<_> = residual
            .chunks(wide)
            .map(|r| {
                let rows = if with_inject { row } else { G.rank };
                stream_mix(r, &norm, &down[..rows * wide], &up, n, EPS)
            })
            .collect();
        let mut d_lo = Cuda::alloc_zeros::<f32>(&stream, positions * G.rank).expect("alloc");
        let mut d_inject = Cuda::alloc_zeros::<f32>(&stream, positions * G.streams).expect("alloc");
        let mut d_mixed = Cuda::alloc_zeros::<f32>(&stream, positions * n).expect("alloc");
        step.mix_down(
            &stream,
            G,
            SplitMatrix {
                quants: &dq,
                scales: &ds,
            },
            with_inject.then_some(SplitMatrix {
                quants: &jq,
                scales: &js,
            }),
            &d_xn,
            &mut d_lo,
            &mut d_inject,
            positions,
        )
        .expect("mix down");
        step.mix_up(
            &stream,
            G,
            SplitMatrix {
                quants: &uq,
                scales: &us,
            },
            &d_lo,
            &d_xn,
            &mut d_mixed,
            positions,
        )
        .expect("mix up");
        let label = if with_inject {
            "a layer's"
        } else {
            "the head's"
        };
        if with_inject {
            let inject = Cuda::download(&stream, &d_inject).expect("read back");
            let want: Vec<f32> = want.iter().flat_map(|m| m.inject.clone()).collect();
            report(&format!("{label} inject"), &inject, &want, &THROUGH_ZERO);
        }
        let mixed = Cuda::download(&stream, &d_mixed).expect("read back");
        let want: Vec<f32> = want.iter().flat_map(|m| m.input.clone()).collect();
        report(&format!("{label} mixed"), &mixed, &want, &THROUGH_ZERO);
    }
}

/// The narrow pass's indexer kernels are the wide pass's with the rotation
/// dealt across threads: the same block keys, carry and queries, one
/// position at a time over a run that completes blocks and leaves one open.
#[test]
fn the_step_indexer_writes_what_the_wide_one_writes() {
    use llmcuda_cuda::kernels::qwen4_step::Qwen4StepKernels;

    let Some(ctx) = setup() else { return };
    let stream = ctx.default_stream();
    let kernels = Qwen4Kernels::new(&ctx).expect("kernels load");
    let step = Qwen4StepKernels::new(&ctx).expect("step kernels compile");
    let ix = IX;
    let total = 4 * ix.block + 3;
    let mut rng = Xorshift64Star::new(0x1DE7_57E9);
    let raw = rng.vec_f32(total * ix.dim, -1.0, 1.0);
    let queries = rng.vec_f32(total * ix.heads * ix.dim, -1.0, 1.0);
    let k_norm = rng.vec_f32(ix.dim, 0.5, 1.5);
    let q_norm = rng.vec_f32(ix.dim, 0.5, 1.5);
    let d_k_norm = Cuda::upload(&stream, &k_norm).unwrap();
    let d_q_norm = Cuda::upload(&stream, &q_norm).unwrap();

    let run = |wide: bool| -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let mut pooled = Cuda::alloc_zeros::<f32>(&stream, (total / ix.block) * ix.dim).unwrap();
        let mut partial = Cuda::alloc_zeros::<f32>(&stream, ix.dim).unwrap();
        let mut rotated = Vec::new();
        for p in 0..total {
            let d_raw = Cuda::upload(&stream, &raw[p * ix.dim..][..ix.dim]).unwrap();
            let width = ix.heads * ix.dim;
            let mut d_q = Cuda::upload(&stream, &queries[p * width..][..width]).unwrap();
            let d_p = Cuda::upload(&stream, &[p as i32]).unwrap();
            if wide {
                kernels
                    .index_pool(
                        &stream,
                        ix,
                        &d_raw,
                        &mut partial,
                        &mut pooled,
                        &d_k_norm,
                        &d_p,
                        p,
                        1,
                    )
                    .unwrap();
                kernels
                    .index_query(&stream, ix, &mut d_q, &d_q_norm, &d_p, 1)
                    .unwrap();
            } else {
                step.index_pool(
                    &stream,
                    ix,
                    &d_raw,
                    &mut partial,
                    &mut pooled,
                    &d_k_norm,
                    &d_p,
                    p,
                    1,
                )
                .unwrap();
                step.index_query(&stream, ix, &mut d_q, &d_q_norm, &d_p, 1)
                    .unwrap();
            }
            rotated.extend(Cuda::download(&stream, &d_q).unwrap());
        }
        (
            Cuda::download(&stream, &pooled).unwrap(),
            Cuda::download(&stream, &partial).unwrap(),
            rotated,
        )
    };
    let (wide, narrow) = (run(true), run(false));
    for (what, a, b) in [
        ("block keys", &wide.0, &narrow.0),
        ("carry", &wide.1, &narrow.1),
        ("queries", &wide.2, &narrow.2),
    ] {
        let differing = a
            .iter()
            .zip(b)
            .filter(|(x, y)| x.to_bits() != y.to_bits())
            .count();
        println!(
            "{what}: {differing} of {} elements differ in any bit",
            a.len()
        );
        assert_eq!(differing, 0, "{what}");
    }
}

/// The two-launch selection (`Qwen4SelectKernels`) against the one-block
/// kernel it stands in for: the same scores to the bit and the same blocks,
/// at the model's own indexer over a few thousand blocks, for one row and
/// for a pass of them, with duplicated keys so that ties straddle the
/// threshold, and with every score zero.
#[test]
fn the_two_launch_selection_picks_what_the_one_block_kernel_picks() {
    use llmcuda_cuda::kernels::qwen4_step::Qwen4SelectKernels;

    let Some(ctx) = setup() else { return };
    let stream = ctx.default_stream();
    let kernels = Qwen4Kernels::new(&ctx).expect("kernels load");
    let select = Qwen4SelectKernels::new(&ctx).expect("selection kernels compile");
    let ix = Indexer { keep: 512, ..IX };
    assert!(Qwen4SelectKernels::serves(ix));
    let mut rng = Xorshift64Star::new(0x5E1E_C7ED);
    let blocks = 3001;
    let stride = blocks + 7;
    let mut pooled = rng.vec_f32(blocks * ix.dim, -1.0, 1.0);
    // Every seventh key repeats the one before it: equal scores, in runs.
    for b in (7..blocks).step_by(7) {
        let (head, tail) = pooled.split_at_mut(b * ix.dim);
        tail[..ix.dim].copy_from_slice(&head[(b - 1) * ix.dim..]);
    }
    let d_pooled = Cuda::upload(&stream, &pooled).unwrap();

    // (first position, rows): a decode step deep in, one just past the
    // budget, one still inside it, and passes that cross block boundaries.
    for (case, &(p0, rows, zero)) in [
        (blocks * ix.block - 1, 1, false),
        (ix.keep * ix.block + 5, 1, false),
        (ix.keep * ix.block - 9, 1, false),
        (blocks * ix.block - 40, 37, false),
        (ix.keep * ix.block - 6, 19, false),
        (blocks * ix.block - 40, 5, true),
    ]
    .iter()
    .enumerate()
    {
        let width = ix.heads * ix.dim;
        let queries = if zero {
            vec![0.0f32; rows * width]
        } else {
            rng.vec_f32(rows * width, -1.0, 1.0)
        };
        let d_q = Cuda::upload(&stream, &queries).unwrap();
        let d_p = Cuda::upload(&stream, &[p0 as i32]).unwrap();
        let run = |two: bool| -> (Vec<f32>, Vec<i32>) {
            let mut scores = Cuda::alloc_zeros::<f32>(&stream, rows * stride).unwrap();
            let mut out = Cuda::upload(&stream, &vec![-1i32; rows * ix.keep]).unwrap();
            if two {
                select
                    .index_select(
                        &stream,
                        ix,
                        &d_q,
                        &d_pooled,
                        &mut scores,
                        &mut out,
                        &d_p,
                        p0,
                        rows,
                        stride,
                    )
                    .unwrap();
            } else {
                kernels
                    .index_select(
                        &stream,
                        ix,
                        &d_q,
                        &d_pooled,
                        &mut scores,
                        &mut out,
                        &d_p,
                        p0,
                        rows,
                        stride,
                    )
                    .unwrap();
            }
            (
                Cuda::download(&stream, &scores).unwrap(),
                Cuda::download(&stream, &out).unwrap(),
            )
        };
        let (one, two) = (run(false), run(true));
        let differing = one
            .0
            .iter()
            .zip(&two.0)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        let picked = one.1.iter().zip(&two.1).filter(|(a, b)| a != b).count();
        println!(
            "case {case} (position {p0}, {rows} rows): {differing} of {} scores differ in any \
             bit, {picked} of {} selected blocks differ",
            one.0.len(),
            one.1.len()
        );
        assert_eq!(differing, 0, "case {case}: scores");
        assert_eq!(picked, 0, "case {case}: selection");
    }
}

/// An image sequence's indexer: the pool and query kernels given `rope_dim`
/// zero normalize without rotating, and `q4s_mrope_rotate` turns each block
/// key to its first member's `(t, h, w)` and each query to its row's, as
/// `apply_imrope` does. Rows whose three components differ test the
/// section rule; a text row's triple must reproduce the text rotation the
/// query kernel makes, to the bit.
#[test]
fn the_indexer_rotates_an_image_pass_to_its_positions() {
    use llmcuda_cuda::kernels::qwen4_step::Qwen4SelectKernels;

    let Some(ctx) = setup() else { return };
    let stream = ctx.default_stream();
    let kernels = Qwen4Kernels::new(&ctx).expect("kernels load");
    let select = Qwen4SelectKernels::new(&ctx).expect("selection kernels compile");
    let ix = IX;
    let sections = [11u32, 11, 10];
    let unrotated = Indexer { rope_dim: 0, ..ix };
    // A pass that starts inside a block and completes three.
    let (at, t) = (6usize, 3 * ix.block + 1);
    let first_block = at / ix.block;
    let blocks = (at + t) / ix.block - first_block;
    let mut rng = Xorshift64Star::new(0x1A6E_9051);
    let raw = rng.vec_f32((at + t) * ix.dim, -1.0, 1.0);
    let queries = rng.vec_f32(t * ix.heads * ix.dim, -1.0, 1.0);
    let k_norm = rng.vec_f32(ix.dim, 0.5, 1.5);
    let q_norm = rng.vec_f32(ix.dim, 0.5, 1.5);
    // Every row an image row with three different components, but the last,
    // which is text.
    let triple = |p: usize| -> MropePos {
        if p + 1 == at + t {
            MropePos::text(p as u32 - 3)
        } else {
            MropePos {
                t: 2 + (p / 5) as u32,
                h: 2 + (p / 5) as u32 + (p % 3) as u32,
                w: 2 + (p / 5) as u32 + (p % 5) as u32,
            }
        }
    };
    let flat = |positions: &mut dyn Iterator<Item = usize>| -> Vec<i32> {
        positions
            .flat_map(|p| {
                let m = triple(p);
                [m.t as i32, m.h as i32, m.w as i32]
            })
            .collect()
    };
    let d_rows = Cuda::upload(&stream, &flat(&mut (at..at + t))).unwrap();
    let d_blocks = Cuda::upload(
        &stream,
        &flat(&mut (first_block..first_block + blocks).map(|b| b * ix.block)),
    )
    .unwrap();

    // The blocks before the pass are pooled first, at text positions.
    let d_k_norm = Cuda::upload(&stream, &k_norm).unwrap();
    let d_q_norm = Cuda::upload(&stream, &q_norm).unwrap();
    let mut partial = Cuda::alloc_zeros::<f32>(&stream, ix.dim).unwrap();
    let mut pooled = Cuda::alloc_zeros::<f32>(&stream, (first_block + blocks) * ix.dim).unwrap();
    let before = Cuda::upload(&stream, &[0i32]).unwrap();
    let d_raw = Cuda::upload(&stream, &raw[..at * ix.dim]).unwrap();
    kernels
        .index_pool(
            &stream,
            ix,
            &d_raw,
            &mut partial,
            &mut pooled,
            &d_k_norm,
            &before,
            0,
            at,
        )
        .unwrap();
    let position = Cuda::upload(&stream, &[at as i32]).unwrap();
    let d_raw = Cuda::upload(&stream, &raw[at * ix.dim..]).unwrap();
    kernels
        .index_pool(
            &stream,
            unrotated,
            &d_raw,
            &mut partial,
            &mut pooled,
            &d_k_norm,
            &position,
            at,
            t,
        )
        .unwrap();
    select
        .mrope_rotate(
            &stream,
            ix,
            &mut pooled,
            &d_blocks,
            first_block,
            blocks,
            1,
            sections,
        )
        .unwrap();
    let mut d_q = Cuda::upload(&stream, &queries).unwrap();
    select
        .index_query(&stream, unrotated, &mut d_q, &d_q_norm, &position, t)
        .unwrap();
    select
        .mrope_rotate(&stream, ix, &mut d_q, &d_rows, 0, t, ix.heads, sections)
        .unwrap();

    let want_keys: Vec<f32> = (first_block..first_block + blocks)
        .flat_map(|b| {
            let mut mean = vec![0.0f32; ix.dim];
            for m in 0..ix.block {
                for (acc, v) in mean.iter_mut().zip(&raw[(b * ix.block + m) * ix.dim..]) {
                    *acc += v;
                }
            }
            for v in &mut mean {
                *v /= ix.block as f32;
            }
            apply_imrope(
                &rms(&mean, &k_norm),
                triple(b * ix.block),
                ix.rope_dim as u32,
                sections,
                ix.theta,
            )
        })
        .collect();
    let want_queries: Vec<f32> = (0..t * ix.heads)
        .flat_map(|i| {
            let q = &queries[i * ix.dim..][..ix.dim];
            apply_imrope(
                &rms(q, &q_norm),
                triple(at + i / ix.heads),
                ix.rope_dim as u32,
                sections,
                ix.theta,
            )
        })
        .collect();
    let keys = Cuda::download(&stream, &pooled).unwrap();
    report(
        "image block keys",
        &keys[first_block * ix.dim..],
        &want_keys,
        &THROUGH_ZERO,
    );
    let got = Cuda::download(&stream, &d_q).unwrap();
    report("image queries", &got, &want_queries, &THROUGH_ZERO);

    // The text row against the query kernel's own rotation at its position.
    let width = ix.heads * ix.dim;
    let last = t - 1;
    let text_at = Cuda::upload(&stream, &[triple(at + last).t as i32]).unwrap();
    let mut d_text = Cuda::upload(&stream, &queries[last * width..]).unwrap();
    select
        .index_query(&stream, ix, &mut d_text, &d_q_norm, &text_at, 1)
        .unwrap();
    let text = Cuda::download(&stream, &d_text).unwrap();
    let differing = text
        .iter()
        .zip(&got[last * width..])
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    println!("text row: {differing} of {width} elements differ in any bit");
    assert_eq!(differing, 0);
}

/// The MTP block's input, `q4s_mtp_input`, against
/// `llmcuda_kernels::qwen4::mtp_input` at the model's widths: each position's
/// embedding normalized over `hidden`, each stream of its residual
/// normalized over all four streams at once. The values pass through zero,
/// and the two norms differ from the reference only by a reduction's order.
#[test]
fn the_mtp_input_matches_the_reference() {
    use llmcuda_cuda::kernels::qwen4_step::Qwen4SelectKernels;

    let Some(ctx) = setup() else { return };
    let stream = ctx.default_stream();
    let select = Qwen4SelectKernels::new(&ctx).expect("selection kernels compile");
    let (n, s, positions) = (G.hidden, G.streams, 3usize);
    let wide = n * s;
    let mut rng = Xorshift64Star::new(0x07F1_A9E7);
    let e = rng.vec_f32(positions * n, -1.0, 1.0);
    // Streams of different scales, so that the whole-residual norm is not
    // each stream's own.
    let h: Vec<f32> = (0..positions * wide)
        .map(|i| rng.vec_f32(1, -1.0, 1.0)[0] * (1 + (i / n) % s) as f32)
        .collect();
    let enorm = rng.vec_f32(n, 0.5, 1.5);
    let hnorm = rng.vec_f32(wide, 0.5, 1.5);
    let want: Vec<f32> = (0..positions)
        .flat_map(|p| {
            llmcuda_kernels::qwen4::mtp_input(
                &e[p * n..][..n],
                &h[p * wide..][..wide],
                &enorm,
                &hnorm,
                EPS,
            )
        })
        .collect();

    let d_e = Cuda::upload(&stream, &e).unwrap();
    let d_h = Cuda::upload(&stream, &h).unwrap();
    let d_enorm = Cuda::upload(&stream, &enorm).unwrap();
    let d_hnorm = Cuda::upload(&stream, &hnorm).unwrap();
    let mut d_out = Cuda::alloc_zeros::<f32>(&stream, positions * 2 * wide).unwrap();
    select
        .mtp_input(
            &stream, &d_e, &d_h, &d_enorm, &d_hnorm, &mut d_out, positions, n, s, EPS,
        )
        .unwrap();
    let got = Cuda::download(&stream, &d_out).unwrap();
    report("mtp input", &got, &want, &THROUGH_ZERO);
}
