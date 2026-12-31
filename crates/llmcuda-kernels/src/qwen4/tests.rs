use super::*;

#[test]
fn a_zero_gate_mixer_returns_half_the_mean_of_the_normalized_streams() {
    let n = 2;
    // Two streams, unit gains, zero projections: every gate is
    // sigmoid(0), and no injection rows beyond the one-wide bottleneck.
    let residual = [3.0f32, 4.0, 0.0, 2.0];
    let m = stream_mix(&residual, &[1.0; 4], &[0.0; 4], &[0.0; 4], n, 0.0);
    let rms0 = (12.5f32).sqrt();
    let rms1 = (2.0f32).sqrt();
    assert!((m.input[0] - 0.5 * 0.5 * (3.0 / rms0)).abs() < 1e-6);
    assert!((m.input[1] - 0.5 * 0.5 * (4.0 / rms0 + 2.0 / rms1)).abs() < 1e-6);
    assert!(m.inject.is_empty());
}

#[test]
fn the_mixer_splits_bottleneck_rows_from_injection_rows() {
    let n = 1;
    // Two streams of width one; `down` has one bottleneck row and two
    // injection rows. With eps 0 each stream normalizes to +-1.
    let down = [0.0, 0.0, 2.0, 0.0, 0.0, -4.0];
    let m = stream_mix(&[5.0, 7.0], &[1.0, 1.0], &down, &[0.0, 0.0], n, 0.0);
    assert_eq!(m.inject, vec![1.0, -2.0]);
}

#[test]
fn a_zero_injection_is_a_plain_residual_add() {
    let mut residual = vec![1.0f32, 2.0, 3.0, 4.0];
    stream_combine(&mut residual, &[10.0, 20.0], &[0.0, 0.0]);
    assert_eq!(residual, vec![11.0, 22.0, 13.0, 24.0]);
}

#[test]
fn a_short_sequence_reads_every_earlier_position() {
    for rank in 0..40 {
        let got = sparse_selection(rank, 4, 2048, |_| panic!("no block is scored"));
        assert_eq!(got, (0..=rank).collect::<Vec<_>>());
    }
}

#[test]
fn past_the_budget_the_best_blocks_and_the_tail_are_read() {
    // Budget of two blocks of four; position 14 sees blocks 0..3 whole
    // and a tail of 12, 13, 14.
    let scores = [0.5f32, 2.0, 0.5];
    let got = sparse_selection(14, 4, 8, |b| scores[b]);
    // Block 1 wins; blocks 0 and 2 tie and the earlier one is kept.
    assert_eq!(got, vec![0, 1, 2, 3, 4, 5, 6, 7, 12, 13, 14]);
    // A position that completes a block has no tail, and sees that block.
    let got = sparse_selection(15, 4, 8, |b| [0.0, 0.0, 1.0, 3.0][b]);
    assert_eq!(got, vec![8, 9, 10, 11, 12, 13, 14, 15]);
}

fn engram_config() -> EngramConfig {
    let mut multipliers = [0u64; llmcuda_model::qwen4::ENGRAM_MAX_NGRAM];
    multipliers[..3].copy_from_slice(&[7, 11, 13]);
    let mut head_offsets = [0u32; llmcuda_model::qwen4::ENGRAM_MAX_HEADS];
    let mut head_rows = [0u32; llmcuda_model::qwen4::ENGRAM_MAX_HEADS];
    head_offsets[..2].copy_from_slice(&[0, 100]);
    head_rows[..2].copy_from_slice(&[97, 89]);
    EngramConfig {
        layer: 1,
        ngram: 3,
        heads_per_ngram: 1,
        conv_kernel: 2,
        eos_token: 5,
        image_token: 5,
        video_token: 6,
        row_dim: 2,
        table_rows: 200,
        multipliers,
        head_offsets,
        head_rows,
    }
}

#[test]
fn the_hash_pads_with_end_of_sequence_and_resets_after_one() {
    let e = engram_config();
    let rows = engram_rows(&e, &[9, 5, 8, 3]);
    let bigram = |a: u64, b: u64| ((a * 7) ^ (b * 11)) % 97;
    let trigram = |a: u64, b: u64, c: u64| ((a * 7) ^ (b * 11) ^ (c * 13)) % 89 + 100;
    // Position 0 has no predecessors: both read as end-of-sequence.
    assert_eq!(rows[0..2], [bigram(9, 5) as u32, trigram(9, 5, 5) as u32]);
    // Position 1 is itself end-of-sequence, which does not cut its own window.
    assert_eq!(rows[2..4], [bigram(5, 9) as u32, trigram(5, 9, 5) as u32]);
    // Position 2 sees the end-of-sequence at 1 and nothing before it.
    assert_eq!(rows[4..6], [bigram(8, 5) as u32, trigram(8, 5, 5) as u32]);
    // Position 3: the cut is two back, so the bigram is whole.
    assert_eq!(rows[6..8], [bigram(3, 8) as u32, trigram(3, 8, 5) as u32]);
}

#[test]
fn the_engram_convolution_is_causal_and_dilated_by_the_ngram() {
    let e = engram_config();
    let n = 1;
    // One stream of width one, embedding of four (two heads of two).
    // The key is zero, so every gate is sigmoid(0) = 0.5; the value is
    // the first embedding element.
    let key = [0.0f32; 4];
    let value = [1.0f32, 0.0, 0.0, 0.0];
    let w = EngramWeights {
        key: &key,
        value: &value,
        norm_key: &[1.0],
        norm_query: &[1.0],
        norm_conv: &[1.0],
        // Only the older tap, three positions back.
        conv: &[1.0, 0.0],
    };
    let positions = 5;
    let mut emb = vec![0.0f32; positions * 4];
    for p in 0..positions {
        emb[p * 4] = if p == 1 { -2.0 } else { 2.0 };
    }
    let mut residual = vec![1.0f32; positions];
    let (gate, gated, conv) = engram(&e, &w, &emb, &mut residual, n, 0.0);
    assert!(gate.iter().all(|&g| g == 0.5));
    assert_eq!(gated, vec![1.0, -1.0, 1.0, 1.0, 1.0]);
    // Normalized gated values are their signs; positions 0..3 have no
    // tap three back and convolve to silu(0) = 0.
    assert_eq!(&conv[..3], &[0.0, 0.0, 0.0]);
    assert!((conv[3] - silu(1.0)).abs() < 1e-6);
    assert!((conv[4] - silu(-1.0)).abs() < 1e-6);
    assert!((residual[4] - (1.0 + 1.0 + silu(-1.0))).abs() < 1e-6);
}
