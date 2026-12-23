use super::*;
use crate::compare::{Tolerance, assert_matches};
use crate::gdn::recurrent::recurrent_forward;
use crate::rng::Xorshift64Star;

/// `(q, k, v, log_decay, beta)` for a random test sequence.
type RandomGdnSequence = (
    Vec<Vec<f32>>,
    Vec<Vec<f32>>,
    Vec<Vec<f32>>,
    Vec<f32>,
    Vec<f32>,
);

fn random_sequence(rng: &mut Xorshift64Star, seq_len: usize, head_dim: usize) -> RandomGdnSequence {
    let q: Vec<Vec<f32>> = (0..seq_len)
        .map(|_| rng.vec_f32(head_dim, -1.0, 1.0))
        .collect();
    let k: Vec<Vec<f32>> = (0..seq_len)
        .map(|_| rng.vec_f32(head_dim, -1.0, 1.0))
        .collect();
    let v: Vec<Vec<f32>> = (0..seq_len)
        .map(|_| rng.vec_f32(head_dim, -1.0, 1.0))
        .collect();
    // Decay in log-space, negative (decay <= 1), a realistic range for
    // a sigmoid/softplus-derived gate.
    let log_decay = rng.vec_f32(seq_len, -0.5, 0.0);
    let beta = rng.vec_f32(seq_len, 0.1, 0.9);
    (q, k, v, log_decay, beta)
}

fn flatten_outputs(o: &[Vec<f32>]) -> Vec<f32> {
    o.iter().flatten().copied().collect()
}

/// The headline test: chunked and recurrent forms must agree closely
/// on identical input. This is the project's stated correctness gate
/// for Gated DeltaNet (`Tolerance::gdn_chunk_vs_recurrent`) and the
/// single most important assertion in this crate — a failure here is a
/// real finding about the derivation above, not a flaky test.
#[test]
fn chunked_and_recurrent_forms_agree_on_a_multi_chunk_sequence() {
    let mut rng = Xorshift64Star::new(2024);
    let head_dim = 32;
    let chunk_len = 16;
    let seq_len = 100; // spans multiple chunks, last chunk partial.
    let (q, k, v, log_decay, beta) = random_sequence(&mut rng, seq_len, head_dim);

    let (rec_out, rec_state) = recurrent_forward(head_dim, &q, &k, &v, &log_decay, &beta, None);
    let (chunk_out, chunk_state) =
        chunked_forward(head_dim, chunk_len, &q, &k, &v, &log_decay, &beta, None);

    // Gate on the full tolerance -- max-abs, max-rel, non-finite count
    // and cosine. Cosine alone would accept a uniformly scaled output,
    // which is exactly the drift this crate exists to catch.
    let tol = Tolerance::gdn_chunk_vs_recurrent();
    assert_matches(
        &flatten_outputs(&chunk_out),
        &flatten_outputs(&rec_out),
        &tol,
    );
    assert_matches(&chunk_state, &rec_state, &tol);
}

#[test]
fn chunked_and_recurrent_agree_when_chunk_len_equals_sequence_length() {
    let mut rng = Xorshift64Star::new(7);
    let head_dim = 16;
    let seq_len = 24;
    let (q, k, v, log_decay, beta) = random_sequence(&mut rng, seq_len, head_dim);

    let (rec_out, _) = recurrent_forward(head_dim, &q, &k, &v, &log_decay, &beta, None);
    let (chunk_out, _) = chunked_forward(head_dim, seq_len, &q, &k, &v, &log_decay, &beta, None);

    assert_matches(
        &flatten_outputs(&chunk_out),
        &flatten_outputs(&rec_out),
        &Tolerance::gdn_chunk_vs_recurrent(),
    );
}

#[test]
fn chunked_and_recurrent_agree_when_chunk_len_is_one() {
    // chunk_len=1 degenerates the chunked form to (almost) the
    // recurrent form token-by-token; this exercises the triangular
    // solve at its smallest non-trivial size (1x1).
    let mut rng = Xorshift64Star::new(8);
    let head_dim = 8;
    let seq_len = 10;
    let (q, k, v, log_decay, beta) = random_sequence(&mut rng, seq_len, head_dim);

    let (rec_out, _) = recurrent_forward(head_dim, &q, &k, &v, &log_decay, &beta, None);
    let (chunk_out, _) = chunked_forward(head_dim, 1, &q, &k, &v, &log_decay, &beta, None);

    assert_matches(
        &flatten_outputs(&chunk_out),
        &flatten_outputs(&rec_out),
        &Tolerance::gdn_chunk_vs_recurrent(),
    );
}

#[test]
fn chunked_forward_respects_a_nonzero_initial_state() {
    let mut rng = Xorshift64Star::new(9);
    let head_dim = 12;
    let seq_len = 30;
    let (q, k, v, log_decay, beta) = random_sequence(&mut rng, seq_len, head_dim);
    let initial_state: GdnState = rng.vec_f32(head_dim * head_dim, -0.5, 0.5);

    let (rec_out, rec_state) = recurrent_forward(
        head_dim,
        &q,
        &k,
        &v,
        &log_decay,
        &beta,
        Some(&initial_state),
    );
    let (chunk_out, chunk_state) = chunked_forward(
        head_dim,
        8,
        &q,
        &k,
        &v,
        &log_decay,
        &beta,
        Some(&initial_state),
    );

    let tol = Tolerance::gdn_chunk_vs_recurrent();
    assert_matches(
        &flatten_outputs(&chunk_out),
        &flatten_outputs(&rec_out),
        &tol,
    );
    assert_matches(&chunk_state, &rec_state, &tol);
}

/// The equivalence test at Qwen3.6's actual Gated DeltaNet shape
/// (`ModelConfig::qwen3_6_35b_a3b().gdn`: `head_dim=128`,
/// `chunk_len=64`), rather than an arbitrary small size — this is the
/// shape every real GDN layer in the model runs at.
#[test]
fn chunked_and_recurrent_agree_at_the_configured_qwen3_6_gdn_shape() {
    let cfg = llmcuda_model::ModelConfig::qwen3_6_35b_a3b();
    let head_dim = cfg.gdn.head_dim as usize;
    let chunk_len = cfg.gdn.chunk_len as usize;

    let mut rng = Xorshift64Star::new(36);
    let seq_len = chunk_len * 3 + 5; // several full chunks plus a partial one.
    let (q, k, v, log_decay, beta) = random_sequence(&mut rng, seq_len, head_dim);

    let (rec_out, rec_state) = recurrent_forward(head_dim, &q, &k, &v, &log_decay, &beta, None);
    let (chunk_out, chunk_state) =
        chunked_forward(head_dim, chunk_len, &q, &k, &v, &log_decay, &beta, None);

    let tol = Tolerance::gdn_chunk_vs_recurrent();
    assert_matches(
        &flatten_outputs(&chunk_out),
        &flatten_outputs(&rec_out),
        &tol,
    );
    assert_matches(&chunk_state, &rec_state, &tol);
}

/// The per-token log-decays measured on the real model, as `(token,
/// log_decay)`.
///
/// The first two are verbatim from Qwen3.6: block 0's smallest per-token
/// log-decay is -91.578 (token 1, value head 9) and block 20's is -12.436
/// (token 9, head 7). The other two put the same magnitudes in the second
/// and third chunks, so a failure has to survive a chunk-to-chunk state
/// handoff rather than only the opening chunk.
const REAL_DECAY_SPIKES: [(usize, f32); 4] =
    [(1, -91.578), (9, -12.436), (70, -91.578), (150, -45.0)];

/// The oracle must stay finite at the decay rates the real model actually
/// produces.
///
/// This is the defect this module was reformulated to fix. The old
/// `v_t / lambda_t` form needed the reciprocal of a cumulative decay, and
/// `lambda` reaches `exp(-91.578) = 1.691e-40` by the second token of a
/// chunk, so the quotient overflowed fp32 at `|v_t| > 5.8e-2` against
/// activations of order 1. Measured on this exact input with that form:
/// **25082 of 25216 outputs and 16384 of 16384 state elements
/// non-finite**. With the substitution `u'_t =
/// lambda_t u_t` (see the module docs) no decay is ever divided by, every
/// surviving factor is `exp` of a non-positive argument, and the count is
/// 0 and 0.
///
/// `llmcuda-kernels` is the project's oracle: every CUDA kernel is graded
/// against it, so an oracle that cannot evaluate the real model's inputs
/// silently ungates everything downstream.
#[test]
fn chunked_forward_stays_finite_at_this_models_real_decay_rates() {
    let cfg = llmcuda_model::ModelConfig::qwen3_6_35b_a3b();
    let head_dim = cfg.gdn.head_dim as usize;
    let chunk_len = cfg.gdn.chunk_len as usize;
    // 197 = 3 * 64 + 5: three whole chunks and a ragged tail, so the
    // spikes land in three different chunks and a state handoff follows
    // each one.
    let seq_len = 197;

    let mut rng = Xorshift64Star::new(0xDECA);
    let (q, k, v, mut log_decay, beta) = random_sequence(&mut rng, seq_len, head_dim);
    for (t, value) in REAL_DECAY_SPIKES {
        assert!(t < seq_len);
        log_decay[t] = value;
    }
    // A non-zero carried-in state, so the `lambda_t * (S_in k_t)` term is
    // exercised rather than multiplied by zero.
    let initial_state: GdnState = rng.vec_f32(head_dim * head_dim, -0.25, 0.25);

    let (out, state) = chunked_forward(
        head_dim,
        chunk_len,
        &q,
        &k,
        &v,
        &log_decay,
        &beta,
        Some(&initial_state),
    );

    let flat_out = flatten_outputs(&out);
    let out_nonfinite = flat_out.iter().filter(|x| !x.is_finite()).count();
    let state_nonfinite = state.iter().filter(|x| !x.is_finite()).count();
    println!(
        "min per-token log-decay {:.3} (lambda {:.3e}); non-finite: \
             {out_nonfinite}/{} outputs, {state_nonfinite}/{} state elements",
        log_decay.iter().copied().fold(f32::INFINITY, f32::min),
        log_decay
            .iter()
            .copied()
            .fold(f32::INFINITY, f32::min)
            .exp(),
        flat_out.len(),
        state.len(),
    );
    assert_eq!(
        out_nonfinite, 0,
        "the chunked reference produced non-finite outputs at the real model's decay rates",
    );
    assert_eq!(state_nonfinite, 0, "the chunk-end state is non-finite");

    // Finite is necessary but not sufficient: the recurrent form never
    // accumulates a decay and is immune to this defect, so it is the
    // oracle for the oracle here.
    let (rec_out, rec_state) = recurrent_forward(
        head_dim,
        &q,
        &k,
        &v,
        &log_decay,
        &beta,
        Some(&initial_state),
    );
    let tol = Tolerance::gdn_chunk_vs_recurrent();
    assert_matches(&flat_out, &flatten_outputs(&rec_out), &tol);
    assert_matches(&state, &rec_state, &tol);
}

#[test]
fn chunk_boundary_placement_does_not_change_the_result() {
    // The same sequence split into differently-sized chunks must
    // produce the same output: chunking is an implementation detail of
    // how the (identical) recurrence is computed, not a change to it.
    let mut rng = Xorshift64Star::new(10);
    let head_dim = 8;
    let seq_len = 48;
    let (q, k, v, log_decay, beta) = random_sequence(&mut rng, seq_len, head_dim);

    let (out_a, _) = chunked_forward(head_dim, 16, &q, &k, &v, &log_decay, &beta, None);
    let (out_b, _) = chunked_forward(head_dim, 7, &q, &k, &v, &log_decay, &beta, None);

    assert_matches(
        &flatten_outputs(&out_a),
        &flatten_outputs(&out_b),
        &Tolerance::gdn_chunk_vs_recurrent(),
    );
}
