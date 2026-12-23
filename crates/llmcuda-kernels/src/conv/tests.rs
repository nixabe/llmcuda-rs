use super::*;
use crate::compare::{Tolerance, assert_matches};
use crate::rng::Xorshift64Star;

const K: usize = 4;

#[test]
fn a_unit_impulse_on_the_last_tap_is_the_identity() {
    // Tap `conv_kernel - 1` multiplies the current token. If the taps were
    // reversed this would instead delay the signal by three tokens, which
    // is the single most likely way to get this kernel wrong.
    let channels = 3;
    let seq_len = 5;
    let mut rng = Xorshift64Star::new(101);
    let x = rng.vec_f32(seq_len * channels, -1.0, 1.0);
    let mut weight = vec![0.0f32; channels * K];
    for ch in 0..channels {
        weight[ch * K + (K - 1)] = 1.0;
    }
    let state = vec![0.0f32; channels * (K - 1)];
    let (out, _) = causal_depthwise_conv1d(&x, &weight, &state, seq_len, channels, K);
    assert_eq!(out, x, "the last tap must select the current token");
}

#[test]
fn a_unit_impulse_on_the_first_tap_delays_by_conv_kernel_minus_one() {
    let channels = 2;
    let seq_len = 6;
    let mut rng = Xorshift64Star::new(102);
    let x = rng.vec_f32(seq_len * channels, -1.0, 1.0);
    let mut weight = vec![0.0f32; channels * K];
    for ch in 0..channels {
        weight[ch * K] = 1.0;
    }
    let state = vec![0.0f32; channels * (K - 1)];
    let (out, _) = causal_depthwise_conv1d(&x, &weight, &state, seq_len, channels, K);

    // The first K-1 outputs read the zero state; the rest are x delayed.
    for ch in 0..channels {
        for t in 0..K - 1 {
            assert_eq!(out[t * channels + ch], 0.0);
        }
        for t in K - 1..seq_len {
            assert_eq!(out[t * channels + ch], x[(t - (K - 1)) * channels + ch]);
        }
    }
}

#[test]
fn the_output_is_causal_a_later_token_cannot_change_an_earlier_output() {
    // The property the whole module exists to guarantee, checked by
    // perturbation rather than by inspection: rewrite token `t` and every
    // output before `t` must be bit-identical.
    let channels = 4;
    let seq_len = 12;
    let mut rng = Xorshift64Star::new(103);
    let weight = rng.vec_f32(channels * K, -0.5, 0.5);
    let state = rng.vec_f32(channels * (K - 1), -1.0, 1.0);
    let x = rng.vec_f32(seq_len * channels, -1.0, 1.0);
    let (base, _) = causal_depthwise_conv1d(&x, &weight, &state, seq_len, channels, K);

    const PERTURBED: usize = 7;
    let mut y = x.clone();
    for ch in 0..channels {
        y[PERTURBED * channels + ch] += 100.0;
    }
    let (perturbed, _) = causal_depthwise_conv1d(&y, &weight, &state, seq_len, channels, K);

    assert_eq!(
        &base[..PERTURBED * channels],
        &perturbed[..PERTURBED * channels],
        "a token changed an output that precedes it — the conv is not causal",
    );
    assert_ne!(
        base[PERTURBED * channels],
        perturbed[PERTURBED * channels],
        "the perturbed token did not reach its own output",
    );
}

#[test]
fn the_conv_is_depthwise_channels_do_not_mix() {
    let channels = 5;
    let seq_len = 8;
    let mut rng = Xorshift64Star::new(104);
    let weight = rng.vec_f32(channels * K, -1.0, 1.0);
    let state = rng.vec_f32(channels * (K - 1), -1.0, 1.0);
    let mut x = vec![0.0f32; seq_len * channels];
    // Only channel 2 carries a signal.
    for t in 0..seq_len {
        x[t * channels + 2] = 1.0 + t as f32;
    }
    let mut zeroed_state = state.clone();
    for ch in 0..channels {
        if ch != 2 {
            for j in 0..K - 1 {
                zeroed_state[ch * (K - 1) + j] = 0.0;
            }
        }
    }
    let (out, _) = causal_depthwise_conv1d(&x, &weight, &zeroed_state, seq_len, channels, K);
    for t in 0..seq_len {
        for ch in 0..channels {
            if ch != 2 {
                assert_eq!(
                    out[t * channels + ch],
                    0.0,
                    "channel {ch} picked up signal from channel 2",
                );
            }
        }
    }
}

#[test]
fn streaming_one_token_at_a_time_reproduces_the_batched_result() {
    // The decode path is the batched path with seq_len = 1 and the cache
    // threaded through. If these disagree, prefill and decode are two
    // different models — exactly the failure `AGENTS.md` warns about.
    let channels = 6;
    let seq_len = 17;
    let mut rng = Xorshift64Star::new(105);
    let weight = rng.vec_f32(channels * K, -0.8, 0.8);
    let state0 = rng.vec_f32(channels * (K - 1), -1.0, 1.0);
    let x = rng.vec_f32(seq_len * channels, -2.0, 2.0);

    let (batched, batched_state) =
        causal_depthwise_conv1d(&x, &weight, &state0, seq_len, channels, K);

    let mut state = state0.clone();
    let mut streamed = Vec::with_capacity(seq_len * channels);
    for t in 0..seq_len {
        let token = &x[t * channels..(t + 1) * channels];
        let (out, next) = causal_depthwise_conv1d(token, &weight, &state, 1, channels, K);
        streamed.extend_from_slice(&out);
        state = next;
    }

    // Both accumulate the same taps in the same ascending order over the
    // same operands, so this is exact, not merely close.
    assert_eq!(streamed, batched);
    assert_eq!(state, batched_state);
}

#[test]
fn the_cache_holds_the_last_conv_kernel_minus_one_inputs() {
    let channels = 3;
    let seq_len = 9;
    let mut rng = Xorshift64Star::new(106);
    let weight = rng.vec_f32(channels * K, -1.0, 1.0);
    let state = rng.vec_f32(channels * (K - 1), -1.0, 1.0);
    let x = rng.vec_f32(seq_len * channels, -1.0, 1.0);
    let (_, new_state) = causal_depthwise_conv1d(&x, &weight, &state, seq_len, channels, K);

    for ch in 0..channels {
        for j in 0..K - 1 {
            // oldest first: j = 0 is token seq_len - 3.
            let t = seq_len - (K - 1) + j;
            assert_eq!(new_state[ch * (K - 1) + j], x[t * channels + ch]);
        }
    }
}

#[test]
fn a_batch_shorter_than_the_kernel_keeps_part_of_the_old_state() {
    // ggml's `s_idx = conv_input->ne[0] - conv_states->ne[0]` slides into
    // the previous state when n_t < d_conv - 1. Dropping that would reset
    // the convolution's history on any 1- or 2-token step, i.e. on every
    // decode step.
    let channels = 2;
    let mut rng = Xorshift64Star::new(107);
    let weight = rng.vec_f32(channels * K, -1.0, 1.0);
    let state = rng.vec_f32(channels * (K - 1), -1.0, 1.0);
    let x = rng.vec_f32(channels, -1.0, 1.0);

    let (_, new_state) = causal_depthwise_conv1d(&x, &weight, &state, 1, channels, K);
    for ch in 0..channels {
        // Shifted left by one: the two most recent old entries, then x.
        assert_eq!(new_state[ch * (K - 1)], state[ch * (K - 1) + 1]);
        assert_eq!(new_state[ch * (K - 1) + 1], state[ch * (K - 1) + 2]);
        assert_eq!(new_state[ch * (K - 1) + 2], x[ch]);
    }
}

#[test]
fn a_hand_computed_three_tap_window_matches() {
    // One channel, K = 4, weights [1, 2, 3, 4], state [10, 20, 30],
    // x = [1, 2].
    //   out[0] = 1*10 + 2*20 + 3*30 + 4*1  = 10 + 40 + 90 + 4  = 144
    //   out[1] = 1*20 + 2*30 + 3*1  + 4*2  = 20 + 60 + 3  + 8  = 91
    let weight = [1.0f32, 2.0, 3.0, 4.0];
    let state = [10.0f32, 20.0, 30.0];
    let x = [1.0f32, 2.0];
    let (out, new_state) = causal_depthwise_conv1d(&x, &weight, &state, 2, 1, 4);
    assert_matches(&out, &[144.0, 91.0], &Tolerance::tight_fp32());
    assert_eq!(new_state, vec![30.0, 1.0, 2.0]);
}

#[test]
fn a_zero_state_and_zero_input_produce_exactly_zero() {
    let channels = 4;
    let seq_len = 3;
    let mut rng = Xorshift64Star::new(108);
    let weight = rng.vec_f32(channels * K, -5.0, 5.0);
    let x = vec![0.0f32; seq_len * channels];
    let state = vec![0.0f32; channels * (K - 1)];
    let (out, new_state) = causal_depthwise_conv1d(&x, &weight, &state, seq_len, channels, K);
    assert!(out.iter().all(|&v| v == 0.0));
    assert!(new_state.iter().all(|&v| v == 0.0));
}

#[test]
fn conv_kernel_one_is_a_per_channel_scale_with_no_state() {
    let channels = 3;
    let seq_len = 4;
    let mut rng = Xorshift64Star::new(109);
    let weight = rng.vec_f32(channels, -2.0, 2.0);
    let x = rng.vec_f32(seq_len * channels, -1.0, 1.0);
    let (out, new_state) = causal_depthwise_conv1d(&x, &weight, &[], seq_len, channels, 1);
    assert!(new_state.is_empty());
    for t in 0..seq_len {
        for ch in 0..channels {
            assert_eq!(out[t * channels + ch], x[t * channels + ch] * weight[ch]);
        }
    }
}

#[test]
#[should_panic(expected = "weight must be")]
fn a_mis_shaped_weight_is_rejected_rather_than_silently_reinterpreted() {
    causal_depthwise_conv1d(&[1.0, 2.0], &[1.0, 2.0, 3.0], &[0.0; 3], 2, 1, 4);
}
