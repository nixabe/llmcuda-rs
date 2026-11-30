//! CPU references for the DSpark drafter's own steps: the mix of target
//! hidden-state taps its context is projected from, and its recurrent
//! Markov head.
//!
//! Transcribed from llama.cpp PR 32218: `src/models/dflash.cpp`
//! (`build_inject_ctx_mix`) and `src/models/dspark.cpp`
//! (`build_dspark_markov_head`, the `rnn_state` path with a greedy draw).

/// `out[r][j] = sum_t mix[t] * planes[t][r][j]`: every plane is `[rows][n]`.
pub fn ctx_mix(planes: &[&[f32]], mix: &[f32]) -> Vec<f32> {
    assert_eq!(planes.len(), mix.len());
    let len = planes.first().map_or(0, |p| p.len());
    let mut out = vec![0.0f32; len];
    for (plane, &m) in planes.iter().zip(mix) {
        assert_eq!(plane.len(), len);
        for (o, &x) in out.iter_mut().zip(*plane) {
            *o += m * x;
        }
    }
    out
}

/// The rnn head's input: `[state | w1[prev] | hidden | f_rnn]`.
pub fn joint_input(state: &[f32], w1_prev: &[f32], hidden: &[f32], f_rnn: &[f32]) -> Vec<f32> {
    let mut joint = Vec::with_capacity(state.len() + w1_prev.len() + hidden.len() + f_rnn.len());
    joint.extend_from_slice(state);
    joint.extend_from_slice(w1_prev);
    joint.extend_from_slice(hidden);
    joint.extend_from_slice(f_rnn);
    joint
}

/// One recurrent step from the joint projection (bias added), three chunks
/// of `state.len()`: gate, candidate, Markov vector. Updates `state` and
/// returns the Markov vector.
pub fn gate(joint: &[f32], state: &mut [f32]) -> Vec<f32> {
    let rank = state.len();
    assert_eq!(joint.len(), 3 * rank);
    let mut markov = vec![0.0f32; rank];
    for i in 0..rank {
        let g = 1.0 / (1.0 + (-joint[i]).exp());
        let c = joint[rank + i].tanh();
        state[i] = c + g * (state[i] - c);
        markov[i] = joint[2 * rank + i].tanh();
    }
    markov
}

/// The token whose soft-capped `base + bias + b` is largest, the lowest id
/// among equals. `cap` zero compares the sums themselves.
pub fn pick(base: &[f32], bias: &[f32], b: &[f32], cap: f32) -> usize {
    let mut best = (f32::NEG_INFINITY, 0usize);
    for (i, ((&x, &y), &z)) in base.iter().zip(bias).zip(b).enumerate() {
        let mut v = x + y + z;
        if cap > 0.0 {
            v = cap * (v / cap).tanh();
        }
        if v > best.0 {
            best = (v, i);
        }
    }
    best.1
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_mix_is_a_weighted_sum_of_planes() {
        let a = [1.0f32, 2.0, 3.0, 4.0];
        let b = [10.0f32, 20.0, 30.0, 40.0];
        assert_eq!(
            ctx_mix(&[&a, &b], &[0.5, -1.0]),
            vec![-9.5, -19.0, -28.5, -38.0]
        );
    }

    #[test]
    fn a_closed_gate_takes_the_candidate_and_an_open_one_keeps_the_state() {
        // rank 2: gate logits, candidate logits, markov logits.
        let mut state = [0.25f32, -0.5];
        let markov = gate(&[-100.0, 100.0, 1.0, 2.0, 0.0, 0.5], &mut state);
        assert!((state[0] - 1.0f32.tanh()).abs() < 1e-6);
        assert!((state[1] + 0.5).abs() < 1e-6);
        assert_eq!(markov[0], 0.0);
        assert!((markov[1] - 0.5f32.tanh()).abs() < 1e-7);
    }

    #[test]
    fn the_pick_adds_both_biases_and_breaks_ties_low() {
        assert_eq!(pick(&[0.0, 1.0, 1.0], &[0.0; 3], &[0.0; 3], 30.0), 1);
        assert_eq!(pick(&[0.0, 1.0, 1.0], &[2.0, 0.0, 0.0], &[0.0; 3], 0.0), 0);
        assert_eq!(pick(&[0.0, 1.0, 1.0], &[0.0; 3], &[0.0, 0.0, 0.5], 30.0), 2);
        // A cap flattens what it saturates: the first of them wins.
        assert_eq!(pick(&[1e4, 2e4], &[0.0; 2], &[0.0; 2], 30.0), 0);
    }
}
