//! The n-gram hash embedding added to the streams at four layers
//! (`build_engram`).

use super::rms_unit;
use crate::gemv::gemv;
use crate::norm::sigmoid;

/// llama.cpp's `HY_V4_FLASH_ENGRAM_EPS`.
pub const EPS: f32 = f32::EPSILON;

/// One layer's weights: `heads` rows of `row_dim` a position, `streams`
/// streams of `n`.
#[derive(Debug, Clone, Copy)]
pub struct EngramWeights<'a> {
    /// `[(streams + 1) * n][heads * row_dim]`: a key a stream, then the
    /// value they share.
    pub key_value: &'a [f32],
    /// `[streams + 1][n]`.
    pub key_value_bias: &'a [f32],
    /// `[heads][row_dim]`.
    pub row_norm: &'a [f32],
    /// `[streams][n]`: the key norm's and the query norm's weights, folded.
    pub gate: &'a [f32],
    /// `[n]`.
    pub value_scale: &'a [f32],
    /// `[streams][n]`: added to the gate, a channel at a time.
    pub stream_scale: &'a [f32],
}

/// The gathered table rows of one position as the projection reads them:
/// each normalized, and scaled by its head's weight.
pub fn normalize_rows(rows: &[f32], row_dim: usize, weight: &[f32]) -> Vec<f32> {
    rows.chunks(row_dim)
        .zip(weight.chunks(row_dim))
        .flat_map(|(row, w)| {
            let unit = rms_unit(row, EPS);
            unit.into_iter().zip(w).map(|(x, w)| x * w)
        })
        .collect()
}

/// The gate of one stream: the sigmoid of the signed root of how far its
/// `query` and `key` agree.
fn agreement(query: &[f32], key: &[f32], weight: &[f32]) -> f32 {
    let (query, key) = (rms_unit(query, EPS), rms_unit(key, EPS));
    let dot: f32 = query
        .iter()
        .zip(&key)
        .zip(weight)
        .map(|((q, k), w)| q * k * w)
        .sum();
    let dot = dot / (query.len() as f32).sqrt();
    let root = dot.abs().max(1e-6).sqrt();
    // The sign of zero counts as positive, as `copysign`'s does.
    sigmoid(if dot < 0.0 { -root } else { root })
}

/// Add one position's embedding to its `streams`, and give the gates.
///
/// `rows` are its gathered table rows, `[heads][row_dim]`. A position whose
/// rows do not count (an image's) is not to be passed: nothing is added to
/// it.
pub fn add(streams: &mut [f32], rows: &[f32], row_dim: usize, w: EngramWeights<'_>) -> Vec<f32> {
    let n = w.value_scale.len();
    let count = streams.len() / n;
    let input = normalize_rows(rows, row_dim, w.row_norm);
    let mut projected = gemv(w.key_value, (count + 1) * n, input.len(), &input);
    for (p, b) in projected.iter_mut().zip(w.key_value_bias) {
        *p += b;
    }
    let (keys, value) = projected.split_at(count * n);
    let value = rms_unit(value, EPS);
    let mut gates = Vec::with_capacity(count);
    for (s, stream) in streams.chunks_mut(n).enumerate() {
        let row = s * n..(s + 1) * n;
        let gate = agreement(stream, &keys[row.clone()], &w.gate[row.clone()]);
        let offsets = &w.stream_scale[row];
        for (j, x) in stream.iter_mut().enumerate() {
            *x += value[j] * w.value_scale[j] * (gate + offsets[j]);
        }
        gates.push(gate);
    }
    gates
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two streams of two channels, one head of two: with no projection the
    /// keys and the value are the biases.
    fn added(gate_weight: f32, streams: [f32; 4]) -> ([f32; 4], Vec<f32>) {
        let mut x = streams;
        let gates = add(
            &mut x,
            &[3.0, 4.0],
            2,
            EngramWeights {
                key_value: &[0.0; 12],
                key_value_bias: &[1.0, 1.0, 1.0, 1.0, 2.0, 2.0],
                row_norm: &[1.0, 1.0],
                gate: &[gate_weight; 4],
                value_scale: &[1.0, 10.0],
                stream_scale: &[0.0, 0.0, 1.0, 2.0],
            },
        );
        (x, gates)
    }

    #[test]
    fn the_value_is_gated_a_stream_and_scaled_a_channel() {
        let (x, gates) = added(0.0, [1.0; 4]);
        // No agreement: the gate is the sigmoid of the smallest root, 1e-3.
        let g = sigmoid(1e-3);
        assert_eq!(gates, [g, g]);
        let want = [
            1.0 + g,
            1.0 + 10.0 * g,
            1.0 + (g + 1.0),
            1.0 + 10.0 * (g + 2.0),
        ];
        for (x, w) in x.iter().zip(want) {
            assert!((x - w).abs() < 1e-5, "{x} {w}");
        }
    }

    #[test]
    fn agreement_raises_a_gate_and_opposition_lowers_it() {
        let (_, gates) = added(1.0, [1.0, 1.0, -1.0, -1.0]);
        // Unit rows of two channels: a dot product of 2 over sqrt(2).
        let root = 2f32.sqrt().sqrt();
        assert!((gates[0] - sigmoid(root)).abs() < 1e-6);
        assert!((gates[1] - sigmoid(-root)).abs() < 1e-6);
    }

    #[test]
    fn rows_are_normalized_each_on_its_own() {
        let rows = normalize_rows(&[3.0, 3.0, 500.0, 500.0], 2, &[1.0, 2.0, 3.0, 4.0]);
        for (r, w) in rows.iter().zip([1.0, 2.0, 3.0, 4.0]) {
            assert!((r - w).abs() < 1e-5, "{r} {w}");
        }
    }
}
