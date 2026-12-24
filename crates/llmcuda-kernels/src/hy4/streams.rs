//! The parallel residual streams: read through a gate before a block,
//! written with one weight a stream after it, each stream keeping its own
//! residual (`build_hc_pre`, `build_hc_post`, `build_hc_head`).

use super::rms_unit;
use crate::gemv::gemv;
use crate::norm::sigmoid;

/// One gate's weights. A block's has two halves, for reading the streams and
/// for writing them; the head's has the first alone.
#[derive(Debug, Clone, Copy)]
pub struct GateWeights<'a> {
    /// `[gates][streams * n]`.
    pub mix: &'a [f32],
    /// `[gates]`.
    pub base: &'a [f32],
    /// One a half.
    pub scale: &'a [f32],
}

/// What a block reads of the streams, and the weights its output is written
/// to them with (none for the head's gate).
#[derive(Debug, Clone, PartialEq)]
pub struct Read {
    pub input: Vec<f32>,
    pub write: Vec<f32>,
}

/// Read one position's `streams`, `[streams][n]` side by side.
///
/// `eps` is the norm's, `gate_eps` what is added to every gate, and
/// `magnitude` the factor on the writing ones.
pub fn read(
    streams: &[f32],
    n: usize,
    w: GateWeights<'_>,
    eps: f32,
    gate_eps: f32,
    magnitude: f32,
) -> Read {
    let count = streams.len() / n;
    let mixed = gemv(w.mix, w.base.len(), streams.len(), &rms_unit(streams, eps));
    let gate = |i: usize| sigmoid(mixed[i] * w.scale[i / count] + w.base[i]);
    let mut input = vec![0.0f32; n];
    for (s, stream) in streams.chunks(n).enumerate() {
        let g = gate(s) + gate_eps;
        for (o, x) in input.iter_mut().zip(stream) {
            *o += x * g;
        }
    }
    let write = (count..w.base.len()).map(|i| gate(i) * magnitude + gate_eps);
    Read {
        input,
        write: write.collect(),
    }
}

/// Add a block's `output` to every stream, by its weight.
pub fn write(streams: &mut [f32], output: &[f32], weights: &[f32]) {
    for (stream, &w) in streams.chunks_mut(output.len()).zip(weights) {
        for (r, o) in stream.iter_mut().zip(output) {
            *r += o * w;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// With no mixing the gates are constants, and what a block reads and
    /// writes can be worked out by hand.
    #[test]
    fn a_gate_without_mixing_is_its_base() {
        let streams = [1.0, 2.0, 3.0, 4.0];
        let mix = [0.0; 16];
        let w = GateWeights {
            mix: &mix,
            base: &[0.0, f32::MIN, 0.0, f32::MAX],
            scale: &[1.0, 1.0],
        };
        let r = read(&streams, 2, w, 1e-5, 0.0, 2.0);
        assert_eq!(r.input, [0.5, 1.0], "half of the first, none of the second");
        assert_eq!(r.write, [1.0, 2.0]);
        let mut after = streams;
        write(&mut after, &[10.0, 20.0], &r.write);
        assert_eq!(after, [11.0, 22.0, 23.0, 44.0]);
    }

    /// The mix is of the normalized streams, so its gates do not move when
    /// all of them grow together.
    #[test]
    fn gates_do_not_depend_on_the_streams_scale() {
        let streams: Vec<f32> = (0..8).map(|i| (i as f32 - 3.3) * 0.7).collect();
        let mix: Vec<f32> = (0..32).map(|i| ((i * 7 % 11) as f32 - 5.0) * 0.1).collect();
        let w = GateWeights {
            mix: &mix,
            base: &[0.1, -0.2, 0.3, 0.0],
            scale: &[0.5, 1.5],
        };
        let at = |k: f32| {
            let scaled: Vec<f32> = streams.iter().map(|x| x * k).collect();
            read(&scaled, 4, w, 0.0, 1e-6, 2.0).write
        };
        for (a, b) in at(1.0).iter().zip(at(1000.0)) {
            assert!((a - b).abs() < 1e-5, "{a} {b}");
        }
    }
}
