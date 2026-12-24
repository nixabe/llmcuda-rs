//! The rotary embedding: interleaved pairs, interleaved M-RoPE sections.

use super::ROPE;
use crate::mrope::MropePos;

/// `(cos, sin)` of every pair at one position.
pub type Turn = [(f32, f32); ROPE / 2];

/// The rotation of position `pos` at rotary base `base`.
///
/// Pair `i` turns by `component * base^(-2i / 64)`. The component is the
/// position's time, row and column in turn over the first thirty pairs and
/// its time on the last two: sections `[12, 10, 10, 0]` under
/// `GGML_ROPE_TYPE_IMROPE`, whose fourth plane this model fills with the
/// time (`hy_v4_flash_pos`). A text position has all three equal.
///
/// The angle is taken in fp64. llama.cpp multiplies it out in fp32, which at
/// a million positions is off by up to 0.03 of a radian.
pub fn turn(pos: MropePos, base: f32) -> Turn {
    std::array::from_fn(|i| {
        let component = match i {
            30.. => pos.t,
            _ if i % 3 == 0 => pos.t,
            _ if i % 3 == 1 => pos.h,
            _ => pos.w,
        };
        let freq = f64::from(base).powf(-2.0 * i as f64 / ROPE as f64);
        let angle = f64::from(component) * freq;
        (angle.cos() as f32, angle.sin() as f32)
    })
}

/// Rotates `x`, [`ROPE`] wide, in place: pair `i` is elements `2i` and
/// `2i + 1`.
///
/// llama.cpp reorders the pairs to split halves first
/// (`hy_v4_flash_rope_to_neox`), on queries and keys alike, so their
/// products are these.
pub fn rotate(x: &mut [f32], turn: &Turn) {
    assert_eq!(x.len(), ROPE, "a rotated part is {ROPE} wide");
    for (pair, &(c, s)) in x.as_chunks_mut::<2>().0.iter_mut().zip(turn) {
        let [a, b] = *pair;
        *pair = [a * c - b * s, a * s + b * c];
    }
}

/// Rotates the last [`ROPE`] elements of `x` and leaves the others alone.
pub fn rotate_tail(x: &mut [f32], turn: &Turn) {
    let front = x.len() - ROPE;
    rotate(&mut x[front..], turn);
}
