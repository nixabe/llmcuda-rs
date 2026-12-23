//! Multimodal RoPE position assignment for mixed text + image sequences.
//!
//! Qwen3.6's attention layers are trained with M-RoPE: every token carries a
//! three-component position `(t, h, w)` and each rotary channel reads one of
//! the three, per the GGUF's `qwen35moe.rope.dimension_sections`. For pure
//! text the three components are equal, and every section layout collapses
//! to ordinary RoPE — which is why the text path can keep its scalar
//! positions untouched. Image spans are where the components diverge, and
//! this module is the reference for how.
//!
//! The assignment rule, identical in vLLM
//! (`Qwen3VLForConditionalGeneration._get_mrope_input_positions`,
//! `vllm/model_executor/models/qwen3_vl.py`) and exllamav3
//! (`gen_mrope_pos_ids`, `exllamav3/exllamav3_ext/rope.cu`):
//!
//! - a text token at running base `P` gets `(P, P, P)` and advances the
//!   base by 1;
//! - the `k`-th token of an image whose merged grid is `gh x gw`, entering
//!   at base `B`, gets `(B, B + k / gw, B + k % gw)`;
//! - after the image the base advances to `B + max(1, gh, gw)` — the
//!   maximum component seen, plus one. An image occupies `max(gh, gw)`
//!   positions of sequence "time", not `gh * gw`.
//!
//! Decode continues from the final base with all components equal, so a
//! sequence's rope state after its last image is fully described by one
//! scalar — vLLM stores it as `mrope_position_delta`.

/// Three-component rope position for one token.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MropePos {
    /// Temporal component.
    pub t: u32,
    /// Height component.
    pub h: u32,
    /// Width component.
    pub w: u32,
}

impl MropePos {
    /// The all-equal position a pure-text token gets.
    pub const fn text(p: u32) -> Self {
        Self { t: p, h: p, w: p }
    }

    /// Whether all three components agree — true for every token of a
    /// text-only sequence, and the condition under which M-RoPE equals
    /// ordinary RoPE.
    pub const fn is_scalar(self) -> bool {
        self.t == self.h && self.h == self.w
    }
}

/// One image's placement inside a token sequence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImageSpan {
    /// Index of the image's first embedding token in the sequence.
    pub start: usize,
    /// Merged grid height (`grid_h / spatial_merge`).
    pub grid_h: u32,
    /// Merged grid width (`grid_w / spatial_merge`).
    pub grid_w: u32,
}

impl ImageSpan {
    /// Tokens this span occupies in the sequence.
    pub const fn len(&self) -> usize {
        (self.grid_h * self.grid_w) as usize
    }

    /// Whether the span is empty (degenerate; preprocessing never emits one).
    pub const fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Assign `(t, h, w)` positions to a sequence of `seq_len` tokens containing
/// `spans` (sorted by `start`, non-overlapping).
///
/// Returns the per-token positions and the base the *next* token after the
/// sequence would get — the scalar decode continues from.
///
/// # Panics
/// If spans overlap, are unsorted, or extend past `seq_len`.
pub fn assign_positions(seq_len: usize, spans: &[ImageSpan]) -> (Vec<MropePos>, u32) {
    let mut out = Vec::with_capacity(seq_len);
    let mut base: u32 = 0;
    let mut i = 0usize;

    for span in spans {
        assert!(
            span.start >= i,
            "image spans must be sorted and non-overlapping"
        );
        assert!(
            span.start + span.len() <= seq_len,
            "image span extends past the sequence"
        );

        // Text run up to the span.
        while i < span.start {
            out.push(MropePos::text(base));
            base += 1;
            i += 1;
        }

        // The image grid, all rooted at the entry base.
        let gw = span.grid_w;
        for k in 0..span.len() as u32 {
            out.push(MropePos {
                t: base,
                h: base + k / gw,
                w: base + k % gw,
            });
        }
        i += span.len();
        // max component seen is base + max(grid_h, grid_w) - 1 (t contributes
        // base + 0); advance to one past it.
        base += span.grid_h.max(span.grid_w).max(1);
    }

    // Trailing text.
    while i < seq_len {
        out.push(MropePos::text(base));
        base += 1;
        i += 1;
    }

    (out, base)
}

/// Applies interleaved M-RoPE (llama.cpp `GGML_ROPE_TYPE_IMROPE`) to the
/// leading `rope_dim` dimensions of one head vector, leaving the tail
/// untouched — the three-component sibling of [`crate::rope::apply_rope`].
///
/// Pair `j` (NEOX pairing: dimension `j` with `j + rope_dim/2`) reads its
/// position from channel `j % 3` — `t, h, w` — bounded by `sections`:
/// `h` requires `j < 3*sections[1]`, `w` requires `j < 3*sections[2]`, and
/// everything else falls back to `t`. The frequency uses the *global* pair
/// index (`theta_base^(-2j/rope_dim)`), unlike the vision tower's
/// per-section restart. Ported from `ggml_mrope_cache_init`
/// (`ggml/src/ggml-cpu/ops.cpp`, the `GGML_ROPE_TYPE_IMROPE` branch) with
/// `sections` from GGUF `qwen35moe.rope.dimension_sections` = `[11,11,10]`
/// (the fourth section is 0 and dead).
///
/// With `pos.is_scalar()` this is exactly [`crate::rope::apply_rope`] —
/// the collapse the engine's text path relies on, asserted in the tests.
pub fn apply_imrope(
    head_vec: &[f32],
    pos: MropePos,
    rope_dim: u32,
    sections: [u32; 3],
    theta_base: f32,
) -> Vec<f32> {
    let head_dim = head_vec.len();
    let rope_dim = rope_dim as usize;
    assert_eq!(rope_dim % 2, 0, "apply_imrope: rope_dim must be even");
    assert!(rope_dim <= head_dim);
    let half = rope_dim / 2;
    assert_eq!(
        (sections[0] + sections[1] + sections[2]) as usize,
        half,
        "sections must cover every rotary pair"
    );

    let mut out = head_vec.to_vec();
    for j in 0..half {
        let ju = j as u32;
        let p = if ju % 3 == 1 && ju < 3 * sections[1] {
            pos.h
        } else if ju % 3 == 2 && ju < 3 * sections[2] {
            pos.w
        } else {
            pos.t
        };
        let freq = f64::from(theta_base).powf(-2.0 * j as f64 / rope_dim as f64);
        let angle = f64::from(p) * freq;
        let (sin_a, cos_a) = (angle.sin() as f32, angle.cos() as f32);

        let x0 = head_vec[j];
        let x1 = head_vec[j + half];
        out[j] = x0 * cos_a - x1 * sin_a;
        out[j + half] = x0 * sin_a + x1 * cos_a;
    }
    out
}

/// The `qwen35moe.rope.dimension_sections` value, minus its dead fourth
/// entry.
pub const QWEN3_6_SECTIONS: [u32; 3] = [11, 11, 10];

#[cfg(test)]
mod tests;
