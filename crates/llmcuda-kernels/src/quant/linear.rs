//! The formats of 32 weights and one scale: Q8_0, Q4_0, and their kin.

use half::f16;

use super::rows::BlockSizeError;

/// Block size for Q8_0 (`QK8_0` in `ggml-common.h`).
pub const QK8_0: usize = 32;

/// A Q8_0 block: 32 int8 quants sharing one fp16 delta.
///
/// Layout matches `block_q8_0` in `ggml-common.h`: `{ ggml_half d; int8_t
/// qs[QK8_0]; }`.
#[derive(Debug, Clone, Copy)]
pub struct BlockQ8_0 {
    pub d: f16,
    pub qs: [i8; QK8_0],
}

/// Dequantizes one Q8_0 block: `y[j] = qs[j] * d`.
///
/// Ported from `dequantize_row_q8_0` (`ggml-quants.c:553`).
pub fn dequantize_q8_0(block: &BlockQ8_0) -> [f32; QK8_0] {
    let d = block.d.to_f32();
    let mut y = [0.0f32; QK8_0];
    for (y_j, &q_j) in y.iter_mut().zip(block.qs.iter()) {
        *y_j = f32::from(q_j) * d;
    }
    y
}

/// Quantizes 32 values into a Q8_0 block.
///
/// Ported from `quantize_row_q8_0_ref` (`ggml-quants.c:276`): per-block
/// delta is `amax / 127`, each element is `round(x / delta)`.
pub fn quantize_q8_0(x: &[f32; QK8_0]) -> BlockQ8_0 {
    let amax = x.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
    let d = amax / 127.0;
    let inv_d = if d != 0.0 { 1.0 / d } else { 0.0 };

    let mut qs = [0i8; QK8_0];
    for (j, &v) in x.iter().enumerate() {
        qs[j] = (v * inv_d).round() as i8;
    }
    BlockQ8_0 {
        d: f16::from_f32(d),
        qs,
    }
}

/// Block size for Q4_0 (`QK4_0` in `ggml-common.h`).
pub const QK4_0: usize = 32;

/// A Q4_0 block: 32 4-bit quants sharing one fp16 delta, two per byte.
///
/// Layout matches `block_q4_0` in `ggml-common.h`: `{ ggml_half d; uint8_t
/// qs[QK4_0/2]; }`.
#[derive(Debug, Clone, Copy)]
pub struct BlockQ4_0 {
    pub d: f16,
    pub qs: [u8; QK4_0 / 2],
}

/// Dequantizes one Q4_0 block: `y[j] = (q - 8) * d`.
///
/// Ported from `dequantize_row_q4_0`. **The two nibbles of a byte are not
/// adjacent outputs**: byte `j` carries element `j` in its low nibble and
/// element `j + 16` in its high nibble. Reading them as consecutive would
/// interleave every row and still produce plausible-looking magnitudes,
/// which is precisely the class of bug a differential test exists to catch.
pub fn dequantize_q4_0(block: &BlockQ4_0) -> [f32; QK4_0] {
    let d = block.d.to_f32();
    let mut y = [0.0f32; QK4_0];
    for (j, &b) in block.qs.iter().enumerate() {
        // Operand order `q * d`, as in Q8_0; `d * q` rounds differently.
        y[j] = ((b & 0x0F) as i32 - 8) as f32 * d;
        y[j + QK4_0 / 2] = ((b >> 4) as i32 - 8) as f32 * d;
    }
    y
}

/// Quantizes 32 values into a Q4_0 block.
///
/// Not a port of llama.cpp's `quantize_row_q4_0_ref`, which derives the
/// delta from the most negative element; this picks it from the max
/// magnitude against the 4-bit range. See the module docs on why the
/// quantizer only has to be correct, not optimal.
pub fn quantize_q4_0(x: &[f32; QK4_0]) -> BlockQ4_0 {
    let amax = x.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
    // Codes are `raw - 8` for raw in 0..=15, i.e. -8..=7. Scaling by the
    // larger end (8) would let a maximal positive element round to 8 and
    // wrap; 7 is the honest bound for the positive side.
    let d = if amax > 0.0 { amax / 7.0 } else { 0.0 };

    let mut qs = [0u8; QK4_0 / 2];
    for j in 0..QK4_0 / 2 {
        let code = |v: f32| -> u8 {
            let q = if d != 0.0 { (v / d).round() } else { 0.0 };
            (q.clamp(-8.0, 7.0) as i32 + 8) as u8
        };
        qs[j] = code(x[j]) | (code(x[j + QK4_0 / 2]) << 4);
    }
    BlockQ4_0 {
        d: f16::from_f32(d),
        qs,
    }
}

// ---------------------------------------------------------------------
// Decoding whole rows from GGUF bytes
// ---------------------------------------------------------------------
//
// The block structs above mirror `ggml-common.h` field for field, but Rust
// gives no layout guarantee for them, so the bytes are parsed explicitly
// rather than transmuted. That is the correct call regardless of speed:
// these are reference paths, and a `#[repr(C)]` transmute would silently
// depend on padding rules that differ from C's for `[i8; 32]` followed by
// nothing.

/// Serialized size of one Q8_0 block: `ggml_half` + 32 × `int8_t`.
pub const BLOCK_Q8_0_BYTES: usize = 2 + QK8_0;

/// Serialized size of one Q4_0 block: `ggml_half` + 16 packed nibble pairs.
pub const BLOCK_Q4_0_BYTES: usize = 2 + QK4_0 / 2;

impl BlockQ8_0 {
    /// Parse one block from its on-disk representation.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, BlockSizeError> {
        if bytes.len() != BLOCK_Q8_0_BYTES {
            return Err(BlockSizeError {
                format: "q8_0",
                expected: BLOCK_Q8_0_BYTES,
                found: bytes.len(),
            });
        }
        let d = f16::from_le_bytes([bytes[0], bytes[1]]);
        let mut qs = [0i8; QK8_0];
        for (q, &b) in qs.iter_mut().zip(&bytes[2..]) {
            *q = b as i8;
        }
        Ok(Self { d, qs })
    }

    /// Write this block in its on-disk representation.
    ///
    /// The exact inverse of [`Self::from_bytes`], and the reason it exists is
    /// the differential harness: a device kernel for a format no shipped file
    /// stores has nothing to read unless a test can *build* a tensor in that
    /// format, and building one by hand in each test is how two tests end up
    /// disagreeing about a bit layout.
    pub fn to_bytes(&self) -> [u8; BLOCK_Q8_0_BYTES] {
        let mut out = [0u8; BLOCK_Q8_0_BYTES];
        out[..2].copy_from_slice(&self.d.to_le_bytes());
        for (b, &q) in out[2..].iter_mut().zip(&self.qs) {
            *b = q as u8;
        }
        out
    }
}

impl BlockQ4_0 {
    /// Parse one block from its on-disk representation.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, BlockSizeError> {
        if bytes.len() != BLOCK_Q4_0_BYTES {
            return Err(BlockSizeError {
                format: "q4_0",
                expected: BLOCK_Q4_0_BYTES,
                found: bytes.len(),
            });
        }
        let d = f16::from_le_bytes([bytes[0], bytes[1]]);
        let mut qs = [0u8; QK4_0 / 2];
        qs.copy_from_slice(&bytes[2..]);
        Ok(Self { d, qs })
    }

    /// Write this block in its on-disk representation.
    pub fn to_bytes(&self) -> [u8; BLOCK_Q4_0_BYTES] {
        let mut out = [0u8; BLOCK_Q4_0_BYTES];
        out[..2].copy_from_slice(&self.d.to_le_bytes());
        out[2..].copy_from_slice(&self.qs);
        out
    }
}
