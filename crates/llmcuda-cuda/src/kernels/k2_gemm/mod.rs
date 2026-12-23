//! Fixed-buffer K2 integer projections for Turing. Decode uses DP4A; prefill
//! uses integer tensor cores. Per-group scales, affine correction, and the
//! reduction tree are shared across dense, routed, and flattened shapes.
//!
//! Q4 records retain 128 bytes of nibble codes, half d/dmin and eight scale and
//! eight min bytes ([`Q4_RECORD_BYTES`]). Q6 records keep 192 bytes of six-bit
//! codes as low-nibble and high-pair words per 32 values, half d and sixteen
//! signed subscales, padded to whole 128-byte lines per four rows
//! ([`Q6_RECORD_BYTES`]).
//! Dense and expert weights interleave each word across four rows. Repacking
//! and activation arenas are allocated at construction.
//!
//! Activation codes use 32-value scales. The production path retains 16 bits,
//! split into signed high/low bytes for DP4A or four nibble planes for IMMA.
//! Q4's affine offset uses the original activation sum. Every launch adds four
//! 32-value terms as `(t0+t2)+(t1+t3)` before advancing the 128-value window,
//! including Q6's paired 16-value subscales. Fixed dispatch runs preserve flat
//! route indices, so grouping never changes the reduction order.

mod kernels;
mod prepare;
mod project;

pub use kernels::{K2Gemm, Q4_RECORD_BYTES, Q6_RECORD_BYTES};
pub use prepare::K2Prepared;
pub use project::K2DenseTarget;
