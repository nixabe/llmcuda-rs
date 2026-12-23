//! The decode shape of the `inkling2_loop` forward: a handful of rows, each
//! the next position of its own sequence.
//!
//! [`super::InklingPass`] runs this shape correctly and slowly — its
//! launches are sized for hundreds of rows, and at one row a layer is some
//! sixty of them. Here a layer is about a dozen: the attention inputs, one
//! or two projection packs, keys and values into the cache, attention, the
//! output projection, everything up to the routing, the two expert
//! projections, and the tail. The contractions are the decode GEMM
//! ([`super::device::kernels::inkling::DecodeGemm`]): the arithmetic class of
//! the prefill path — binary16 activations, the binary16 of each stored
//! weight, fp32 accumulation — in a different summation order, so the two
//! paths agree to rounding and not to the bit.

mod layer;
mod pack;
mod run;
mod step;

pub(super) use pack::{
    DecodeLayer, PACK_GATE, PACK_K, PACK_K_TAPS, PACK_Q, PACK_REL, PACK_SINK, PACK_V, PACK_V_TAPS,
};
pub use step::InklingDecode;
pub(crate) use step::MAX_DECODE_ROWS;
