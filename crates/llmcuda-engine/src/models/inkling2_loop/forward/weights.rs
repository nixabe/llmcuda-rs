//! One tensor's weights in the layouts its products read.

use std::sync::Arc;

use super::super::device::Buffer;
use super::super::device::kernels::hgemm::HalfWeight;
use super::decode;
use super::memory::Buf;

/// A matrix `[rows][k]` in a format the fp16 GEMM contracts.
pub(super) enum Dense {
    /// Split Q8_0: row-major, or with `records` in the records of
    /// [`q8_records`], which the dense GEMMs read and the expert ones do
    /// not.
    Q8 {
        q: Buf<i8>,
        scales: Buf<u16>,
        records: bool,
    },
    Bf16 {
        bytes: Buffer<u8>,
        exponent: i32,
    },
}

pub(super) struct Matrix {
    pub(super) w: Dense,
    pub(super) rows: usize,
    pub(super) k: usize,
}

impl Dense {
    pub(super) fn half(&self) -> HalfWeight<'_> {
        match self {
            Dense::Q8 {
                q,
                scales,
                records: false,
            } => HalfWeight::Q8_0 { q, scales },
            Dense::Q8 {
                q,
                scales,
                records: true,
            } => HalfWeight::Q8Records { q, scales },
            Dense::Bf16 { bytes, exponent } => HalfWeight::Bf16 {
                bytes,
                exponent: *exponent,
            },
        }
    }
}

impl Matrix {
    pub(super) fn half(&self) -> HalfWeight<'_> {
        self.w.half()
    }
}

/// Q8_0 as the file stores it, split into its codes and its scales' bits.
pub(super) fn split_q8_0(bytes: &[u8]) -> (Vec<i8>, Vec<u16>) {
    let blocks = bytes.as_chunks::<34>().0;
    let mut q = Vec::with_capacity(blocks.len() * 32);
    let mut scales = Vec::with_capacity(blocks.len());
    for block in blocks {
        scales.push(u16::from_le_bytes([block[0], block[1]]));
        q.extend(block[2..].iter().map(|b| *b as i8));
    }
    (q, scales)
}

/// One layer's experts for one projection: `[experts][rows][k]`.
pub(super) enum ExpertStack {
    /// Tile-major (`nv4_tile_major`), partners `partner` rows apart.
    Nvfp4 {
        bytes: Buffer<u8>,
        scales: Option<Buffer<f32>>,
        partner: usize,
    },
    /// Tile-major (`iq2s_tile_major`); `grid` is the format's codebook.
    Iq2S {
        bytes: Buffer<u8>,
        grid: Arc<Buffer<u64>>,
        scales: Option<Buffer<f32>>,
        partner: usize,
    },
    /// Tile-major (`q2_0_tile_major`).
    Q2 {
        bytes: Buffer<u8>,
        scales: Option<Buffer<f32>>,
        partner: usize,
    },
    Dense(Dense),
}

pub(super) struct Experts {
    pub(super) w: ExpertStack,
    pub(super) rows: usize,
    pub(super) k: usize,
}

impl Experts {
    /// The stack as a GEMM operand, and its per-expert scales.
    pub(super) fn half(&self) -> (HalfWeight<'_>, Option<&Buffer<f32>>) {
        match &self.w {
            ExpertStack::Nvfp4 {
                bytes,
                scales,
                partner,
            } => (
                HalfWeight::Nvfp4 {
                    bytes,
                    scale: 1.0,
                    partner: *partner,
                },
                scales.as_ref(),
            ),
            ExpertStack::Iq2S {
                bytes,
                grid,
                scales,
                partner,
            } => (
                HalfWeight::Iq2S {
                    bytes,
                    grid,
                    scale: 1.0,
                    partner: *partner,
                },
                scales.as_ref(),
            ),
            ExpertStack::Q2 {
                bytes,
                scales,
                partner,
            } => (
                HalfWeight::Q2_0 {
                    bytes,
                    scale: 1.0,
                    partner: *partner,
                },
                scales.as_ref(),
            ),
            ExpertStack::Dense(d) => (d.half(), None),
        }
    }
}

pub(super) struct Controller {
    pub(super) down: Matrix,
    pub(super) gain: Matrix,
    pub(super) forget: Matrix,
}

pub(super) struct LoopLayer {
    pub(super) msg_query: Buffer<f32>,
    /// Q, K, V, FFN.
    pub(super) ctrl: [Controller; 4],
}

pub(super) struct Layer {
    pub(super) sliding: bool,
    pub(super) q: Matrix,
    pub(super) k: Matrix,
    pub(super) v: Matrix,
    pub(super) o: Matrix,
    pub(super) gate: Matrix,
    pub(super) rel: Matrix,
    pub(super) sink: Matrix,
    pub(super) k_conv_proj: Option<Matrix>,
    pub(super) v_conv_proj: Option<Matrix>,
    /// One norm on a sliding layer; Q, K and V input norms on a full one.
    pub(super) norms: Vec<Buffer<f32>>,
    pub(super) q_clip: Buffer<f32>,
    pub(super) rel_clip: Buffer<f32>,
    pub(super) rel_bias: Buffer<f32>,
    pub(super) k_conv: Buffer<f32>,
    pub(super) v_conv: Buffer<f32>,
    pub(super) attn_conv: Buffer<f32>,
    pub(super) ffn_conv: Buffer<f32>,
    pub(super) attn_query: Option<Buffer<f32>>,
    pub(super) ffn_query: Buffer<f32>,
    pub(super) ffn_norm: Buffer<f32>,
    pub(super) router: Buffer<f32>,
    pub(super) route_bias: Buffer<f32>,
    pub(super) gate_up: Experts,
    pub(super) down: Experts,
    pub(super) looped: Option<LoopLayer>,
    /// The same projections, packed for the decode GEMM.
    pub(super) decode: decode::DecodeLayer,
}

/// The token embedding table, as stored (Q8_0 or bf16 rows).
pub(super) enum Embedding {
    Device(Buffer<u8>),
    /// On the host: rows are widened there and uploaded a step at a time.
    Host(Vec<u8>),
}
