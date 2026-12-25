//! The residual streams between two blocks.

use std::ops::Range;
use std::sync::Arc;

use llmcuda_backend::{Backend, KernelLaunch, PushArg};

use super::{
    Activations, MAX_HIDDEN, ROW_THREADS, Res, STREAMS, TrunkError, TrunkKernels, grid, need,
};
use crate::backend::Cuda;
use crate::comm::{JOINT_BLOCKS, JOINT_THREADS, Joint};
use cudarc::driver::{CudaSlice, CudaStream};

/// One gate over the streams: a block's, with a half for reading and a half
/// for writing, or the head's, which only reads.
pub struct Gate {
    /// `[gates][STREAMS * n]`.
    pub mix: CudaSlice<f32>,
    /// `[gates]`.
    pub base: CudaSlice<f32>,
    /// One a half.
    pub scale: CudaSlice<f32>,
}

/// A block's output, `[positions][n]`.
pub enum Output<'a> {
    Whole(&'a CudaSlice<f32>),
    /// This card's part of it: the turn sums it over the cards first, and
    /// leaves the sum there. For up to [`SPREAD_ROWS`] positions, by
    /// [`TrunkKernels::joined`].
    Part(&'a mut CudaSlice<f32>, Joint),
}

/// A block's output on its way to the streams.
pub struct Write<'a> {
    pub output: Output<'a>,
    /// `[n]`: the weight of the norm it leaves the block through.
    pub norm: &'a CudaSlice<f32>,
    /// `[positions][STREAMS]`, from the block's own read.
    pub weights: &'a CudaSlice<f32>,
}

/// What the next block reads.
pub struct Read<'a> {
    pub gate: &'a Gate,
    /// `[n]`: the weight of the norm it enters the block through.
    pub norm: &'a CudaSlice<f32>,
    /// `[positions][n]`.
    pub input: Activations<'a>,
    /// `[positions][STREAMS]`: what the block's output is to be written
    /// with. None for the head's gate.
    pub weights: Option<&'a mut CudaSlice<f32>>,
    /// Added to every gate, and the factor on the writing ones.
    pub gate_eps: f32,
    pub magnitude: f32,
}

/// Most positions a turn spreads over the card. Above, a block a position
/// covers more of it than the reads can fill.
pub const SPREAD_ROWS: usize = 8;

/// Channels a block of a spread turn. Mirrors `H4_PART`.
const PART: usize = 128;

/// Sums a block of a spread turn leaves. Mirrors the `H4_SUM_*` of
/// `streams.cuh`.
const PART_SUMS: usize = 32;

/// Where the blocks of a spread turn leave their sums for one another, and
/// the number of the last launch that did, which its sums carry.
pub struct TurnScratch {
    sums: CudaSlice<u64>,
    number: u32,
}

impl TurnScratch {
    /// Room for hidden states of `n`.
    pub fn new(stream: &Arc<CudaStream>, n: usize) -> Res<Self> {
        let sums = SPREAD_ROWS * n.div_ceil(PART) * PART_SUMS;
        Ok(Self {
            sums: Cuda::alloc_zeros(stream, sums)?,
            number: 0,
        })
    }
}

impl TrunkKernels {
    /// Write one block's output to the streams, `[positions][STREAMS][n]`,
    /// and read the next one's input from them. Either may be left out.
    ///
    /// `eps` is the epsilon of all three norms. A position's bits do not
    /// depend on the others of its pass, as long as every pass is of
    /// [`GEMV_MAX_ROWS`](super::GEMV_MAX_ROWS) positions or fewer, or of
    /// more: the sums are taken in one order below it and another above.
    #[allow(clippy::too_many_arguments)]
    pub fn turn(
        &self,
        stream: &Arc<CudaStream>,
        streams: &mut CudaSlice<f32>,
        write: Option<Write<'_>>,
        read: Option<Read<'_>>,
        n: usize,
        positions: usize,
        eps: f32,
        scratch: &mut TurnScratch,
    ) -> Res<()> {
        self.turn_rows(stream, streams, write, read, n, 0..positions, eps, scratch)
    }

    /// [`Self::turn`] for some of a pass's positions, which start past its
    /// first only where they end past [`SPREAD_ROWS`].
    #[allow(clippy::too_many_arguments)]
    pub fn turn_rows(
        &self,
        stream: &Arc<CudaStream>,
        streams: &mut CudaSlice<f32>,
        mut write: Option<Write<'_>>,
        read: Option<Read<'_>>,
        n: usize,
        rows: Range<usize>,
        eps: f32,
        scratch: &mut TurnScratch,
    ) -> Res<()> {
        let positions = rows.end;
        if n > MAX_HIDDEN {
            return Err(TrunkError::Shape("a hidden state of at most 4,096"));
        }
        need("turn streams", positions * STREAMS * n, streams.len())?;
        if let Some(w) = &write {
            let held = match &w.output {
                Output::Whole(o) => o.len(),
                Output::Part(o, _) => o.len(),
            };
            need("turn output", positions * n, held)?;
            need("turn output norm", n, w.norm.len())?;
            need("turn write weights", positions * STREAMS, w.weights.len())?;
        }
        let gates = match &read {
            None => 0,
            Some(r) => {
                let gates = if r.weights.is_some() { 2 } else { 1 } * STREAMS;
                need("turn gate mix", gates * STREAMS * n, r.gate.mix.len())?;
                need("turn gate base", gates, r.gate.base.len())?;
                need("turn gate scale", gates / STREAMS, r.gate.scale.len())?;
                need("turn input norm", n, r.norm.len())?;
                r.input.need("turn input", positions * n)?;
                if let Some(w) = &r.weights {
                    need("turn read weights", positions * STREAMS, w.len())?;
                }
                gates
            }
        };
        if rows.is_empty() {
            return Ok(());
        }
        let (n_i, gates_i) = (n as i32, gates as i32);
        let (gate_eps, magnitude) = read
            .as_ref()
            .map_or((0.0, 0.0), |r| (r.gate_eps, r.magnitude));
        let spread = positions <= SPREAD_ROWS;
        if spread && rows.start > 0 {
            return Err(TrunkError::Shape("a spread turn from the first position"));
        }
        let first = rows.start as i32;
        let null = &self.null;
        let blocks = n.div_ceil(PART);
        let mut joint = None;
        if let Some(Write {
            output: Output::Part(_, j),
            ..
        }) = &write
        {
            if !spread || PART != JOINT_THREADS || positions * blocks > JOINT_BLOCKS {
                return Err(TrunkError::Shape(
                    "an output in parts in a spread turn of few blocks",
                ));
            }
            joint = Some(*j);
        }
        if spread {
            let sums = positions * blocks * PART_SUMS;
            need("turn scratch", sums, scratch.sums.len())?;
            scratch.number = scratch.number.wrapping_add(1);
        }
        let missing = TrunkError::Shape("kernels made without the other cards");
        let kernel = match (spread, joint) {
            (false, _) => &self.turn,
            (true, None) => &self.turn_spread,
            (true, Some(_)) => self.turn_joint.as_ref().ok_or(missing)?,
        };
        let mut l = Cuda::launch(stream, kernel);
        l.arg(streams);
        match &mut write {
            Some(w) => {
                match &mut w.output {
                    Output::Whole(o) => l.arg(*o),
                    Output::Part(o, _) => l.arg(&mut **o),
                };
                l.arg(w.norm).arg(w.weights)
            }
            None => l.arg(null).arg(null).arg(null),
        };
        match read {
            Some(r) => {
                l.arg(&r.gate.mix).arg(&r.gate.base);
                l.arg(&r.gate.scale).arg(r.norm);
                match r.input.full {
                    Some(b) => l.arg(b),
                    None => l.arg(null),
                };
                match r.input.half {
                    Some(b) => l.arg(b),
                    None => l.arg(null),
                };
                match r.weights {
                    Some(b) => l.arg(b),
                    None => l.arg(null),
                };
            }
            None => {
                for _ in 0..7 {
                    l.arg(null);
                }
            }
        }
        if spread {
            l.arg(&mut scratch.sums).arg(&scratch.number);
        }
        l.arg(&n_i)
            .arg(&gates_i)
            .arg(&eps)
            .arg(&gate_eps)
            .arg(&magnitude);
        if let Some(joint) = &joint {
            l.arg(joint);
        }
        if !spread {
            l.arg(&first);
        }
        let blocks = match spread {
            true => grid(blocks, positions, PART as u32),
            false => grid(rows.len(), 1, ROW_THREADS),
        };
        // SAFETY: a block, or a row of them, a position below `positions`,
        // whose threads leave out channels past `n`, inside the lengths
        // checked above; the kernel leaves out what a null pointer stands
        // for, and writes no weights for a gate of one half. A spread turn's
        // blocks wait for one another, and a processor has room for several
        // times as many. An output in parts has as many blocks as
        // `joint.cuh` allows, and the caller launches the same turn on every
        // card.
        unsafe { l.launch(blocks) }?;
        Ok(())
    }
}
