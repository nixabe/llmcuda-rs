//! The recurrent layer: its launches for a wide pass, and the one for a
//! narrow pass.

use std::sync::Arc;

use cudarc::driver::DeviceRepr;
use llmcuda_backend::{Backend, KernelLaunch, PushArg};

use super::super::inkling::{InklingError, cfg, need};
use super::super::muse::{Act22, need_planes, push_planes};
use super::each::NOWHERE;
use super::kernels::NemoKernels;
use super::products::GEMV_MAX_ROWS;
use super::rows::address;
use crate::dev::{Cuda, CudaSlice, CudaStream};

/// The recurrent layer's weights that are not matrices.
#[derive(Debug, Clone, Copy)]
pub struct DeltaWeights<'a> {
    /// `[channels][4]`, the current token's tap last.
    pub conv: &'a CudaSlice<f32>,
    /// `[heads]`: the offset and the factor of the log decay. A factor above
    /// zero makes a state grow, unless `decay_min` is below zero: a wide pass
    /// is then not as exact as it is otherwise ([`NemoKernels::delta`]).
    pub dt: &'a CudaSlice<f32>,
    pub a: &'a CudaSlice<f32>,
    /// Bounds the log decay from below when it is negative, and by zero from
    /// above.
    pub decay_min: f32,
}

/// What the rule's output goes through: the gate's projection
/// `[rows][heads * 64]`, and the norm's weight `[heads * 64]`.
#[derive(Debug, Clone, Copy)]
pub struct DeltaGate<'a> {
    pub gate: &'a CudaSlice<f32>,
    pub norm: &'a CudaSlice<f32>,
    pub eps: f32,
}

/// What a sequence keeps of a recurrent layer: the convolution's last three
/// rows `[3][channels]`, and the state `[heads][64][128]`.
pub struct DeltaCarried<'a> {
    pub hist: &'a mut CudaSlice<f32>,
    pub state: &'a mut CudaSlice<f32>,
}

/// One sequence's rows of a narrow pass, which follow each other, and what it
/// carries from one to the next.
pub struct DeltaRun<'a> {
    pub of: DeltaCarried<'a>,
    pub rows: usize,
}

/// `NdRuns` of `turn.cuh`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct RunsArg {
    hist: [u64; GEMV_MAX_ROWS],
    state: [u64; GEMV_MAX_ROWS],
    end: [i32; GEMV_MAX_ROWS],
}

// SAFETY: `repr(C)`, with the field order and sizes of `turn.cuh`'s
// `NdRuns`, whose addresses are 64-bit.
unsafe impl DeviceRepr for RunsArg {}

/// Where a narrow pass leaves what is carried as it is after each row but a
/// sequence's last: the history and then the state of the `i`th such row of
/// the pass at `at + i * apart` of `floats`. Both are multiples of four, for
/// they are written four floats at a time.
pub struct DeltaKept<'a> {
    pub floats: &'a mut CudaSlice<f32>,
    pub at: usize,
    pub apart: usize,
}

/// A recurrent head's widths, which the kernels are built for: its keys,
/// its values and the updates a token makes.
pub const DELTA_KEY: usize = 128;
pub const DELTA_VALUE: usize = 64;
pub const DELTA_STEPS: usize = 3;
/// Floats a head has of a token: its query, its keys and its values. Mirrors
/// `ND_REC`.
pub const DELTA_RECORD: usize = DELTA_KEY + DELTA_STEPS * (DELTA_KEY + DELTA_VALUE);
/// Rows that a wide pass takes the rule through at a time, and the words that
/// a head has of so many. Mirror `NC_T` and `NC_WORDS` of `chunk.cuh`.
const CHUNK_ROWS: usize = 16;
const CHUNK_WORDS: usize = 6932;
/// The most a grid holds along its second axis, which has a pass's chunks.
const GRID_CHUNKS: usize = 65_535;
/// The floats that `turn.cuh` writes of a kept row at a time, a `float4`, whose
/// address is a multiple of its size.
const KEPT_LANE: usize = 4;

/// A pass's rows and heads, once they are known to fit what counts them: the
/// kernels count rows, a row's channels and a pass's heads in `i32`, and a
/// chunk is a row of the grid.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Extent {
    rows: i32,
    heads: i32,
    chunks: usize,
    /// Words of all of its chunks.
    words: usize,
}

impl Extent {
    fn of(rows: usize, heads: usize) -> Result<Self, InklingError> {
        let counted = |n: usize, by: usize| n.checked_mul(by).and_then(|n| i32::try_from(n).ok());
        let chunks = rows.div_ceil(CHUNK_ROWS);
        if chunks > GRID_CHUNKS {
            return Err(InklingError::Shape(
                "a recurrent pass of over 1,048,560 rows",
            ));
        }
        if counted(heads, DELTA_RECORD).is_none() || counted(rows, heads).is_none() {
            return Err(InklingError::Shape(
                "more recurrent heads than an i32 counts",
            ));
        }
        let words = chunks
            .checked_mul(heads)
            .and_then(|n| n.checked_mul(CHUNK_WORDS))
            .ok_or(InklingError::Shape("a recurrent pass past what memory has"))?;
        Ok(Self {
            rows: rows as i32,
            heads: heads as i32,
            chunks,
            words,
        })
    }

    /// [`Self::of`] the rows of a narrow pass's sequences, each of which has
    /// some: what is kept of a pass is found by how many sequences are before.
    fn of_runs(runs: impl IntoIterator<Item = usize>, heads: usize) -> Result<Self, InklingError> {
        let mut every = 0usize;
        for rows in runs {
            if rows == 0 {
                return Err(InklingError::Shape("a sequence of no rows in a pass"));
            }
            every = every.saturating_add(rows);
        }
        Self::of(every, heads)
    }

    /// No rows or no heads: nothing that a grid could be made of.
    fn is_nothing(self) -> bool {
        self.words == 0
    }

    /// Where the last of `count` rows that a narrow pass keeps ends, from `at`
    /// on and `apart` from each other, and that distance as the kernel has it.
    fn kept(self, at: usize, apart: usize, count: usize) -> Result<(usize, i64), InklingError> {
        let one = self.heads as usize * (3 * DELTA_RECORD + DELTA_VALUE * DELTA_KEY);
        let begins = |at: usize| at.is_multiple_of(KEPT_LANE);
        if !begins(at) || (count > 1 && !begins(apart)) {
            return Err(InklingError::Shape("kept rows that no float4 begins at"));
        }
        if count > 1 && apart < one {
            return Err(InklingError::Shape("kept rows that lie over each other"));
        }
        let end = count
            .saturating_sub(1)
            .checked_mul(apart)
            .and_then(|n| n.checked_add(at))
            .and_then(|n| n.checked_add(one));
        match (end, i64::try_from(apart)) {
            (Some(end), Ok(apart)) => Ok((end, apart)),
            _ => Err(InklingError::Shape("kept rows past what memory has")),
        }
    }

    /// What [`NemoKernels::delta_chain`] reads and writes.
    fn check_chain(
        self,
        chunks: &CudaSlice<f32>,
        state: &CudaSlice<f32>,
        out: &CudaSlice<f32>,
    ) -> Result<(), InklingError> {
        let (rows, heads) = (self.rows as usize, self.heads as usize);
        need("delta chunks", chunks.len(), self.words)?;
        need("delta state", state.len(), heads * DELTA_KEY * DELTA_VALUE)?;
        need("delta out", out.len(), rows * heads * DELTA_VALUE)
    }
}

/// The three projections of a pass's rows, as computed: the queries
/// `[rows][heads * 128]`, the keys and the values `[rows][3][heads][..]`.
#[derive(Debug, Clone, Copy)]
pub struct DeltaInputs<'a> {
    pub q: &'a CudaSlice<f32>,
    pub k: &'a CudaSlice<f32>,
    pub v: &'a CudaSlice<f32>,
}

/// The decay's projection `[rows][heads]` and the rates' `[rows][3][heads]`.
#[derive(Debug, Clone, Copy)]
pub struct DeltaRates<'a> {
    pub alpha: &'a CudaSlice<f32>,
    pub beta: &'a CudaSlice<f32>,
}

impl DeltaInputs<'_> {
    fn check(&self, heads: usize, rows: usize) -> Result<(), InklingError> {
        need("delta q", self.q.len(), rows * heads * DELTA_KEY)?;
        need(
            "delta k",
            self.k.len(),
            rows * heads * DELTA_STEPS * DELTA_KEY,
        )?;
        need(
            "delta v",
            self.v.len(),
            rows * heads * DELTA_STEPS * DELTA_VALUE,
        )
    }
}

impl DeltaGate<'_> {
    fn check(&self, rows: usize, heads: usize) -> Result<(), InklingError> {
        let n = heads * DELTA_VALUE;
        need("delta gate", self.gate.len(), rows * n)?;
        need("delta norm", self.norm.len(), n)
    }
}

impl DeltaCarried<'_> {
    fn check(&self, heads: usize) -> Result<(), InklingError> {
        need("delta history", self.hist.len(), 3 * heads * DELTA_RECORD)?;
        let state = heads * DELTA_KEY * DELTA_VALUE;
        need("delta state", self.state.len(), state)
    }
}

fn check(
    x: DeltaInputs<'_>,
    r: DeltaRates<'_>,
    w: DeltaWeights<'_>,
    rows: usize,
    heads: usize,
) -> Result<(), InklingError> {
    let channels = heads * DELTA_RECORD;
    x.check(heads, rows)?;
    need("delta conv", w.conv.len(), 4 * channels)?;
    need("delta dt", w.dt.len(), heads)?;
    need("delta a", w.a.len(), heads)?;
    need("delta alpha", r.alpha.len(), rows * heads)?;
    need("delta beta", r.beta.len(), rows * heads * DELTA_STEPS)
}

impl NemoKernels {
    /// Floats [`Self::delta`] works in for `rows` rows, or that it does not
    /// take so many.
    pub fn delta_workspace(rows: usize, heads: usize) -> Result<usize, InklingError> {
        Ok(Extent::of(rows, heads)?.words)
    }

    /// The recurrent layer from its projections to its output projection's
    /// input, advancing one sequence's convolution history `[3][channels]`
    /// and state `[heads][64][128]`:
    /// `conv::causal_depthwise_conv1d`, SiLU, `nemochonk::delta_product` a
    /// token, then the gated norm a head.
    ///
    /// The rule's products are on the tensor cores, their operands rounded to
    /// binary16 and their sums in fp32, and so are the state it leaves and
    /// the output. How the rows are cut into passes changes their last bits.
    /// Values and a state that binary16 does not hold are taken times a power
    /// of two that brings them within it.
    ///
    /// How near that is to the rule in fp32 is known for decays of at most one
    /// alone: every [`DeltaWeights::a`] at most zero, as the model's loader has
    /// it, or [`DeltaWeights::decay_min`] below zero. What is rounded of a key
    /// or a value is then never more of the state than when it was. A decay
    /// above one is taken, a token at a time, so that what fp32 holds of a
    /// state that grows is finite; but the keys and values are still rounded,
    /// and what was rounded grows with the state. Where a step then takes back
    /// most of what has grown, what was rounded may be more than what should be
    /// left. [`Self::delta_narrow`] has all of it in fp32, which is a thousand
    /// times as near there. It is not exact either: fp32's rounding grows too.
    ///
    /// `chunks` is scratch of [`Self::delta_workspace`] floats and `out` of
    /// `rows * heads *` [`DELTA_VALUE`], which is left holding the rule's own
    /// output. What does not fit is refused before the history moves.
    #[allow(clippy::too_many_arguments)]
    pub fn delta(
        &self,
        stream: &Arc<CudaStream>,
        x: DeltaInputs<'_>,
        r: DeltaRates<'_>,
        w: DeltaWeights<'_>,
        of: DeltaCarried<'_>,
        chunks: &mut CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        rows: usize,
        heads: usize,
    ) -> Result<(), InklingError> {
        let DeltaCarried { hist, state } = of;
        Extent::of(rows, heads)?.check_chain(chunks, state, out)?;
        self.delta_chunks(stream, x, r, w, hist, chunks, rows, heads)?;
        self.delta_chain(stream, chunks, state, out, rows, heads)
    }

    /// The first part of [`Self::delta`]: the convolution, and what is of
    /// sixteen rows alone, into `chunks`; and the history moved on. It has
    /// the whole card.
    ///
    /// The keys and the values that it leaves are binary16, whatever the decays
    /// are: see [`Self::delta`] for what that is enough for, which is decays of
    /// at most one.
    #[allow(clippy::too_many_arguments)]
    pub fn delta_chunks(
        &self,
        stream: &Arc<CudaStream>,
        x: DeltaInputs<'_>,
        r: DeltaRates<'_>,
        w: DeltaWeights<'_>,
        hist: &mut CudaSlice<f32>,
        chunks: &mut CudaSlice<f32>,
        rows: usize,
        heads: usize,
    ) -> Result<(), InklingError> {
        let extent = Extent::of(rows, heads)?;
        let channels = heads * DELTA_RECORD;
        check(x, r, w, rows, heads)?;
        need("delta history", hist.len(), 3 * channels)?;
        need("delta chunks", chunks.len(), extent.words)?;
        if extent.is_nothing() {
            return Ok(());
        }
        let mut l = Cuda::launch(stream, &self.chunk);
        l.arg(x.q)
            .arg(x.k)
            .arg(x.v)
            .arg(w.conv)
            .arg(&*hist)
            .arg(r.alpha)
            .arg(r.beta)
            .arg(w.dt)
            .arg(w.a)
            .arg(chunks)
            .arg(&extent.heads)
            .arg(&extent.rows)
            .arg(&w.decay_min);
        // SAFETY: a block a head's chunk, which is its own; lengths checked
        // above.
        unsafe { l.launch(cfg((heads, extent.chunks, 1), 256, 0)) }?;
        let mut l = Cuda::launch(stream, &self.carry);
        l.arg(x.q)
            .arg(x.k)
            .arg(x.v)
            .arg(&mut *hist)
            .arg(&extent.heads)
            .arg(&extent.rows);
        // SAFETY: a thread a channel, after the convolution on `stream`.
        unsafe { l.launch(cfg((channels.div_ceil(256), 1, 1), 256, 0)) }?;
        Ok(())
    }

    /// The rest of it: the state through the chunks, one after another, and
    /// what the queries read of it.
    ///
    /// It takes its time for the order of the chunks and not for the card: a
    /// head has a processor, and the others are free for a kernel that begins
    /// beside it on another stream.
    ///
    /// Chunks with a decay above one are worked a token at a time in fp32, which
    /// keeps a state that grows from passing what binary16 holds, and not what
    /// was rounded of its keys and values from growing too: see [`Self::delta`].
    pub fn delta_chain(
        &self,
        stream: &Arc<CudaStream>,
        chunks: &CudaSlice<f32>,
        state: &mut CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        rows: usize,
        heads: usize,
    ) -> Result<(), InklingError> {
        let extent = Extent::of(rows, heads)?;
        extent.check_chain(chunks, state, out)?;
        if extent.is_nothing() {
            return Ok(());
        }
        let mut l = Cuda::launch(stream, &self.chain);
        l.arg(chunks).arg(state).arg(out);
        l.arg(&extent.heads).arg(&extent.rows);
        // SAFETY: a block a head, which has its own state and columns of the
        // output; every length checked above.
        unsafe { l.launch(cfg((heads, 1, 1), 256, 0)) }?;
        Ok(())
    }

    /// `rms_norm(x * silu(gate), norm, eps)` a head of `[rows][heads][64]`,
    /// into binary16 and/or the planes.
    #[allow(clippy::too_many_arguments)]
    pub fn gated_norm(
        &self,
        stream: &Arc<CudaStream>,
        x: &CudaSlice<f32>,
        g: DeltaGate<'_>,
        out16: Option<&mut CudaSlice<u16>>,
        out32: Option<&mut CudaSlice<f32>>,
        planes: Option<&mut Act22>,
        rows: usize,
        heads: usize,
    ) -> Result<(), InklingError> {
        let extent = Extent::of(rows, heads)?;
        let n = heads * DELTA_VALUE;
        need("gated norm x", x.len(), rows * n)?;
        g.check(rows, heads)?;
        if let Some(o) = &out16 {
            need("gated norm out16", o.len(), rows * n)?;
        }
        if let Some(o) = &out32 {
            need("gated norm out32", o.len(), rows * n)?;
        }
        need_planes(&planes, rows * n, n)?;
        if extent.is_nothing() {
            return Ok(());
        }
        let (a16, a32) = (
            address(out16.as_deref(), stream),
            address(out32.as_deref(), stream),
        );
        let null = 0u64;
        let mut l = Cuda::launch(stream, &self.gated_norm);
        l.arg(x).arg(g.gate).arg(g.norm).arg(&a16).arg(&a32);
        push_planes(&mut l, &planes, &null);
        l.arg(&extent.heads).arg(&extent.rows).arg(&g.eps);
        // SAFETY: a warp a head of a row, lengths checked above; the
        // outputs are borrowed to here.
        unsafe { l.launch(cfg(((rows * heads).div_ceil(8), 1, 1), 256, 0)) }?;
        Ok(())
    }

    /// [`Self::delta`] and [`Self::gated_norm`] in one launch, for a pass so
    /// narrow that each of their four is over before the next has begun, of
    /// the rows of one sequence or of several, `runs`, one's after the
    /// other's; and `kept`, what is carried after each row. All in fp32, a
    /// row at a time: a row has the same bits however they are cut.
    #[allow(clippy::too_many_arguments)]
    pub fn delta_narrow(
        &self,
        stream: &Arc<CudaStream>,
        x: DeltaInputs<'_>,
        r: DeltaRates<'_>,
        w: DeltaWeights<'_>,
        g: DeltaGate<'_>,
        runs: &mut [DeltaRun<'_>],
        kept: Option<DeltaKept<'_>>,
        out32: Option<&mut CudaSlice<f32>>,
        planes: Option<&mut Act22>,
        heads: usize,
    ) -> Result<(), InklingError> {
        if runs.is_empty() || runs.len() > GEMV_MAX_ROWS {
            return Err(InklingError::Shape("the rows of a few sequences"));
        }
        let extent = Extent::of_runs(runs.iter().map(|run| run.rows), heads)?;
        let (mut arg, mut rows) = (RunsArg::default(), 0);
        for (i, run) in runs.iter_mut().enumerate() {
            run.of.check(heads)?;
            rows += run.rows;
            arg.hist[i] = Cuda::address(&*run.of.hist, stream).raw();
            arg.state[i] = Cuda::address(&*run.of.state, stream).raw();
            arg.end[i] = rows as i32;
        }
        check(x, r, w, rows, heads)?;
        g.check(rows, heads)?;
        let (mut kept_at, mut apart) = (0u64, 0i64);
        let count = rows - runs.len().min(rows);
        if let Some(k) = &kept
            && count > 0
        {
            let end;
            (end, apart) = extent.kept(k.at, k.apart, count)?;
            need("delta kept", k.floats.len(), end)?;
            let floats = Cuda::address(&*k.floats, stream);
            kept_at = floats.element::<f32>(k.at).raw();
        }
        let n = heads * DELTA_VALUE;
        if let Some(o) = &out32 {
            need("delta out32", o.len(), rows * n)?;
        }
        need_planes(&planes, rows * n, n)?;
        if extent.is_nothing() {
            return Ok(());
        }
        let a32 = address(out32.as_deref(), stream);
        let null = 0u64;
        let mut l = Cuda::launch(stream, &self.turn);
        l.arg(x.q)
            .arg(x.k)
            .arg(x.v)
            .arg(w.conv)
            .arg(&NOWHERE)
            .value(&arg)
            .arg(r.alpha)
            .arg(r.beta)
            .arg(w.dt)
            .arg(w.a)
            .arg(g.gate)
            .arg(g.norm)
            .arg(&a32);
        push_planes(&mut l, &planes, &null);
        l.arg(&extent.heads).arg(&w.decay_min).arg(&g.eps);
        l.arg(&kept_at).arg(&apart);
        // SAFETY: a block a head of a sequence, of its state, its history and
        // its rows, and of what is kept of each; the sequences' are not each
        // other's, being borrowed apart. Lengths checked above, and the
        // outputs borrowed to here.
        unsafe { l.launch(cfg((heads, runs.len(), 1), 256, 0)) }?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn refused(rows: usize, heads: usize) -> bool {
        let refused = matches!(Extent::of(rows, heads), Err(InklingError::Shape(_)));
        assert_eq!(NemoKernels::delta_workspace(rows, heads).is_err(), refused);
        refused
    }

    #[test]
    fn a_pass_has_a_chunk_for_every_sixteen_rows_begun() {
        for (rows, chunks) in [(0, 0), (1, 1), (16, 1), (17, 2), (2048, 128), (2049, 129)] {
            let extent = Extent::of(rows, 24).unwrap();
            let count = (extent.rows as usize, extent.heads, extent.chunks);
            assert_eq!(count, (rows, 24, chunks));
            assert_eq!(extent.words, chunks * 24 * CHUNK_WORDS);
            assert_eq!(
                NemoKernels::delta_workspace(rows, 24).unwrap(),
                extent.words
            );
        }
    }

    #[test]
    fn a_pass_of_more_chunks_than_a_grid_has_rows_is_refused() {
        let most = GRID_CHUNKS * CHUNK_ROWS;
        assert_eq!(most, 1_048_560);
        assert_eq!(Extent::of(most, 24).unwrap().chunks, 65_535);
        for rows in [most + 1, 1 << 31, 1 << 32, usize::MAX - 14, usize::MAX] {
            assert!(refused(rows, 24), "{rows} rows");
            assert!(refused(rows, 0), "{rows} rows of no head");
        }
    }

    #[test]
    fn heads_whose_channels_an_i32_does_not_count_are_refused() {
        let most = i32::MAX as usize / DELTA_RECORD;
        assert_eq!(Extent::of(1, most).unwrap().heads as usize, most);
        for heads in [most + 1, 1 << 31, 1 << 32, 1 << 57, usize::MAX] {
            assert!(refused(1, heads), "{heads} heads");
            assert!(refused(0, heads), "{heads} heads of no row");
        }
        // Each fits, and the two together do not.
        assert!(!refused(1_048_560, 2048));
        assert!(refused(1_048_560, 2049));
    }

    #[test]
    fn a_pass_of_no_heads_or_no_rows_is_nothing() {
        for (rows, heads) in [(0, 24), (3, 0), (0, 0)] {
            assert!(Extent::of(rows, heads).unwrap().is_nothing());
        }
        assert!(Extent::of_runs([1, 2], 0).unwrap().is_nothing());
        assert!(!Extent::of_runs([1], 1).unwrap().is_nothing());
    }

    #[test]
    fn a_sequence_of_no_rows_is_refused_wherever_it_stands() {
        for runs in [&[0][..], &[0, 3], &[3, 0], &[1, 0, 2]] {
            let of = Extent::of_runs(runs.iter().copied(), 24);
            assert!(matches!(of, Err(InklingError::Shape(_))), "{runs:?}");
        }
        assert_eq!(
            Extent::of_runs([2, 1, 3], 24).unwrap(),
            Extent::of(6, 24).unwrap()
        );
        assert!(Extent::of_runs([usize::MAX, usize::MAX], 24).is_err());
        assert!(Extent::of_runs([usize::MAX, 1], 24).is_err());
    }

    #[test]
    fn kept_rows_lie_apart_and_end_where_a_usize_does() {
        let pass = Extent::of(4, 24).unwrap();
        let one = 24 * (3 * 704 + 64 * 128);
        for at in [0, 4, 8] {
            assert_eq!(pass.kept(at, one, 3).unwrap(), (at + 3 * one, one as i64));
            assert_eq!(pass.kept(at, one + 4, 2).unwrap().0, at + 2 * one + 4);
            // One row lies over nothing, and nothing is so far from it.
            assert_eq!(pass.kept(at, 0, 1).unwrap(), (at + one, 0));
            assert_eq!(pass.kept(at, 7, 1).unwrap(), (at + one, 7));
        }
        let refused = |at, apart, count| {
            let kept = pass.kept(at, apart, count);
            assert!(
                matches!(kept, Err(InklingError::Shape(_))),
                "{at} {apart} {count}"
            );
        };
        // Between two float4, from the start on or from the second row on.
        for off in [1, 2, 3, 7] {
            refused(off, one, 1);
            refused(off, one, 3);
            refused(0, one + off, 2);
        }
        refused(0, one - 4, 2);
        // The product, either sum, and a distance that an i64 has as negative,
        // all of them multiples of four.
        let last = usize::MAX - 3;
        refused(0, 1 << 62, 5);
        refused(last - one, one, 2);
        refused(last - one + 4, 0, 1);
        refused(0, i64::MAX as usize + 1, 2);
        assert_eq!(pass.kept(last - one, 0, 1).unwrap().0, last);
        assert_eq!(pass.kept(0, i64::MAX as usize, 1).unwrap().1, i64::MAX);
    }
}
