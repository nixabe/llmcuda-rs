//! A layer's attention, launch by launch, and the scratch it runs in.

use std::ops::Range;
use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream};
use llmcuda_backend::{Backend, DeviceAddress};

use super::band::Unfolded;
use super::front::{BOARD_WORDS, Chosen, FRONT_ROWS};
use super::kernels::{ExpandAt, Hy4Kernels};
use super::pass::{RUN_ROWS, Runs};
use super::read::{AttendAt, splits};
use super::select::score_stride;
use super::{
    HeadStack, Hy4Error, INDEX_DIM, INDEX_HEADS, LATENT, PICKS, POOL, Pass, QUERY, ROPE, RowFormat,
    VALUE, WINDOW, need,
};
use crate::backend::Cuda;
use crate::comm::Comm;
use crate::kernels::hy4_trunk::Activations;

/// A pass on the device. Every layer reads the same one.
pub struct PassView<'a> {
    pub rows: usize,
    /// [`Pass::table`].
    pub table: &'a CudaSlice<i32>,
    /// [`Hy4Kernels::turns`]'s two.
    pub sparse_turns: &'a CudaSlice<f32>,
    pub window_turns: &'a CudaSlice<f32>,
    /// At least [`Pass::pools`]. The launches' shapes are functions of this
    /// and the row count alone, so a caller that wants them fixed across
    /// passes gives the capacity.
    pub pools: usize,
    /// [`Pass::longest`].
    pub longest: usize,
    /// `[rows]`, the first position a window layer reads
    /// ([`window_starts`](super::window_starts)); `None` where that is
    /// [`WINDOW`] positions back, as it is for text.
    pub window_from: Option<&'a CudaSlice<i32>>,
    pub(super) runs: Runs,
}

impl<'a> PassView<'a> {
    /// `pass`, whose table is in `table`.
    pub fn new(
        pass: &Pass,
        table: &'a CudaSlice<i32>,
        sparse_turns: &'a CudaSlice<f32>,
        window_turns: &'a CudaSlice<f32>,
    ) -> Self {
        Self {
            rows: pass.rows(),
            table,
            sparse_turns,
            window_turns,
            pools: pass.pools(),
            longest: pass.longest(),
            window_from: None,
            runs: pass.runs,
        }
    }

    pub(super) fn check(&self, turns: &CudaSlice<f32>) -> Result<(), Hy4Error> {
        need("pass table", self.table.len(), self.rows * 4)?;
        need("pass rotations", turns.len(), self.rows * ROPE)
    }
}

/// A layer's caches.
#[derive(Clone, Copy)]
pub struct LayerCaches {
    /// The layer's [`slot_table`](super::slot_table), an entry a sequence
    /// the pass names.
    pub slots: DeviceAddress,
    pub format: RowFormat,
    /// Positions the latent caches wrap at, [`window_ring`](super::window_ring);
    /// zero for one that holds every position.
    pub ring: usize,
}

/// The weights between a layer's query and key projections and its output
/// gate.
pub struct LayerWeights<'a> {
    pub k_b: &'a HeadStack,
    pub v_b: &'a HeadStack,
    /// `[heads]`
    pub sinks: &'a CudaSlice<f32>,
    /// `[512]`
    pub kv_norm: &'a CudaSlice<f32>,
    pub eps: f32,
}

/// A sparse layer's indexer weights on the key side.
pub struct IndexerWeights<'a> {
    /// `indexer_k_norm [128]`, `kpool_value [128][128]`, `kpool_gate
    /// [128][128]`, `kpool_ape [4][128]` and `compressor_norm [128]`, end to
    /// end, as the file has each.
    pub tensors: &'a CudaSlice<f32>,
    pub eps: f32,
}

impl IndexerWeights<'_> {
    /// Floats [`Self::tensors`] holds.
    pub const ELEMENTS: usize = 2 * INDEX_DIM + 2 * INDEX_DIM * INDEX_DIM + POOL * INDEX_DIM;

    /// Whether these and `rows` rows of `indexer_k`'s output are whole.
    pub(super) fn check(&self, keys: &CudaSlice<f32>, rows: usize) -> Result<(), Hy4Error> {
        need("indexer keys", keys.len(), rows * INDEX_DIM)?;
        need("indexer weights", self.tensors.len(), Self::ELEMENTS)
    }
}

/// The outputs of a sparse layer's indexer projections for a pass.
pub struct IndexerInputs<'a> {
    /// `indexer_k`'s, `[rows][128]`.
    pub keys: &'a CudaSlice<f32>,
    /// `indexer_q_b`'s, `[rows][16][128]`.
    pub queries: &'a CudaSlice<f32>,
    /// `indexer_proj`'s, `[rows][16]`.
    pub weights: &'a CudaSlice<f32>,
    /// The cards that have the same pass and pools, if there are others:
    /// each picks for some of a wide pass's rows, and they give each other
    /// what they picked; of a narrow pass's pools, where they are many, each
    /// looks through some.
    pub among: Option<&'a Comm>,
}

impl IndexerInputs<'_> {
    /// Whether the queries and their weights are those of `rows` rows.
    pub(super) fn check(&self, rows: usize) -> Result<(), Hy4Error> {
        let queries = rows * INDEX_HEADS * INDEX_DIM;
        need("indexer queries", self.queries.len(), queries)?;
        need(
            "indexer head weights",
            self.weights.len(),
            rows * INDEX_HEADS,
        )
    }
}

/// Where a layer's attention goes, `[rows][heads][256]`: what `v_b` makes of
/// it, or that through the output gate.
pub struct AttentionOutput<'a> {
    /// The gate's projection, `[rows][heads][256]`; the output is multiplied
    /// by its sigmoid.
    pub gate: Option<&'a CudaSlice<f32>>,
    pub to: Activations<'a>,
}

/// In fp32, and not gated.
impl<'a> From<&'a mut CudaSlice<f32>> for AttentionOutput<'a> {
    fn from(out: &'a mut CudaSlice<f32>) -> Self {
        let to = Activations {
            full: Some(out),
            half: None,
        };
        Self { gate: None, to }
    }
}

/// What a device's scratch is sized for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Hy4Limits {
    /// Rows of the widest pass.
    pub rows: usize,
    /// Most heads a layer has on this card.
    pub heads: usize,
    /// Rows whose queries and outputs are held at a time; a wider pass goes
    /// through its attention in slices.
    pub slice: usize,
    /// Positions of the longest sequence.
    pub positions: usize,
    /// Bytes for the pools' scores, raised to what one row needs. A pass
    /// whose scores do not fit is scored in slices.
    pub score_bytes: usize,
}

impl Hy4Limits {
    /// A slice's default rows: 2 x 36 MiB of queries and outputs at 64
    /// heads. Eight times the multiprocessors, since a wide window read is a
    /// block a row and has the card to itself: at 512 its last wave is a
    /// tenth full.
    pub const SLICE: usize = 576;
    /// The default for the scores.
    pub const SCORE_BYTES: usize = 64 << 20;
}

/// Everything the kernels write that no pass outlives. One a device.
pub struct Hy4Scratch {
    limits: Hy4Limits,
    pub(super) absorbed: CudaSlice<u16>,
    /// `[rows][heads][splits][512]` of the last read, and how many splits it
    /// was in.
    latent: CudaSlice<u16>,
    splits: usize,
    /// `[rows][heads][splits][4]`, for more than one.
    tops: CudaSlice<f32>,
    pub(super) scores: CudaSlice<f32>,
    /// What the blocks of a [front launch](super::front) count on, at zero
    /// between two of them.
    pub(super) board: CudaSlice<u32>,
    /// The keys and values of a window layer's longest run, taken out of the
    /// latent; empty where no pass has one.
    pub(super) unfolded: CudaSlice<u16>,
    /// `[rows][511]`: what the last sparse layer's rows read.
    pub picks: CudaSlice<i32>,
}

impl Hy4Scratch {
    /// Allocate for `limits`.
    pub fn new(stream: &Arc<CudaStream>, limits: Hy4Limits) -> Result<Self, Hy4Error> {
        let slice = limits.slice.min(limits.rows).max(1);
        let limits = Hy4Limits { slice, ..limits };
        // The most splits any run is in, over a layer's heads.
        let read = (1..=limits.rows.min(72))
            .map(|rows| rows.min(slice) * splits(rows, false).max(splits(rows, true)))
            .max()
            .map_or(slice, |splits| splits.max(slice))
            * limits.heads;
        let stride = score_stride(limits.positions / POOL).max(8);
        let scores = (limits.score_bytes / 4).clamp(stride, stride * limits.rows.max(1));
        let unfolded = Self::unfolded(&limits);
        Ok(Self {
            limits,
            absorbed: Cuda::alloc_zeros(stream, slice * limits.heads * LATENT)?,
            latent: Cuda::alloc_zeros(stream, read * LATENT)?,
            splits: 1,
            tops: Cuda::alloc_zeros(stream, read * 4)?,
            scores: Cuda::alloc_zeros(stream, scores)?,
            board: Cuda::alloc_zeros(stream, limits.rows.min(FRONT_ROWS) * BOARD_WORDS)?,
            unfolded: Cuda::alloc_zeros(stream, unfolded.max(1))?,
            picks: Cuda::alloc_zeros(stream, limits.rows * PICKS)?,
        })
    }

    /// Whether a layer of the pass begins with one launch.
    fn front(&self, pass: &PassView) -> bool {
        pass.rows <= FRONT_ROWS.min(self.limits.slice)
    }

    /// The layer's heads, where a run of its rows fits here.
    pub(super) fn fits(&self, w: &LayerWeights, run: &Range<usize>) -> Result<usize, Hy4Error> {
        let heads = w.k_b.heads();
        if heads != w.v_b.heads() {
            return Err(Hy4Error::Shape("k_b and v_b of one layer"));
        }
        if heads > self.limits.heads || run.len() > self.limits.slice || run.end > self.limits.rows
        {
            return Err(Hy4Error::Shape("a run or a layer wider than the scratch"));
        }
        Ok(heads)
    }

    /// Device bytes it holds.
    pub fn bytes(&self) -> usize {
        (self.absorbed.len() + self.latent.len() + self.unfolded.len()) * 2
            + (self.tops.len() + self.scores.len() + self.board.len() + self.picks.len()) * 4
    }
}

impl Hy4Scratch {
    /// Binary16 elements of the keys and values of a window layer's longest
    /// run, where a pass may have one.
    pub fn unfolded(limits: &Hy4Limits) -> usize {
        match limits.rows >= RUN_ROWS {
            true => Unfolded::new(limits.rows, limits.heads).elements(),
            false => 0,
        }
    }
}

impl Hy4Kernels {
    /// A window layer's attention: append the pass's cache rows, then
    /// `[rows][heads][256]` to `out`.
    ///
    /// `q` is `q_b`'s output, `[rows][heads][256]`, `kv` `kv_a`'s,
    /// `[rows][576]`; neither is rotated or normalized.
    #[allow(clippy::too_many_arguments)]
    pub fn window_layer<'a>(
        &self,
        stream: &Arc<CudaStream>,
        pass: &PassView,
        caches: &LayerCaches,
        w: &LayerWeights,
        q: &CudaSlice<f32>,
        kv: &CudaSlice<f32>,
        scratch: &mut Hy4Scratch,
        out: impl Into<AttentionOutput<'a>>,
    ) -> Result<(), Hy4Error> {
        let mut out = out.into();
        let turns = pass.window_turns;
        let narrow = scratch.front(pass);
        if narrow {
            self.front(stream, pass, turns, caches, w, q, kv, None, scratch)?;
        } else {
            self.append(stream, pass, turns, caches, kv, w.kv_norm, w.eps)?;
        }
        let reads = Reads {
            window: WINDOW,
            turns,
        };
        // An image's window is longer than it is in positions.
        let runs = match pass.window_from {
            None => pass.runs,
            Some(_) => Runs::default(),
        };
        let mut from = 0;
        for run in runs.of(RUN_ROWS) {
            self.read(
                stream,
                pass,
                &reads,
                caches,
                w,
                q,
                scratch,
                &mut out,
                from..run.start,
                narrow,
                None,
            )?;
            from = run.end;
            self.band(stream, pass, caches, w, q, scratch, &mut out, run)?;
        }
        self.read(
            stream,
            pass,
            &reads,
            caches,
            w,
            q,
            scratch,
            &mut out,
            from..pass.rows,
            narrow,
            None,
        )
    }

    /// A sparse layer's: as [`Self::window_layer`], with the indexer's
    /// update and selection before the read.
    #[allow(clippy::too_many_arguments)]
    pub fn sparse_layer<'a>(
        &self,
        stream: &Arc<CudaStream>,
        pass: &PassView,
        caches: &LayerCaches,
        w: &LayerWeights,
        ix: &IndexerWeights,
        q: &CudaSlice<f32>,
        kv: &CudaSlice<f32>,
        x: &IndexerInputs,
        scratch: &mut Hy4Scratch,
        out: impl Into<AttentionOutput<'a>>,
    ) -> Result<(), Hy4Error> {
        let mut out = out.into();
        let turns = pass.sparse_turns;
        let mut chosen = Chosen::Nothing;
        let mut closing = None;
        let narrow = scratch.front(pass);
        if narrow {
            // Where every row is a sequence's own, none scores the pool
            // another completes, and the read's launch has time for them.
            if pass.longest == 1 {
                closing = Some((ix, x.keys));
            }
            let indexer = Some((ix, x));
            chosen = self.front(stream, pass, turns, caches, w, q, kv, indexer, scratch)?;
        } else {
            self.append(stream, pass, turns, caches, kv, w.kv_norm, w.eps)?;
            self.update_pools(stream, pass, caches, ix, x.keys)?;
        }
        let (scores, picks) = (&mut scratch.scores, &mut scratch.picks);
        match chosen {
            Chosen::Nothing => self.select(stream, pass, caches, x, scores, picks)?,
            Chosen::Floors => self.select_listed(
                stream,
                pass,
                caches,
                x,
                (0..pass.rows).into(),
                scores,
                picks,
            )?,
            Chosen::Picks => {}
        }
        let reads = Reads { window: 0, turns };
        let rows = 0..pass.rows;
        self.read(
            stream, pass, &reads, caches, w, q, scratch, &mut out, rows, narrow, closing,
        )
    }

    /// Queries into the latent, unless they are there, the attention, and
    /// out of the latent.
    #[allow(clippy::too_many_arguments)]
    fn read(
        &self,
        stream: &Arc<CudaStream>,
        pass: &PassView,
        reads: &Reads,
        caches: &LayerCaches,
        w: &LayerWeights,
        q: &CudaSlice<f32>,
        scratch: &mut Hy4Scratch,
        out: &mut AttentionOutput,
        rows: Range<usize>,
        absorbed: bool,
        closing: Option<(&IndexerWeights, &CudaSlice<f32>)>,
    ) -> Result<(), Hy4Error> {
        let slice = scratch.limits.slice;
        for from in rows.clone().step_by(slice) {
            let run = from..rows.end.min(from + slice);
            if !absorbed {
                self.absorb(stream, w, q, scratch, run.clone())?;
            }
            self.attend_closing(
                stream,
                pass,
                reads,
                caches,
                w,
                q,
                scratch,
                run.clone(),
                closing,
            )?;
            self.expand(stream, w, scratch, out, run)?;
        }
        Ok(())
    }

    /// [`Self::window_layer`]'s second step, over a run of the pass's rows
    /// no longer than a slice: `k_b` over the unrotated part of every query
    /// head, to the scratch.
    pub fn absorb(
        &self,
        stream: &Arc<CudaStream>,
        w: &LayerWeights,
        q: &CudaSlice<f32>,
        scratch: &mut Hy4Scratch,
        run: Range<usize>,
    ) -> Result<(), Hy4Error> {
        let heads = scratch.fits(w, &run)?;
        need("queries", q.len(), run.end * heads * QUERY)?;
        let from = Cuda::address(q, stream).element::<f32>(run.start * heads * QUERY);
        let to = Cuda::address(&scratch.absorbed, stream);
        self.absorb_at(stream, w.k_b, from, to, run.len())
    }

    /// Its third: what every head reads of the latent cache, to the
    /// scratch. A sparse layer's rows read [`Hy4Scratch::picks`].
    #[allow(clippy::too_many_arguments)]
    pub fn attend(
        &self,
        stream: &Arc<CudaStream>,
        pass: &PassView,
        reads: &Reads,
        caches: &LayerCaches,
        w: &LayerWeights,
        q: &CudaSlice<f32>,
        scratch: &mut Hy4Scratch,
        run: Range<usize>,
    ) -> Result<(), Hy4Error> {
        self.attend_closing(stream, pass, reads, caches, w, q, scratch, run, None)
    }

    /// [`Self::attend`], and with it [`Self::update_pools`] of a narrow
    /// sparse pass none of whose rows reads the pools it writes.
    #[allow(clippy::too_many_arguments)]
    fn attend_closing(
        &self,
        stream: &Arc<CudaStream>,
        pass: &PassView,
        reads: &Reads,
        caches: &LayerCaches,
        w: &LayerWeights,
        q: &CudaSlice<f32>,
        scratch: &mut Hy4Scratch,
        run: Range<usize>,
        closing: Option<(&IndexerWeights, &CudaSlice<f32>)>,
    ) -> Result<(), Hy4Error> {
        let heads = scratch.fits(w, &run)?;
        pass.check(reads.turns)?;
        need("queries", q.len(), run.end * heads * QUERY)?;
        if run.end > pass.rows {
            return Err(Hy4Error::Shape("a run past its pass"));
        }
        let closing = match closing {
            Some((ix, keys)) => {
                ix.check(keys, pass.rows)?;
                let tensors = Cuda::address(ix.tensors, stream);
                Some((Cuda::address(keys, stream), tensors, ix.eps))
            }
            None => None,
        };
        let at = AttendAt {
            absorbed: Cuda::address(&scratch.absorbed, stream),
            q: Cuda::address(q, stream).element::<f32>(run.start * heads * QUERY),
            turns: Cuda::address(reads.turns, stream).element::<f32>(run.start * ROPE),
            table: Cuda::address(pass.table, stream).element::<i32>(run.start * 4),
            picks: Cuda::address(&scratch.picks, stream).element::<i32>(run.start * PICKS),
            window_from: match pass.window_from {
                Some(from) => {
                    need("window starts", from.len(), pass.rows)?;
                    Cuda::address(from, stream).element::<i32>(run.start)
                }
                None => DeviceAddress::from_raw(0),
            },
            out: Cuda::address(&scratch.latent, stream),
            tops: Cuda::address(&scratch.tops, stream),
            heads,
            rows: run.len(),
            pass_rows: pass.rows,
            closing,
        };
        scratch.splits = self.attend_at(stream, &at, caches, w.sinks, reads.window)?;
        Ok(())
    }

    /// Its last: `v_b` over what the heads read, and the output gate.
    pub fn expand(
        &self,
        stream: &Arc<CudaStream>,
        w: &LayerWeights,
        scratch: &Hy4Scratch,
        out: &mut AttentionOutput,
        run: Range<usize>,
    ) -> Result<(), Hy4Error> {
        let heads = scratch.fits(w, &run)?;
        let (from, to) = (run.start * heads * VALUE, run.end * heads * VALUE);
        let mut at = ExpandAt {
            latent: Cuda::address(&scratch.latent, stream),
            tops: Cuda::address(&scratch.tops, stream),
            splits: scratch.splits,
            gate: DeviceAddress::from_raw(0),
            full: DeviceAddress::from_raw(0),
            half: DeviceAddress::from_raw(0),
        };
        if let Some(gate) = out.gate {
            need("output gate", gate.len(), to)?;
            at.gate = Cuda::address(gate, stream).element::<f32>(from);
        }
        if let Some(full) = &out.to.full {
            need("attention output", full.len(), to)?;
            at.full = Cuda::address(full, stream).element::<f32>(from);
        }
        if let Some(half) = &out.to.half {
            need("attention output in binary16", half.len(), to)?;
            at.half = Cuda::address(half, stream).element::<u16>(from);
        }
        self.expand_at(stream, w.v_b, &at, run.len())
    }
}

/// What the rows of [`Hy4Kernels::attend`] read by.
pub struct Reads<'a> {
    /// Positions a row reads, or zero for a sparse layer.
    pub window: usize,
    /// The pass's rotations at the layer's base.
    pub turns: &'a CudaSlice<f32>,
}
