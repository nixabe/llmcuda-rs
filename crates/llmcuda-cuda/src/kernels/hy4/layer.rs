//! A layer's attention, launch by launch, and the scratch it runs in.

use std::ops::Range;
use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream};
use llmcuda_backend::{Backend, DeviceAddress};

use super::kernels::{AttendAt, Hy4Kernels, PARTIAL, splits};
use super::select::score_stride;
use super::{
    HeadStack, Hy4Error, INDEX_DIM, LATENT, PICKS, POOL, Pass, QUERY, ROPE, RowFormat, VALUE,
    WINDOW, need,
};
use crate::backend::Cuda;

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
}

/// The outputs of a sparse layer's indexer projections for a pass.
pub struct IndexerInputs<'a> {
    /// `indexer_k`'s, `[rows][128]`.
    pub keys: &'a CudaSlice<f32>,
    /// `indexer_q_b`'s, `[rows][16][128]`.
    pub queries: &'a CudaSlice<f32>,
    /// `indexer_proj`'s, `[rows][16]`.
    pub weights: &'a CudaSlice<f32>,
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
    absorbed: CudaSlice<u16>,
    latent: CudaSlice<u16>,
    part: CudaSlice<f32>,
    scores: CudaSlice<f32>,
    /// `[rows][511]`: what the last sparse layer's rows read.
    pub picks: CudaSlice<i32>,
}

impl Hy4Scratch {
    /// Allocate for `limits`.
    pub fn new(stream: &Arc<CudaStream>, limits: Hy4Limits) -> Result<Self, Hy4Error> {
        let slice = limits.slice.min(limits.rows).max(1);
        let limits = Hy4Limits { slice, ..limits };
        let wide = slice * limits.heads * LATENT;
        let part = (1..=limits.rows.min(72))
            .flat_map(|rows| [true, false].map(|w| (rows, splits(rows, w))))
            .filter(|&(_, splits)| splits > 1)
            .map(|(rows, splits)| rows.min(slice) * limits.heads * splits * PARTIAL)
            .max()
            .unwrap_or(1);
        let stride = score_stride(limits.positions / POOL).max(8);
        let scores = (limits.score_bytes / 4).clamp(stride, stride * limits.rows.max(1));
        Ok(Self {
            limits,
            absorbed: Cuda::alloc_zeros(stream, wide)?,
            latent: Cuda::alloc_zeros(stream, wide)?,
            part: Cuda::alloc_zeros(stream, part)?,
            scores: Cuda::alloc_zeros(stream, scores)?,
            picks: Cuda::alloc_zeros(stream, limits.rows * PICKS)?,
        })
    }

    /// The layer's heads, where a run of its rows fits here.
    fn fits(&self, w: &LayerWeights, run: &Range<usize>) -> Result<usize, Hy4Error> {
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
        (self.absorbed.len() + self.latent.len()) * 2
            + (self.part.len() + self.scores.len() + self.picks.len()) * 4
    }
}

impl Hy4Kernels {
    /// A window layer's attention: append the pass's cache rows, then
    /// `[rows][heads][256]` to `out`, what the output gate multiplies.
    ///
    /// `q` is `q_b`'s output, `[rows][heads][256]`, `kv` `kv_a`'s,
    /// `[rows][576]`; neither is rotated or normalized.
    #[allow(clippy::too_many_arguments)]
    pub fn window_layer(
        &self,
        stream: &Arc<CudaStream>,
        pass: &PassView,
        caches: &LayerCaches,
        w: &LayerWeights,
        q: &CudaSlice<f32>,
        kv: &CudaSlice<f32>,
        scratch: &mut Hy4Scratch,
        out: &mut CudaSlice<f32>,
    ) -> Result<(), Hy4Error> {
        let turns = pass.window_turns;
        self.append(stream, pass, turns, caches, kv, w.kv_norm, w.eps)?;
        self.read(stream, pass, turns, caches, w, q, scratch, out, WINDOW)
    }

    /// A sparse layer's: as [`Self::window_layer`], with the indexer's
    /// update and selection before the read.
    #[allow(clippy::too_many_arguments)]
    pub fn sparse_layer(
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
        out: &mut CudaSlice<f32>,
    ) -> Result<(), Hy4Error> {
        let turns = pass.sparse_turns;
        self.append(stream, pass, turns, caches, kv, w.kv_norm, w.eps)?;
        self.update_pools(stream, pass, caches, ix, x.keys)?;
        let (scores, picks) = (&mut scratch.scores, &mut scratch.picks);
        self.select(stream, pass, caches, x, scores, picks)?;
        self.read(stream, pass, turns, caches, w, q, scratch, out, 0)
    }

    /// Queries into the latent, the attention, and out of the latent.
    #[allow(clippy::too_many_arguments)]
    fn read(
        &self,
        stream: &Arc<CudaStream>,
        pass: &PassView,
        turns: &CudaSlice<f32>,
        caches: &LayerCaches,
        w: &LayerWeights,
        q: &CudaSlice<f32>,
        scratch: &mut Hy4Scratch,
        out: &mut CudaSlice<f32>,
        window: usize,
    ) -> Result<(), Hy4Error> {
        let slice = scratch.limits.slice;
        for from in (0..pass.rows).step_by(slice) {
            let run = from..pass.rows.min(from + slice);
            self.absorb(stream, w, q, scratch, run.clone())?;
            let reads = Reads { window, turns };
            self.attend(stream, pass, &reads, caches, w, q, scratch, run.clone())?;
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
        let heads = scratch.fits(w, &run)?;
        pass.check(reads.turns)?;
        need("queries", q.len(), run.end * heads * QUERY)?;
        if run.end > pass.rows {
            return Err(Hy4Error::Shape("a run past its pass"));
        }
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
            heads,
            rows: run.len(),
            pass_rows: pass.rows,
        };
        self.attend_at(
            stream,
            &at,
            caches,
            w.sinks,
            &mut scratch.part,
            reads.window,
        )
    }

    /// Its last: `v_b` over what the heads read.
    pub fn expand(
        &self,
        stream: &Arc<CudaStream>,
        w: &LayerWeights,
        scratch: &Hy4Scratch,
        out: &mut CudaSlice<f32>,
        run: Range<usize>,
    ) -> Result<(), Hy4Error> {
        let heads = scratch.fits(w, &run)?;
        need("attention output", out.len(), run.end * heads * VALUE)?;
        let from = Cuda::address(&scratch.latent, stream);
        let to = Cuda::address(out, stream).element::<f32>(run.start * heads * VALUE);
        self.expand_at(stream, w.v_b, from, to, run.len())
    }
}

/// What the rows of [`Hy4Kernels::attend`] read by.
pub struct Reads<'a> {
    /// Positions a row reads, or zero for a sparse layer.
    pub window: usize,
    /// The pass's rotations at the layer's base.
    pub turns: &'a CudaSlice<f32>,
}
