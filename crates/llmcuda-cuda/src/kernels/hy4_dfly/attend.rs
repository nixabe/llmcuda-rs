//! A draft layer's attention: the target's rows, the block's own, and what
//! every head of every row reads of both.

use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream};
use llmcuda_backend::{Backend, DeviceAddress, KernelLaunch, PushArg};

use super::{BLOCK, DflyKernels, HISTORY, KEYS, grid, need};
use crate::backend::Cuda;
use crate::kernels::hy4::{
    ExpandAt, Hy4Error, Hy4Kernels, LATENT, LayerCaches, LayerWeights, PICKS, POOL, QUERY, ROPE,
    ROW, RowFormat, Slot, VALUE, slot_table,
};

/// Queries a block of threads of the products has. Mirrors `DF_QUERIES`.
const QUERIES: usize = 32;
/// Pools a block of threads gathers.
const GATHERED: usize = 8;
/// Blocks a group of queries' keys are spread over.
const SPLITS: usize = 16;

/// The target's row a draft goes on from.
#[derive(Clone, Copy)]
pub struct Source {
    /// Its position, an index in its sequence: the last the target consumed.
    pub position: usize,
    /// The address of its sequence's latent cache, one a draft layer, of the
    /// target layer that is the draft layer's pair.
    pub latents: DeviceAddress,
    pub format: RowFormat,
    /// What its row picked at the first of those target layers, and how many
    /// picks further those of the next are. Read only past
    /// [`PICKS`] pools before its own.
    pub picks: DeviceAddress,
    pub picks_stride: usize,
}

impl Source {
    /// Rows of the target's cache it read, itself the last.
    pub const fn reads(&self) -> usize {
        let own = self.position / POOL;
        let before = if own > PICKS { PICKS } else { own };
        before * POOL + self.position % POOL + 1
    }
}

/// Every layer's keys, `[layers][KEYS][576]` binary16.
pub struct DraftKeys {
    keys: CudaSlice<u16>,
    /// A layer's keys as a cache of one sequence, `[layers][3]`.
    slots: CudaSlice<u64>,
    layers: usize,
}

impl DraftKeys {
    pub fn new(stream: &Arc<CudaStream>, layers: usize) -> Result<Self, Hy4Error> {
        let keys = Cuda::alloc_zeros(stream, layers * KEYS * ROW)?;
        let base = Cuda::address(&keys, stream);
        let slots: Vec<Slot> = (0..layers)
            .map(|l| Slot::window(base.element::<u16>(l * KEYS * ROW)))
            .collect();
        Ok(Self {
            keys,
            slots: Cuda::upload(stream, &slot_table(&slots))?,
            layers,
        })
    }

    /// Layer `layer`'s keys, for [`Hy4Kernels::append`] to put the block's
    /// own rows into, at [`Source::reads`] on.
    pub fn own_rows(&self, stream: &Arc<CudaStream>, layer: usize) -> LayerCaches {
        LayerCaches {
            slots: Cuda::address(&self.slots, stream).element::<u64>(layer * 3),
            format: RowFormat::Half,
            ring: 0,
        }
    }

    /// Device bytes it holds.
    pub fn bytes(&self) -> usize {
        self.keys.len() * 2 + self.slots.len() * 8
    }

    /// The keys, for a test to look at.
    pub fn raw(&self) -> &CudaSlice<u16> {
        &self.keys
    }
}

/// What an attention writes and no layer outlives.
pub struct AttendScratch {
    absorbed: CudaSlice<u16>,
    scores: CudaSlice<f32>,
    weights: CudaSlice<u16>,
    totals: CudaSlice<f32>,
    latent: CudaSlice<u16>,
    heads: usize,
}

impl AttendScratch {
    /// For [`BLOCK`] rows of `heads`.
    pub fn new(stream: &Arc<CudaStream>, heads: usize) -> Result<Self, Hy4Error> {
        let queries = BLOCK * heads;
        Ok(Self {
            absorbed: Cuda::alloc_zeros(stream, queries * LATENT)?,
            scores: Cuda::alloc_zeros(stream, queries * KEYS)?,
            weights: Cuda::alloc_zeros(stream, queries * KEYS)?,
            totals: Cuda::alloc_zeros(stream, queries)?,
            latent: Cuda::alloc_zeros(stream, queries * LATENT)?,
            heads,
        })
    }

    /// Device bytes it holds.
    pub fn bytes(&self) -> usize {
        (self.absorbed.len() + self.weights.len() + self.latent.len()) * 2
            + (self.scores.len() + self.totals.len()) * 4
    }
}

impl DflyKernels {
    /// Put the rows `source` read of each layer's paired cache at the
    /// beginning of its keys.
    pub fn gather(
        &self,
        stream: &Arc<CudaStream>,
        source: &Source,
        keys: &mut DraftKeys,
    ) -> Result<(), Hy4Error> {
        let kernel = match source.format {
            RowFormat::Half => &self.gather[0],
            RowFormat::Q8_0 => &self.gather[1],
        };
        let (stride, position) = (source.picks_stride as i32, source.position as i32);
        let mut l = Cuda::launch(stream, kernel);
        l.arg(&source.latents)
            .arg(&source.picks)
            .arg(&mut keys.keys)
            .arg(&stride)
            .arg(&position);
        let pools = source.reads().div_ceil(POOL);
        // SAFETY: a block has eight pools of one layer, of no more than
        // `HISTORY` rows; the caches and the picks are the caller's
        // contract, as `Source` has it.
        unsafe { l.launch(grid(pools.div_ceil(GATHERED), keys.layers, 256)) }?;
        Ok(())
    }

    /// What every head of the block's rows reads, `[rows][heads][256]`, the
    /// input of the output gate.
    ///
    /// `q` is `q_b`'s output, `[rows][heads][256]`, not turned; `turns` the
    /// rows' rotations, `[rows][64]`. The layer's keys have the target's
    /// `history` rows and then the block's own.
    #[allow(clippy::too_many_arguments)]
    pub fn attend(
        &self,
        stream: &Arc<CudaStream>,
        target: &Hy4Kernels,
        w: &LayerWeights,
        keys: &DraftKeys,
        layer: usize,
        history: usize,
        q: &CudaSlice<f32>,
        turns: &CudaSlice<f32>,
        rows: usize,
        scratch: &mut AttendScratch,
        out: &mut CudaSlice<f32>,
    ) -> Result<(), Hy4Error> {
        let heads = w.k_b.heads();
        if heads != w.v_b.heads() || heads > scratch.heads {
            return Err(Hy4Error::Shape("a draft layer's heads"));
        }
        if !(1..=BLOCK).contains(&rows) || !(1..=HISTORY).contains(&history) || layer >= keys.layers
        {
            return Err(Hy4Error::Shape(
                "a block of one to eight rows over a history",
            ));
        }
        need("draft queries", q.len(), rows * heads * QUERY)?;
        need("draft rotations", turns.len(), rows * ROPE)?;
        need("draft sinks", w.sinks.len(), heads)?;
        need("draft reads", out.len(), rows * heads * VALUE)?;
        let s = scratch;
        let at = |b: &CudaSlice<u16>| Cuda::address(b, stream);
        target.absorb_at(
            stream,
            w.k_b,
            Cuda::address(q, stream),
            at(&s.absorbed),
            rows,
        )?;
        let queries = rows * heads;
        let reads = history + rows;
        let from = at(&keys.keys).element::<u16>(layer * KEYS * ROW);
        let (heads_i, queries_i) = (heads as i32, queries as i32);
        let (history_i, reads_i) = (history as i32, reads as i32);
        let groups = queries.div_ceil(QUERIES);

        let mut l = Cuda::launch(stream, &self.score);
        l.arg(&s.absorbed)
            .arg(q)
            .arg(turns)
            .arg(&from)
            .arg(&mut s.scores)
            .arg(&heads_i)
            .arg(&queries_i)
            .arg(&reads_i);
        let splits = reads.div_ceil(8).div_ceil(8).min(SPLITS);
        // SAFETY: the inputs were checked above and `reads` is within
        // `KEYS`; a block writes its own queries' scores of its own keys.
        unsafe { l.launch(grid(splits, groups, 256)) }?;

        let mut l = Cuda::launch(stream, &self.weigh);
        l.arg(&s.scores)
            .arg(w.sinks)
            .arg(&mut s.weights)
            .arg(&mut s.totals)
            .arg(&heads_i)
            .arg(&queries_i)
            .arg(&history_i)
            .arg(&reads_i);
        // SAFETY: a warp a query, within the scratch `heads` was checked
        // against.
        unsafe { l.launch(grid(queries.div_ceil(8), 1, 256)) }?;

        let mut l = Cuda::launch(stream, &self.read);
        l.arg(&s.weights)
            .arg(&s.totals)
            .arg(&from)
            .arg(&mut s.latent)
            .arg(&queries_i)
            .arg(&reads_i);
        // SAFETY: as above; a block writes 32 elements of its own queries.
        unsafe { l.launch(grid(LATENT / 32, groups, 256)) }?;
        let none = DeviceAddress::from_raw(0);
        let at = ExpandAt {
            latent: at(&s.latent),
            tops: none,
            splits: 1,
            gate: none,
            full: Cuda::address(&*out, stream),
            half: none,
        };
        target.expand_at(stream, w.v_b, &at, rows)
    }
}
