//! What a card's passes work in. Made once, for the widest pass.

use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream};
use llmcuda_backend::{Backend, DeviceAddress, Element};
use llmcuda_cuda::Cuda;
use llmcuda_cuda::kernels::hy4::{self, Hy4Limits, Hy4Scratch, Slot};
use llmcuda_cuda::kernels::hy4_trunk::{Activations, BestScratch, GEMV_MAX_ROWS, TurnScratch};
use llmcuda_cuda::kernels::moe_low::LowBuffers;
use llmcuda_model::{Hy4Config, ModelConfig};

use super::kernels::{Kernels, Products};
use super::loader::COLUMNS;
use super::share::Share;
use super::state::HyState;
use super::{Limits, MAX_SEQUENCES, Res, err};
use crate::device::cuda::library::{self, LibraryGemm};

/// Rows of a pass a head can be asked for: one a sequence.
pub const MAX_OUTPUTS: usize = MAX_SEQUENCES;

/// The input of a product, in the form the pass's width reads.
pub(super) struct Acts {
    pub full: CudaSlice<f32>,
    pub half: CudaSlice<u16>,
    /// Whether a wide pass has `full` too, which has to have been made for it.
    pub always_full: bool,
}

impl Acts {
    /// Rows of `width`, for the products alone.
    fn new(stream: &Arc<CudaStream>, rows: usize, width: usize) -> Res<Self> {
        Ok(Self {
            full: zeros(stream, rows.min(GEMV_MAX_ROWS) * width)?,
            half: zeros(stream, rows * width)?,
            always_full: false,
        })
    }

    /// As [`Self::new`], with room for fp32 rows at any width.
    fn with_full(stream: &Arc<CudaStream>, rows: usize, width: usize) -> Res<Self> {
        Ok(Self {
            full: zeros(stream, rows * width)?,
            half: zeros(stream, rows * width)?,
            always_full: true,
        })
    }

    /// Where a kernel writes a pass of `rows`.
    pub fn to(&mut self, rows: usize) -> Activations<'_> {
        let narrow = rows <= GEMV_MAX_ROWS;
        Activations {
            full: (narrow || self.always_full).then_some(&mut self.full),
            half: (!narrow).then_some(&mut self.half),
        }
    }
}

fn zeros<T: Element>(stream: &Arc<CudaStream>, len: usize) -> Res<CudaSlice<T>> {
    Cuda::alloc_zeros::<T>(stream, len.max(1)).map_err(err)
}

/// Lengths a pass's buffers have a row, on one card.
struct Widths {
    hidden: usize,
    /// Widest of what is written once and read by the next launch: a layer's
    /// queries, a feed-forward block's gate and up rows, an n-gram
    /// embedding's keys and value.
    wide: usize,
    /// Every head's output.
    heads: usize,
    /// Widest input of a block's last product.
    joined: usize,
    latent: usize,
    /// A position's rows of a table of n-grams, and the keys and value they
    /// are made into.
    table: usize,
    keys: usize,
}

impl Widths {
    fn new(config: &ModelConfig, hy: &Hy4Config, share: &Share) -> Self {
        let hidden = config.hidden_size as usize;
        let latent = hy.latent as usize;
        let layers = share.layers.clone();
        let most = layers.clone().map(|l| hy.heads(config, l as u32) as usize);
        let heads = share.heads(most.max().unwrap_or(2)).len();
        let dense = share.layers.start < hy.leading_dense as usize;
        let ff = match config.ffn {
            llmcuda_model::config::FfnConfig::Moe(moe) => moe.expert_intermediate as usize,
            _ => 0,
        };
        let ff = share.ff(ff).len();
        let dense = match dense {
            true => share.ff(hy.dense_intermediate as usize).len(),
            false => 0,
        };
        let engram = hy.engram.as_ref().filter(|e| {
            let here = |&l: &u32| layers.contains(&(l as usize));
            e.layers.iter().any(here)
        });
        let keys = engram.map_or(0, |_| (hy.streams as usize + 1) * hidden);
        let table = engram.map_or(0, |e| e.width());
        let queries = heads * hy4::QUERY;
        let joined = [
            heads * hy4::VALUE,
            (ff + latent).next_multiple_of(COLUMNS),
            dense.next_multiple_of(COLUMNS),
            table,
        ];
        Self {
            hidden,
            wide: queries.max(2 * dense).max(2 * ff).max(keys),
            heads: heads * hy4::VALUE,
            joined: joined.into_iter().max().unwrap_or(0),
            latent,
            table,
            keys,
        }
    }
}

pub(super) struct Scratch {
    /// Rows of the widest pass.
    pub rows: usize,

    // What a pass is, from the host.
    pub table: CudaSlice<i32>,
    pub positions: CudaSlice<i32>,
    pub sparse_turns: CudaSlice<f32>,
    pub window_turns: CudaSlice<f32>,
    pub tokens: CudaSlice<u8>,
    /// A buffer a hashing layer.
    pub engram: Vec<CudaSlice<u8>>,
    pub live: CudaSlice<i32>,
    /// `[rows][hidden]`, a pass's rows of images, on a card that embeds for
    /// a model that reads them.
    pub images: Option<CudaSlice<f32>>,

    /// `[layers][MAX_SEQUENCES]` slots, and whose they are.
    slots: CudaSlice<u64>,
    residents: Vec<u64>,

    /// `[rows][streams][hidden]`.
    pub streams: CudaSlice<f32>,
    /// `[rows][streams]`: what the block that runs is written back with,
    /// and the next one's, which take turns.
    pub gates: [CudaSlice<f32>; 2],
    pub turn: TurnScratch,
    /// A block's input, and its output.
    pub x: Acts,
    pub out: CudaSlice<f32>,
    /// The input of a block's last product.
    pub y: Acts,

    /// The next hashing layer's rows, and its keys and value, of a pass of
    /// a few rows, which has them made beside another block.
    pub hashed_rows: Acts,
    pub hashed: CudaSlice<f32>,

    pub q_a: CudaSlice<f32>,
    pub q_r: Acts,
    pub kv: CudaSlice<f32>,
    pub wide: CudaSlice<f32>,
    pub gate: CudaSlice<f32>,
    pub attended: CudaSlice<f32>,
    pub index_keys: CudaSlice<f32>,
    pub index_queries: CudaSlice<f32>,
    pub index_weights: CudaSlice<f32>,
    pub hy: Hy4Scratch,

    pub logits: CudaSlice<f32>,
    pub ids: CudaSlice<i32>,
    pub route: CudaSlice<f32>,
    pub latent: CudaSlice<f32>,
    pub routed: CudaSlice<f32>,
    pub low: LowBuffers,

    pub products: Products,

    /// The rows the head is asked for, and what it gives.
    pub outputs: CudaSlice<f32>,
    pub vocabulary: CudaSlice<f32>,
    pub best: BestScratch,
}

impl Scratch {
    /// For passes of up to `rows` rows over sequences of up to `positions`,
    /// through layers with Q8_0 matrices of the shapes `dense`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        stream: &Arc<CudaStream>,
        kernels: &Kernels,
        config: &ModelConfig,
        hy: &Hy4Config,
        share: &Share,
        rows: usize,
        positions: usize,
        dense: &[(usize, usize)],
    ) -> Res<Self> {
        let w = Widths::new(config, hy, share);
        let streams = hy.streams as usize;
        let moe = super::moe(config)?;
        let (experts, top_k) = (moe.num_experts as usize, moe.experts_per_token as usize);
        let (index_heads, index_dim) = (hy.indexer_heads as usize, hy.indexer_dim as usize);
        let first = share.layers.start == 0;
        let last = share.layers.end == config.num_layers as usize;
        let (engram_layers, engram_bytes) = match &hy.engram {
            None => (0, 0),
            Some(e) => (e.layers.len(), e.heads() * e.row_dim as usize / 32 * 18),
        };
        let here = |module: usize| {
            let layer = hy.engram.as_ref().map(|e| e.layers[module] as usize);
            layer.is_some_and(|l| share.layers.contains(&l))
        };
        let floats = |width: usize| zeros::<f32>(stream, rows * width);
        let vocab = match last {
            true => share.vocab(config.vocab_size as usize).len(),
            false => 0,
        };
        Ok(Self {
            rows,
            table: zeros(stream, rows * 4)?,
            positions: zeros(stream, rows * 3)?,
            sparse_turns: floats(hy4::ROPE)?,
            window_turns: floats(hy4::ROPE)?,
            tokens: zeros(stream, if first { rows * w.hidden / 32 * 34 } else { 0 })?,
            engram: (0..engram_layers)
                .map(|m| zeros(stream, if here(m) { rows * engram_bytes } else { 0 }))
                .collect::<Res<_>>()?,
            live: zeros(stream, rows)?,
            images: None,
            slots: zeros(stream, share.layers.len() * MAX_SEQUENCES * 3)?,
            residents: Vec::with_capacity(MAX_SEQUENCES),
            streams: floats(streams * w.hidden)?,
            gates: [floats(streams)?, floats(streams)?],
            turn: TurnScratch::new(stream, w.hidden).map_err(err)?,
            x: Acts::with_full(stream, rows, w.hidden)?,
            out: floats(w.hidden)?,
            y: Acts::new(stream, rows, w.joined)?,
            hashed_rows: Acts::new(stream, rows.min(GEMV_MAX_ROWS), w.table)?,
            hashed: zeros(stream, rows.min(GEMV_MAX_ROWS) * w.keys)?,
            q_a: floats(hy.q_rank as usize)?,
            q_r: Acts::new(stream, rows, hy.q_rank as usize)?,
            kv: floats(hy4::ROW)?,
            wide: floats(w.wide)?,
            gate: floats(w.heads)?,
            attended: floats(w.heads)?,
            index_keys: floats(index_dim)?,
            index_queries: floats(index_heads * index_dim)?,
            index_weights: floats(index_heads)?,
            hy: Hy4Scratch::new(
                stream,
                Hy4Limits {
                    rows,
                    heads: w.heads / hy4::VALUE,
                    slice: Hy4Limits::SLICE,
                    positions,
                    score_bytes: Hy4Limits::SCORE_BYTES,
                },
            )
            .map_err(err)?,
            logits: floats(experts)?,
            ids: zeros(stream, rows * top_k)?,
            route: floats(top_k)?,
            latent: floats(w.latent)?,
            routed: floats(w.latent)?,
            low: kernels.experts.buffers(stream, rows).map_err(err)?,
            products: {
                let partial = kernels.partial_sums(rows, &w.shapes(hy, experts));
                {
                    let summed = share.is_partial().then_some(w.hidden);
                    Products::new(stream, partial, rows, dense, summed)?
                }
            },
            outputs: zeros(stream, MAX_OUTPUTS * w.hidden)?,
            vocabulary: zeros(stream, MAX_OUTPUTS * vocab)?,
            best: BestScratch::new(stream, MAX_OUTPUTS).map_err(err)?,
        })
    }

    /// The device table of the caches of `states`, one entry a sequence and
    /// layer, uploaded when the sequences are not the last pass's. Returns
    /// where it starts and the bytes to a layer's next.
    pub fn slots(
        &mut self,
        stream: &Arc<CudaStream>,
        rank: usize,
        states: &[&HyState],
    ) -> Res<(DeviceAddress, usize)> {
        let same = self.residents.len() == states.len()
            && self.residents.iter().zip(states).all(|(id, s)| *id == s.id);
        let layers = self.slots.len() / (MAX_SEQUENCES * 3);
        if !same {
            let mut table = vec![0u64; self.slots.len()];
            for (i, state) in states.iter().enumerate() {
                let caches = state.ranks[rank].lock();
                for (
                    layer,
                    Slot {
                        latent,
                        pools,
                        open,
                    },
                ) in caches.slots(stream).enumerate()
                {
                    let at = (layer * MAX_SEQUENCES + i) * 3;
                    table[at..at + 3].copy_from_slice(&[latent.raw(), pools.raw(), open.raw()]);
                }
            }
            debug_assert_eq!(table.len(), layers * MAX_SEQUENCES * 3);
            Cuda::copy_from_host(stream, &table, &mut self.slots, 0).map_err(err)?;
            self.residents.clear();
            self.residents.extend(states.iter().map(|s| s.id));
        }
        Ok((
            Cuda::address(&self.slots, stream),
            MAX_SEQUENCES * 3 * size_of::<u64>(),
        ))
    }
}

impl Widths {
    /// Rows and columns of the products a pass makes, for their partial
    /// sums.
    fn shapes(&self, hy: &Hy4Config, experts: usize) -> Vec<(usize, usize)> {
        let q_rank = hy.q_rank as usize;
        vec![
            (q_rank, self.hidden),
            (hy4::ROW, self.hidden),
            (hy.indexer_dim as usize, self.hidden),
            (self.heads, self.hidden),
            (self.wide, self.hidden),
            (self.latent, self.hidden),
            (self.heads, q_rank),
            ((hy.indexer_heads * hy.indexer_dim) as usize, q_rank),
            (self.hidden, self.heads),
            (self.hidden, self.joined),
            (self.hidden, (2 * self.latent).next_multiple_of(COLUMNS)),
            (experts, self.hidden),
            (hy.indexer_heads as usize, self.hidden),
        ]
    }
}

/// What the tensor-core products' partial sums can take: a grid is split
/// only while its blocks are under a wave and a quarter, in four at most.
const PARTIAL_BYTES: usize = 32 << 20;

/// Device bytes a card's [`Scratch`] takes: what a server plans for.
pub(crate) fn scratch_bytes(
    config: &ModelConfig,
    hy: &Hy4Config,
    share: &Share,
    limits: Limits,
) -> Res<usize> {
    let w = Widths::new(config, hy, share);
    let shape = super::experts_shape(config, hy, share)?;
    let (rows, streams) = (limits.pass_rows, hy.streams as usize);
    let indexer = (hy.indexer_heads * (hy.indexer_dim + 1) + hy.indexer_dim) as usize;
    let table = hy.engram.as_ref();
    let table = table.map_or(0, |e| e.layers.len() * e.width() * 18 / 32);
    let hashed = rows.min(GEMV_MAX_ROWS) * (4 * (w.table + w.keys) + 2 * w.table);
    // fp32 values a row, then the binary16 copies the products read.
    let full = (streams + 2) * w.hidden
        + 2 * streams
        + 2 * hy4::ROPE
        + hy.q_rank as usize
        + hy4::ROW
        + w.wide
        + 2 * w.heads
        + indexer
        + shape.num_experts
        + 2 * shape.top_k
        + 2 * w.latent;
    let parts = share.is_partial() && rows >= library::RUNS_FROM;
    let parts = if parts { w.hidden } else { 0 };
    let half = w.hidden + w.joined + hy.q_rank as usize + parts;
    let of_rows = rows * (4 * full + 2 * half + 4 * (4 + 3 + 1) + w.hidden / 32 * 34 + table);

    // As `Hy4Scratch`: a slice's queries and outputs in the latent, the
    // pools' scores and what they pick.
    let slice = rows.min(Hy4Limits::SLICE);
    let unfolded = Hy4Scratch::unfolded(&Hy4Limits {
        rows,
        heads: w.heads / hy4::VALUE,
        slice,
        positions: limits.positions,
        score_bytes: Hy4Limits::SCORE_BYTES,
    });
    let attention = 2 * (2 * slice * w.heads / hy4::VALUE * hy4::LATENT + unfolded)
        + Hy4Limits::SCORE_BYTES.max(limits.positions / hy4::POOL * 4)
        + 4 * rows * hy4::PICKS;
    let experts = LowBuffers::bytes_for(&shape, rows).map_err(err)?;
    let last = share.layers.end == config.num_layers as usize;
    let vocab = match last {
        true => share.vocab(config.vocab_size as usize).len(),
        false => 0,
    };
    let head = 4 * MAX_OUTPUTS * (w.hidden + vocab);
    // The planner has no layers to ask; these are no smaller than theirs.
    let widest = w.shapes(hy, 0).into_iter().map(|(n, k)| (n, k, 1));
    let library = LibraryGemm::bytes(rows, &widest.collect::<Vec<_>>());
    Ok(of_rows + hashed + attention + experts + head + PARTIAL_BYTES + library)
}
