//! Layers of the real shapes over synthetic caches.

use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream};
use llmcuda_backend::{Backend, Element};
use llmcuda_cuda::Cuda;
use llmcuda_cuda::kernels::hy4::{
    AttentionOutput, HeadStack, Hy4Error, Hy4Kernels, Hy4Limits, Hy4Scratch, INDEX_DIM,
    INDEX_HEADS, IndexerInputs, IndexerWeights, LATENT, LayerCaches, LayerWeights, NARROW_ROWS,
    NOPE, OPEN_RING_BYTES, POOL, Pass, PassView, QUERY, ROPE, ROW, RowFormat, Segment, Slot, VALUE,
    WINDOW, pool_key_bytes, slot_table, window_ring,
};
use llmcuda_cuda::kernels::hy4_trunk::Activations;

use super::Failure;
use super::real::{Real, first};

struct Rng(u64);

impl Rng {
    fn unit(&mut self) -> f32 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        ((self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32) / (1u64 << 23) as f32 - 1.0
    }

    fn vec(&mut self, n: usize, size: f32) -> Vec<f32> {
        (0..n).map(|_| self.unit() * size).collect()
    }
}

/// `len` elements made of `block` over and over.
fn tiled<T: Element>(
    stream: &Arc<CudaStream>,
    block: &[T],
    len: usize,
) -> Result<CudaSlice<T>, Failure> {
    let source = Cuda::upload(stream, block)?;
    let mut out = Cuda::alloc_zeros::<T>(stream, len)?;
    for at in (0..len).step_by(block.len()) {
        Cuda::copy(stream, &source, 0, &mut out, at, block.len().min(len - at))?;
    }
    Ok(out)
}

fn halves(x: &[f32]) -> Vec<u16> {
    x.iter()
        .map(|&v| half::f16::from_f32(v).to_bits())
        .collect()
}

/// Indexer queries that have the share `alike` in common.
fn alike(rng: &mut Rng, rows: usize, alike: f32) -> Vec<f32> {
    let shared = rng.vec(INDEX_HEADS * INDEX_DIM, alike);
    (0..rows)
        .flat_map(|_| {
            let own = rng.vec(INDEX_HEADS * INDEX_DIM, 1.0 - alike);
            own.iter()
                .zip(&shared)
                .map(|(a, b)| a + b)
                .collect::<Vec<_>>()
        })
        .collect()
}

pub struct Case<'a> {
    pub sparse: bool,
    pub rows: usize,
    pub context: usize,
    pub format: RowFormat,
    pub heads: usize,
    pub alike: f32,
    /// Whether all pools have one key.
    pub equal: bool,
    pub real: Option<&'a Real>,
    pub rounds: usize,
    /// Layers with weights and caches of their own.
    pub layers: usize,
    /// Whether the output goes through a gate, and in a pass of more than
    /// [`NARROW_ROWS`] rows to binary16, as in a forward.
    pub gated: bool,
}

/// Positions, and pools, between where two layers' caches of a sequence
/// start in its one allocation: a layer finds nothing another left in the
/// L2 cache, and a million positions are held once.
const APART: usize = 8_192;
const POOLS_APART: usize = 16_384;

/// One layer's own.
struct Layer {
    k_b: HeadStack,
    v_b: HeadStack,
    sinks: CudaSlice<f32>,
    kv_norm: CudaSlice<f32>,
    tensors: CudaSlice<f32>,
    slots: CudaSlice<u64>,
}

/// A case's caches, weights and inputs.
pub struct Rig {
    pass: Pass,
    ring: usize,
    format: RowFormat,
    pub sparse: bool,
    layers: Vec<Layer>,
    table: CudaSlice<i32>,
    sparse_turns: CudaSlice<f32>,
    window_turns: CudaSlice<f32>,
    pub q: CudaSlice<f32>,
    pub kv: CudaSlice<f32>,
    keys: CudaSlice<f32>,
    queries: CudaSlice<f32>,
    weights: CudaSlice<f32>,
    // What the slots point at.
    _held: Vec<(CudaSlice<u8>, CudaSlice<u16>, CudaSlice<f32>)>,
}

/// What the kernels write.
pub struct Outputs {
    pub scratch: Hy4Scratch,
    pub scores: CudaSlice<f32>,
    pub out: Written,
}

/// A layer's output and its gate.
pub struct Written {
    full: Option<CudaSlice<f32>>,
    half: Option<CudaSlice<u16>>,
    gate: Option<CudaSlice<f32>>,
}

impl Written {
    pub fn to(&mut self) -> AttentionOutput<'_> {
        AttentionOutput {
            gate: self.gate.as_ref(),
            to: Activations {
                full: self.full.as_mut(),
                half: self.half.as_mut(),
            },
        }
    }
}

impl Rig {
    pub fn new(stream: &Arc<CudaStream>, k: &Hy4Kernels, c: &Case) -> Result<Self, Failure> {
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
        let sequences = if c.rows <= 4 { c.rows } else { 1 };
        let each = c.rows / sequences;
        let segments: Vec<Segment> = (0..sequences)
            .map(|s| Segment {
                sequence: s as u32,
                start: (c.context - each) as u32,
                rows: each as u32,
            })
            .collect();
        let pass = Pass::new(&segments);
        let ring = if c.sparse {
            0
        } else {
            window_ring(WINDOW, each, 16)
        };
        let positions = if c.sparse { c.context } else { ring };

        // Caches: a stretch of random rows, over and over. A q8_0 cache is
        // given random codes and one scale.
        let stretch = 4_096usize;
        let latent_block: Vec<u8> = match c.format {
            RowFormat::Half => halves(&rng.vec(stretch * ROW, 1.7))
                .iter()
                .flat_map(|h| h.to_le_bytes())
                .collect(),
            RowFormat::Q8_0 => {
                let scale = half::f16::from_f32(1.7 / 127.0).to_bits().to_le_bytes();
                let mut block = Vec::with_capacity(RowFormat::Q8_0.bytes(stretch));
                for _ in 0..stretch / POOL {
                    block.extend((0..POOL * ROW).map(|_| (rng.unit() * 127.0) as i8 as u8));
                    block.extend(scale.repeat(POOL * ROW / 32));
                }
                block
            }
        };
        // Pool keys do not repeat: a selection costs what its ties do.
        // A window layer has none.
        let (pool_keys, pools_apart) = if c.sparse {
            let apart = pool_key_bytes(POOLS_APART * POOL) / 2;
            (pool_key_bytes(positions) / 2, apart)
        } else {
            (1, 0)
        };
        let pool_block = match c.real {
            Some(real) if c.sparse => real.pools(positions.div_ceil(POOL)),
            _ if c.equal => halves(&vec![0.5; pool_keys]),
            _ => halves(&rng.vec(pool_keys, 1.5)),
        };
        let apart = c.format.bytes(APART);
        let mut held = Vec::new();
        for _ in 0..sequences {
            let more = c.layers - 1;
            held.push((
                tiled(
                    stream,
                    &latent_block,
                    c.format.bytes(positions) + more * apart,
                )?,
                tiled(stream, &pool_block, pool_keys + more * pools_apart)?,
                Cuda::alloc_zeros::<f32>(stream, OPEN_RING_BYTES / 4)?,
            ));
        }
        // Weights, too, are a stretch over and over.
        const BLOCKS: usize = 2_048;
        let mut stretch_of_blocks = Vec::with_capacity(BLOCKS * 34);
        for _ in 0..BLOCKS {
            stretch_of_blocks.extend(half::f16::from_f32(0.0005).to_bits().to_le_bytes());
            stretch_of_blocks.extend((0..32).map(|_| (rng.unit() * 127.0) as i8 as u8));
        }
        let mut layers = Vec::new();
        for layer in 0..c.layers {
            let slots: Vec<Slot> = held
                .iter()
                .map(|(latent, pools, open)| Slot {
                    latent: Cuda::address(latent, stream).element::<u8>(layer * apart),
                    pools: Cuda::address(pools, stream).element::<u16>(layer * pools_apart),
                    open: Cuda::address(open, stream),
                })
                .collect();
            let stack = |output: usize, input: usize| {
                let blocks = c.heads * output * input / 32;
                HeadStack::upload(
                    stream,
                    &stretch_of_blocks.repeat(blocks.div_ceil(BLOCKS))[..blocks * 34],
                    c.heads,
                    output,
                    input,
                )
            };
            layers.push(Layer {
                k_b: stack(LATENT, NOPE)?,
                v_b: stack(VALUE, LATENT)?,
                sinks: Cuda::upload(stream, &rng.vec(c.heads, 1.0))?,
                kv_norm: Cuda::upload(stream, &vec![1.0f32; LATENT])?,
                tensors: Cuda::upload(stream, &rng.vec(IndexerWeights::ELEMENTS, 0.2))?,
                slots: Cuda::upload(stream, &slot_table(&slots))?,
            });
        }

        let table = Cuda::upload(stream, pass.table())?;
        let at: Vec<i32> = pass
            .table()
            .as_chunks::<4>()
            .0
            .iter()
            .flat_map(|r| [r[0]; 3])
            .collect();
        let at = Cuda::upload(stream, &at)?;
        let mut sparse_turns = Cuda::alloc_zeros::<f32>(stream, c.rows * ROPE)?;
        let mut window_turns = Cuda::alloc_zeros::<f32>(stream, c.rows * ROPE)?;
        k.turns(stream, &at, &mut sparse_turns, &mut window_turns, c.rows)?;
        if let Some(real) = c.real {
            sparse_turns = Cuda::upload(stream, first(&real.turns, c.rows * ROPE)?)?;
        }
        let q = Cuda::upload(stream, &rng.vec(c.rows * c.heads * QUERY, 4.0))?;
        let kv = Cuda::upload(stream, &rng.vec(c.rows * ROW, 1.0))?;
        let (queries, weights) = match c.real {
            Some(real) => (
                real.queries(c.rows)?.to_vec(),
                first(&real.weights, c.rows * INDEX_HEADS)?.to_vec(),
            ),
            None => (
                alike(&mut rng, c.rows, c.alike),
                vec![0.5f32; c.rows * INDEX_HEADS],
            ),
        };
        Ok(Self {
            ring,
            format: c.format,
            sparse: c.sparse,
            layers,
            table,
            sparse_turns,
            window_turns,
            q,
            kv,
            keys: Cuda::upload(stream, &rng.vec(c.rows * INDEX_DIM, 1.0))?,
            queries: Cuda::upload(stream, &queries)?,
            weights: Cuda::upload(stream, &weights)?,
            pass,
            _held: held,
        })
    }

    pub fn outputs(&self, stream: &Arc<CudaStream>, c: &Case) -> Result<Outputs, Failure> {
        let limits = Hy4Limits {
            rows: c.rows,
            heads: c.heads,
            slice: Hy4Limits::SLICE,
            positions: c.context,
            score_bytes: Hy4Limits::SCORE_BYTES,
        };
        let scores = (limits.score_bytes / 4).max((c.context / POOL).next_multiple_of(8));
        Ok(Outputs {
            scratch: Hy4Scratch::new(stream, limits)?,
            scores: Cuda::alloc_zeros(stream, scores)?,
            out: {
                let len = c.rows * c.heads * VALUE;
                let half = c.gated && c.rows > NARROW_ROWS;
                Written {
                    full: (!half)
                        .then(|| Cuda::alloc_zeros(stream, len))
                        .transpose()?,
                    half: half.then(|| Cuda::alloc_zeros(stream, len)).transpose()?,
                    gate: c
                        .gated
                        .then(|| Cuda::alloc_zeros(stream, len))
                        .transpose()?,
                }
            },
        })
    }

    pub fn view(&self) -> PassView<'_> {
        PassView::new(
            &self.pass,
            &self.table,
            &self.sparse_turns,
            &self.window_turns,
        )
    }

    pub fn caches(&self, stream: &Arc<CudaStream>, layer: usize) -> LayerCaches {
        LayerCaches {
            slots: Cuda::address(&self.layers[layer].slots, stream),
            format: self.format,
            ring: self.ring,
        }
    }

    pub fn weights(&self, layer: usize) -> LayerWeights<'_> {
        let l = &self.layers[layer];
        LayerWeights {
            k_b: &l.k_b,
            v_b: &l.v_b,
            sinks: &l.sinks,
            kv_norm: &l.kv_norm,
            eps: 1e-5,
        }
    }

    pub fn indexer(&self, layer: usize) -> (IndexerWeights<'_>, IndexerInputs<'_>) {
        (
            IndexerWeights {
                tensors: &self.layers[layer].tensors,
                eps: 1e-5,
            },
            IndexerInputs {
                keys: &self.keys,
                queries: &self.queries,
                weights: &self.weights,
                among: None,
            },
        )
    }

    /// A layer as a forward runs it.
    pub fn layer(
        &self,
        stream: &Arc<CudaStream>,
        k: &Hy4Kernels,
        layer: usize,
        to: &mut Outputs,
    ) -> Result<(), Hy4Error> {
        let (view, caches, w) = (self.view(), self.caches(stream, layer), self.weights(layer));
        let (q, kv, scratch, out) = (&self.q, &self.kv, &mut to.scratch, to.out.to());
        if self.sparse {
            let (ix, x) = self.indexer(layer);
            k.sparse_layer(stream, &view, &caches, &w, &ix, q, kv, &x, scratch, out)
        } else {
            k.window_layer(stream, &view, &caches, &w, q, kv, scratch, out)
        }
    }
}
