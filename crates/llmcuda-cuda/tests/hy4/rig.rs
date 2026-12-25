//! A device, a sequence's random projections, and its caches at one layer.

use std::sync::{Arc, PoisonError, RwLock, RwLockReadGuard, RwLockWriteGuard};

use cudarc::driver::{CudaContext, CudaSlice, CudaStream};
use llmcuda_backend::Backend;
use llmcuda_cuda::device::{DeviceInfo, driver_available};
use llmcuda_cuda::kernels::hy4::{
    AttentionOutput, HeadStack, Hy4Kernels, Hy4Limits, Hy4Scratch, IndexerInputs, IndexerWeights,
    LayerCaches, LayerWeights, OPEN_RING_BYTES, Pass, PassView, RowFormat, Segment, Slot, WINDOW,
    pool_key_bytes, slot_table, window_starts,
};
use llmcuda_cuda::{Cuda, Rank};
use llmcuda_kernels::hy4 as reference;
use llmcuda_kernels::hy4::{INDEX_DIM, INDEX_HEADS, KEY, LATENT, NOPE, POOL, QUERY, VALUE};
use llmcuda_kernels::mrope::MropePos;
use llmcuda_kernels::quant::{dequantize_row_q8_0, quantize_q8_0};
use llmcuda_kernels::rng::Xorshift64Star;

pub const EPS: f32 = 1e-5;

pub struct Rig {
    pub stream: Arc<CudaStream>,
    pub kernels: Hy4Kernels,
    /// `None` for a rank's: the test that made the ranks has [`alone`].
    _beside: Option<RwLockReadGuard<'static, ()>>,
}

/// Read by every test with a rig, and written by one whose ranks may share a
/// card.
static CARD: RwLock<()> = RwLock::new(());

/// The card for one test by itself, for one whose ranks may share it. Another
/// that loaded its kernels while one rank waits for the other would keep both
/// from ever going on ([`llmcuda_cuda::comm`] says how), until the one gives
/// up, two minutes later, with nothing written.
///
/// The ranks must not load any then either: they do before they meet.
pub fn alone() -> RwLockWriteGuard<'static, ()> {
    CARD.write().unwrap_or_else(PoisonError::into_inner)
}

/// A device and its kernels, or a reported skip.
pub fn rig() -> Option<Rig> {
    if !driver_available() {
        println!("SKIPPED: no CUDA driver present");
        return None;
    }
    // Before anything is loaded.
    let beside = CARD.read().unwrap_or_else(PoisonError::into_inner);
    let ctx: Arc<CudaContext> = match Cuda::open(0) {
        Ok(c) => c,
        Err(e) => {
            println!("SKIPPED: could not create a context on device 0: {e}");
            return None;
        }
    };
    let info = DeviceInfo::from_context(0, &ctx).expect("device properties readable");
    if !info.is_supported() {
        println!("SKIPPED: device 0 is below the sm_75 minimum");
        return None;
    }
    let kernels = Hy4Kernels::new(&ctx).expect("the hy4 kernels compile");
    Some(Rig {
        stream: Cuda::default_stream(&ctx),
        kernels,
        _beside: Some(beside),
    })
}

impl Rig {
    /// A rank's, on its own thread.
    pub fn of(rank: &Rank) -> Self {
        Self {
            stream: Arc::clone(&rank.stream),
            kernels: Hy4Kernels::new(&rank.device).expect("the hy4 kernels compile"),
            _beside: None,
        }
    }

    pub fn up<T: llmcuda_backend::Element>(&self, x: &[T]) -> CudaSlice<T> {
        Cuda::upload(&self.stream, x).expect("upload")
    }

    /// Ranks that share a card share its context, and a copy to the host keeps
    /// every other call off that until the stream comes to it. The rank this
    /// one waits for could then never send, so the stream is waited for first,
    /// which keeps nobody off.
    pub fn down<T: llmcuda_backend::Element + Default>(&self, x: &CudaSlice<T>) -> Vec<T> {
        self.stream.synchronize().expect("idle");
        let mut out = vec![T::default(); x.len()];
        Cuda::copy_to_host(&self.stream, x, 0, &mut out).expect("read back");
        out
    }
}

/// `x` as Q8_0 bytes, and the values they stand for.
pub fn q8_0(x: &[f32]) -> (Vec<u8>, Vec<f32>) {
    let bytes: Vec<u8> = x
        .as_chunks::<32>()
        .0
        .iter()
        .flat_map(|block| quantize_q8_0(block).to_bytes())
        .collect();
    let values = dequantize_row_q8_0(&bytes).expect("whole blocks");
    (bytes, values)
}

/// A layer's weights on the host, `k_b` and `v_b` in Q8_0.
pub struct HostWeights {
    pub heads: usize,
    pub eps: f32,
    pub k_b: (Vec<u8>, Vec<f32>),
    pub v_b: (Vec<u8>, Vec<f32>),
    pub sinks: Vec<f32>,
    pub kv_norm: Vec<f32>,
    /// `IndexerWeights::tensors`.
    pub indexer: Vec<f32>,
}

impl HostWeights {
    pub fn random(rng: &mut Xorshift64Star, heads: usize) -> Self {
        let square = INDEX_DIM * INDEX_DIM;
        let indexer = [
            rng.vec_f32(INDEX_DIM, 0.5, 1.5),
            rng.vec_f32(2 * square, -0.2, 0.2),
            rng.vec_f32(POOL * INDEX_DIM, -0.5, 0.5),
            rng.vec_f32(INDEX_DIM, 0.5, 1.5),
        ];
        Self {
            heads,
            eps: EPS,
            k_b: q8_0(&rng.vec_f32(heads * LATENT * NOPE, -0.05, 0.05)),
            v_b: q8_0(&rng.vec_f32(heads * VALUE * LATENT, -0.08, 0.08)),
            sinks: rng.vec_f32(heads, -1.0, 6.0),
            kv_norm: rng.vec_f32(LATENT, 0.5, 1.5),
            indexer: indexer.concat(),
        }
    }

    pub fn indexer(&self) -> reference::Indexer<'_> {
        let square = INDEX_DIM * INDEX_DIM;
        let (k_norm, rest) = self.indexer.split_at(INDEX_DIM);
        let (value, rest) = rest.split_at(square);
        let (gate, rest) = rest.split_at(square);
        let (ape, comp_norm) = rest.split_at(POOL * INDEX_DIM);
        reference::Indexer {
            k_norm,
            value,
            gate,
            ape,
            comp_norm,
            eps: self.eps,
        }
    }

    pub fn layer(&self, sparse: bool) -> reference::LayerWeights<'_> {
        reference::LayerWeights {
            heads: self.heads,
            k_b: &self.k_b.1,
            v_b: &self.v_b.1,
            sinks: &self.sinks,
            kv_norm: &self.kv_norm,
            eps: self.eps,
            indexer: sparse.then(|| self.indexer()),
        }
    }
}

pub struct DeviceWeights {
    pub eps: f32,
    pub k_b: HeadStack,
    pub v_b: HeadStack,
    pub sinks: CudaSlice<f32>,
    pub kv_norm: CudaSlice<f32>,
    pub indexer: CudaSlice<f32>,
}

impl DeviceWeights {
    pub fn new(rig: &Rig, w: &HostWeights) -> Self {
        let stack = |bytes: &[u8], output, input| {
            HeadStack::upload(&rig.stream, bytes, w.heads, output, input).expect("a stack")
        };
        Self {
            eps: w.eps,
            k_b: stack(&w.k_b.0, LATENT, NOPE),
            v_b: stack(&w.v_b.0, VALUE, LATENT),
            sinks: rig.up(&w.sinks),
            kv_norm: rig.up(&w.kv_norm),
            indexer: rig.up(&w.indexer),
        }
    }

    pub fn layer(&self) -> LayerWeights<'_> {
        LayerWeights {
            k_b: &self.k_b,
            v_b: &self.v_b,
            sinks: &self.sinks,
            kv_norm: &self.kv_norm,
            eps: self.eps,
        }
    }

    pub fn indexer(&self) -> IndexerWeights<'_> {
        IndexerWeights {
            tensors: &self.indexer,
            eps: self.eps,
        }
    }
}

/// The projections' outputs for every position of a sequence.
#[derive(Clone)]
pub struct Inputs {
    pub heads: usize,
    pub positions: Vec<MropePos>,
    pub q: Vec<f32>,
    pub kv: Vec<f32>,
    pub index_k: Vec<f32>,
    pub index_q: Vec<f32>,
    pub index_w: Vec<f32>,
}

impl Inputs {
    /// `n` positions; past the 40th, an image of 6 by 7 where there is room
    /// for it, so that rotary positions and places in the sequence part.
    pub fn random(rng: &mut Xorshift64Star, heads: usize, n: usize, q: f32) -> Self {
        let image = llmcuda_kernels::mrope::ImageSpan {
            start: 40,
            grid_h: 6,
            grid_w: 7,
        };
        let spans: &[_] = if n >= 40 + image.len() { &[image] } else { &[] };
        Self {
            positions: llmcuda_kernels::mrope::assign_positions(n, spans).0,
            ..Self::text(rng, heads, n, q)
        }
    }

    /// `n` positions of text.
    pub fn text(rng: &mut Xorshift64Star, heads: usize, n: usize, q: f32) -> Self {
        Self {
            heads,
            positions: (0..n as u32).map(MropePos::text).collect(),
            q: rng.vec_f32(n * heads * QUERY, -q, q),
            kv: rng.vec_f32(n * KEY, -2.0, 2.0),
            index_k: rng.vec_f32(n * INDEX_DIM, -1.0, 1.0),
            index_q: rng.vec_f32(n * INDEX_HEADS * INDEX_DIM, -1.0, 1.0),
            index_w: rng.vec_f32(n * INDEX_HEADS, -0.3, 1.0),
        }
    }

    pub fn view(&self, n: usize) -> reference::LayerInputs<'_> {
        reference::LayerInputs {
            positions: &self.positions[..n],
            q: &self.q[..n * self.heads * QUERY],
            kv: &self.kv[..n * KEY],
            index_k: &self.index_k[..n * INDEX_DIM],
            index_q: &self.index_q[..n * INDEX_HEADS * INDEX_DIM],
            index_w: &self.index_w[..n * INDEX_HEADS],
        }
    }
}

/// Which rows of which inputs a pass takes: `(inputs, sequence, start,
/// rows)`.
pub type Take<'a> = (&'a Inputs, u32, usize, usize);

/// A pass's inputs on the device.
pub struct DevicePass {
    pub pass: Pass,
    pub table: CudaSlice<i32>,
    pub sparse_turns: CudaSlice<f32>,
    pub window_turns: CudaSlice<f32>,
    pub q: CudaSlice<f32>,
    pub kv: CudaSlice<f32>,
    pub index: [CudaSlice<f32>; 3],
    /// Where a window's start is not its length back, as past an image.
    pub window_from: Option<CudaSlice<i32>>,
}

impl DevicePass {
    pub fn new(rig: &Rig, takes: &[Take]) -> Self {
        let segments: Vec<Segment> = takes
            .iter()
            .map(|&(_, sequence, start, rows)| Segment {
                sequence,
                start: start as u32,
                rows: rows as u32,
            })
            .collect();
        let pass = Pass::new(&segments);
        let gather = |of: &dyn Fn(&Inputs) -> (&[f32], usize)| {
            let rows: Vec<f32> = takes
                .iter()
                .flat_map(|&(x, _, start, rows)| {
                    let (all, width) = of(x);
                    &all[start * width..(start + rows) * width]
                })
                .copied()
                .collect();
            rig.up(&rows)
        };
        let positions: Vec<i32> = takes
            .iter()
            .flat_map(|&(x, _, start, rows)| &x.positions[start..start + rows])
            .flat_map(|p| [p.t as i32, p.h as i32, p.w as i32])
            .collect();
        let window_from: Vec<i32> = takes
            .iter()
            .flat_map(|&(x, _, start, rows)| {
                let times: Vec<u32> = x.positions.iter().map(|p| p.t).collect();
                window_starts(&times, start, rows)
            })
            .collect();
        let plain = takes.iter().flat_map(|&(_, _, start, rows)| {
            (start..start + rows).map(|p| (p + 1).saturating_sub(WINDOW) as i32)
        });
        let plain = plain.eq(window_from.iter().copied());
        let rows = pass.rows();
        let turns = || Cuda::alloc_zeros::<f32>(&rig.stream, rows * 64).expect("turns");
        let (mut sparse_turns, mut window_turns) = (turns(), turns());
        rig.kernels
            .turns(
                &rig.stream,
                &rig.up(&positions),
                &mut sparse_turns,
                &mut window_turns,
                rows,
            )
            .expect("turns");
        Self {
            table: rig.up(pass.table()),
            window_from: (!plain).then(|| rig.up(&window_from)),
            pass,
            sparse_turns,
            window_turns,
            q: gather(&|x| (&x.q, x.heads * QUERY)),
            kv: gather(&|x| (&x.kv, KEY)),
            index: [
                gather(&|x| (&x.index_k, INDEX_DIM)),
                gather(&|x| (&x.index_q, INDEX_HEADS * INDEX_DIM)),
                gather(&|x| (&x.index_w, INDEX_HEADS)),
            ],
        }
    }

    pub fn view(&self) -> PassView<'_> {
        let turns = (&self.sparse_turns, &self.window_turns);
        let mut view = PassView::new(&self.pass, &self.table, turns.0, turns.1);
        view.window_from = self.window_from.as_ref();
        view
    }

    pub fn indexer(&self) -> IndexerInputs<'_> {
        IndexerInputs {
            keys: &self.index[0],
            queries: &self.index[1],
            weights: &self.index[2],
            among: None,
        }
    }
}

/// One layer on the device, with `sequences` sequences' caches.
pub struct Layer {
    pub sparse: bool,
    pub weights: DeviceWeights,
    pub format: RowFormat,
    pub ring: usize,
    pub latent: Vec<CudaSlice<u8>>,
    pub pools: Vec<CudaSlice<u16>>,
    _open: Vec<CudaSlice<f32>>,
    slots: CudaSlice<u64>,
    pub scratch: Hy4Scratch,
    heads: usize,
}

impl Layer {
    /// `ring` positions a sequence's latent cache wraps at, or zero for one
    /// of `positions`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        rig: &Rig,
        w: &HostWeights,
        sparse: bool,
        format: RowFormat,
        ring: usize,
        positions: usize,
        sequences: usize,
        limits: Hy4Limits,
    ) -> Self {
        // Every byte a kernel must not read is a NaN.
        let held = if ring > 0 { ring } else { positions };
        let latent: Vec<_> = (0..sequences)
            .map(|_| rig.up(&vec![0xffu8; format.bytes(held)]))
            .collect();
        let pools: Vec<_> = (0..sequences)
            .map(|_| rig.up(&vec![0xffffu16; (pool_key_bytes(positions) / 2).max(1)]))
            .collect();
        let open: Vec<_> = (0..sequences)
            .map(|_| rig.up(&vec![f32::NAN; OPEN_RING_BYTES / 4]))
            .collect();
        let slots: Vec<Slot> = (0..sequences)
            .map(|s| Slot {
                latent: Cuda::address(&latent[s], &rig.stream),
                pools: Cuda::address(&pools[s], &rig.stream),
                open: Cuda::address(&open[s], &rig.stream),
            })
            .collect();
        Self {
            sparse,
            weights: DeviceWeights::new(rig, w),
            format,
            ring,
            slots: rig.up(&slot_table(&slots)),
            latent,
            pools,
            _open: open,
            scratch: Hy4Scratch::new(&rig.stream, limits).expect("scratch"),
            heads: w.heads,
        }
    }

    pub fn caches(&self, rig: &Rig) -> LayerCaches {
        LayerCaches {
            slots: Cuda::address(&self.slots, &rig.stream),
            format: self.format,
            ring: self.ring,
        }
    }

    /// The layer over a pass: `[rows][heads * 256]`.
    pub fn run(&mut self, rig: &Rig, takes: &[Take]) -> Vec<f32> {
        let mut out = rig.up(&vec![f32::NAN; self.outputs(takes)]);
        self.run_to(rig, takes, &mut out);
        rig.down(&out)
    }

    /// Elements of a pass's output.
    pub fn outputs(&self, takes: &[Take]) -> usize {
        takes.iter().map(|t| t.3).sum::<usize>() * self.heads * VALUE
    }

    /// The layer over a pass, to `out`.
    pub fn run_to<'a>(&mut self, rig: &Rig, takes: &[Take], out: impl Into<AttentionOutput<'a>>) {
        let x = DevicePass::new(rig, takes);
        let caches = self.caches(rig);
        let (pass, w) = (x.view(), self.weights.layer());
        let (stream, scratch) = (&rig.stream, &mut self.scratch);
        if self.sparse {
            rig.kernels.sparse_layer(
                stream,
                &pass,
                &caches,
                &w,
                &self.weights.indexer(),
                &x.q,
                &x.kv,
                &x.indexer(),
                scratch,
                out,
            )
        } else {
            rig.kernels
                .window_layer(stream, &pass, &caches, &w, &x.q, &x.kv, scratch, out)
        }
        .expect("the layer runs");
    }

    /// Caches alone, as a pass whose output nobody reads would leave them.
    pub fn feed(&mut self, rig: &Rig, takes: &[Take]) {
        let x = DevicePass::new(rig, takes);
        let (pass, caches) = (x.view(), self.caches(rig));
        let turns = if self.sparse {
            &x.sparse_turns
        } else {
            &x.window_turns
        };
        let (stream, w) = (&rig.stream, &self.weights);
        rig.kernels
            .append(stream, &pass, turns, &caches, &x.kv, &w.kv_norm, w.eps)
            .expect("append");
        if self.sparse {
            rig.kernels
                .update_pools(stream, &pass, &caches, &w.indexer(), &x.index[0])
                .expect("pools");
        }
    }
}

/// Most positions a window layer's row of these inputs reads: an image of 42
/// tokens lies in seven of rotary time.
pub const REACH: usize = 512 + 42 - 7;

pub fn limits(rows: usize, heads: usize, positions: usize) -> Hy4Limits {
    Hy4Limits {
        rows,
        heads,
        slice: Hy4Limits::SLICE,
        positions,
        score_bytes: Hy4Limits::SCORE_BYTES,
    }
}
