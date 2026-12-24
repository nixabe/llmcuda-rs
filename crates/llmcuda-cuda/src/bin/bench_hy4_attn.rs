//! Hy4.1-flash attention alone, a layer at a time and a launch at a time.
//!
//! ```sh
//! CUDA_VISIBLE_DEVICES=1 cargo run --release -p llmcuda-cuda --bin bench_hy4_attn \
//!     [layers=window,sparse] [rows=1,3,512,2048] [context=2048,32768,262144,1048576] \
//!     [cache=half,q8] [heads=0] [alike=0.8] [rounds=9]
//! ```
//!
//! Device time of every launch group by timing events, the median of the
//! rounds, over synthetic caches of the real shapes: `append` the cache rows,
//! `pools` the indexer's update, `select` its scores and picks, `absorb` `k_b`,
//! `attend` the read, `expand` `v_b`. Three rows are three sequences, any
//! other count one. `alike` is the share of an indexer query that a pass's
//! rows have in common, and so how much of what they pick is the same pools:
//! at zero no two rows agree on anything, which text does not do.
//!
//! The rates beside `attend` count each row's own reads: its products
//! (heads x keys x (576 + 512)) and its bytes (keys x a cache row), and
//! beside `select` the indexer's products (rows x pools x 16 x 128).

use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream};
use llmcuda_backend::{Backend, Element, EventKind};
use llmcuda_cuda::Cuda;
use llmcuda_cuda::kernels::hy4::{
    HeadStack, Hy4Kernels, Hy4Limits, Hy4Scratch, INDEX_DIM, INDEX_HEADS, IndexerInputs,
    IndexerWeights, LATENT, LayerCaches, LayerWeights, NOPE, OPEN_RING_BYTES, PICKS, POOL, Pass,
    PassView, QUERY, ROPE, ROW, Reads, RowFormat, Segment, Slot, VALUE, WINDOW, pool_key_bytes,
    slot_table, window_ring,
};
use tracing::info;

type Failure = Box<dyn std::error::Error>;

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

/// The bench's arguments, `name=a,b,c`.
struct Args(Vec<String>);

impl Args {
    fn list(&self, name: &str, default: &str) -> Vec<String> {
        let given = self
            .0
            .iter()
            .find_map(|a| a.strip_prefix(name)?.strip_prefix('='));
        given
            .unwrap_or(default)
            .split(',')
            .map(Into::into)
            .collect()
    }

    fn numbers(&self, name: &str, default: &str) -> Result<Vec<usize>, Failure> {
        let list = self.list(name, default);
        Ok(list.iter().map(|v| v.parse()).collect::<Result<_, _>>()?)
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

struct Case {
    sparse: bool,
    rows: usize,
    context: usize,
    format: RowFormat,
    heads: usize,
    alike: f32,
    rounds: usize,
}

const STAGES: [&str; 6] = ["append", "pools", "select", "absorb", "attend", "expand"];

/// Median microseconds of each of [`STAGES`].
fn measure(stream: &Arc<CudaStream>, k: &Hy4Kernels, c: &Case) -> Result<[f64; 6], Failure> {
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let sequences = if c.rows == 3 { 3 } else { 1 };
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

    // Caches: a stretch of random rows, over and over. A q8_0 cache is given
    // random codes and one scale.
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
    let pool_block = halves(&rng.vec(
        if c.sparse {
            pool_key_bytes(positions) / 2
        } else {
            1
        },
        1.5,
    ));
    let (mut latent, mut pools, mut open) = (Vec::new(), Vec::new(), Vec::new());
    for _ in 0..sequences {
        latent.push(tiled(stream, &latent_block, c.format.bytes(positions))?);
        let keys = if c.sparse {
            pool_key_bytes(positions) / 2
        } else {
            1
        };
        pools.push(tiled(stream, &pool_block, keys)?);
        open.push(Cuda::alloc_zeros::<f32>(stream, OPEN_RING_BYTES / 4)?);
    }
    let slots: Vec<Slot> = (0..sequences)
        .map(|s| Slot {
            latent: Cuda::address(&latent[s], stream),
            pools: Cuda::address(&pools[s], stream),
            open: Cuda::address(&open[s], stream),
        })
        .collect();
    let slots = Cuda::upload(stream, &slot_table(&slots))?;
    let caches = LayerCaches {
        slots: Cuda::address(&slots, stream),
        format: c.format,
        ring,
    };

    let stack = |rng: &mut Rng, output: usize, input: usize| {
        let mut bytes = Vec::with_capacity(c.heads * output * input / 32 * 34);
        for _ in 0..c.heads * output * input / 32 {
            bytes.extend(half::f16::from_f32(0.0005).to_bits().to_le_bytes());
            bytes.extend((0..32).map(|_| (rng.unit() * 127.0) as i8 as u8));
        }
        HeadStack::upload(stream, &bytes, c.heads, output, input)
    };
    let (k_b, v_b) = (
        stack(&mut rng, LATENT, NOPE)?,
        stack(&mut rng, VALUE, LATENT)?,
    );
    let sinks = Cuda::upload(stream, &rng.vec(c.heads, 1.0))?;
    let kv_norm = Cuda::upload(stream, &vec![1.0f32; LATENT])?;
    let w = LayerWeights {
        k_b: &k_b,
        v_b: &v_b,
        sinks: &sinks,
        kv_norm: &kv_norm,
        eps: 1e-5,
    };
    let tensors = Cuda::upload(stream, &rng.vec(IndexerWeights::ELEMENTS, 0.2))?;
    let ix = IndexerWeights {
        tensors: &tensors,
        eps: 1e-5,
    };

    let table = Cuda::upload(stream, pass.table())?;
    let at: Vec<i32> = pass
        .table()
        .as_chunks::<4>()
        .0
        .iter()
        .flat_map(|r| [r[0]; 3])
        .collect();
    let mut sparse_turns = Cuda::alloc_zeros::<f32>(stream, c.rows * ROPE)?;
    let mut window_turns = Cuda::alloc_zeros::<f32>(stream, c.rows * ROPE)?;
    let at = Cuda::upload(stream, &at)?;
    k.turns(stream, &at, &mut sparse_turns, &mut window_turns, c.rows)?;
    let q = Cuda::upload(stream, &rng.vec(c.rows * c.heads * QUERY, 4.0))?;
    let kv = Cuda::upload(stream, &rng.vec(c.rows * ROW, 1.0))?;
    let shared = rng.vec(INDEX_HEADS * INDEX_DIM, c.alike);
    let queries: Vec<f32> = (0..c.rows)
        .flat_map(|_| {
            let own = rng.vec(INDEX_HEADS * INDEX_DIM, 1.0 - c.alike);
            own.iter()
                .zip(&shared)
                .map(|(a, b)| a + b)
                .collect::<Vec<_>>()
        })
        .collect();
    let keys = Cuda::upload(stream, &rng.vec(c.rows * INDEX_DIM, 1.0))?;
    let queries = Cuda::upload(stream, &queries)?;
    let weights = Cuda::upload(stream, &vec![0.5f32; c.rows * INDEX_HEADS])?;
    let x = IndexerInputs {
        keys: &keys,
        queries: &queries,
        weights: &weights,
    };
    let view = PassView::new(&pass, &table, &sparse_turns, &window_turns);
    let limits = Hy4Limits {
        rows: c.rows,
        heads: c.heads,
        slice: Hy4Limits::SLICE,
        positions: c.context,
        score_bytes: Hy4Limits::SCORE_BYTES,
    };
    let mut scratch = Hy4Scratch::new(stream, limits)?;
    let mut scores = Cuda::alloc_zeros::<f32>(
        stream,
        (limits.score_bytes / 4).max((c.context / POOL).next_multiple_of(8)),
    )?;
    let mut out = Cuda::alloc_zeros::<f32>(stream, c.rows * c.heads * VALUE)?;
    let turns = if c.sparse {
        &sparse_turns
    } else {
        &window_turns
    };

    let device = Cuda::stream_device(stream).clone();
    let event = || Cuda::new_event(&device, EventKind::Timing);
    let mut times: [Vec<f64>; 6] = Default::default();
    for round in 0..c.rounds + 2 {
        let mut spans = Vec::new();
        let mut span = |stage: usize, run: &mut dyn FnMut() -> Result<(), Failure>| {
            let (from, to) = (event()?, event()?);
            Cuda::record_event(&from, stream)?;
            run()?;
            Cuda::record_event(&to, stream)?;
            spans.push((stage, from, to));
            Ok::<(), Failure>(())
        };
        span(0, &mut || {
            Ok(k.append(stream, &view, turns, &caches, &kv, &kv_norm, 1e-5)?)
        })?;
        if c.sparse {
            span(1, &mut || {
                Ok(k.update_pools(stream, &view, &caches, &ix, &keys)?)
            })?;
            span(2, &mut || {
                Ok(k.select(stream, &view, &caches, &x, &mut scores, &mut scratch.picks)?)
            })?;
        }
        let window = if c.sparse { 0 } else { WINDOW };
        let reads = Reads { window, turns };
        for from in (0..c.rows).step_by(limits.slice) {
            let run = from..c.rows.min(from + limits.slice);
            span(3, &mut || {
                Ok(k.absorb(stream, &w, &q, &mut scratch, run.clone())?)
            })?;
            span(4, &mut || {
                let run = run.clone();
                Ok(k.attend(stream, &view, &reads, &caches, &w, &q, &mut scratch, run)?)
            })?;
            span(5, &mut || {
                Ok(k.expand(stream, &w, &scratch, &mut out, run.clone())?)
            })?;
        }
        Cuda::synchronize(stream)?;
        let mut sums = [0.0f64; 6];
        for (stage, from, to) in &spans {
            sums[*stage] += f64::from(Cuda::elapsed_ms(from, to)?) * 1e3;
        }
        if round >= 2 {
            for (times, sum) in times.iter_mut().zip(sums) {
                times.push(sum);
            }
        }
    }
    Ok(times.map(|mut t| {
        t.sort_by(f64::total_cmp);
        t[t.len() / 2]
    }))
}

fn main() -> Result<(), Failure> {
    let args = Args(llmcuda_log::init_from_args());
    let ctx = Cuda::open(0)?;
    let stream = Cuda::default_stream(&ctx);
    let kernels = Hy4Kernels::new(&ctx)?;
    let heads = args.numbers("heads", "0")?[0];
    let alike: f32 = args.list("alike", "0.8")[0].parse()?;
    let rounds = args.numbers("rounds", "9")?[0];
    let stages = STAGES.map(|s| format!("{s:>9}")).concat();
    info!("layer  cache    rows  context{stages}      us  |  attend T/s  GB/s  select T/s");
    for layer in args.list("layers", "window,sparse") {
        for format in args.list("cache", "half") {
            for context in args.numbers("context", "2048,32768,262144,1048576")? {
                for rows in args.numbers("rows", "1,3,512,2048")? {
                    let sparse = layer == "sparse";
                    if !sparse && context > 32_768 {
                        continue;
                    }
                    let case = Case {
                        sparse,
                        rows,
                        context,
                        format: match format.as_str() {
                            "q8" => RowFormat::Q8_0,
                            _ => RowFormat::Half,
                        },
                        heads: match (heads, sparse) {
                            (0, true) => 32,
                            (0, false) => 64,
                            (n, _) => n,
                        },
                        alike,
                        rounds,
                    };
                    let t = measure(&stream, &kernels, &case)?;
                    let budget = if sparse { (PICKS + 1) * POOL } else { WINDOW };
                    let keys = (rows * context.min(budget)) as f64;
                    let products = keys * case.heads as f64 * (ROW + LATENT) as f64;
                    let bytes = keys * case.format.bytes(POOL) as f64 / POOL as f64;
                    let scored = rows as f64 * (context / POOL) as f64 * 2_048.0;
                    let cells = t.map(|t| format!("{t:>9.1}")).concat();
                    info!(
                        "{layer:<6} {format:<5} {rows:>7} {context:>8}{cells}{:>8.0}  |  {:>10.1} {:>5.0} {:>11.1}",
                        t.iter().sum::<f64>(),
                        products / t[4] * 1e-6,
                        bytes / t[4] * 1e-3,
                        if t[2] > 0.5 {
                            scored / t[2] * 1e-6
                        } else {
                            0.0
                        },
                    );
                }
            }
        }
    }
    Ok(())
}
