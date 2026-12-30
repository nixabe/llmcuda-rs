//! Times a layer of routed experts in low-bit formats (`moe_low`) at the
//! two shapes it was written for, and a card's half of either, against the
//! time the card takes to stream the same weight bytes.
//!
//! ```sh
//! CUDA_VISIBLE_DEVICES=2 cargo run --release -p llmcuda-cuda --bin bench_moe_low
//! ```
//!
//! `LLMCUDA_BENCH_TOKENS=1,3` picks widths, `LLMCUDA_BENCH_SHAPE=hy`, `hy2`
//! (half of each expert's width, as one of two cards holds), `nemo` or
//! `nemo2` a shape, `LLMCUDA_BENCH_FORMATS=IQ2_S,IQ3_XXS,IQ3_S` one layer's formats
//! (gate, up, down; the squared ReLU has no use for the first).
//!
//! Rows pick their experts apart from one another, so that they share few.
//! `LLMCUDA_BENCH_SHARE=1.0,0.7` instead has the distinct experts of a pass
//! be those parts of its picks, and `LLMCUDA_BENCH_PICKS` names a file of a
//! router's own: a line the experts of a row, rows that followed one
//! another on lines that do, and an empty line where they did not.
//!
//! The weights are random bytes, which are weights in these formats, over
//! every one of the 512 experts; the codebook indices are therefore spread
//! as evenly as they can be. Consecutive forwards take different experts
//! and overflow the L2 many times over, as a model's layers do. A time is
//! CUDA events around a run of forwards on one stream, divided by their
//! number, so launches overlap their predecessors as they do in a step. The
//! number after the width is its passes' distinct experts over their picks.

use std::process::ExitCode;
use std::sync::Arc;
use std::time::Instant;

use cudarc::driver::{CudaContext, CudaSlice, CudaStream};
use llmcuda_backend::{Backend, EventKind, KernelLaunch, LaunchDims, PushArg};
use llmcuda_cuda::Cuda;
use llmcuda_cuda::kernels::moe_low::{
    LowActivation, LowExperts, LowFormat, LowFormats, LowMatrix, LowShape, LowStacks,
};
use tracing::{error, info, warn};

type Error = Box<dyn std::error::Error>;

const STREAM_SRC: &str = r#"
extern "C" __global__ void stream_read(
    const uint4* __restrict__ src, long long n, float* __restrict__ sink
) {
    unsigned acc = 0u;
    const long long stride = (long long)gridDim.x * blockDim.x;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        const uint4 v = src[i];
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    // Never true, and ptxas cannot prove it.
    if (acc == 0xdeadbeefu && blockIdx.x == 0xffffffu) sink[0] = (float)acc;
}
"#;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
}

fn random_words(n: usize, seed: u64) -> Vec<u8> {
    let mut rng = Rng(seed);
    let mut out = vec![0u8; n];
    for chunk in out.chunks_mut(8) {
        let word = rng.next().to_le_bytes();
        chunk.copy_from_slice(&word[..chunk.len()]);
    }
    out
}

/// Milliseconds of `f` on `stream`, by events.
fn timed(
    ctx: &Arc<CudaContext>,
    stream: &Arc<CudaStream>,
    mut f: impl FnMut() -> Result<(), Error>,
) -> Result<f64, Error> {
    let from = Cuda::new_event(ctx, EventKind::Timing)?;
    let to = Cuda::new_event(ctx, EventKind::Timing)?;
    Cuda::synchronize(stream)?;
    Cuda::record_event(&from, stream)?;
    f()?;
    Cuda::record_event(&to, stream)?;
    Cuda::synchronize_event(&to)?;
    Ok(f64::from(Cuda::elapsed_ms(&from, &to)?))
}

/// Bytes a second the card streams, reading `buffer` end to end.
fn streaming(
    ctx: &Arc<CudaContext>,
    stream: &Arc<CudaStream>,
    buffer: &CudaSlice<u8>,
) -> Result<f64, Error> {
    let image = Cuda::compile(ctx, STREAM_SRC, "stream_read")?;
    let module = Cuda::load(ctx, &image)?;
    let kernel = Cuda::kernel(&module, "stream_read")?;
    let mut sink = Cuda::alloc_zeros::<f32>(stream, 1)?;
    let vectors = (buffer.len() / 16) as i64;
    let mut run = || {
        timed(ctx, stream, || {
            let mut launch = Cuda::launch(stream, &kernel);
            launch.arg(buffer).arg(&vectors).arg(&mut sink);
            // SAFETY: a grid-stride read of the buffer's whole vectors.
            unsafe { launch.launch(LaunchDims::linear(72 * 32, 256)) }?;
            Ok(())
        })
    };
    run()?;
    let mut best = f64::INFINITY;
    for _ in 0..5 {
        best = best.min(run()?);
    }
    Ok(vectors as f64 * 16.0 / (best * 1e-3))
}

struct Case {
    name: &'static str,
    shape: LowShape,
    activation: LowActivation,
    layers: Vec<LowFormats>,
}

fn cases() -> Result<Vec<Case>, Error> {
    use LowFormat::{Iq2S, Iq2Xxs, Iq3S, Iq3Xxs, Iq4Xs};
    let layer = |gate, up, down| LowFormats { gate, up, down };
    let hy = |name, intermediate| Case {
        name,
        shape: LowShape {
            hidden: 1536,
            intermediate,
            output: 1536,
            num_experts: 512,
            top_k: 16,
        },
        activation: LowActivation::SwigluClamp { limit: 10.0 },
        layers: vec![
            layer(Some(Iq2Xxs), Iq2Xxs, Iq3Xxs),
            layer(Some(Iq2S), Iq2S, Iq3S),
            layer(Some(Iq3S), Iq3S, Iq4Xs),
            layer(Some(Iq4Xs), Iq4Xs, Iq4Xs),
        ],
    };
    let nemo = |name, intermediate| Case {
        name,
        shape: LowShape {
            hidden: 768,
            intermediate,
            output: 768,
            num_experts: 512,
            top_k: 10,
        },
        activation: LowActivation::ReluSquared,
        layers: vec![layer(None, Iq2Xxs, Iq3S), layer(None, Iq3S, Iq3S)],
    };
    let mut cases = vec![
        hy("hy", 1536),
        hy("hy2", 768),
        nemo("nemo", 4096),
        nemo("nemo2", 2048),
    ];
    if let Ok(name) = std::env::var("LLMCUDA_BENCH_SHAPE") {
        cases.retain(|c| c.name == name);
    }
    if let Ok(list) = std::env::var("LLMCUDA_BENCH_FORMATS") {
        let formats: Option<Vec<_>> = list.split(',').map(LowFormat::of_ggml_name).collect();
        let Some(&[gate, up, down]) = formats.as_deref() else {
            return Err(format!("`{list}` is not three formats").into());
        };
        for case in &mut cases {
            let gated = case.activation != LowActivation::ReluSquared;
            case.layers = vec![layer(gated.then_some(gate), up, down)];
        }
    }
    Ok(cases)
}

/// Where a pass's experts come from.
enum Picks {
    /// Each row's uniform over all of them, whatever the others took.
    Apart,
    /// The distinct ones of a pass this part of its picks.
    Share(f64),
    /// Rows a router picked, in runs that followed one another.
    Runs(Vec<Vec<Vec<i32>>>),
}

impl Picks {
    fn from_env(top_k: usize) -> Result<Vec<Self>, Error> {
        if let Ok(path) = std::env::var("LLMCUDA_BENCH_PICKS") {
            let text = std::fs::read_to_string(&path)?;
            let runs = text.split("\n\n").map(|run| {
                let rows = run.lines().filter(|l| !l.is_empty()).map(|line| {
                    let row = line.split_whitespace().map(str::parse::<i32>);
                    let row: Vec<i32> = row
                        .collect::<Result<_, _>>()
                        .map_err(|e| format!("{path}: `{line}`: {e}"))?;
                    if row.len() != top_k {
                        return Err(format!("{path}: `{line}` is not {top_k} experts"));
                    }
                    Ok(row)
                });
                rows.collect::<Result<Vec<_>, String>>()
            });
            return Ok(vec![Self::Runs(runs.collect::<Result<_, _>>()?)]);
        }
        match std::env::var("LLMCUDA_BENCH_SHARE") {
            Ok(list) => list
                .split(',')
                .map(|share| Ok(Self::Share(share.parse()?)))
                .collect(),
            Err(_) => Ok(vec![Self::Apart]),
        }
    }

    /// The experts of the `nth` pass of `tokens` rows.
    fn pass(&self, shape: &LowShape, tokens: usize, nth: u64) -> Result<Vec<i32>, Error> {
        let k = shape.top_k;
        let mut rng = Rng(100 + nth);
        let mut below = |n: usize| (rng.next() >> 32) as usize % n;
        match self {
            Self::Apart => {
                let mut ids: Vec<i32> = Vec::with_capacity(tokens * k);
                for _ in 0..tokens {
                    let row = ids.len();
                    while ids.len() < row + k {
                        let e = below(shape.num_experts) as i32;
                        if !ids[row..].contains(&e) {
                            ids.push(e);
                        }
                    }
                }
                Ok(ids)
            }
            Self::Share(share) => {
                let distinct = (share * (tokens * k) as f64).round() as usize;
                let distinct = distinct.max(k);
                if distinct > shape.num_experts.min(tokens * k) {
                    return Err(format!("no {distinct} experts in {tokens} rows").into());
                }
                let mut all: Vec<i32> = (0..shape.num_experts as i32).collect();
                for i in 0..distinct {
                    let j = i + below(all.len() - i);
                    all.swap(i, j);
                }
                let mut ids = Vec::with_capacity(tokens * k);
                for t in 0..tokens {
                    // Each expert has a row, and what a row still wants are
                    // others' at random; then in no order.
                    let mut row: Vec<i32> = all[..distinct]
                        .iter()
                        .skip(t)
                        .step_by(tokens)
                        .copied()
                        .collect();
                    while row.len() < k {
                        let e = all[below(distinct)];
                        if !row.contains(&e) {
                            row.push(e);
                        }
                    }
                    for i in (1..k).rev() {
                        row.swap(i, below(i + 1));
                    }
                    ids.extend(row);
                }
                Ok(ids)
            }
            Self::Runs(runs) => {
                let run = &runs[nth as usize % runs.len()];
                let starts = (run.len() + 1).saturating_sub(tokens);
                if starts == 0 {
                    return Err(format!("no {tokens} rows in a run").into());
                }
                let from = below(starts);
                Ok(run[from..from + tokens].concat())
            }
        }
    }
}

fn run() -> Result<(), Error> {
    let widths: Vec<usize> = std::env::var("LLMCUDA_BENCH_TOKENS")
        .map_or(Ok(vec![1, 3, 512, 2048]), |list| {
            list.split(',').map(str::parse).collect()
        })?;
    let ctx = Cuda::open(0)?;
    let stream = Cuda::default_stream(&ctx);
    let mut rate = None;
    for case in cases()? {
        let s = case.shape;
        let experts = LowExperts::new(&ctx, &stream, s, case.activation, &case.layers)?;
        let widest = *widths.iter().max().ok_or("no widths")?;
        let mut buffers = experts.buffers(&stream, widest)?;
        info!(
            "{}: {s:?}, {:.0} MiB of buffers at {widest} tokens",
            case.name,
            buffers.bytes() as f64 / (1 << 20) as f64
        );
        for &formats in &case.layers {
            let bytes = |m, f| s.layout(m, f, s.intermediate, 0).device_expert_bytes();
            let put = |m, f, seed| -> Result<_, Error> {
                let words = random_words(bytes(m, f) * s.num_experts, seed);
                Ok(Cuda::upload(&stream, &words)?)
            };
            let gate = match formats.gate {
                Some(f) => Some(put(LowMatrix::Gate, f, 1)?),
                None => None,
            };
            let up = put(LowMatrix::Up, formats.up, 2)?;
            let down = put(LowMatrix::Down, formats.down, 3)?;
            let rate = match rate {
                Some(rate) => rate,
                None => *rate.insert(streaming(&ctx, &stream, &up)?),
            };
            let stacks = LowStacks {
                formats,
                gate: gate.as_ref(),
                up: &up,
                down: &down,
            };
            let expert = formats.gate.map_or(0, |f| bytes(LowMatrix::Gate, f))
                + bytes(LowMatrix::Up, formats.up)
                + bytes(LowMatrix::Down, formats.down);
            let picks = Picks::from_env(s.top_k)?;
            for (&tokens, picks) in widths
                .iter()
                .flat_map(|t| picks.iter().map(move |p| (t, p)))
            {
                let mut rng = Rng(9);
                let x: Vec<f32> = (0..tokens * s.hidden)
                    .map(|_| 2.0 * rng.unit() - 1.0)
                    .collect();
                let x = Cuda::upload(&stream, &x)?;
                let mut out = Cuda::alloc_zeros::<f32>(&stream, tokens * s.output)?;
                let routes = (0..if tokens <= 16 { 24 } else { 8 })
                    .map(|i| {
                        let ids = picks.pass(&s, tokens, i)?;
                        let weights: Vec<f32> = ids.iter().map(|_| rng.unit() / 8.0).collect();
                        let mut distinct = ids.clone();
                        distinct.sort_unstable();
                        distinct.dedup();
                        Ok((
                            Cuda::upload(&stream, &ids)?,
                            Cuda::upload(&stream, &weights)?,
                            distinct.len(),
                        ))
                    })
                    .collect::<Result<Vec<_>, Error>>()?;
                let distinct = routes.iter().map(|r| r.2).sum::<usize>();
                let read = distinct * expert / routes.len();
                let share = distinct as f64 / (routes.len() * tokens * s.top_k) as f64;
                // About a tenth of a second a sample.
                let rounds = if tokens <= 16 { 24 } else { 1 };
                let mut sample = || {
                    let ms = timed(&ctx, &stream, || {
                        for _ in 0..rounds {
                            for (ids, weights, _) in &routes {
                                experts.forward(
                                    &stream,
                                    &mut buffers,
                                    &x,
                                    ids,
                                    weights,
                                    &stacks,
                                    &mut out,
                                    tokens,
                                )?;
                            }
                        }
                        Ok(())
                    })?;
                    Ok::<f64, Error>(ms * 1e3 / (rounds * routes.len()) as f64)
                };
                // The card's clocks take most of a second of work to rise, and
                // a quarter of the time hangs on them.
                let warm = Instant::now();
                while warm.elapsed().as_millis() < 700 {
                    sample()?;
                }
                let mut us = (0..5).map(|_| sample()).collect::<Result<Vec<_>, _>>()?;
                us.sort_by(f64::total_cmp);
                let floor = read as f64 / rate * 1e6;
                let macs = tokens
                    * s.top_k
                    * s.intermediate
                    * (s.hidden * if formats.gate.is_some() { 2 } else { 1 } + s.output);
                info!(
                    "{:<4} {:>7}/{:>7}/{:>7} T={tokens:<4} {share:.2} {:>9.1} us ({:.1}-{:.1}), {:>6.1} MB \
                     streams in {floor:>7.1} us at {:.0} GB/s: {:>5.1}% of it, {:>5.2} TMAC/s",
                    case.name,
                    formats.gate.map_or("-", LowFormat::name),
                    formats.up.name(),
                    formats.down.name(),
                    us[2],
                    us[0],
                    us[4],
                    read as f64 / 1e6,
                    rate / 1e9,
                    100.0 * floor / us[2],
                    macs as f64 / us[2] / 1e6,
                );
            }
        }
    }
    Ok(())
}

fn main() -> ExitCode {
    llmcuda_log::init_from_args();
    if !Cuda::available() {
        warn!("SKIPPED: no CUDA driver on this host");
        return ExitCode::SUCCESS;
    }
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            error!("{e}");
            ExitCode::FAILURE
        }
    }
}
