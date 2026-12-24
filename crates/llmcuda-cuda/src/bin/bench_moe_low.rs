//! Times a layer of routed experts in low-bit formats (`moe_low`) at the
//! two shapes it was written for, against the time the card takes to stream
//! the same weight bytes.
//!
//! ```sh
//! CUDA_VISIBLE_DEVICES=2 cargo run --release -p llmcuda-cuda --bin bench_moe_low
//! ```
//!
//! `LLMCUDA_BENCH_TOKENS=1,3` picks widths, `LLMCUDA_BENCH_SHAPE=hy` or
//! `nemo` a shape, `LLMCUDA_BENCH_FORMATS=IQ2_S,IQ3_XXS,IQ3_S` one layer's
//! formats (gate, up, down; the squared ReLU has no use for the first).
//!
//! The weights are random bytes, which are weights in these formats, over
//! every one of the 512 experts; the codebook indices are therefore spread
//! as evenly as they can be. Consecutive forwards take different experts
//! and overflow the L2 many times over, as a model's layers do. A time is
//! CUDA events around a run of forwards on one stream, divided by their
//! number, so launches overlap their predecessors as they do in a step.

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
    let mut cases = vec![
        Case {
            name: "hy",
            shape: LowShape {
                hidden: 1536,
                intermediate: 1536,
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
        },
        Case {
            name: "nemo",
            shape: LowShape {
                hidden: 768,
                intermediate: 4096,
                output: 768,
                num_experts: 512,
                top_k: 10,
            },
            activation: LowActivation::ReluSquared,
            layers: vec![layer(None, Iq2Xxs, Iq3S), layer(None, Iq3S, Iq3S)],
        },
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

/// Rows of distinct experts, uniform over all of them.
fn route(shape: &LowShape, tokens: usize, seed: u64) -> (Vec<i32>, Vec<f32>) {
    let mut rng = Rng(seed);
    let mut ids: Vec<i32> = Vec::with_capacity(tokens * shape.top_k);
    for _ in 0..tokens {
        let row = ids.len();
        while ids.len() < row + shape.top_k {
            let e = (rng.next() >> 32) as i32 & i32::MAX;
            let e = e % shape.num_experts as i32;
            if !ids[row..].contains(&e) {
                ids.push(e);
            }
        }
    }
    let weights = ids.iter().map(|_| rng.unit() / 8.0).collect();
    (ids, weights)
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
            for &tokens in &widths {
                let mut rng = Rng(9);
                let x: Vec<f32> = (0..tokens * s.hidden)
                    .map(|_| 2.0 * rng.unit() - 1.0)
                    .collect();
                let x = Cuda::upload(&stream, &x)?;
                let mut out = Cuda::alloc_zeros::<f32>(&stream, tokens * s.output)?;
                let routes = (0..8)
                    .map(|i| {
                        let (ids, weights) = route(&s, tokens, 100 + i);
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
                let read = routes.iter().map(|r| r.2).sum::<usize>() * expert / routes.len();
                // About a tenth of a second a sample.
                let rounds = if tokens <= 16 { 64 } else { 1 };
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
                    "{:<4} {:>7}/{:>7}/{:>7} T={tokens:<4} {:>9.1} us ({:.1}-{:.1}), {:>6.1} MB \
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
