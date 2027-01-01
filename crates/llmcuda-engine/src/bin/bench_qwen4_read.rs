//! What a `qwen4exp` decode step costs whose tokens are picked on the host, as
//! a sampled or constrained request's are: its rows of logits read into
//! ordinary memory, and into the page-locked row the server reads them into
//! ([`HostRow`]).
//!
//! `bench_qwen4_read <prompt.ids>`, the model's first shard from
//! `LLMCUDA_QWEN4_MODEL`. The prompt is a file of token ids between spaces;
//! every sequence starts at its own place in it, is run to the same depth by the
//! pieces the server would cut it into, and goes on with its own next token.
//!
//! * `LLMCUDA_BENCH_SEQS` (default `1,3`): sequences stepped together, by
//!   commas.
//! * `LLMCUDA_BENCH_DEPTH` (default 2048): positions before the first step.
//! * `LLMCUDA_BENCH_TOKENS` (default 300): steps, the ways to pick in turns,
//!   there and back. They are cut into `LLMCUDA_BENCH_ROUNDS` (default 4)
//!   stretches, and each way's median step is given for every one.
//!
//! A step is timed from its launch to its last token, with the copies of its
//! rows and the serving runtime's own [`TokenPicker::pick`] over each. The
//! sampler has a top-p of 0.95 and no top-k, which goes over a row several
//! times; the grammar is within the text of a tool call's argument, and the
//! likeliest token it allows is taken. Whatever is picked, the next step reads
//! the likeliest token of each row, so every way has the same text. Wall clock.

use std::sync::Arc;
use std::time::Instant;

use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_engine::models::qwen4exp::cuda::{EngramPlacement, Qwen4Model, Qwen4Pass, Qwen4State};
use llmcuda_engine::sampling::{HostRow, SamplingParams, TokenPicker};
use llmcuda_gguf::GgufFile;
use tracing::{error, info};

#[path = "common/qwen4_prompt.rs"]
mod qwen4_prompt;
#[path = "common/tool_call.rs"]
mod tool_call;
use qwen4_prompt::PromptPasses;
use tool_call::Call;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
type Stream = Arc<cudarc::driver::CudaStream>;

/// Where a step's tokens are picked, and from what memory.
const WAYS: [&str; 5] = [
    "on the card",
    "sampled from ordinary memory",
    "sampled from page-locked",
    "constrained from ordinary",
    "constrained from page-locked",
];

fn number(name: &str, default: usize) -> Result<usize> {
    Ok(std::env::var(name).map_or(Ok(default), |v| v.parse())?)
}

fn main() {
    let args = llmcuda_log::init_from_args();
    if let Err(e) = run(&args) {
        error!("{e}");
        std::process::exit(1);
    }
}

fn run(args: &[String]) -> Result<()> {
    let ids = std::fs::read_to_string(args.first().ok_or("no prompt")?)?;
    let ids = ids.split_whitespace().map(str::parse);
    let source: Vec<u32> = ids.collect::<std::result::Result<_, _>>()?;
    if source.is_empty() {
        return Err("the prompt holds no token ids".into());
    }
    let counts = std::env::var("LLMCUDA_BENCH_SEQS").unwrap_or("1,3".into());
    let counts = counts.split(',').map(str::parse);
    let counts: Vec<usize> = counts.collect::<std::result::Result<_, _>>()?;
    let depth = number("LLMCUDA_BENCH_DEPTH", 2048)?;
    let steps = number("LLMCUDA_BENCH_TOKENS", 300)?;
    if depth == 0 || steps == 0 || counts.contains(&0) {
        return Err("a depth, a count of steps or one of sequences is zero".into());
    }

    let file = Arc::new(GgufFile::open(std::env::var("LLMCUDA_QWEN4_MODEL")?)?);
    let call = Call::new(&file)?;
    let ctx = Cuda::open(0)?;
    let stream = Cuda::default_stream(&ctx);
    let model = Qwen4Model::load(&ctx, &stream, &file, EngramPlacement::Mapped)?;
    let max_seq = depth + steps + 1;
    let mut prompt = PromptPasses::new(&ctx, &stream, &model, depth.min(2048), max_seq)?;
    for count in counts {
        let mut pass = Qwen4Pass::new(&ctx, &stream, &model, count)?;
        pass.enable_batch(&ctx, &stream, &model)?;
        pass.reserve(&stream, &model, max_seq)?;
        // Each from nothing, whatever the count before it ran.
        let (mut states, mut next) = (Vec::new(), Vec::new());
        for s in 0..count {
            let tokens = |at: usize, n: usize| -> Vec<u32> {
                let from = s * 7919 + at;
                (from..from + n).map(|i| source[i % source.len()]).collect()
            };
            let mut state = prompt.widest().new_state(&stream, &model, max_seq)?;
            prompt.reach(&stream, &model, &mut state, depth, false, tokens)?;
            next.push(prompt.greedy(&stream)? as u32);
            states.push(state);
        }
        bench(&stream, &model, &mut pass, &mut states, next, &call, steps)?;
    }
    Ok(())
}

/// Milliseconds of a step of `states` together, each fed its own of `next`
/// first, until its tokens are there, picked each of the [`WAYS`].
fn bench(
    stream: &Stream,
    model: &Qwen4Model,
    pass: &mut Qwen4Pass,
    states: &mut [Qwen4State],
    mut next: Vec<u32>,
    call: &Call,
    steps: usize,
) -> Result<()> {
    let sampling = SamplingParams {
        temperature: 1.0,
        top_p: 0.95,
        seed: 7,
        ..SamplingParams::GREEDY
    };
    let count = states.len();
    let vocab = model.config().vocab_size as usize;
    let mut sampled = TokenPicker::new(sampling, None);
    let mut locked = HostRow::<Cuda>::new(Cuda::stream_device(stream), vocab)?;
    let mut ordinary = vec![0.0f32; vocab];
    let mut scratch = Vec::with_capacity(vocab);
    let mut times = [const { Vec::new() }; WAYS.len()];
    let mut chosen = vec![0i32; count];
    for i in 0..steps {
        // There and back, so that no way always follows the same one.
        let (round, turn) = (i / WAYS.len(), i % WAYS.len());
        let way = match round % 2 {
            0 => turn,
            _ => WAYS.len() - 1 - turn,
        };
        let mut constrained: Vec<_> = (0..count).map(|_| call.picker()).collect::<Result<_>>()?;
        Cuda::synchronize(stream)?;
        let started = Instant::now();
        let mut together: Vec<&mut Qwen4State> = states.iter_mut().collect();
        pass.run_batch(stream, model, &mut together, &next)?;
        if way == 0 {
            pass.greedy_batch(stream, &mut chosen)?;
        } else {
            let logits = pass.batch_logits().expect("enabled above");
            for (row, constrained) in constrained.iter_mut().enumerate() {
                let logits = match way % 2 {
                    0 => locked.read(stream, logits, row)?,
                    _ => {
                        Cuda::copy_to_host(stream, logits, row * vocab, &mut ordinary)?;
                        &mut ordinary[..]
                    }
                };
                let picker = if way < 3 { &mut sampled } else { constrained };
                std::hint::black_box(picker.pick(logits, &mut scratch));
            }
        }
        times[way].push(started.elapsed().as_secs_f64() * 1e3);
        if way != 0 {
            pass.greedy_batch(stream, &mut chosen)?;
        }
        next.iter_mut()
            .zip(&chosen)
            .for_each(|(next, &id)| *next = id as u32);
    }
    let rounds = number("LLMCUDA_BENCH_ROUNDS", 4)?.max(1);
    for (way, times) in WAYS.iter().zip(times) {
        let each = times.len().div_ceil(rounds).max(1);
        let medians: Vec<String> = times
            .chunks(each)
            .map(|stretch| {
                let mut stretch = stretch.to_vec();
                stretch.sort_by(f64::total_cmp);
                format!("{:.3}", stretch[stretch.len() / 2])
            })
            .collect();
        let medians = medians.join(" ");
        info!("{count} sequence(s): a step {medians} ms, its tokens {way}");
    }
    Ok(())
}
