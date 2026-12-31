//! How fast NemoChonk reads a prompt that nobody drafts from, its pieces for
//! their caches alone or whole, and what a step costs whose row of logits
//! goes to the host, as a sampled or constrained token's does.
//!
//! `bench_nemo_read <prompt.ids>`, the model from `LLMCUDA_MODEL`. The prompt
//! is a file of token ids between spaces, read over and over up to a length.
//!
//! * `LLMCUDA_BENCH_CARDS` (default 1), `LLMCUDA_BENCH_SPLIT`,
//!   `LLMCUDA_BENCH_KEPT`, `LLMCUDA_BENCH_WIDTH` (default 2048) and
//!   `LLMCUDA_CACHE_TYPE_K` are `bench_nemo_mtp`'s.
//! * `LLMCUDA_BENCH_DEPTHS` (default 16384): prompt lengths, by commas.
//! * `LLMCUDA_BENCH_ROUNDS` (default 3) reads each length both ways in turn,
//!   the first of a round changing about.
//! * `LLMCUDA_BENCH_TOKENS` (default 256) are decoded greedily after the last
//!   round of a length, every other one chosen from the row on the host: the
//!   medians.
//!
//! The logits after a prompt are the same bits both ways, or it fails. Wall
//! clock.

use std::time::Instant;

use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_engine::models::nemochonk::cuda::{NemoCards, NemoSequence};
use llmcuda_gguf::GgufFile;
use llmcuda_model::ModelConfig;
use llmcuda_model::config::KvCacheTypes;
use tracing::{error, info};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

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
    let prompt: Vec<u32> = ids.collect::<std::result::Result<_, _>>()?;
    let depths = std::env::var("LLMCUDA_BENCH_DEPTHS").unwrap_or("16384".into());
    let depths = depths.split(',').map(str::parse);
    let depths: Vec<usize> = depths.collect::<std::result::Result<_, _>>()?;
    let rounds = number("LLMCUDA_BENCH_ROUNDS", 3)?;
    let tokens = number("LLMCUDA_BENCH_TOKENS", 256)?;
    let longest = depths.iter().max().ok_or("no length")?;
    let mut cards = load(longest + tokens + 1)?;
    let cache = KvCacheTypes::from_env()?.k;
    let mut sequence = cards.sequence(longest + tokens + 1, cache, false)?;
    for depth in depths {
        let prompt: Vec<u32> = prompt.iter().copied().cycle().take(depth).collect();
        let mut rates = [const { Vec::new() }; 2];
        let mut after: Option<Vec<f32>> = None;
        for round in 0..rounds {
            for turn in 0..2 {
                let whole = (round + turn) % 2 == 0;
                let (rate, logits) = read(&mut cards, &mut sequence, &prompt, whole)?;
                rates[usize::from(whole)].push(format!("{rate:.0}"));
                if after.get_or_insert_with(|| logits.clone()) != &logits {
                    return Err(format!("other logits after {depth} tokens").into());
                }
            }
        }
        let [caches, whole] = rates.map(|r| r.join(" "));
        info!("{depth} tokens: whole {whole} tok/s, for the caches {caches}");
        steps(&mut cards, &mut sequence, tokens)?;
    }
    Ok(())
}

fn load(capacity: usize) -> Result<NemoCards> {
    let file = GgufFile::open(std::env::var("LLMCUDA_MODEL")?)?;
    let count = number("LLMCUDA_BENCH_CARDS", 1)?;
    let open = |i| -> Result<_> { Ok(Cuda::default_stream(&Cuda::open(i)?)) };
    let streams = (0..count).map(open).collect::<Result<Vec<_>>>()?;
    let width = number("LLMCUDA_BENCH_WIDTH", 2048)?;
    let tensor = std::env::var("LLMCUDA_BENCH_SPLIT").is_ok_and(|split| split == "tensor");
    let mut cards = if tensor {
        let streams = streams
            .try_into()
            .map_err(|_| "a tensor split is over two cards")?;
        NemoCards::load_halves(&streams, &file, width, capacity, false)?
    } else {
        let layers = ModelConfig::from_gguf(&file)?.num_layers as usize;
        let from = |card: usize| card * layers / count;
        let ranges: Vec<_> = (0..count).map(|c| from(c)..from(c + 1)).collect();
        NemoCards::load(&streams, &file, &ranges, width, capacity, false)?
    };
    if cards.share(&file)? {
        info!("two cards share narrow passes");
    }
    if number("LLMCUDA_BENCH_KEPT", 0)? > 0 {
        let taken = cards.keep_halves(&[usize::MAX; 2])?;
        info!("dense matrices in binary16 too: {taken:?} bytes");
    }
    Ok(cards)
}

/// Read `prompt` from the start, all of its pieces but the last `whole` or
/// for their caches: tokens a second until its first token is chosen, and the
/// logits it is chosen from.
fn read(
    cards: &mut NemoCards,
    sequence: &mut NemoSequence,
    prompt: &[u32],
    whole: bool,
) -> Result<(f64, Vec<f32>)> {
    sequence.reset(cards)?;
    cards.synchronize()?;
    let started = Instant::now();
    let mut pieces = prompt.chunks(cards.width()).peekable();
    while let Some(piece) = pieces.next() {
        match pieces.peek() {
            None => cards.run(sequence, piece, 1, None)?,
            Some(_) if whole => cards.run(sequence, piece, 0, None)?,
            Some(_) => cards.read(sequence, piece)?,
        }
    }
    cards.greedy(1)?;
    let seconds = started.elapsed().as_secs_f64();
    let mut logits = vec![0.0; cards.vocab()];
    cards.logits(0, &mut logits)?;
    Ok((prompt.len() as f64 / seconds, logits))
}

/// Milliseconds of a step of one row, its token chosen on the card, and of one
/// whose logits come to the host for it.
fn steps(cards: &mut NemoCards, sequence: &mut NemoSequence, tokens: usize) -> Result<()> {
    let mut times = [const { Vec::new() }; 2];
    let mut row = cards.host_row()?;
    let mut token = cards.greedy(1)?[0] as u32;
    for i in 0..tokens {
        let started = Instant::now();
        cards.run(sequence, &[token], 1, None)?;
        let host = i % 2 == 1;
        if host {
            cards.logits_on_host(0, &mut row)?;
        } else {
            token = cards.greedy(1)?[0] as u32;
        }
        times[usize::from(host)].push(started.elapsed().as_secs_f64() * 1e3);
        if host {
            token = cards.greedy(1)?[0] as u32;
        }
    }
    let [card, host] = times.map(|mut times| {
        times.sort_by(f64::total_cmp);
        times.get(times.len() / 2).copied().unwrap_or(f64::NAN)
    });
    info!("a step {card:.3} ms, with its logits on the host {host:.3}");
    Ok(())
}
