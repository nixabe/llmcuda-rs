//! `hy_v4_flash` prefill and decode throughput of one sequence, on the
//! device forward over its cards.
//!
//! `bench_hy4 <pp>@<depth>[,<pp>@<depth>...] [tg]`, model from
//! `LLMCUDA_MODEL`: at each depth a prompt of `pp` tokens in passes of at
//! most `LLMCUDA_BENCH_CHUNK` rows (default 2048), then `tg` (default 64)
//! decode steps. One load runs every shape, for the load is the long part.
//! `LLMCUDA_BENCH_ROUNDS` (default 3) rounds a shape, the first a warm-up.
//!
//! * `LLMCUDA_BENCH_SPLIT` is `layer` (default) or `tensor`, over
//!   `LLMCUDA_BENCH_CARDS` cards (default 2; `1` is no split).
//! * `LLMCUDA_CACHE_TYPE_K` and `LLMCUDA_CACHE_TYPE_V` set the cache format.
//! * `LLMCUDA_HY4_LAYERS` loads the first layers alone: a forward small
//!   enough to compare two builds on, whose output says nothing.
//!
//! The depth is claimed and not read (`HyState::assume_position`): what a
//! pass costs there is the same, over keys that are zeros. Tokens are
//! pseudo-random, so the n-gram rows are scattered as a text's are. Wall
//! clock around whole phases, the cards synchronized.

use std::sync::Arc;
use std::time::Instant;

use llmcuda_engine::models::hy_v4_flash::cuda::{HyModel, HyState, Limits};
use llmcuda_engine::models::hy_v4_flash::layer_ranges;
use llmcuda_gguf::GgufFile;
use llmcuda_model::config::KvCacheTypes;
use llmcuda_model::{EngramStore, Hy4Config, ModelConfig, SplitMode};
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
    let shapes: Vec<(usize, usize)> = args
        .first()
        .map_or("2048@0", String::as_str)
        .split(',')
        .map(|shape| {
            let (pp, depth) = shape.split_once('@').unwrap_or((shape, "0"));
            Ok((pp.parse()?, depth.parse()?))
        })
        .collect::<Result<_>>()?;
    let tg: usize = args.get(1).map_or(Ok(64), |s| s.parse())?;
    let rounds = number("LLMCUDA_BENCH_ROUNDS", 3)?;
    let cards = number("LLMCUDA_BENCH_CARDS", 2)?;
    let mode = match std::env::var("LLMCUDA_BENCH_SPLIT").as_deref() {
        _ if cards == 1 => SplitMode::None,
        Ok("tensor") => SplitMode::Tensor,
        _ => SplitMode::Layer,
    };
    let positions = shapes.iter().map(|(pp, depth)| pp + depth + tg + 1).max();
    let limits = Limits {
        pass_rows: number("LLMCUDA_BENCH_CHUNK", 2048)?,
        positions: positions.unwrap_or(1).next_multiple_of(4),
    };

    let file = Arc::new(GgufFile::open(std::env::var("LLMCUDA_MODEL")?)?);
    let mut config = ModelConfig::from_gguf(&file)?;
    config.num_layers = number("LLMCUDA_HY4_LAYERS", config.num_layers as usize)? as u32;
    config.kv_cache = KvCacheTypes::from_env()?;
    let vocab = config.vocab_size as usize;
    let hy: &mut Hy4Config = config.get_mut().ok_or("not hy_v4_flash")?;
    hy.engram_store = EngramStore::Mapped;
    let ranges = layer_ranges(
        &file,
        &config,
        limits.positions as u64,
        &vec![48 << 30; cards],
    );
    let ordinals: Vec<usize> = (0..cards).collect();
    let started = Instant::now();
    let mut model = HyModel::load(&ordinals, mode, &ranges, &file, config, limits)?;
    let gib = |bytes: usize| bytes as f64 / f64::from(1 << 30);
    let weights = model.weight_bytes()?;
    let weights: Vec<String> = weights.iter().map(|&b| format!("{:.2}", gib(b))).collect();
    let mut state = model.new_state(limits.positions)?;
    info!(
        "split {mode}, layers {ranges:?}: {} GiB a card in {:.0} s; caches of {} positions {:.2} GiB",
        weights.join(" + "),
        started.elapsed().as_secs_f64(),
        limits.positions,
        gib(state.bytes()),
    );

    let tokens: Vec<i32> = (0..limits.positions as u64)
        .map(|i| (((i * 2_654_435_761) >> 7) % (vocab as u64 - 1000)) as i32)
        .collect();
    for (pp, depth) in shapes {
        for round in 0..rounds {
            assert!(state.assume_position(depth), "past the caches");
            let (prefill, decode) = measure(&mut model, &mut state, &tokens, pp, tg)?;
            info!(
                "{} depth {depth} PP {pp} TG {tg}: prefill {prefill:.3} s {:.1} tok/s | decode {:.2} ms/step {:.2} tok/s",
                if round == 0 { "warm-up " } else { "measured" },
                pp as f64 / prefill,
                decode / tg as f64 * 1e3,
                tg as f64 / decode,
            );
        }
    }
    Ok(())
}

/// Seconds a prompt of `pp` tokens takes from where `state` is, and `tg`
/// steps after it.
fn measure(
    model: &mut HyModel,
    state: &mut HyState,
    tokens: &[i32],
    pp: usize,
    tg: usize,
) -> Result<(f64, f64)> {
    let (from, width) = (state.position(), model.pass_rows());
    let mut next = [0];
    model.synchronize()?;
    let started = Instant::now();
    while state.position() < from + pp {
        let end = (state.position() + width).min(from + pp);
        let outputs = usize::from(end == from + pp);
        model.forward(&mut [(&tokens[..end], state)], outputs)?;
    }
    model.greedy(&mut next)?;
    model.synchronize()?;
    let prefill = started.elapsed().as_secs_f64();
    let started = Instant::now();
    for _ in 0..tg {
        let end = state.position() + 1;
        model.forward(&mut [(&tokens[..end], state)], 1)?;
        model.greedy(&mut next)?;
    }
    model.synchronize()?;
    Ok((prefill, started.elapsed().as_secs_f64()))
}
