//! How far a way of running Hy4.1-flash is from another, on real text.
//!
//! Reads one tokenized text in windows of 2,048 positions: most of each in
//! passes of up to a given width, and the last 256 eight at a time, which is
//! the decode path, taking every one's next-token distribution. So the
//! positions compared are computed alike, and what differs is what the rows
//! before them left in the caches: how a wide pass rounds, or how the caches
//! keep it. The first run writes its distributions to a file, and a later one
//! is reported against them: perplexity, the KL divergence a position (mean,
//! median, p99, and the farthest) and how often the likeliest token is the same.
//!
//! `hy4_quality [width] [windows]`, by default 2048 and 8. `LLMCUDA_MODEL`
//! (its first shard), `LLMCUDA_QUALITY_TEXT` (UTF-8),
//! `LLMCUDA_QUALITY_REFERENCE` (written if it is not there; 124 MB a window),
//! `LLMCUDA_HY4_SPLIT=tensor` for that split, and the cache's formats from
//! the variables `KvCacheTypes` reads. A width of 8 with f16 caches is the
//! reference that rounds least.
#[path = "../tokenizer.rs"]
#[allow(dead_code)]
mod tokenizer;

use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::sync::Arc;

use llmcuda_engine::models::hy_v4_flash::cuda::{HyModel, Limits};
use llmcuda_engine::models::hy_v4_flash::layer_ranges;
use llmcuda_gguf::GgufFile;
use llmcuda_model::{EngramStore, Hy4Config, KvCacheTypes, ModelConfig, SplitMode};
use tracing::{error, info};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

const WINDOW: usize = 2048;
/// Positions of a window that are compared, and how many a pass.
const COMPARED: usize = 256;
const ROWS: usize = 8;

fn env(name: &str) -> Result<String> {
    std::env::var(name).map_err(|_| format!("set {name}").into())
}

/// Natural-log softmax, summed in f64 so the tail is not lost.
fn log_softmax(logits: &mut [f32]) {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum: f64 = logits.iter().map(|&x| f64::from(x - max).exp()).sum();
    let log_sum = sum.ln() as f32 + max;
    logits.iter_mut().for_each(|x| *x -= log_sum);
}

fn argmax(row: &[f32]) -> usize {
    let best = row.iter().enumerate();
    best.max_by(|a, b| a.1.total_cmp(b.1)).map_or(0, |(i, _)| i)
}

/// `sum p (log p - log q)` over log-probabilities.
fn divergence(p: &[f32], q: &[f32]) -> f64 {
    let each = p.iter().zip(q);
    let sum: f64 = each
        .map(|(&p, &q)| f64::from(p).exp() * f64::from(p - q))
        .sum();
    sum.max(0.0)
}

/// Where the reference's distributions go to, or come from.
enum Reference {
    Written(BufWriter<File>),
    Read(BufReader<File>),
}

fn run(width: usize, windows: usize) -> Result<()> {
    let path = std::path::PathBuf::from(env("LLMCUDA_MODEL")?);
    let text = std::fs::read_to_string(env("LLMCUDA_QUALITY_TEXT")?)?;
    let tokenizer = tokenizer::from_gguf(&path)?;
    let encoding = tokenizer.encode(text, true).map_err(|e| e.to_string())?;
    let tokens: Vec<i32> = encoding.get_ids().iter().map(|&t| t as i32).collect();
    let end = windows * WINDOW;
    if tokens.len() <= end {
        return Err(format!("the text has {} tokens, not {end}", tokens.len()).into());
    }

    let file = Arc::new(GgufFile::open(&path)?);
    let mut config = ModelConfig::from_gguf(&file)?;
    config.kv_cache = KvCacheTypes::from_env()?;
    let (caches, vocab) = (config.kv_cache, config.vocab_size as usize);
    let hy: &mut Hy4Config = config.get_mut().ok_or("not hy_v4_flash")?;
    hy.engram_store = EngramStore::Mapped(Default::default());
    let mode = match std::env::var("LLMCUDA_HY4_SPLIT").as_deref() {
        Ok("tensor") => SplitMode::Tensor,
        _ => SplitMode::Layer,
    };
    let ranges = layer_ranges(&file, &config, end as u64, &[48 << 30; 2]);
    let limits = Limits {
        pass_rows: width.max(ROWS),
        positions: end,
    };
    let mut model = HyModel::load(&[0, 1], mode, &ranges, &file, config, limits)?;
    let mut state = model.new_state(end)?;

    let reference = std::path::PathBuf::from(env("LLMCUDA_QUALITY_REFERENCE")?);
    let mut reference = match reference.exists() {
        true => Reference::Read(BufReader::with_capacity(1 << 20, File::open(&reference)?)),
        false => Reference::Written(BufWriter::with_capacity(1 << 20, File::create(&reference)?)),
    };
    let (mut row, mut other) = (vec![0.0f32; vocab], vec![0.0f32; vocab]);
    let mut bytes = vec![0u8; 4 * vocab];
    let (mut surprise, mut apart, mut alike) = (0.0, vec![], 0);
    while state.position() < end {
        let at = state.position();
        let compared = at % WINDOW >= WINDOW - COMPARED;
        let left = match compared {
            true => ROWS,
            false => width.min(WINDOW - COMPARED - at % WINDOW),
        };
        let outputs = if compared { ROWS } else { 1 };
        model.forward(&mut [(&tokens[..at + left], &mut state)], outputs)?;
        for i in (0..ROWS).filter(|_| compared) {
            model.logits(i, &mut row)?;
            log_softmax(&mut row);
            surprise -= f64::from(row[tokens[at + i + 1] as usize]);
            match &mut reference {
                Reference::Written(to) => {
                    let values = row.iter().flat_map(|v| v.to_le_bytes());
                    bytes.iter_mut().zip(values).for_each(|(b, v)| *b = v);
                    to.write_all(&bytes)?;
                }
                Reference::Read(from) => {
                    from.read_exact(&mut bytes)?;
                    let values = bytes.as_chunks::<4>().0.iter();
                    let values = values.map(|&b| f32::from_le_bytes(b));
                    other.iter_mut().zip(values).for_each(|(o, v)| *o = v);
                    apart.push((divergence(&other, &row), at + i));
                    alike += usize::from(argmax(&other) == argmax(&row));
                }
            }
        }
    }
    let n = windows * COMPARED;
    let what = format!(
        "split {mode}, cache {}/{}, passes of {width}: {n} positions, perplexity {:.4}",
        caches.k.name(),
        caches.v.name(),
        (surprise / n as f64).exp()
    );
    if let Reference::Written(mut to) = reference {
        to.flush()?;
        info!("{what}, now the reference");
        return Ok(());
    }
    apart.sort_by(|a, b| a.0.total_cmp(&b.0));
    info!(
        "{what}, KL from the reference mean {:.6} median {:.6} p99 {:.6}, likeliest token alike {alike} of {n}",
        apart.iter().map(|a| a.0).sum::<f64>() / n as f64,
        apart[n / 2].0,
        apart[n * 99 / 100].0,
    );
    let farthest = apart.iter().rev().take(8);
    let farthest: Vec<_> = farthest
        .map(|(kl, at)| format!("{kl:.3} at {at}"))
        .collect();
    info!("farthest: {}", farthest.join(", "));
    Ok(())
}

fn main() {
    let args = llmcuda_log::init_from_args();
    let number = |i: usize, default: usize| args.get(i).map_or(Ok(default), |s| s.parse());
    let done = match (number(0, 2048), number(1, 8)) {
        (Ok(width), Ok(windows)) => run(width, windows),
        _ => Err("hy4_quality [width] [windows]".into()),
    };
    if let Err(e) = done {
        error!("{e}");
        std::process::exit(1);
    }
}
