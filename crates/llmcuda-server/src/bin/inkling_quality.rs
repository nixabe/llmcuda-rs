//! What a smaller Inkling 2 Mini file, or a quantized cache, costs the model
//! on real text.
//!
//! Teacher-forces one tokenized text through a reference file with a
//! binary16 cache, then through each file and cache format under test, and
//! reports against the reference: perplexity, the KL divergence of each
//! position's next-token distribution (mean, p99, max) and how often the
//! top-1 token agrees. This is llama.cpp's
//! `llama-perplexity --kl-divergence` measurement — the one a quantizer's
//! size-against-KLD table is made with — run through this engine, because
//! llama.cpp cannot quantize this architecture's cache (it has no
//! flash-attention path for it) and a differential kernel test shows only
//! that the kernels read the stored values correctly, not what storing
//! fewer bits does.
//!
//! The text goes through prefill passes, every row's logits read back: a
//! position's attention reads the cache every earlier position wrote, in the
//! format under test, as decode does.
//!
//! - `LLMCUDA_INKLING_QUALITY_REFERENCE`: the reference GGUF (binary16 cache)
//! - `LLMCUDA_INKLING_QUALITY_RUNS`: comma-separated `file@cache` or
//!   `file@cache/rings`, each one of `f16`, `q8_0`: the full-attention
//!   caches' format and the sliding layers' rings' (binary16 unless given)
//! - `LLMCUDA_INKLING_QUALITY_TEXT`: a UTF-8 file
//! - `LLMCUDA_INKLING_QUALITY_TOKENS`: positions scored (default 2048)
//! - `LLMCUDA_INKLING_QUALITY_PASS`: rows a pass (default 256)
//!
//! The reference's log-probabilities are held in host RAM: positions x
//! vocabulary x 4 B, 1.6 GiB at the default.
#[path = "../tokenizer.rs"]
#[allow(dead_code)]
mod tokenizer;

use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_engine::models::inkling2_loop::{InklingModel, InklingPass, InklingState, Segment};
use llmcuda_gguf::GgufFile;
use llmcuda_model::{KvCacheType, KvCacheTypes};
use std::sync::Arc;
use tracing::{error, info};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn env(name: &str) -> Result<String> {
    std::env::var(name).map_err(|_| format!("set {name}").into())
}

/// Teacher-force `tokens` through the model in `path` with cache format
/// `kv` and ring format `rings`, in passes of `pass_rows`, calling `each`
/// with every position's logits. The model is loaded per call and dropped
/// with it, so two files never hold two copies on the card.
#[allow(clippy::too_many_arguments)]
fn teacher_force(
    ctx: &<Cuda as Backend>::Device,
    stream: &<Cuda as Backend>::Stream,
    path: &str,
    kv: KvCacheType,
    rings: KvCacheType,
    tokens: &[i32],
    pass_rows: usize,
    mut each: impl FnMut(usize, &[f32]),
) -> Result<()> {
    let file = GgufFile::open(path)?;
    let mut model = InklingModel::load(ctx, stream, &file)?;
    model.set_kv_cache(KvCacheTypes { k: kv, v: kv })?;
    model.set_sliding_cache(rings == KvCacheType::Q8_0);
    let model = Arc::new(model);
    let vocab = model.config().vocab_size as usize;
    let mut state = InklingState::bounded(stream, &model, tokens.len(), pass_rows)?;
    let mut at = 0;
    while at < tokens.len() {
        let rows = pass_rows.min(tokens.len() - at);
        // A pass per width: at most two, the full one and the tail.
        let mut pass = InklingPass::with_logit_rows(&model, stream, rows, rows)?;
        while at + rows <= tokens.len() {
            pass.run(
                stream,
                &mut [Segment {
                    state: &mut state,
                    rows,
                }],
                &tokens[at..at + rows],
                None,
            )?;
            pass.logits(stream, 0, rows)?;
            let logits = Cuda::download(stream, pass.head_logits())?;
            for row in 0..rows {
                each(at + row, &logits[row * vocab..(row + 1) * vocab]);
            }
            at += rows;
            if rows < pass_rows {
                break;
            }
        }
    }
    Ok(())
}

/// Natural-log softmax, in f64 so 200K-way sums do not lose the tail.
fn log_softmax(logits: &[f32]) -> Vec<f32> {
    let top = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let sum: f64 = logits.iter().map(|&x| (x as f64 - top).exp()).sum();
    let shift = top + sum.ln();
    logits.iter().map(|&x| (x as f64 - shift) as f32).collect()
}

fn argmax(x: &[f32]) -> usize {
    x.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map_or(0, |(i, _)| i)
}

fn run() -> Result<()> {
    let reference_path = env("LLMCUDA_INKLING_QUALITY_REFERENCE")?;
    let text = std::fs::read_to_string(env("LLMCUDA_INKLING_QUALITY_TEXT")?)?;
    let number = |name: &str, default: usize| -> Result<usize> {
        Ok(std::env::var(name)
            .ok()
            .map(|v| v.parse())
            .transpose()?
            .unwrap_or(default))
    };
    let limit = number("LLMCUDA_INKLING_QUALITY_TOKENS", 2048)?;
    let pass_rows = number("LLMCUDA_INKLING_QUALITY_PASS", 256)?.max(1);
    let runs: Vec<(String, KvCacheType, KvCacheType)> = env("LLMCUDA_INKLING_QUALITY_RUNS")?
        .split(',')
        .map(|run| {
            let (path, formats) = run
                .rsplit_once('@')
                .ok_or_else(|| format!("run `{run}` is not file@cache"))?;
            let (kv, rings) = formats.split_once('/').unwrap_or((formats, "f16"));
            Ok((
                path.to_string(),
                kv.parse::<KvCacheType>()?,
                rings.parse::<KvCacheType>()?,
            ))
        })
        .collect::<Result<_>>()?;

    let tok = tokenizer::from_gguf(std::path::Path::new(&reference_path))?;
    let encoding = tok.encode(text.as_str(), true).map_err(|e| e.to_string())?;
    let mut tokens: Vec<i32> = encoding.get_ids().iter().map(|&t| t as i32).collect();
    // One more token than positions scored: the last position's target.
    tokens.truncate(limit + 1);
    if tokens.len() < 2 {
        return Err("the text tokenizes to fewer than two tokens".into());
    }
    let scored = tokens.len() - 1;

    let ctx = Cuda::open(0)?;
    let stream = Cuda::default_stream(&ctx);
    let vocab = {
        let file = GgufFile::open(&reference_path)?;
        llmcuda_model::ModelConfig::from_gguf(&file)?.vocab_size as usize
    };
    info!(
        "{scored} positions ({} tokens of text), vocab {vocab}, passes of {pass_rows}",
        encoding.get_ids().len()
    );

    let mut reference = vec![0.0f32; scored * vocab];
    let mut reference_nll = 0.0f64;
    teacher_force(
        &ctx,
        &stream,
        &reference_path,
        KvCacheType::F16,
        KvCacheType::F16,
        &tokens[..scored],
        pass_rows,
        |p, logits| {
            let lp = log_softmax(logits);
            reference_nll -= lp[tokens[p + 1] as usize] as f64;
            reference[p * vocab..(p + 1) * vocab].copy_from_slice(&lp);
        },
    )?;
    info!(
        "reference {reference_path} @f16: perplexity {:.4}",
        (reference_nll / scored as f64).exp()
    );

    for (path, kv, rings) in runs {
        let mut nll = 0.0f64;
        let mut kl = Vec::with_capacity(scored);
        let mut agree = 0usize;
        teacher_force(
            &ctx,
            &stream,
            &path,
            kv,
            rings,
            &tokens[..scored],
            pass_rows,
            |p, logits| {
                let lp = log_softmax(logits);
                let r = &reference[p * vocab..(p + 1) * vocab];
                nll -= lp[tokens[p + 1] as usize] as f64;
                kl.push(
                    r.iter()
                        .zip(&lp)
                        .map(|(&a, &b)| (a as f64).exp() * (a as f64 - b as f64))
                        .sum::<f64>()
                        .max(0.0),
                );
                agree += usize::from(argmax(r) == argmax(&lp));
            },
        )?;
        let mean = kl.iter().sum::<f64>() / scored as f64;
        let mut sorted = kl.clone();
        sorted.sort_by(f64::total_cmp);
        let p99 = sorted[(scored * 99 / 100).min(scored - 1)];
        info!(
            "{path} @{}/{}: perplexity {:.4}  KL vs reference mean {:.6} p99 {:.6} max {:.6}  top-1 agreement {:.2}% ({agree}/{scored})",
            kv.name(),
            rings.name(),
            (nll / scored as f64).exp(),
            mean,
            p99,
            sorted[scored - 1],
            100.0 * agree as f64 / scored as f64,
        );
    }
    Ok(())
}

fn main() {
    llmcuda_log::init_from_args();
    if let Err(e) = run() {
        error!("{e}");
        std::process::exit(1);
    }
}
