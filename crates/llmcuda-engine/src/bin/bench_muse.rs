//! Muse-Glimmer prefill and decode throughput, shaped like
//! `llama-batched-bench`: `N` sequences, each prefilled with `PP` tokens in
//! pieces of at most 2048 rows, as the server runs them, then `TG` decode
//! steps of one row a sequence, batched.
//!
//! `bench_muse <pp> <tg> <n>[,<n>...] [depth]`, model from `LLMCUDA_MODEL`.
//! `depth` positions (default 0) precede the timed prefill. They are
//! prefilled for real unless `LLMCUDA_BENCH_FAKE_DEPTH` is set, which only
//! claims them (`MuseState::assume_position`): attention's cost at a depth
//! is the same, though its inputs are not a text's. Wall clock around
//! whole phases with the stream synchronized; `LLMCUDA_BENCH_ROUNDS`
//! (default 3) rounds, the first reported as a warm-up.
//! `LLMCUDA_BENCH_CHECKSUM` hashes the last step's logits by their bits;
//! the warm-up's is the one to compare. `LLMCUDA_BENCH_VERIFY=<m>[,...]`
//! then times, at `N` = 1, verify passes of `m` rows of the one sequence
//! after its prefill, each taken back before the next: a drafted step's
//! trunk at that depth. `LLMCUDA_BENCH_CHUNK` caps the prefill pieces
//! (the pass's width) below 2048, as the server's `--prefill-chunk`;
//! `LLMCUDA_CACHE_TYPE_K` and `LLMCUDA_CACHE_TYPE_V` set the cache format
//! as its `--cache-type-k` and `--cache-type-v` do (q8_0 on the HIP forward
//! only).
//!
//! `LLMCUDA_BENCH_PROFILE`, on the HIP forward, then runs one more round
//! with every stage's end marked by an event and reports the device time
//! by stage, products by matrix and format; the marks cost the round a
//! little, so its totals are read against each other, not as the speed. In
//! a step the head's product, the last before the host waits, is charged
//! to the last `post` before it (seen on the Windows runtime).
//!
//! The same source is `llmcuda-engine-hip`'s `bench_muse`, on the HIP
//! forward.
use std::sync::Arc;
use std::time::Instant;

use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_engine::models::muse_glimmer::{MuseModel, MusePass, MuseState, SERVING_PASS_ROWS};
use tracing::{error, info};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn run(args: &[String]) -> Result<()> {
    let pp: usize = args.first().map_or(Ok(2048), |s| s.parse())?;
    let tg: usize = args.get(1).map_or(Ok(64), |s| s.parse())?;
    let widths: Vec<usize> = args
        .get(2)
        .map_or("1,3", String::as_str)
        .split(',')
        .map(str::parse)
        .collect::<std::result::Result<_, _>>()?;
    let depth: usize = args.get(3).map_or(Ok(0), |s| s.parse())?;
    let fake = std::env::var_os("LLMCUDA_BENCH_FAKE_DEPTH").is_some();
    let rounds: usize = std::env::var("LLMCUDA_BENCH_ROUNDS")
        .ok()
        .map(|s| s.parse())
        .transpose()?
        .unwrap_or(3);
    let chunk: usize = std::env::var("LLMCUDA_BENCH_CHUNK")
        .ok()
        .map(|s| s.parse())
        .transpose()?
        .unwrap_or(SERVING_PASS_ROWS);
    let path = std::env::var("LLMCUDA_MODEL")?;
    let file = Arc::new(llmcuda_gguf::GgufFile::open(&path)?);
    let ctx = Cuda::open(0)?;
    let stream = Cuda::default_stream(&ctx);
    let started = Instant::now();
    let mut model = MuseModel::load(&ctx, &stream, &file)?;
    model.set_kv_cache(llmcuda_model::config::KvCacheTypes::from_env()?)?;
    info!(
        "loaded {:.2} GiB in {:.1} s",
        model.weight_bytes() as f64 / (1u64 << 30) as f64,
        started.elapsed().as_secs_f64()
    );
    let vocab = model.vocab();
    let token = |i: usize| (((i as u64 * 2_654_435_761) >> 7) % (vocab as u64 - 1000)) as u32;
    let width = pp.clamp(1, chunk.clamp(1, SERVING_PASS_ROWS));
    let max_seq = depth + pp + tg + 1;
    let mut pass = MusePass::new(&stream, &model, width, max_seq)?;

    for &n in &widths {
        let mut states = (0..n)
            .map(|_| MuseState::new(&stream, &model, max_seq))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        info!(
            "caches: {:.1} MiB a sequence of {max_seq} positions",
            states[0].bytes() as f64 / (1u64 << 20) as f64,
        );
        // The depth, once: every round starts from it.
        let t0 = Instant::now();
        for (s, state) in states.iter_mut().enumerate() {
            if fake {
                state.assume_position(depth);
                continue;
            }
            let mut at = 0;
            while at < depth {
                let rows = width.min(depth - at);
                let piece: Vec<u32> = (0..rows).map(|i| token(s * 7919 + at + i)).collect();
                pass.prefill(&stream, &model, state, &piece, false, None)?;
                at += rows;
            }
        }
        Cuda::synchronize(&stream)?;
        if depth > 0 && !fake {
            let t = t0.elapsed().as_secs_f64();
            info!(
                "depth {depth} N {n}: prefilled in {t:.1} s, {:.1} tok/s",
                (n * depth) as f64 / t
            );
        }
        for round in 0..rounds {
            // Back to the depth. Past the first round a sliding layer's
            // ring holds the round before's later keys, not the depth's
            // window: the cost is the same and the values are not, so
            // only the warm-up's checksum is the text's.
            for state in &mut states {
                assert!(state.assume_position(depth));
            }
            Cuda::synchronize(&stream)?;
            let t0 = Instant::now();
            for (s, state) in states.iter_mut().enumerate() {
                let mut at = 0;
                while at < pp {
                    let rows = width.min(pp - at);
                    let piece: Vec<u32> = (0..rows)
                        .map(|i| token(s * 7919 + depth + at + i))
                        .collect();
                    pass.prefill(&stream, &model, state, &piece, at + rows == pp, None)?;
                    at += rows;
                }
            }
            Cuda::synchronize(&stream)?;
            let t_pp = t0.elapsed().as_secs_f64();
            let t1 = Instant::now();
            for step in 0..tg {
                let tokens: Vec<u32> = (0..n).map(|s| token(s * 104_729 + step)).collect();
                let mut refs: Vec<&mut MuseState> = states.iter_mut().collect();
                pass.decode(&stream, &model, &mut refs, &tokens)?;
                pass.greedy(&stream, &model, n)?;
            }
            Cuda::synchronize(&stream)?;
            let t_tg = t1.elapsed().as_secs_f64();
            if std::env::var_os("LLMCUDA_BENCH_CHECKSUM").is_some() {
                let logits = Cuda::download(&stream, pass.logits())?;
                let sum = logits[..n * vocab]
                    .iter()
                    .fold(0xcbf2_9ce4_8422_2325u64, |h, v| {
                        (h ^ u64::from(v.to_bits())).wrapping_mul(0x0100_0000_01b3)
                    });
                info!("checksum of the last step's logits: {sum:016x}");
            }
            info!(
                "{} depth {depth}{} PP {pp} TG {tg} N {n}: prefill {t_pp:.3} s {:.1} tok/s | decode {t_tg:.3} s {:.2} tok/s ({:.2} ms/step)",
                if round == 0 { "warm-up " } else { "measured" },
                if fake && depth > 0 { " (claimed)" } else { "" },
                (n * pp) as f64 / t_pp,
                (n * tg) as f64 / t_tg,
                t_tg / tg as f64 * 1e3,
            );
        }
        #[cfg(all(feature = "muse-hip", not(feature = "qwen")))]
        if n == 1 && std::env::var_os("LLMCUDA_BENCH_PROFILE").is_some() {
            let pieces: Vec<u32> = (0..pp).map(|i| token(depth + i)).collect();
            profile(
                &ctx,
                &stream,
                &model,
                &mut pass,
                &mut states[0],
                depth,
                &pieces,
                tg,
            )?;
        }
        if n == 1 {
            verify_steps(&stream, &model, &mut pass, &mut states[0], depth + pp, tg)?;
        }
    }
    Ok(())
}

/// `LLMCUDA_BENCH_PROFILE`: the prefill of `prompt` at `depth`, then `tg`
/// steps after it, their device time by stage.
#[cfg(all(feature = "muse-hip", not(feature = "qwen")))]
#[allow(clippy::too_many_arguments)]
fn profile(
    ctx: &std::sync::Arc<cudarc::driver::CudaContext>,
    stream: &std::sync::Arc<cudarc::driver::CudaStream>,
    model: &MuseModel,
    pass: &mut MusePass,
    state: &mut MuseState,
    depth: usize,
    prompt: &[u32],
    tg: usize,
) -> Result<()> {
    let steps = tg.min(16);
    let width = pass.width();
    let passes = prompt.len().div_ceil(width).max(steps);
    *pass.profile() = Some(llmcuda_engine::models::muse_glimmer::Profile::new(
        ctx,
        800 * passes + 8,
    )?);
    let report = |what: &str, pass: &mut MusePass, over: usize| -> Result<()> {
        let Some(p) = pass.profile() else {
            return Ok(());
        };
        let mut totals = p.totals()?;
        p.clear();
        totals.sort_by(|a, b| b.1.total_cmp(&a.1));
        let sum: f32 = totals.iter().map(|t| t.1).sum();
        info!(
            "{what}, device ms by stage: {:.3} in all",
            sum / over as f32
        );
        for (label, ms) in totals {
            info!(
                "  {label:<22} {:>9.3}  {:>5.1}%",
                ms / over as f32,
                100.0 * ms / sum
            );
        }
        Ok(())
    };
    assert!(state.assume_position(depth));
    for (i, piece) in prompt.chunks(width).enumerate() {
        let last = (i + 1) * width >= prompt.len();
        pass.prefill(stream, model, state, piece, last, None)?;
    }
    report("prefill", pass, 1)?;
    for step in 0..steps {
        pass.decode(
            stream,
            model,
            &mut [&mut *state],
            &[1000 + 17 * step as u32],
        )?;
        pass.greedy(stream, model, 1)?;
    }
    report("a decode step", pass, steps)?;
    *pass.profile() = None;
    Ok(())
}

/// `LLMCUDA_BENCH_VERIFY=<m>[,<m>...]`: `tg` verify passes of `m` rows of
/// one sequence at `at`, each taken back before the next, so every pass is
/// as deep as the first — what a drafted step's trunk costs there.
fn verify_steps(
    stream: &std::sync::Arc<cudarc::driver::CudaStream>,
    model: &MuseModel,
    pass: &mut MusePass,
    state: &mut MuseState,
    at: usize,
    tg: usize,
) -> Result<()> {
    let Some(list) = std::env::var("LLMCUDA_BENCH_VERIFY").ok() else {
        return Ok(());
    };
    let widths: Vec<usize> = list
        .split(',')
        .map(str::parse)
        .collect::<std::result::Result<_, _>>()?;
    for round in 0..2 {
        for &m in &widths {
            assert!(state.assume_position(at));
            let tokens: Vec<u32> = (0..m as u32).map(|i| 1000 + 17 * i).collect();
            Cuda::synchronize(stream)?;
            let t0 = Instant::now();
            for _ in 0..tg {
                pass.verify(stream, model, state, &tokens, None)?;
                assert!(state.rewind_in_place(model, at));
            }
            Cuda::synchronize(stream)?;
            let t = t0.elapsed().as_secs_f64() / tg as f64;
            info!(
                "{} verify at {at}: {m} rows {:.2} ms/pass",
                if round == 0 { "warm-up " } else { "measured" },
                t * 1e3,
            );
        }
    }
    Ok(())
}

pub fn main() {
    let args = llmcuda_log::init_from_args();
    if let Err(e) = run(&args) {
        error!("{e}");
        std::process::exit(1);
    }
}
