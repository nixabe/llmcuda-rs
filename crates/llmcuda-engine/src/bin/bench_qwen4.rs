//! `qwen4exp` on one device, without the server: prefill and decode rates at
//! chosen depths, and where a pass's time goes.
//!
//! A whole-server A/B of this model costs a load of a 35 GB file a session.
//! This loads once and measures, at each depth in `LLMCUDA_BENCH_DEPTHS`:
//!
//! - the prefill rate reaching it, in passes of `LLMCUDA_BENCH_PASS` rows;
//! - one more pass of that width with the device drained at every named
//!   intermediate, so its time is attributed to the mixers, the three blocks,
//!   the combines, the n-gram embedding and the head;
//! - `LLMCUDA_BENCH_DECODE` one-row steps, each with its logits copied to the
//!   host and the greedy token fed back, as serving does;
//! - a few more steps attributed like the pass.
//!
//! The attributed runs drain the device dozens of times a layer, so their
//! total is slower than the rate above them; read their shares, not their sum.
//!
//! ```text
//! CUDA_VISIBLE_DEVICES=0 LLMCUDA_QWEN4_MODEL=<first shard> \
//!   cargo run --release -p llmcuda-engine --bin bench_qwen4
//! ```
//!
//! - `LLMCUDA_BENCH_TOKENS_FILE`: whitespace-separated token ids to prefill
//!   from, repeated as needed. Without it the ids are pseudo-random, which
//!   routes experts unlike text does.
//! - `LLMCUDA_BENCH_DEPTHS` (default `2048`): comma-separated positions.
//! - `LLMCUDA_BENCH_PASS` (default 512), `LLMCUDA_BENCH_DECODE` (default 64).
//! - `LLMCUDA_BENCH_SEQS` (default 1): sequences decoded together.
//! - `LLMCUDA_BENCH_EVERY_HEAD=1`: ask every prefill pass for its logits.
//!   Without it only the last one before a depth is, as the server does.
//! - `LLMCUDA_BENCH_AB=<VAR>[=<value>[,<value>...]]`: an A/B of one switch a
//!   pass reads when it is built. A set of passes is made with `VAR` unset and
//!   one with it set to each value (`1` if none is given), and
//!   `LLMCUDA_BENCH_ROUNDS` (default 3) rounds run each in turn from a fresh
//!   sequence — interleaved pairs for one load of the model, where a pair of
//!   processes is two — the last of a round going first in the next. The
//!   attributed runs are left out. Not for a switch the model reads when it
//!   loads. Sets that differ in nothing differ by up to 0.3% at prefill and
//!   0.5% at decode, by where their buffers lie and whose turn it is: for less
//!   than that, make four and compare the middle two with the outer two
//!   (`<VAR>=1,1,0` where `0` is what unset means), which leaves 0.2% a
//!   round, of either sign.
//! - `LLMCUDA_QWEN4_ENGRAM`: `device` (default), `host` or `mapped`.
//!   `mapped` loads in a third of the time and reads its table rows through
//!   the page cache, so the whole measurement then runs twice and the first
//!   round — which is the disk — is not reported.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Instant;

use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_cuda::device::driver_available;
use llmcuda_engine::models::qwen4exp::cuda::{
    EngramPlacement, MIN_PARTIAL_ROWS, Qwen4Model, Qwen4Pass, Qwen4State, next_piece,
};
use llmcuda_gguf::GgufFile;
use tracing::{error, info, warn};

fn main() -> ExitCode {
    llmcuda_log::init_from_args();
    if !driver_available() {
        warn!("SKIPPED: no CUDA driver present");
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

fn argmax(logits: &[f32]) -> u32 {
    logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map_or(0, |(i, _)| i as u32)
}

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(default)
}

/// Time by section: seconds and how many intervals ended there.
#[derive(Default)]
struct Profile {
    sections: BTreeMap<&'static str, (f64, u32)>,
}

impl Profile {
    fn section(name: &str) -> &'static str {
        match name {
            "model.input_embed" => "embed",
            "ple_embd" | "ple_gate" | "ple_gated_value" | "ple_conv_out" => "engram",
            "hc_norm" => "mixer norm",
            "hc_inject" => "mixer down+inject",
            "hc_gate" => "mixer up",
            "hc_mixed" => "mixer gate",
            "indexer_k_raw" => "indexer key proj",
            "linear_attn_out" => "gdn",
            "attn_output" => "attention (+index)",
            "ffn_out" => "moe",
            "hc_combine" | "l_last" => "combine",
            "result_norm" => "head mixer copy",
            _ => "other",
        }
    }

    fn report(&self, what: &str, total: f64) {
        info!("{what}: {:.2} ms attributed", total * 1e3);
        let mut rows: Vec<_> = self.sections.iter().collect();
        rows.sort_by(|a, b| b.1.0.total_cmp(&a.1.0));
        for (name, (seconds, count)) in rows {
            info!(
                "  {name:<22} {:>9.3} ms {:>5.1}%  ({count} intervals)",
                seconds * 1e3,
                seconds / total * 100.0
            );
        }
    }
}

struct Bench {
    stream: Arc<cudarc::driver::CudaStream>,
    model: Qwen4Model,
    source: Vec<u32>,
}

impl Bench {
    fn tokens(&self, seq: usize, at: usize, n: usize) -> Vec<u32> {
        // Each sequence reads the source from its own offset, so sequences
        // decoded together are not the same text.
        let shift = seq * 7919;
        (at..at + n)
            .map(|i| self.source[(i + shift) % self.source.len()])
            .collect()
    }

    fn profiled(
        &self,
        pass: &mut Qwen4Pass,
        state: &mut Qwen4State,
        tokens: &[u32],
        profile: &mut Profile,
    ) -> Result<f64, Box<dyn std::error::Error>> {
        Cuda::synchronize(&self.stream)?;
        let start = Instant::now();
        let mut last = start;
        let stream = Arc::clone(&self.stream);
        pass.run_with_waypoints(
            &self.stream,
            &self.model,
            state,
            tokens,
            &mut |name, _, _| {
                Cuda::synchronize(&stream).expect("the device drains");
                let now = Instant::now();
                let entry = profile.sections.entry(Profile::section(name)).or_default();
                entry.0 += (now - last).as_secs_f64();
                entry.1 += 1;
                last = now;
            },
        )?;
        Cuda::synchronize(&self.stream)?;
        let end = Instant::now();
        let entry = profile.sections.entry("lm head").or_default();
        entry.0 += (end - last).as_secs_f64();
        entry.1 += 1;
        Ok((end - start).as_secs_f64())
    }
}

/// The passes a measurement runs through, as the serving runtime holds
/// them: a wide pass that runs any piece of `MIN_PARTIAL_ROWS` rows or
/// more, under that a pass a power of two, the one-row step, and for
/// sequences decoded together a pass of a row each.
///
/// Boxed where it is made: a set is 52 KB, and the two arms of an A/B held
/// by value were a fifth of a megabyte of `run`'s frame.
struct Passes {
    wide: Qwen4Pass,
    narrow: Vec<Qwen4Pass>,
    step: Qwen4Pass,
    batch: Option<Qwen4Pass>,
    /// `LLMCUDA_BENCH_EVERY_HEAD`, read with the switches of the passes.
    every_head: bool,
}

impl Passes {
    fn new(
        ctx: &Arc<cudarc::driver::CudaContext>,
        stream: &Arc<cudarc::driver::CudaStream>,
        model: &Qwen4Model,
        width: usize,
        seqs: usize,
        max_seq: usize,
    ) -> Result<Box<Self>, Box<dyn std::error::Error>> {
        let mut wide = Qwen4Pass::new(ctx, stream, model, width)?;
        let mut narrow: Vec<Qwen4Pass> = Vec::new();
        let mut n = width.min(MIN_PARTIAL_ROWS);
        while n > 1 {
            n /= 2;
            narrow.push(Qwen4Pass::new(ctx, stream, model, n)?);
        }
        let mut step = Qwen4Pass::new(ctx, stream, model, 1)?;
        let batch = if seqs > 1 {
            let mut pass = Qwen4Pass::new(ctx, stream, model, seqs)?;
            pass.enable_batch(ctx, stream, model)?;
            pass.reserve(stream, model, max_seq)?;
            Some(pass)
        } else {
            None
        };
        wide.reserve(stream, model, max_seq)?;
        step.reserve(stream, model, max_seq)?;
        for pass in &mut narrow {
            pass.reserve(stream, model, max_seq)?;
        }
        Ok(Box::new(Self {
            wide,
            narrow,
            step,
            batch,
            every_head: std::env::var("LLMCUDA_BENCH_EVERY_HEAD").is_ok_and(|v| v == "1"),
        }))
    }
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let Some(path) = std::env::var_os("LLMCUDA_QWEN4_MODEL").map(PathBuf::from) else {
        warn!("SKIPPED: set LLMCUDA_QWEN4_MODEL to the first shard of a qwen4exp GGUF");
        return Ok(());
    };
    let placement = match std::env::var("LLMCUDA_QWEN4_ENGRAM").as_deref() {
        Ok("host") => EngramPlacement::Host,
        Ok("mapped") => EngramPlacement::Mapped,
        _ => EngramPlacement::Device,
    };
    let width = env_usize("LLMCUDA_BENCH_PASS", 512);
    let decode = env_usize("LLMCUDA_BENCH_DECODE", 64);
    let seqs = env_usize("LLMCUDA_BENCH_SEQS", 1).max(1);
    let mut depths: Vec<usize> = std::env::var("LLMCUDA_BENCH_DEPTHS")
        .unwrap_or_else(|_| "2048".to_owned())
        .split(',')
        .filter_map(|d| d.trim().parse().ok())
        .collect();
    depths.sort_unstable();
    let deepest = *depths.last().ok_or("no depth to measure at")?;
    let max_seq = deepest + width + 2 * decode + 64;

    let ctx = Cuda::open(0)?;
    let stream = Cuda::default_stream(&ctx);
    let used = || -> Result<f64, Box<dyn std::error::Error>> {
        let (free, total) = llmcuda_cuda::memory_info(&ctx)?;
        Ok((total - free) as f64 / (1u64 << 20) as f64)
    };
    let at_start = used()?;
    let loading = Instant::now();
    let file = Arc::new(GgufFile::open(&path)?);
    let model = Qwen4Model::load(&ctx, &stream, &file, placement)?;
    Cuda::synchronize(&stream)?;
    let after_model = used()?;
    info!(
        "loaded in {:.0} s: weights {:.0} MiB, n-gram table {placement:?}",
        loading.elapsed().as_secs_f64(),
        after_model - at_start
    );

    let vocab = model.config().vocab_size;
    let source: Vec<u32> = match std::env::var_os("LLMCUDA_BENCH_TOKENS_FILE") {
        Some(file) => std::fs::read_to_string(file)?
            .split(|c: char| !c.is_ascii_digit())
            .filter_map(|t| t.parse().ok())
            .filter(|&t| t < vocab)
            .collect(),
        None => {
            warn!("no LLMCUDA_BENCH_TOKENS_FILE: pseudo-random ids, which route unlike text");
            let mut x = 0x5EED_6D17_2026u64;
            (0..65536)
                .map(|_| {
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    (x % u64::from(vocab)) as u32
                })
                .collect()
        }
    };
    if source.is_empty() {
        return Err("the token file holds no ids".into());
    }

    // One set of passes, or with `LLMCUDA_BENCH_AB` one an arm: the passes
    // read their switches when they are built, so the two arms differ by
    // the variable alone and share the model, the card and the load.
    let ab = std::env::var("LLMCUDA_BENCH_AB").ok();
    let mut arms: Vec<(String, Box<Passes>)> = Vec::new();
    match &ab {
        None => arms.push((
            String::new(),
            Passes::new(&ctx, &stream, &model, width, seqs, max_seq)?,
        )),
        Some(spec) => {
            let (name, values) = spec.split_once('=').unwrap_or((spec, "1"));
            let before = std::env::var_os(name);
            let set = values.split(',').map(|value| (true, value));
            for (on, value) in [(false, "")].into_iter().chain(set) {
                // SAFETY: the only thread there is; the workers a pass may
                // start are not started yet, and read nothing of the
                // environment after their construction.
                unsafe {
                    if on {
                        std::env::set_var(name, value);
                    } else {
                        std::env::remove_var(name);
                    }
                }
                let label = if on {
                    format!("[{name}={value}] ")
                } else {
                    format!("[{name} unset] ")
                };
                arms.push((
                    label,
                    Passes::new(&ctx, &stream, &model, width, seqs, max_seq)?,
                ));
            }
            // SAFETY: as above.
            unsafe {
                match before {
                    Some(v) => std::env::set_var(name, v),
                    None => std::env::remove_var(name),
                }
            }
        }
    }
    Cuda::synchronize(&stream)?;
    let bench = Bench {
        stream: Arc::clone(&stream),
        model,
        source,
    };
    let mut host_logits = vec![0f32; vocab as usize];

    // A mapped table's rows are page faults the first time they are read:
    // the first round is the disk and is not reported. With two arms every
    // round after it is a pair, the arms alternating.
    let warm = usize::from(placement == EngramPlacement::Mapped);
    let rounds = warm
        + match &ab {
            Some(_) => env_usize("LLMCUDA_BENCH_ROUNDS", 3),
            None => 1,
        };
    for round in 0..rounds {
        let report = round >= warm;
        // The arm that runs second finds a warmer card: turns about.
        if round > 0 {
            arms.reverse();
        }
        for (label, passes) in &mut arms {
            let Passes {
                wide,
                narrow,
                step,
                batch,
                every_head,
            } = &mut **passes;
            let mut states: Vec<Qwen4State> = (0..seqs)
                .map(|_| wide.new_state(&stream, &bench.model, max_seq))
                .collect::<Result<_, _>>()?;
            Cuda::synchronize(&stream)?;
            if round == 0 {
                info!(
                    "{label}passes of {width} rows and narrower, {seqs} sequence(s) of {max_seq}: \
                     {:.0} MiB in use",
                    used()? - after_model
                );
            }

            for &depth in &depths {
                // --- prefill to the depth ------------------------------------
                Cuda::synchronize(&stream)?;
                let start = Instant::now();
                let mut rows = 0usize;
                for (s, state) in states.iter_mut().enumerate() {
                    while state.position() < depth {
                        let n = next_piece(depth - state.position(), width);
                        let pass = if wide.takes(n) {
                            &mut *wide
                        } else {
                            narrow.iter_mut().find(|p| p.takes(n)).unwrap_or(&mut *step)
                        };
                        let tokens = bench.tokens(s, state.position(), n);
                        let asked = *every_head || state.position() + n == depth;
                        pass.run_piece(&stream, &bench.model, state, &tokens, asked)?;
                        rows += n;
                    }
                }
                Cuda::synchronize(&stream)?;
                let seconds = start.elapsed().as_secs_f64();
                if rows > 0 && report {
                    info!(
                        "{label}prefill to {depth}: {rows} rows in {:.3} s, {:.0} tok/s",
                        seconds,
                        rows as f64 / seconds
                    );
                }

                // --- one attributed pass -------------------------------------
                if ab.is_none() {
                    let mut profile = Profile::default();
                    let tokens = bench.tokens(0, states[0].position(), width);
                    let total = bench.profiled(wide, &mut states[0], &tokens, &mut profile)?;
                    if report {
                        profile.report(&format!("one {width}-row pass at {depth}"), total);
                    }
                }

                // --- decode --------------------------------------------------
                let mut next: Vec<u32> = (0..seqs)
                    .map(|s| bench.tokens(s, states[s].position(), 1)[0])
                    .collect();
                // `LLMCUDA_BENCH_HOST_CHOICE=1` reads each row of logits back
                // and takes its argmax on the host, as a sampled request's
                // step does.
                let host_choice =
                    std::env::var("LLMCUDA_BENCH_HOST_CHOICE").is_ok_and(|v| v == "1");
                let mut chosen = vec![0i32; seqs];
                let mut trace: Vec<u32> = Vec::new();
                for timed in 0..2 {
                    Cuda::synchronize(&stream)?;
                    let start = Instant::now();
                    for _ in 0..decode {
                        match batch.as_mut() {
                            None => {
                                step.run(&stream, &bench.model, &mut states[0], &[next[0]])?;
                                if host_choice {
                                    Cuda::copy_to_host(
                                        &stream,
                                        step.logits().ok_or("the step left no logits")?,
                                        0,
                                        &mut host_logits,
                                    )?;
                                    next[0] = argmax(&host_logits);
                                } else {
                                    next[0] = step.greedy(&stream)? as u32;
                                }
                            }
                            Some(pass) => {
                                let mut together: Vec<&mut Qwen4State> =
                                    states.iter_mut().collect();
                                pass.run_batch(&stream, &bench.model, &mut together, &next)?;
                                if host_choice {
                                    let logits = pass.batch_logits().expect("enabled above");
                                    for (row, token) in next.iter_mut().enumerate() {
                                        Cuda::copy_to_host(
                                            &stream,
                                            logits,
                                            row * vocab as usize,
                                            &mut host_logits,
                                        )?;
                                        *token = argmax(&host_logits);
                                    }
                                } else {
                                    pass.greedy_batch(&stream, &mut chosen)?;
                                    for (token, &id) in next.iter_mut().zip(&chosen) {
                                        *token = id as u32;
                                    }
                                }
                            }
                        }
                        trace.extend_from_slice(&next);
                    }
                    let seconds = start.elapsed().as_secs_f64();
                    if timed == 1 && report {
                        // What was generated, so that two runs can be told
                        // to have decoded the same tokens.
                        let digest = trace.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &t| {
                            (h ^ u64::from(t)).wrapping_mul(0x0000_0100_0000_01b3)
                        });
                        info!(
                            "{label}decode at {depth}, {seqs} sequence(s): {:.1} tok/s aggregate, \
                             {:.2} ms a step, tokens {digest:016x}",
                            (decode * seqs) as f64 / seconds,
                            seconds / decode as f64 * 1e3
                        );
                    }
                }

                if ab.is_none() {
                    let mut profile = Profile::default();
                    let mut total = 0.0;
                    const STEPS: usize = 8;
                    for _ in 0..STEPS {
                        total += bench.profiled(step, &mut states[0], &[next[0]], &mut profile)?;
                    }
                    for (seconds, _) in profile.sections.values_mut() {
                        *seconds /= STEPS as f64;
                    }
                    if report {
                        profile
                            .report(&format!("one decode step at {depth}"), total / STEPS as f64);
                    }
                }
            }
        }
    }
    Ok(())
}
