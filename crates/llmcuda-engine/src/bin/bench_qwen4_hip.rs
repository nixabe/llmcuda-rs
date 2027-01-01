//! `qwen4exp` on the HIP backend: prefill and decode throughput, and device
//! time by stage.
//!
//! ```text
//! bench_qwen4 <first shard> [--depth N] [--pass N] [--steps N] [--engram host|mapped]
//!             [--max-seq N] [--host-expert-layers N] [--seed N] [--engram-table <gguf>]
//!             [--group N] [--windows N] [--host-expert-cache N]
//! ```
//!
//! Prefills `depth` positions in passes of `pass` (default 4096 in 512),
//! then decodes `steps` single positions (default 64) after them. The
//! logits of the last pass, or group of them, are asked for and no
//! other's, as the server asks for a prompt's (`Qwen4Pass::run_piece`), so
//! a prefill in one piece is the last alone. Token ids
//! are arbitrary but fixed by `--seed` (default 0): a run with a new seed
//! reads n-gram table rows no earlier run read, so a mapped table is read
//! cold. The sequence is allocated for `depth + 2 *
//! steps` positions, or `--max-seq` if that is more. `--host-expert-layers`
//! keeps the routed experts of the first N layers in host memory, as the
//! server's option of that name, and so do `--host-expert-cache` (0 here
//! unless given) and `--engram-table`. `--group N`
//! runs the prefill's passes N at a time layer by layer
//! (`Qwen4Pass::run_group`'s way), as the server does with a grant of several;
//! a line a group. The last step's logits are hashed by their bits at the
//! end, so runs that must agree can be held to it. `--windows N` then times N
//! passes of every width from 1 to 32 rows with a row of logits each
//! (`Qwen4Pass::run_rows`), unprofiled by the host clock: what a drafter's
//! verification window costs against a step. Times are HIP events around every stage of every
//! pass (`Profile`), so the stage split and the totals are device time; the
//! decode figure is device time a step too, with no sampling or host round
//! trip. Then as many steps again unprofiled, by the host clock: a step's
//! wall time and the part of it spent enqueuing, which says whether the
//! decode is bound by the device or by the host's launches (the stage
//! events themselves cost the host time, so a profile that marks finely
//! starves the device and overstates every stage). Pin the device with
//! `HIP_VISIBLE_DEVICES`.
//!
//! The attention caches are in the format `LLMCUDA_CACHE_TYPE_K` and
//! `LLMCUDA_CACHE_TYPE_V` say, f16 by default, as the server's options. The
//! device memory in use is reported after the weights, the passes and the
//! sequence of `depth` positions are allocated.

use std::sync::Arc;

use llmcuda_backend::Backend;
use llmcuda_engine::models::qwen4exp::hip::{EngramPlacement, Profile, Qwen4Model, Qwen4Pass};
use llmcuda_gguf::GgufFile;
use llmcuda_hip::Hip;
use tracing::info;

fn flag(args: &[String], name: &str) -> Option<String> {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1).cloned())
}

fn main() {
    let args = llmcuda_log::init_from_args();
    let Some(path) = args.first().filter(|a| !a.starts_with("--")) else {
        tracing::error!("usage: bench_qwen4 <first shard> [--depth N] [--pass N] [--steps N]");
        std::process::exit(2);
    };
    let num = |name: &str, default: usize| {
        flag(&args, name).map_or(default, |v| v.parse().expect("a number"))
    };
    let (depth, pass, steps) = (num("--depth", 4096), num("--pass", 512), num("--steps", 64));
    let group = num("--group", 1);
    let placement = match flag(&args, "--engram").as_deref() {
        Some("host") => EngramPlacement::Host,
        None | Some("mapped") => EngramPlacement::Mapped,
        Some(other) => panic!("--engram {other}: host or mapped"),
    };
    assert!(
        pass > 0 && group > 0 && depth.is_multiple_of(pass * group),
        "--depth must be whole groups of passes"
    );

    let file = Arc::new(GgufFile::open(path).expect("the model parses"));
    let ctx = Hip::open(0).expect("device 0");
    let stream = Hip::default_stream(&ctx);
    let started = std::time::Instant::now();
    let used = || {
        let (free, total) = llmcuda_hip::memory_info(&ctx).expect("memory info");
        (total - free) as f64 / f64::from(1u32 << 30)
    };
    let at_start = used();
    let host_experts = num("--host-expert-layers", 0);
    let table = flag(&args, "--engram-table")
        .map(|path| Arc::new(GgufFile::open(path).expect("the table parses")));
    let mut model = Qwen4Model::load_with_table(
        &ctx,
        &stream,
        &file,
        placement,
        table.as_ref(),
        host_experts,
    )
    .expect("the model loads");
    model
        .cache_host_experts(&stream, num("--host-expert-cache", 0))
        .expect("the expert caches are made");
    let kv = llmcuda_model::config::KvCacheTypes::from_env().expect("the cache types parse");
    model.set_kv_cache(kv).expect("the cache format is served");
    let weights = used();
    info!(
        "loaded in {:.1} s: {:.2} GiB on the device ({:.2} GiB before), caches K {} V {}, \
         {host_experts} layers' experts in host memory",
        started.elapsed().as_secs_f32(),
        weights - at_start,
        at_start,
        kv.k,
        kv.v
    );

    let vocab = model.config().vocab_size;
    let seed = num("--seed", 0) as u64;
    let token =
        |i: usize| ((i as u64 * 7919 + 13 + seed * 104_729) % u64::from(vocab.min(150_000))) as u32;
    let mut prefill = Qwen4Pass::new(&ctx, &stream, &model, pass).expect("a pass");
    let mut step = Qwen4Pass::new(&ctx, &stream, &model, 1).expect("a step");
    let windows = num("--windows", 0);
    const WINDOW_WIDTHS: [usize; 7] = [1, 2, 3, 4, 8, 16, 32];
    let window_rows = (windows + 1) * WINDOW_WIDTHS.iter().sum::<usize>();
    let max_seq = (depth + 2 * steps + window_rows).max(num("--max-seq", 0));
    prefill
        .reserve(&stream, &model, max_seq)
        .expect("indexer scratch");
    step.reserve(&stream, &model, max_seq)
        .expect("indexer scratch");
    if group > 1 {
        prefill
            .reserve_group(&stream, &model, group)
            .expect("group room");
    }
    let mut profile = Profile::new(&ctx, 1024 * group).expect("events");

    let passes = used();
    // One pass first, unmeasured: the kernels compile and load on first use.
    {
        let mut warm = prefill
            .new_state(&stream, &model, pass + 1)
            .expect("a sequence");
        let ids: Vec<u32> = (0..pass).map(token).collect();
        prefill
            .run(&stream, &model, &mut warm, &ids)
            .expect("the pass runs");
        step.run(&stream, &model, &mut warm, &[token(pass)])
            .expect("the step runs");
        Hip::synchronize(&stream).expect("the device finishes");
    }

    let mut state = prefill
        .new_state(&stream, &model, max_seq)
        .expect("a sequence");
    Hip::synchronize(&stream).expect("the device finishes");
    let all_in = used();
    info!(
        "device memory: passes and their scratch {:.2} GiB, a sequence of {max_seq} {:.2} GiB; \
         {:.2} GiB in use by everything, this process {:.2}",
        passes - weights,
        all_in - passes,
        all_in,
        all_in - at_start
    );
    let mut sum: Vec<(String, f32)> = Vec::new();
    let add = |profile: &Profile, sum: &mut Vec<(String, f32)>| {
        for (label, ms) in profile.totals().expect("the events complete") {
            match sum.iter_mut().find(|(l, _)| *l == label) {
                Some(entry) => entry.1 += ms,
                None => sum.push((label, ms)),
            }
        }
    };
    let span = pass * group;
    // Device time misses what the device waits for the host (reading the
    // embedding rows, say) before a pass's first kernel; the wall clock,
    // the profile's reads included, does not.
    let prefill_started = std::time::Instant::now();
    for p in 0..depth / span {
        let ids: Vec<u32> = (p * span..(p + 1) * span).map(token).collect();
        profile.clear();
        let last = (p + 1) * span == depth;
        prefill
            .run_piece_profiled(&stream, &model, &mut state, &ids, last, Some(&mut profile))
            .expect("the pass runs");
        let totals = profile.totals().expect("the events complete");
        let ms: f32 = totals.iter().map(|(_, ms)| ms).sum();
        info!(
            "pass {p:>3} (positions {:>6}..{:>6}): {ms:8.1} ms, {:7.1} positions/s",
            p * span,
            (p + 1) * span,
            span as f32 * 1000.0 / ms
        );
        add(&profile, &mut sum);
    }
    let prefill_wall = prefill_started.elapsed().as_secs_f32();
    let all: f32 = sum.iter().map(|(_, ms)| ms).sum();
    info!(
        "prefill {depth} positions in passes of {pass}: {all:.1} ms device time, {:.1} positions/s; \
         {:.1} s wall, {:.1} positions/s",
        depth as f32 * 1000.0 / all,
        prefill_wall,
        depth as f32 / prefill_wall
    );
    for (label, ms) in &sum {
        info!("  {label:<12} {ms:>9.2} ms  {:>5.1}%", 100.0 * ms / all);
    }

    let mut sum = Vec::new();
    for i in 0..steps {
        profile.clear();
        step.run_profiled(
            &stream,
            &model,
            &mut state,
            &[token(depth + i)],
            Some(&mut profile),
        )
        .expect("the step runs");
        add(&profile, &mut sum);
    }
    let all: f32 = sum.iter().map(|(_, ms)| ms).sum();
    info!(
        "decode {steps} steps after {depth}: {:.3} ms a step device time, {:.1} tokens/s",
        all / steps as f32,
        steps as f32 * 1000.0 / all
    );
    for (label, ms) in &sum {
        info!(
            "  {label:<12} {:>9.3} ms a step  {:>5.1}%",
            ms / steps as f32,
            100.0 * ms / all
        );
    }

    // The same steps unprofiled, by the host clock: what enqueuing a step
    // costs, and a step's wall time when the device is kept fed. Where the
    // two are close the decode is bound by the host's launches, and the
    // device time above is mostly the device waiting for them.
    Hip::synchronize(&stream).expect("the device finishes");
    let (mut enqueue, started) = (std::time::Duration::ZERO, std::time::Instant::now());
    for i in 0..steps {
        let at = std::time::Instant::now();
        step.run(&stream, &model, &mut state, &[token(depth + steps + i)])
            .expect("the step runs");
        enqueue += at.elapsed();
    }
    Hip::synchronize(&stream).expect("the device finishes");
    let wall = started.elapsed();
    let mut logits = vec![0.0f32; vocab as usize];
    Hip::copy_to_host(
        &stream,
        step.logits().expect("the step's logits"),
        0,
        &mut logits,
    )
    .expect("read back");
    Hip::synchronize(&stream).expect("the device finishes");
    let checksum = logits.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, v| {
        (h ^ u64::from(v.to_bits())).wrapping_mul(0x0100_0000_01b3)
    });
    info!(
        "decode {steps} more steps unprofiled: {:.3} ms a step wall, {:.3} ms of it enqueuing",
        wall.as_secs_f64() * 1000.0 / steps as f64,
        enqueue.as_secs_f64() * 1000.0 / steps as f64
    );
    info!("checksum of the last step's logits: {checksum:016x}");

    let mut at = depth + 2 * steps;
    for width in WINDOW_WIDTHS.into_iter().filter(|_| windows > 0) {
        let mut window = Qwen4Pass::new(&ctx, &stream, &model, width).expect("a window");
        window
            .reserve(&stream, &model, max_seq)
            .expect("indexer scratch");
        window.prepare_rows(&stream, &model).expect("row logits");
        let mut best = f64::MAX;
        let mut total = 0.0;
        for _ in 0..windows {
            let ids: Vec<u32> = (at..at + width).map(token).collect();
            at += width;
            let started = std::time::Instant::now();
            window
                .run_rows(&stream, &model, &mut state, &ids)
                .expect("the window runs");
            Hip::synchronize(&stream).expect("the device finishes");
            let ms = started.elapsed().as_secs_f64() * 1000.0;
            best = best.min(ms);
            total += ms;
        }
        if width <= 4 {
            let ids: Vec<u32> = (at..at + width).map(token).collect();
            at += width;
            profile.clear();
            window
                .run_profiled(&stream, &model, &mut state, &ids, Some(&mut profile))
                .expect("the window runs");
            let line: Vec<String> = profile
                .totals()
                .expect("the events complete")
                .iter()
                .map(|(label, ms)| format!("{label} {ms:.2}"))
                .collect();
            info!("  {width} rows by stage, ms: {}", line.join(", "));
        }
        let mean = total / windows as f64;
        info!(
            "window of {width:>2} rows: {mean:7.3} ms mean, {best:7.3} best, {:6.3} ms a row",
            mean / width as f64
        );
    }
}
