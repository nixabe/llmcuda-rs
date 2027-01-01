//! `qwen4exp` on the HIP backend against the CPU reference, on the real
//! weights.
//!
//! The forward (`llmcuda-engine/src/models/qwen4exp/hip`) runs a prompt as one prefill
//! pass and then a few single-position steps; `llmcuda_kernels::qwen4` runs
//! the same tokens from position zero in one piece. The last position's
//! logits are compared at each point, so the prefill products, the chunked
//! Gated DeltaNet scan, the decode step, the carried convolution, cache and
//! n-gram state are all on the path.
//!
//! Needs the model (`LLMCUDA_QWEN4_MODEL`, the first shard) and a HIP
//! device; skips without either. The prompts held to the reference are
//! short, so every attention layer reads every earlier position: the
//! indexer's block selection is not held to it here (`llmcuda-hip`'s
//! `gq_differential` holds the sparse attention kernel to its reference).
//! The one test deep enough to read sparsely compares the forward with
//! itself (`a_piece_without_logits_leaves_the_same_state`).
//!
//! ## What agreement means here
//!
//! The device products contract int8-quantized activations, as llama.cpp's
//! do; the reference keeps them fp32. On UD-IQ2_S every operator agrees to
//! 0.9999 at layer 0 (`every_layer_tracks_the_reference`), and the
//! separation then grows smoothly, mostly through the routed experts'
//! outputs, where a near-tie for the eighth expert goes the other way:
//! the residual is at 0.995 by layer 40, and a position's logits land
//! anywhere from 0.983 to 0.999 (measured over positions 8-12), the argmax
//! the same at every one. A wrong operator shows as a step at its layer.
//!
//! The steps are also held to a pass over the same positions at once,
//! which shares their arithmetic: measured 0.9983 at worst, the difference
//! being the decode step's and the chunked scan's summation orders, and
//! the experts those flip.

#[allow(dead_code)]
#[path = "qwen4_common/mod.rs"]
mod qwen4_common;

use std::sync::Arc;

use llmcuda_backend::Backend;
use llmcuda_engine::cache::buffer::Home;
use llmcuda_engine::models::qwen4exp::hip::{
    EngramPlacement, Qwen4Checkpoint, Qwen4Model, Qwen4Pass,
};
use llmcuda_hip::Hip;
use llmcuda_kernels::compare::compare;
use llmcuda_kernels::qwen4;

/// One test at a time on the device. Each loads the 12 GiB model: run
/// together, cargo's test threads oversubscribe the 16 GiB card, the
/// driver spills into host memory, and on a 32 GiB host that exhausted
/// the commit limit and took the machine down.
static DEVICE: std::sync::Mutex<()> = std::sync::Mutex::new(());

const LOGIT_COSINE: f32 = 0.98;
/// Floor on the residual after every layer, free-running: the CUDA
/// reference test's floor for the reference against llama.cpp.
const FREE_RUNNING_COSINE: f32 = 0.99;
const LOGIT_MAX_ABS: f32 = 2.5;
/// Floor on the steps' logits against one pass over the same positions.
const CARRIED_COSINE: f32 = 0.997;

fn argmax(x: &[f32]) -> usize {
    x.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i)
        .expect("non-empty")
}

#[test]
fn prefill_then_steps_match_the_reference() {
    let _device = DEVICE
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let Some(file) = qwen4_common::model() else {
        return;
    };
    let Ok(ctx) = Hip::open(0) else {
        println!("SKIPPED: no HIP device");
        return;
    };
    let file = Arc::new(file);
    let stream = Hip::default_stream(&ctx);
    let model =
        Qwen4Model::load(&ctx, &stream, &file, EngramPlacement::Mapped).expect("the model loads");

    // Any ids would do. The last one repeats the second, so a position's
    // n-gram rows are not all distinct.
    let tokens: Vec<u32> = vec![
        760, 3974, 13477, 38063, 34088, 916, 279, 15678, 5562, 13, 576, 3974,
    ];
    let prefill = 8;

    let h = qwen4_common::hparams(&file);
    let w = qwen4_common::FileWeights::new(&file);

    let mut prefill_pass = Qwen4Pass::new(&ctx, &stream, &model, prefill).expect("a pass");
    let mut step = Qwen4Pass::new(&ctx, &stream, &model, 1).expect("a step");
    let mut state = prefill_pass
        .new_state(&stream, &model, 64)
        .expect("a sequence");
    let vocab = h.config.vocab_size as usize;
    let mut got = vec![0.0f32; vocab];

    for end in prefill..=tokens.len() {
        if end == prefill {
            prefill_pass
                .run(&stream, &model, &mut state, &tokens[..prefill])
                .expect("the prefill runs");
            Hip::copy_to_host(
                &stream,
                prefill_pass.logits().expect("the run's logits"),
                0,
                &mut got,
            )
            .expect("read back");
        } else {
            step.run(&stream, &model, &mut state, &tokens[end - 1..end])
                .expect("the step runs");
            Hip::copy_to_host(
                &stream,
                step.logits().expect("the run's logits"),
                0,
                &mut got,
            )
            .expect("read back");
        }
        Hip::synchronize(&stream).expect("the device finishes");

        // The same positions as one fresh pass: the device's own arithmetic,
        // so what differs from the steps is only the state they carried.
        let mut whole = Qwen4Pass::new(&ctx, &stream, &model, end).expect("a pass");
        let mut fresh = whole.new_state(&stream, &model, 64).expect("a sequence");
        whole
            .run(&stream, &model, &mut fresh, &tokens[..end])
            .expect("the pass runs");
        let mut one = vec![0.0f32; vocab];
        Hip::copy_to_host(
            &stream,
            whole.logits().expect("the run's logits"),
            0,
            &mut one,
        )
        .expect("read back");
        Hip::synchronize(&stream).expect("the device finishes");
        let carried = compare(&got, &one);

        let hidden = qwen4::hidden_states(&h, &w, &tokens[..end], &mut |_, _, _| {});
        let n = h.config.hidden_size as usize;
        let want = qwen4::logits(&h, &w, &hidden[(end - 1) * n..][..n]);
        let c = compare(&got, &want);
        let c_one = compare(&one, &want);
        println!(
            "{end:>2} positions ({}): against the reference cosine {:.5}, max-abs {:.3}, \
             argmax {} / {}; one pass against the reference {:.5}; \
             against one pass cosine {:.6}, max-abs {:.4}",
            if end == prefill { "prefill" } else { "step" },
            c.cosine_similarity,
            c.max_abs_error,
            argmax(&got),
            argmax(&want),
            c_one.cosine_similarity,
            carried.cosine_similarity,
            carried.max_abs_error,
        );
        assert!(
            c.cosine_similarity >= LOGIT_COSINE && c.max_abs_error <= LOGIT_MAX_ABS,
            "{end} positions: {c:?}"
        );
        assert_eq!(argmax(&got), argmax(&want), "{end} positions: the argmax");
        assert!(
            carried.cosine_similarity >= CARRIED_COSINE,
            "{end} positions against one pass: {carried:?}"
        );
    }
}

/// The residual after every layer, against the reference's, for one pass:
/// where a wrong operator would show as a step at its layer, rounding
/// separates the two smoothly.
#[test]
fn every_layer_tracks_the_reference() {
    let _device = DEVICE
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let Some(file) = qwen4_common::model() else {
        return;
    };
    let Ok(ctx) = Hip::open(0) else {
        println!("SKIPPED: no HIP device");
        return;
    };
    let file = Arc::new(file);
    let stream = Hip::default_stream(&ctx);
    let model =
        Qwen4Model::load(&ctx, &stream, &file, EngramPlacement::Mapped).expect("the model loads");
    // Forty positions: wide enough that the pass takes the wave-matrix
    // products for its projections (16 columns) and its routed experts (32
    // positions), which the decode-width test above never reaches.
    let tokens: Vec<u32> = (0..40u32).map(|i| (i * 7919 + 13) % 150_000).collect();
    let t = tokens.len();

    let h = qwen4_common::hparams(&file);
    let w = qwen4_common::FileWeights::new(&file);
    let mut want: Vec<(String, usize, Vec<f32>)> = Vec::new();
    qwen4::hidden_states(&h, &w, &tokens, &mut |name, layer, values| {
        want.push((name.to_owned(), layer, values.to_vec()));
    });

    let mut got: Vec<(String, usize, Vec<f32>)> = Vec::new();
    let mut pass = Qwen4Pass::new(&ctx, &stream, &model, t).expect("a pass");
    let mut state = pass.new_state(&stream, &model, 64).expect("a sequence");
    pass.run_with_waypoints(
        &stream,
        &model,
        &mut state,
        &tokens,
        &mut |name, layer, buf| {
            let mut host = vec![0.0f32; Hip::buffer_len(buf)];
            Hip::copy_to_host(&stream, buf, 0, &mut host).expect("read back");
            Hip::synchronize(&stream).expect("the device finishes");
            got.push((name.to_owned(), layer, host));
        },
    )
    .expect("the pass runs");

    let mut worst = f32::INFINITY;
    for (name, layer, values) in &got {
        // The reference taps a node once a layer per occurrence; match the
        // first not yet taken.
        let Some(at) = want.iter().position(|(n, l, _)| n == name && l == layer) else {
            continue;
        };
        let (_, _, reference) = want.remove(at);
        let c = compare(&values[..reference.len()], &reference);
        let width = reference.len() / t;
        let last = compare(
            &values[(t - 1) * width..][..width],
            &reference[(t - 1) * width..],
        );
        println!(
            "{name:<16} {:>3}: cosine {:.5} (last position {:.5}), max-abs {:.4}",
            if *layer == usize::MAX {
                "-".to_owned()
            } else {
                layer.to_string()
            },
            c.cosine_similarity,
            last.cosine_similarity,
            c.max_abs_error
        );
        if name == "l_last" {
            worst = worst.min(c.cosine_similarity);
        }
    }
    println!("worst residual cosine {worst:.5}");
    assert!(
        worst >= FREE_RUNNING_COSINE,
        "worst residual cosine {worst}"
    );
}

/// An n-gram table given in place of the model's (`load_with_table`, the
/// server's `--engram-table`) is the one the rows are read from.
///
/// Needs `LLMCUDA_QWEN4_ENGRAM_TABLE` besides the model: a GGUF holding a
/// table of the model's shape, such as one of the `engram-*.gguf` files
/// published beside a quant. A pass's logits with it are compared with the
/// same pass's on the model's own table: identical when the file carries
/// the same rows (a copy of the model's table, which is how this was run),
/// and close, not identical, for a table in another format.
#[test]
fn an_alternate_table_is_the_one_read() {
    let _device = DEVICE
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let Some(file) = qwen4_common::model() else {
        return;
    };
    let Some(table) = std::env::var_os("LLMCUDA_QWEN4_ENGRAM_TABLE") else {
        println!("SKIPPED: LLMCUDA_QWEN4_ENGRAM_TABLE is not set");
        return;
    };
    let Ok(ctx) = Hip::open(0) else {
        println!("SKIPPED: no HIP device");
        return;
    };
    let (file, stream) = (Arc::new(file), Hip::default_stream(&ctx));
    let table = Arc::new(llmcuda_gguf::GgufFile::open(&table).expect("the table file opens"));
    let tokens: Vec<u32> = vec![760, 3974, 13477, 38063, 34088, 916, 279, 15678, 5562, 13];
    let logits = |table: Option<&Arc<llmcuda_gguf::GgufFile>>| {
        let model =
            Qwen4Model::load_with_table(&ctx, &stream, &file, EngramPlacement::Mapped, table, 0)
                .expect("the model loads");
        let mut pass = Qwen4Pass::new(&ctx, &stream, &model, tokens.len()).expect("a pass");
        let mut state = pass.new_state(&stream, &model, 64).expect("a sequence");
        pass.run(&stream, &model, &mut state, &tokens)
            .expect("the pass runs");
        let mut out = vec![0.0f32; model.config().vocab_size as usize];
        Hip::copy_to_host(
            &stream,
            pass.logits().expect("the run's logits"),
            0,
            &mut out,
        )
        .expect("read back");
        out
    };
    let own = logits(None);
    let other = logits(Some(&table));
    let r = compare(&other, &own);
    println!(
        "alternate table against the model's: cosine {:.6}, max-abs {:.4}, argmax {} / {}",
        r.cosine_similarity,
        r.max_abs_error,
        argmax(&other),
        argmax(&own)
    );
    assert!(r.cosine_similarity >= LOGIT_COSINE, "{r:?}");
    assert_eq!(argmax(&other), argmax(&own));
}

/// The attention caches in q8_0 (`set_kv_cache`, the server's
/// `--cache-type-k q8_0 --cache-type-v q8_0`): a prefill and four steps,
/// each position's logits held to the reference's floors as the binary16
/// cache is, and compared with the binary16 cache's.
#[test]
fn a_q8_0_cache_tracks_the_reference() {
    let _device = DEVICE
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    use llmcuda_model::config::{KvCacheType, KvCacheTypes};
    let Some(file) = qwen4_common::model() else {
        return;
    };
    let Ok(ctx) = Hip::open(0) else {
        println!("SKIPPED: no HIP device");
        return;
    };
    let (file, stream) = (Arc::new(file), Hip::default_stream(&ctx));
    let tokens: Vec<u32> = vec![
        760, 3974, 13477, 38063, 34088, 916, 279, 15678, 5562, 13, 576, 3974,
    ];
    let prefill = 8;
    let run = |kv: KvCacheTypes| -> Vec<Vec<f32>> {
        let mut model = Qwen4Model::load(&ctx, &stream, &file, EngramPlacement::Mapped)
            .expect("the model loads");
        model.set_kv_cache(kv).expect("the format is served");
        let vocab = model.config().vocab_size as usize;
        let mut pass = Qwen4Pass::new(&ctx, &stream, &model, prefill).expect("a pass");
        let mut step = Qwen4Pass::new(&ctx, &stream, &model, 1).expect("a step");
        let mut state = pass.new_state(&stream, &model, 64).expect("a sequence");
        let mut out = Vec::new();
        for end in prefill..=tokens.len() {
            let mut got = vec![0.0f32; vocab];
            if end == prefill {
                pass.run(&stream, &model, &mut state, &tokens[..prefill])
                    .expect("the prefill runs");
                Hip::copy_to_host(
                    &stream,
                    pass.logits().expect("the run's logits"),
                    0,
                    &mut got,
                )
                .expect("read back");
            } else {
                step.run(&stream, &model, &mut state, &tokens[end - 1..end])
                    .expect("the step runs");
                Hip::copy_to_host(
                    &stream,
                    step.logits().expect("the run's logits"),
                    0,
                    &mut got,
                )
                .expect("read back");
            }
            Hip::synchronize(&stream).expect("the device finishes");
            out.push(got);
        }
        out
    };
    let half = run(KvCacheTypes::F16);
    let q8 = run(KvCacheTypes {
        k: KvCacheType::Q8_0,
        v: KvCacheType::Q8_0,
    });
    let h = qwen4_common::hparams(&file);
    let w = qwen4_common::FileWeights::new(&file);
    let n = h.config.hidden_size as usize;
    for (i, end) in (prefill..=tokens.len()).enumerate() {
        let hidden = qwen4::hidden_states(&h, &w, &tokens[..end], &mut |_, _, _| {});
        let want = qwen4::logits(&h, &w, &hidden[(end - 1) * n..][..n]);
        let c = compare(&q8[i], &want);
        let c_half = compare(&q8[i], &half[i]);
        println!(
            "{end:>2} positions: q8_0 against the reference cosine {:.5}, max-abs {:.3}, \
             argmax {} / {}; against binary16 cosine {:.6}",
            c.cosine_similarity,
            c.max_abs_error,
            argmax(&q8[i]),
            argmax(&want),
            c_half.cosine_similarity,
        );
        assert!(
            c.cosine_similarity >= LOGIT_COSINE && c.max_abs_error <= LOGIT_MAX_ABS,
            "{end} positions: {c:?}"
        );
        assert_eq!(argmax(&q8[i]), argmax(&want), "{end} positions: the argmax");
    }
}

/// Routed experts held in host memory (`load_with_table`'s
/// `host_expert_layers`, the server's `--host-expert-layers`) are the same
/// bytes read by the same kernels: a pass of 40 positions, which copies a
/// host layer's stacks to the device first, and twelve single-position
/// steps, which read them in place, give the logits of the model with every
/// expert on the device, bit for bit. So do the steps of a model whose host
/// layers each cache 32 experts on the device
/// (`Qwen4Model::cache_host_experts`, the server's `--host-expert-cache`):
/// twelve steps select up to 96 of a layer's experts, so slots are reused.
#[test]
fn host_resident_experts_change_nothing() {
    let _device = DEVICE
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let Some(file) = qwen4_common::model() else {
        return;
    };
    let Ok(ctx) = Hip::open(0) else {
        println!("SKIPPED: no HIP device");
        return;
    };
    let (file, stream) = (Arc::new(file), Hip::default_stream(&ctx));
    let tokens: Vec<u32> = (0..52u32).map(|i| (i * 7919 + 13) % 150_000).collect();
    let wide = 40;
    let run = |host_layers: usize, cached: usize| -> Vec<Vec<f32>> {
        let mut model = Qwen4Model::load_with_table(
            &ctx,
            &stream,
            &file,
            EngramPlacement::Mapped,
            None,
            host_layers,
        )
        .expect("the model loads");
        let held = model
            .cache_host_experts(&stream, cached)
            .expect("the caches are made");
        assert_eq!(held > 0, cached > 0 && host_layers > 0);
        let vocab = model.config().vocab_size as usize;
        let mut pass = Qwen4Pass::new(&ctx, &stream, &model, wide).expect("a pass");
        let mut step = Qwen4Pass::new(&ctx, &stream, &model, 1).expect("a step");
        let mut state = pass.new_state(&stream, &model, 64).expect("a sequence");
        let mut out = Vec::new();
        let mut read = |logits: &_| {
            let mut got = vec![0.0f32; vocab];
            Hip::copy_to_host(&stream, logits, 0, &mut got).expect("read back");
            Hip::synchronize(&stream).expect("the device finishes");
            out.push(got);
        };
        pass.run(&stream, &model, &mut state, &tokens[..wide])
            .expect("the pass runs");
        read(pass.logits().expect("the run's logits"));
        for p in wide..tokens.len() {
            step.run(&stream, &model, &mut state, &tokens[p..=p])
                .expect("the step runs");
            read(step.logits().expect("the run's logits"));
        }
        out
    };
    let device = run(0, 0);
    for (what, host) in [
        ("in host memory", run(6, 0)),
        ("in host memory, 32 cached", run(6, 32)),
    ] {
        let mut worst = 0.0f32;
        for (i, (a, b)) in host.iter().zip(&device).enumerate() {
            worst = worst.max(compare(a, b).max_abs_error);
            assert_eq!(a, b, "six layers' experts {what}: output {i} differs");
        }
        println!(
            "a pass of 40 and {} steps, six layers' experts {what} against none: max-abs {worst:e}",
            host.len() - 1
        );
    }
}

/// Passes run as a group (`Qwen4Pass::run_group`: every pass through a layer
/// before the next layer) are the same arithmetic as the passes one after
/// another, so every logit is the same bit for bit, and so is the state
/// they leave: the steps after them agree too. Four layers' experts in host
/// memory, so the group's single copy of each half of a layer's stacks is
/// on the path — every pass's gate and up products before any pass's down
/// products, each pass keeping what its first half leaves its second —
/// and two groups in a row, so is a copy kept from the group before.
#[test]
fn a_group_is_its_passes_one_after_another() {
    let _device = DEVICE
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let Some(file) = qwen4_common::model() else {
        return;
    };
    let Ok(ctx) = Hip::open(0) else {
        println!("SKIPPED: no HIP device");
        return;
    };
    let (file, stream) = (Arc::new(file), Hip::default_stream(&ctx));
    let wide = 32;
    let tokens: Vec<u32> = (0..6 * wide as u32 + 2)
        .map(|i| (i * 7919 + 13) % 150_000)
        .collect();
    let model = Qwen4Model::load_with_table(&ctx, &stream, &file, EngramPlacement::Mapped, None, 4)
        .expect("the model loads");
    let vocab = model.config().vocab_size as usize;
    let mut pass = Qwen4Pass::new(&ctx, &stream, &model, wide).expect("a pass");
    let mut step = Qwen4Pass::new(&ctx, &stream, &model, 1).expect("a step");
    pass.reserve_group(&stream, &model, 3).expect("group room");
    let read = |logits: &_| {
        let mut got = vec![0.0f32; vocab];
        Hip::copy_to_host(&stream, logits, 0, &mut got).expect("read back");
        Hip::synchronize(&stream).expect("the device finishes");
        got
    };
    // Cuts of the six passes: one at a time, and as 1 + 3 + 2.
    let mut outputs = Vec::new();
    for cut in [&[1usize, 1, 1, 1, 1, 1][..], &[1, 3, 2]] {
        let mut state = pass.new_state(&stream, &model, 256).expect("a sequence");
        let mut out = Vec::new();
        let mut at = 0;
        for &passes in cut {
            let piece = &tokens[at..at + passes * wide];
            if passes == 1 {
                pass.run(&stream, &model, &mut state, piece)
            } else {
                pass.run_group(&stream, &model, &mut state, piece)
            }
            .expect("the passes run");
            at += passes * wide;
            out.push((at, read(pass.logits().expect("the run's logits"))));
        }
        for p in at..tokens.len() {
            step.run(&stream, &model, &mut state, &tokens[p..=p])
                .expect("the step runs");
            out.push((p + 1, read(step.logits().expect("the run's logits"))));
        }
        outputs.push(out);
    }
    let (single, grouped) = (&outputs[0], &outputs[1]);
    for (at, logits) in grouped {
        let (_, same) = single
            .iter()
            .find(|(p, _)| p == at)
            .expect("the single passes end there too");
        let r = compare(logits, same);
        println!(
            "after {at} positions: grouped against single, max-abs {:e}",
            r.max_abs_error
        );
        assert_eq!(logits, same, "the logits after {at} positions differ");
    }
}

/// A prompt prefilled as the server does it (`Qwen4Pass::run_piece`, logits
/// asked of the last piece alone, whose others stop the last layer at what
/// the sequence keeps) against one whose every piece was asked for them:
/// the last piece's logits and the steps after it are the same bit for bit.
///
/// Deep enough that the later pieces, and every step, choose the blocks
/// they read, by the keys the last layer's indexer was left. In groups, in
/// passes alone and in passes narrow enough for the vector dots and the
/// one-row recurrence. Then again with the MTP block loaded, which reads
/// the residual the last layer leaves: a chain of its drafts is the same.
#[test]
fn a_piece_without_logits_leaves_the_same_state() {
    let _device = DEVICE
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let Some(file) = qwen4_common::model() else {
        return;
    };
    let Ok(ctx) = Hip::open(0) else {
        println!("SKIPPED: no HIP device");
        return;
    };
    let (file, stream) = (Arc::new(file), Hip::default_stream(&ctx));
    let token = |i: usize| ((i * 7919 + 13) % 150_000) as u32;
    // The last layer's experts on the device, and with every layer's in host
    // memory, where a layer left out is not copied in either.
    let cases = [
        (false, 6, "the device"),
        (false, usize::MAX, "the host"),
        (true, 6, "the device"),
    ];
    for (mtp, host_layers, home) in cases {
        let loaded = Qwen4Model::load_serving(
            &ctx,
            &stream,
            &file,
            EngramPlacement::Mapped,
            None,
            host_layers,
            mtp,
        );
        let model = match loaded {
            Ok(model) => model,
            Err(error) if mtp => {
                println!("SKIPPED with the MTP block, which does not load: {error}");
                return;
            }
            Err(error) => panic!("the model loads: {error}"),
        };
        let vocab = model.config().vocab_size as usize;
        let ix = model.indexer();
        // Rows a pass, and passes a piece: groups past the last position
        // that reads every one before it, then narrower and narrower.
        let (wide, group) = (512usize, 4usize);
        let mut cut = vec![(wide, group); ix.keep * ix.block / (wide * group) + 1];
        cut.extend([(wide, 2), (wide, 1), (32, 1), (8, 1), (1, 1), (32, 1)]);
        let depth: usize = cut.iter().map(|(rows, passes)| rows * passes).sum();
        let steps = 4;
        let max_seq = depth + steps;
        assert!(!ix.is_dense(depth - 1), "the prompt ends reading sparsely");

        let mut passes = [wide, 32, 8, 1].map(|rows| {
            let pass = Qwen4Pass::new(&ctx, &stream, &model, rows).expect("a pass");
            (rows, pass)
        });
        let widest = &mut passes[0].1;
        widest
            .reserve(&stream, &model, max_seq)
            .expect("indexer scratch");
        widest
            .reserve_group(&stream, &model, group)
            .expect("group room");
        let read = |logits: &_| {
            let mut got = vec![0.0f32; vocab];
            Hip::copy_to_host(&stream, logits, 0, &mut got).expect("read back");
            Hip::synchronize(&stream).expect("the device finishes");
            assert!(got.iter().all(|v| v.is_finite()), "non-finite logits");
            got
        };
        // The last piece's logits, two links' of a chain, a step's each.
        let mut run = |every_piece: bool| {
            let mut state = passes[0]
                .1
                .new_state(&stream, &model, max_seq)
                .expect("a sequence");
            assert_eq!(state.mtp_live(), mtp);
            let mut out = Vec::new();
            let mut at = 0;
            for &(rows, group) in &cut {
                let piece: Vec<u32> = (at..at + rows * group).map(token).collect();
                at += piece.len();
                let (_, pass) = passes
                    .iter_mut()
                    .find(|(width, _)| *width == rows)
                    .expect("a pass of each width");
                let last = at == depth;
                pass.run_piece(&stream, &model, &mut state, &piece, every_piece || last)
                    .expect("the piece runs");
                if last {
                    out.push((
                        "the prompt's last position",
                        read(pass.logits().expect("the run's logits")),
                    ));
                }
            }
            let (_, step) = passes.last_mut().expect("the one-row pass");
            if mtp {
                for link in 0..2 {
                    step.draft(&stream, &model, &mut state, token(depth + link), link)
                        .expect("the link runs");
                    out.push(("a draft", read(step.logits().expect("the run's logits"))));
                }
                step.end_draft(&stream, &mut state).expect("the chain ends");
            }
            for p in depth..max_seq {
                step.run(&stream, &model, &mut state, &[token(p)])
                    .expect("the step runs");
                out.push(("a step", read(step.logits().expect("the run's logits"))));
            }
            // This forward has no batched step, and one it refuses is the
            // last run all the same.
            step.run_batch(&stream, &model, &mut [&mut state], &[token(depth)])
                .expect_err("a batched step");
            assert!(step.logits().is_none(), "an earlier step's logits");
            out
        };
        let whole = run(true);
        let skipped = run(false);
        assert_eq!(whole.len(), skipped.len());
        for (i, ((what, got), (_, want))) in skipped.iter().zip(&whole).enumerate() {
            let differ = got
                .iter()
                .zip(want)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            assert_eq!(
                differ, 0,
                "output {i}, {what}: logits differ, MTP block {mtp}, the last layer's experts \
                 on {home}"
            );
        }
        println!(
            "{depth} positions in {} pieces, {} outputs after them, MTP block {mtp}, the last \
             layer's experts on {home}: the same bits",
            cut.len(),
            whole.len()
        );
    }
}

/// A sequence taken back to a checkpoint goes on as it did from there: the
/// same tokens give the same logits bit for bit, whatever was run past the
/// checkpoint in between. This is what serving's prefix reuse rests on —
/// the caches are left as they are, rows past the checkpoint and all, and
/// only what a checkpoint holds is put back.
///
/// The checkpoint is taken mid-way through an indexer block and after
/// single steps, so the open block's sum, the convolutions' carried inputs
/// and the n-gram window are all something other than a pass's leavings.
#[test]
fn a_rewound_sequence_continues_as_it_did() {
    let _device = DEVICE
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let Some(file) = qwen4_common::model() else {
        return;
    };
    let Ok(ctx) = Hip::open(0) else {
        println!("SKIPPED: no HIP device");
        return;
    };
    let (file, stream) = (Arc::new(file), Hip::default_stream(&ctx));
    let wide = 32;
    let token = |i: u32, salt: u32| (i * 7919 + salt) % 150_000;
    let model = Qwen4Model::load_with_table(&ctx, &stream, &file, EngramPlacement::Mapped, None, 4)
        .expect("the model loads");
    let vocab = model.config().vocab_size as usize;
    let mut pass = Qwen4Pass::new(&ctx, &stream, &model, wide).expect("a pass");
    let mut step = Qwen4Pass::new(&ctx, &stream, &model, 1).expect("a step");
    let read = |logits: &_| {
        let mut got = vec![0.0f32; vocab];
        Hip::copy_to_host(&stream, logits, 0, &mut got).expect("read back");
        Hip::synchronize(&stream).expect("the device finishes");
        got
    };
    let mut state = pass.new_state(&stream, &model, 512).expect("a sequence");
    // Three passes and five steps: position 101.
    let head: Vec<u32> = (0..3 * wide as u32 + 5).map(|i| token(i, 13)).collect();
    for piece in head[..3 * wide].chunks(wide) {
        pass.run(&stream, &model, &mut state, piece)
            .expect("the pass runs");
    }
    for at in 3 * wide..head.len() {
        step.run(&stream, &model, &mut state, &head[at..=at])
            .expect("the step runs");
    }
    let [checkpoint, on_card] = [Home::Host, Home::Device].map(|home| {
        let mut kept = Qwen4Checkpoint::new(&stream, &model, home).expect("a checkpoint");
        state.save(&stream, &mut kept).expect("saved");
        assert_eq!(kept.position(), head.len());
        kept
    });

    // What follows the checkpoint: six steps, then a pass.
    let mut follow = |state: &mut _, salt: u32| {
        let tail: Vec<u32> = (0..6 + wide as u32).map(|i| token(i, salt)).collect();
        let mut out = Vec::new();
        for at in 0..6 {
            step.run(&stream, &model, state, &tail[at..=at])
                .expect("the step runs");
            out.push(read(step.logits().expect("the run's logits")));
        }
        pass.run(&stream, &model, state, &tail[6..])
            .expect("the pass runs");
        out.push(read(pass.logits().expect("the run's logits")));
        out
    };
    let first = follow(&mut state, 101);
    assert_eq!(state.position(), head.len() + 6 + wide);

    // Back, and the same again.
    state.rewind(&stream, &checkpoint).expect("rewound");
    assert_eq!(state.position(), head.len());
    let again = follow(&mut state, 101);
    // Back, other tokens over the same rows, back from the card's own copy,
    // and the same again.
    state.rewind(&stream, &checkpoint).expect("rewound");
    let other = follow(&mut state, 977);
    state.rewind(&stream, &on_card).expect("rewound");
    let third = follow(&mut state, 101);

    assert_ne!(first.last(), other.last(), "other tokens, other logits");
    for (at, want) in first.iter().enumerate() {
        let r = compare(&again[at], want);
        println!(
            "{} past the checkpoint: rewound against straight through, max-abs {:e}",
            at + 1,
            r.max_abs_error
        );
        assert_eq!(&again[at], want, "the logits {} past it differ", at + 1);
        assert_eq!(
            &third[at],
            want,
            "the logits {} past it differ after other tokens were run there",
            at + 1
        );
    }
}

/// The MTP block's plumbing on a real file: a window of four rows is a
/// pass of four with every row's logits kept, its last row the pass's bit
/// for bit, and its rows four steps' to the rounding a pass and steps
/// differ by (a pass of four against the fourth step: cosine 0.9948 on
/// these tokens, which is why the floor is the logits' and not the carried
/// state's); the block drafts the same from a sequence that got there by
/// steps as from one that got there by a window and catch-up, to that
/// rounding; and a draft chain leaves the sequence as it found it, so that
/// a second chain is the first again.
///
/// Whether the drafts are any good is not held here: that is the fraction
/// of them a server's requests keep, which it logs.
#[test]
fn a_window_and_a_draft_chain_leave_a_sequence_as_steps_do() {
    let _device = DEVICE
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let Some(file) = qwen4_common::model() else {
        return;
    };
    if !qwen4_common::has_mtp(&file) {
        return;
    }
    let Ok(ctx) = Hip::open(0) else {
        println!("SKIPPED: no HIP device");
        return;
    };
    let (file, stream) = (Arc::new(file), Hip::default_stream(&ctx));
    let placement = EngramPlacement::Mapped;
    let model = Qwen4Model::load_serving(&ctx, &stream, &file, placement, None, 4, true)
        .expect("the model and its MTP block load");
    let vocab = model.config().vocab_size as usize;
    let wide = 32;
    let token = |i: u32, salt: u32| (i * 7919 + salt) % 150_000;
    let mut pass = Qwen4Pass::new(&ctx, &stream, &model, wide).expect("a pass");
    let mut four = Qwen4Pass::new(&ctx, &stream, &model, 4).expect("a window");
    let mut step = Qwen4Pass::new(&ctx, &stream, &model, 1).expect("a step");
    let read = |logits: &_, row: usize| {
        let mut got = vec![0.0f32; vocab];
        Hip::copy_to_host(&stream, logits, row * vocab, &mut got).expect("read back");
        Hip::synchronize(&stream).expect("the device finishes");
        assert!(got.iter().all(|v| v.is_finite()), "non-finite logits");
        got
    };
    let argmax = |logits: &[f32]| {
        let best = logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1));
        best.expect("a vocabulary").0 as u32
    };
    let cosine = |a: &[f32], b: &[f32]| {
        let dot = |x: &[f32], y: &[f32]| -> f64 {
            x.iter()
                .zip(y)
                .map(|(&p, &q)| f64::from(p) * f64::from(q))
                .sum()
        };
        dot(a, b) / (dot(a, a).sqrt() * dot(b, b).sqrt())
    };
    // A chain of three links from the sequence's position.
    let chain = |step: &mut Qwen4Pass, state: &mut _, first: u32| {
        let (mut fed, mut out) = (first, Vec::new());
        for link in 0..3 {
            step.draft(&stream, &model, state, fed, link)
                .expect("the link runs");
            out.push(read(step.logits().expect("the run's logits"), 0));
            fed = argmax(&out[link]);
        }
        step.end_draft(&stream, state).expect("the chain ends");
        out
    };

    let mut state = pass.new_state(&stream, &model, 512).expect("a sequence");
    assert!(state.mtp_live());
    let head: Vec<u32> = (0..2 * wide as u32).map(|i| token(i, 13)).collect();
    for piece in head.chunks(wide) {
        pass.run(&stream, &model, &mut state, piece)
            .expect("the pass runs");
    }
    let window: Vec<u32> = (0..4).map(|i| token(i, 311)).collect();
    let next = token(9, 577);

    // By steps, and a chain from there, twice.
    state.hold(&stream).expect("held");
    let mut by_step = Vec::new();
    for at in 0..4 {
        step.run(&stream, &model, &mut state, &window[at..=at])
            .expect("the step runs");
        by_step.push(read(step.logits().expect("the run's logits"), 0));
    }
    let after_steps = chain(&mut step, &mut state, next);
    let again = chain(&mut step, &mut state, next);
    for (link, want) in after_steps.iter().enumerate() {
        assert_eq!(&again[link], want, "link {link} of a second chain differs");
    }

    // Back, by a window, and a chain from there.
    state.take_back(&stream).expect("taken back");
    assert_eq!(state.position(), head.len());
    state.hold(&stream).expect("held");
    four.run(&stream, &model, &mut state, &window)
        .expect("the plain pass runs");
    let plain = read(four.logits().expect("the run's logits"), 0);
    state.take_back(&stream).expect("taken back");
    state.hold(&stream).expect("held");
    four.run_rows(&stream, &model, &mut state, &window)
        .expect("the window runs");
    // The window is the pass, with every row's logits kept.
    let last = read(four.row_logits().expect("the window's rows"), 3);
    assert_eq!(
        last, plain,
        "the window's last row is not the pass's logits"
    );
    let rows = four.row_logits().expect("the window's rows");
    for (row, want) in by_step.iter().enumerate() {
        let got = read(rows, row);
        let cos = cosine(&got, want);
        println!("window row {row} against its step: cosine {cos:.6}");
        assert!(
            cos >= f64::from(LOGIT_COSINE),
            "window row {row}: cosine {cos}"
        );
        assert_eq!(argmax(&got), argmax(want), "window row {row}: argmax");
    }
    four.catch_up(&stream, &model, &mut state, &window)
        .expect("the block catches up");
    assert_eq!(state.position(), head.len() + 4);
    let after_window = chain(&mut step, &mut state, next);
    for (link, want) in after_steps.iter().enumerate() {
        let cos = cosine(&after_window[link], want);
        println!("draft link {link}, after a window against after steps: cosine {cos:.6}");
        assert!(cos > 0.99, "draft link {link}: cosine {cos}");
    }
}
