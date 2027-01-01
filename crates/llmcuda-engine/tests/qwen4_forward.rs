//! The `qwen4exp` device forward against its CPU reference and llama.cpp.
//!
//! Needs a GPU, the model (`LLMCUDA_QWEN4_MODEL`, the first shard) and a
//! capture from that exact file (`LLMCUDA_QWEN4_GOLDEN`, default
//! `.golden/qwen4-q4km-golden.bin`), which supplies the prompt. Skips,
//! saying so, without any of them.
//!
//! Three things are held:
//!
//! - **The device against the reference**, every named intermediate of every
//!   layer, both running free from the same tokens. The two compute the same
//!   fp32 arithmetic against the same dequantized weights, so this is the
//!   tight comparison.
//! - **The device against llama.cpp**, at the logits: the same argmax, and a
//!   cosine no worse than the reference's own (`qwen4_reference.rs` explains
//!   why that is 0.997 and not 1).
//! - **A pass shape does not change the answer**: the prompt as one pass, as
//!   one position at a time, and as two uneven pieces reach the same logits.
//!   That is the recurrent state, the key/value caches, the n-gram window
//!   and the n-gram convolution's history all carried correctly.
//!
//! The prompt is 19 tokens, and the indexer's block selection begins past
//! 2,048 positions. So everything but the llama.cpp comparison is run a
//! second time with the indexer's budget narrowed to two blocks of four, in
//! the reference and on the device alike: every query from the twelfth
//! position on then chooses among more blocks than it keeps, in one pass, a
//! position at a time, and in pieces. That holds the device's selection and
//! sparse read to the reference's; what holds the reference's reading to
//! llama.cpp at real depth is `qwen4_long.rs`.
#[allow(dead_code)]
mod qwen4_common;

use std::collections::HashMap;
use std::sync::Arc;

use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_cuda::device::{DeviceInfo, driver_available};
use llmcuda_engine::models::qwen4exp::cuda::{EngramPlacement, Qwen4Model, Qwen4Pass};
use llmcuda_kernels::compare::compare;
use llmcuda_kernels::qwen4;

fn argmax(x: &[f32]) -> usize {
    x.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0
}

#[test]
fn the_device_forward_matches_the_reference_and_llama_cpp() {
    run(None);
}

#[test]
fn a_narrowed_indexer_reads_the_blocks_the_reference_reads() {
    run(Some(8));
}

/// The whole comparison, with the indexer's budget as the file has it or
/// narrowed to `budget` positions.
fn run(budget: Option<u32>) {
    let Some(path) = std::env::var_os("LLMCUDA_QWEN4_MODEL") else {
        println!("SKIPPED: set LLMCUDA_QWEN4_MODEL to the first shard of a qwen4exp GGUF");
        return;
    };
    let Some((file, golden)) = qwen4_common::model_and_golden() else {
        return;
    };
    if !driver_available() {
        println!("SKIPPED: no CUDA driver present");
        return;
    }
    let ctx = match Cuda::open(0) {
        Ok(c) => c,
        Err(e) => {
            println!("SKIPPED: could not create a context on device 0: {e}");
            return;
        }
    };
    if !DeviceInfo::from_context(0, &ctx)
        .expect("device properties readable")
        .is_supported()
    {
        println!("SKIPPED: device 0 is below the sm_75 minimum");
        return;
    }
    let stream = ctx.default_stream();
    let tokens: Vec<u32> = golden.tokens().iter().map(|&t| t as u32).collect();
    let t = tokens.len();

    // --- the reference, free-running, every tap kept ----------------------
    let mut h = qwen4_common::hparams(&file);
    if let Some(budget) = budget {
        h.config
            .get_mut::<llmcuda_model::Qwen4Config>()
            .expect("qwen4exp")
            .sparse_budget = budget;
    }
    let weights = qwen4_common::FileWeights::new(&file);
    let mut reference: HashMap<String, Vec<Vec<f32>>> = HashMap::new();
    let key = |name: &str, layer: usize| {
        if layer == usize::MAX {
            name.to_owned()
        } else {
            format!("{name}-{layer}")
        }
    };
    let mut tap = |name: &str, layer: usize, got: &[f32]| {
        reference
            .entry(key(name, layer))
            .or_default()
            .push(got.to_vec());
    };
    let ref_hidden = qwen4::hidden_states(&h, &weights, &tokens, &mut tap);
    let n = h.config.hidden_size as usize;
    let ref_logits = qwen4::logits(&h, &weights, &ref_hidden[(t - 1) * n..]);
    drop(weights);

    // --- the device --------------------------------------------------------
    let started = std::time::Instant::now();
    let shared = Arc::new(llmcuda_gguf::GgufFile::open(&path).expect("the model parses"));
    let model = Qwen4Model::load_with(
        &ctx,
        &stream,
        &shared,
        h.config.clone(),
        EngramPlacement::Mapped,
    )
    .expect("the model loads");
    let ix = model.indexer();
    println!(
        "indexer keeps {} blocks of {}: {} of {t} positions choose among more",
        ix.keep,
        ix.block,
        (0..t).filter(|&p| !ix.is_dense(p)).count()
    );
    println!("loaded in {:.1} s", started.elapsed().as_secs_f64());
    let mut pass = Qwen4Pass::new(&ctx, &stream, &model, t).expect("the pass builds");
    pass.reserve(&stream, &model, 64).expect("score scratch");
    let mut state = pass.new_state(&stream, &model, 64).expect("a state");

    let mut occurrence: HashMap<String, usize> = HashMap::new();
    let mut worst: HashMap<String, (f32, f32)> = HashMap::new();
    let mut compared = 0usize;
    let mut shape_errors = Vec::new();
    let mut on = |name: &str, layer: usize, got: &cudarc::driver::CudaSlice<f32>| {
        let k = key(name, layer);
        let nth = occurrence.entry(k.clone()).or_default();
        let Some(want) = reference.get(&k).and_then(|v| v.get(*nth)) else {
            return;
        };
        *nth += 1;
        let got = Cuda::download(&stream, got).expect("read back");
        if got.len() != want.len() {
            shape_errors.push(format!(
                "{k}: {} elements, reference has {}",
                got.len(),
                want.len()
            ));
            return;
        }
        let r = compare(&got, want);
        compared += 1;
        let entry = worst.entry(name.to_owned()).or_insert((0.0, 1.0));
        entry.0 = entry.0.max(r.max_abs_error);
        entry.1 = entry.1.min(r.cosine_similarity);
        if name == "l_last" || layer == usize::MAX {
            println!(
                "{k:>22} max_abs {:.3e} cos {:.8}",
                r.max_abs_error, r.cosine_similarity
            );
        }
    };
    pass.run_with_waypoints(&stream, &model, &mut state, &tokens, &mut on)
        .expect("the pass runs");
    assert!(shape_errors.is_empty(), "{shape_errors:#?}");
    let mut names: Vec<_> = worst.iter().collect();
    names.sort_by(|a, b| a.0.cmp(b.0));
    println!("worst over all layers, device against reference ({compared} tensors):");
    for (name, (abs, cos)) in names {
        println!("{name:>20} max_abs {abs:.3e} cos {cos:.8}");
    }
    assert!(compared > 40 * 8, "only {compared} tensors were compared");

    let logits =
        Cuda::download(&stream, pass.logits().expect("the run's logits")).expect("read back");
    let against_reference = compare(&logits, &ref_logits);
    let against_llama = compare(&logits, golden.logits());
    println!(
        "logits against the reference: max_abs {:.3e} cos {:.8}; against llama.cpp: \
         max_abs {:.3e} cos {:.8}; argmax {} / {} / {}",
        against_reference.max_abs_error,
        against_reference.cosine_similarity,
        against_llama.max_abs_error,
        against_llama.cosine_similarity,
        argmax(&logits),
        argmax(&ref_logits),
        argmax(golden.logits()),
    );

    // --- the same prompt at other pass shapes ------------------------------
    let mut one = Qwen4Pass::new(&ctx, &stream, &model, 1).expect("a decode-width pass");
    one.reserve(&stream, &model, 64).expect("score scratch");
    let mut state = one.new_state(&stream, &model, 64).expect("a state");
    for &token in &tokens {
        one.run(&stream, &model, &mut state, &[token])
            .expect("a step");
    }
    let stepped =
        Cuda::download(&stream, one.logits().expect("the run's logits")).expect("read back");
    // The device's choice is the host's: the first of the row's maxima.
    let first_max = |x: &[f32]| x.iter().position(|&v| v == x[argmax(x)]).unwrap() as i32;
    assert_eq!(one.greedy(&stream).expect("a choice"), first_max(&stepped));
    assert_eq!(pass.greedy(&stream).expect("a choice"), first_max(&logits));
    let r = compare(&stepped, &logits);
    println!(
        "one position at a time against one pass: max_abs {:.3e} cos {:.8} argmax {}",
        r.max_abs_error,
        r.cosine_similarity,
        argmax(&stepped)
    );

    let split = 12;
    let mut first = Qwen4Pass::new(&ctx, &stream, &model, split).expect("a pass");
    let mut second = Qwen4Pass::new(&ctx, &stream, &model, t - split).expect("a pass");
    first.reserve(&stream, &model, 64).expect("score scratch");
    second.reserve(&stream, &model, 64).expect("score scratch");
    let mut state = first.new_state(&stream, &model, 64).expect("a state");
    first
        .run(&stream, &model, &mut state, &tokens[..split])
        .expect("the first piece");
    second
        .run(&stream, &model, &mut state, &tokens[split..])
        .expect("the second piece");
    let pieces =
        Cuda::download(&stream, second.logits().expect("the run's logits")).expect("read back");
    let r2 = compare(&pieces, &logits);
    println!(
        "two pieces ({split} + {}) against one pass: max_abs {:.3e} cos {:.8} argmax {}",
        t - split,
        r2.max_abs_error,
        r2.cosine_similarity,
        argmax(&pieces)
    );

    // Measured on an RTX 8000 against the UD-Q4_K_M file: every tap at
    // cosine >= 0.99999988, logits against the reference at 1.0 (max_abs
    // 8.6e-4), against llama.cpp at 0.99831 — the reference's own figure.
    for (name, (_, cos)) in &worst {
        assert!(*cos >= 0.99999, "{name}: worst cosine {cos}");
    }
    assert!(against_reference.cosine_similarity >= 0.999_999);
    if budget.is_none() {
        assert!(against_llama.cosine_similarity >= 0.995);
        assert_eq!(argmax(&logits), argmax(golden.logits()));
    }
    assert!(r.cosine_similarity >= 0.999_999 && r2.cosine_similarity >= 0.999_999);
    assert_eq!(argmax(&logits), argmax(&ref_logits));
    assert_eq!(argmax(&stepped), argmax(&logits));
    assert_eq!(argmax(&pieces), argmax(&logits));
}

/// Any `qwen4exp` model (no llama.cpp golden required): compare 1-token
/// decode, a 4-token narrow pass, a 64-token wide fp32 pass, and a 64-token
/// wide tensor-core pass against the exact CPU reference on the causal prefix.
#[test]
fn wide_and_decode_passes_match_the_reference_without_golden() {
    let Some(path) = std::env::var_os("LLMCUDA_QWEN4_MODEL") else {
        println!("SKIPPED: set LLMCUDA_QWEN4_MODEL to the first shard of a qwen4exp GGUF");
        return;
    };
    if !driver_available() {
        println!("SKIPPED: no CUDA driver present");
        return;
    }
    let ctx = match Cuda::open(0) {
        Ok(c) => c,
        Err(e) => {
            println!("SKIPPED: could not create a context on device 0: {e}");
            return;
        }
    };
    if !DeviceInfo::from_context(0, &ctx)
        .expect("device properties readable")
        .is_supported()
    {
        println!("SKIPPED: device 0 is below the sm_75 minimum");
        return;
    }
    let stream = ctx.default_stream();
    let file = Arc::new(llmcuda_gguf::GgufFile::open(&path).expect("the model parses"));
    let h = qwen4_common::hparams(&file);
    let n = h.config.hidden_size as usize;

    // 4-token prefix checked against the CPU reference, extended to 64 tokens
    // with real prose/markdown tokens so the wide pass exercises every
    // tensor-core path (K-quant/bf16 HGEMM, GDN half stage, attention half
    // stage, mixer half stage, FP16 moe_kq) while causal masking keeps rows
    // 0..4 identical to the 4-token prefix.
    let prefix = [9707u32, 11, 1265, 374];
    let continuation: [u32; 60] = [
        63, 636, 12518, 7800, 3667, 82, 63, 16545, 2943, 9191, 35141, 303, 2250, 1622, 40874, 82,
        11, 660, 198, 1371, 290, 539, 799, 4560, 321, 799, 5904, 8978, 6297, 25, 271, 91, 45693,
        735, 63921, 431, 735, 43320, 735, 198, 91, 12091, 735, 12091, 735, 12091, 735, 198, 91,
        1510, 2852, 593, 85, 16, 24297, 13973, 82, 63, 735, 5097,
    ];
    let mut wide_tokens = Vec::with_capacity(64);
    wide_tokens.extend_from_slice(&prefix);
    wide_tokens.extend_from_slice(&continuation);

    let weights = qwen4_common::FileWeights::new(&file);
    let ref_hidden = qwen4::hidden_states(&h, &weights, &prefix, &mut |_, _, _| {});
    let ref_logits = qwen4::logits(&h, &weights, &ref_hidden[(prefix.len() - 1) * n..]);
    drop(weights);

    let model =
        Qwen4Model::load(&ctx, &stream, &file, EngramPlacement::Mapped).expect("the model loads");

    // 1. One token at a time (fused step mixers, t1 K-quant/split GDN, t1 bf16 gates).
    let mut one = Qwen4Pass::new(&ctx, &stream, &model, 1).expect("t1 pass");
    one.reserve(&stream, &model, 64).expect("reserve");
    let mut state = one.new_state(&stream, &model, 64).expect("state");
    let mut one_hidden = Vec::with_capacity(prefix.len() * n);
    for &tok in &prefix {
        one.run(&stream, &model, &mut state, &[tok]).expect("step");
        one_hidden.extend_from_slice(&Cuda::download(&stream, one.final_hidden()).expect("read"));
    }
    let one_logits =
        Cuda::download(&stream, one.logits().expect("the run's logits")).expect("read");
    let r_one_h = compare(&one_hidden, &ref_hidden);
    let r_one_l = compare(&one_logits, &ref_logits);
    println!(
        "t=1 decode vs ref: hidden cos {:.8} max_abs {:.3e}; logits cos {:.8} max_abs {:.3e}; argmax {} / {}",
        r_one_h.cosine_similarity,
        r_one_h.max_abs_error,
        r_one_l.cosine_similarity,
        r_one_l.max_abs_error,
        argmax(&one_logits),
        argmax(&ref_logits),
    );

    // 2. Four-token narrow pass (t4 step mixers, t4 K-quant/split GDN).
    let mut four = Qwen4Pass::new(&ctx, &stream, &model, 4).expect("t4 pass");
    four.reserve(&stream, &model, 64).expect("reserve");
    let mut state = four.new_state(&stream, &model, 64).expect("state");
    four.run(&stream, &model, &mut state, &prefix)
        .expect("4-token pass");
    let four_hidden = Cuda::download(&stream, four.final_hidden()).expect("read");
    let four_logits =
        Cuda::download(&stream, four.logits().expect("the run's logits")).expect("read");
    let r_four_h = compare(&four_hidden, &ref_hidden);
    let r_four_l = compare(&four_logits, &ref_logits);
    println!(
        "t=4 narrow vs ref: hidden cos {:.8} max_abs {:.3e}; logits cos {:.8} max_abs {:.3e}; argmax {} / {}",
        r_four_h.cosine_similarity,
        r_four_h.max_abs_error,
        r_four_l.cosine_similarity,
        r_four_l.max_abs_error,
        argmax(&four_logits),
        argmax(&ref_logits),
    );

    // 3. 64-token wide pass with tensor cores disabled (fp32 tiled K-quant/bf16).
    let mut wide_fp32 = Qwen4Pass::new(&ctx, &stream, &model, 64).expect("wide fp32 pass");
    wide_fp32.disable_tensor_cores();
    wide_fp32.reserve(&stream, &model, 64).expect("reserve");
    let mut state = wide_fp32.new_state(&stream, &model, 64).expect("state");
    let watch = [
        ("hc_mixed", 0usize),
        ("linear_attn_out", 0),
        ("ffn_out", 0),
        ("attn_output", 3),
        ("ffn_out", 3),
        ("linear_attn_out", 36),
    ];
    let mut fp32_taps: HashMap<(String, usize), Vec<f32>> = HashMap::new();
    wide_fp32
        .run_with_waypoints(
            &stream,
            &model,
            &mut state,
            &wide_tokens,
            &mut |name, layer, got| {
                if watch.contains(&(name, layer)) {
                    fp32_taps
                        .entry((name.to_owned(), layer))
                        .or_insert_with(|| Cuda::download(&stream, got).expect("read"));
                }
            },
        )
        .expect("wide fp32 run");
    let fp32_hidden = Cuda::download(&stream, wide_fp32.final_hidden()).expect("read");
    let fp32_logits =
        Cuda::download(&stream, wide_fp32.logits().expect("the run's logits")).expect("read");
    let r_fp32_h = compare(&fp32_hidden[..prefix.len() * n], &ref_hidden);
    println!(
        "t=64 fp32 prefix vs ref: hidden cos {:.8} max_abs {:.3e}",
        r_fp32_h.cosine_similarity, r_fp32_h.max_abs_error,
    );

    // 4. 64-token wide pass with tensor cores enabled (fp16 HGEMM on K-quants, bf16, Q8_0).
    let mut wide_tc = Qwen4Pass::new(&ctx, &stream, &model, 64).expect("wide tc pass");
    wide_tc.reserve(&stream, &model, 64).expect("reserve");
    let mut state = wide_tc.new_state(&stream, &model, 64).expect("state");
    let mut tc_taps: HashMap<(String, usize), Vec<f32>> = HashMap::new();
    wide_tc
        .run_with_waypoints(
            &stream,
            &model,
            &mut state,
            &wide_tokens,
            &mut |name, layer, got| {
                if watch.contains(&(name, layer)) {
                    tc_taps
                        .entry((name.to_owned(), layer))
                        .or_insert_with(|| Cuda::download(&stream, got).expect("read"));
                }
            },
        )
        .expect("wide tc run");
    for (name, layer) in watch {
        let key = (name.to_owned(), layer);
        if let (Some(a), Some(b)) = (tc_taps.get(&key), fp32_taps.get(&key)) {
            let r = compare(a, b);
            println!(
                "  tc vs fp32 {name}-{layer}: cos {:.8} max_abs {:.3e}",
                r.cosine_similarity, r.max_abs_error
            );
        }
    }
    let tc_hidden = Cuda::download(&stream, wide_tc.final_hidden()).expect("read");
    let tc_logits =
        Cuda::download(&stream, wide_tc.logits().expect("the run's logits")).expect("read");
    let r_tc_prefix = compare(&tc_hidden[..prefix.len() * n], &ref_hidden);
    let r_tc_all_h = compare(&tc_hidden, &fp32_hidden);
    let r_tc_all_l = compare(&tc_logits, &fp32_logits);
    println!(
        "t=64 tc prefix vs ref: hidden cos {:.8} max_abs {:.3e}",
        r_tc_prefix.cosine_similarity, r_tc_prefix.max_abs_error,
    );
    println!(
        "t=64 tc vs fp32 (all 64 rows): hidden cos {:.8}; last logits cos {:.8} argmax {} / {}",
        r_tc_all_h.cosine_similarity,
        r_tc_all_l.cosine_similarity,
        argmax(&tc_logits),
        argmax(&fp32_logits),
    );

    assert!(r_one_h.cosine_similarity >= 0.999_99);
    assert!(r_one_l.cosine_similarity >= 0.999_99);
    assert_eq!(argmax(&one_logits), argmax(&ref_logits));

    assert!(r_four_h.cosine_similarity >= 0.999_99);
    assert!(r_four_l.cosine_similarity >= 0.999_99);
    assert_eq!(argmax(&four_logits), argmax(&ref_logits));

    assert!(r_fp32_h.cosine_similarity >= 0.999_99);
    // Layer-0 GDN (Q6_K/Q8_0) and MoE (FP16 K-quant) must match fp32 tightly.
    let gdn0 = compare(
        &tc_taps[&("linear_attn_out".to_owned(), 0)],
        &fp32_taps[&("linear_attn_out".to_owned(), 0)],
    );
    assert!(
        gdn0.cosine_similarity >= 0.999_9,
        "layer-0 GDN tc vs fp32: {}",
        gdn0.cosine_similarity
    );
    let ffn0 = compare(
        &tc_taps[&("ffn_out".to_owned(), 0)],
        &fp32_taps[&("ffn_out".to_owned(), 0)],
    );
    assert!(
        ffn0.cosine_similarity >= 0.999_9,
        "layer-0 MoE tc vs fp32: {}",
        ffn0.cosine_similarity
    );
    assert!(r_tc_prefix.cosine_similarity >= 0.995);
    assert!(r_tc_all_h.cosine_similarity >= 0.99);
    assert!(r_tc_all_l.cosine_similarity >= 0.98);
    assert_eq!(argmax(&tc_logits), argmax(&fp32_logits));
}
