//! The `inkling2_loop` device forward against the CPU reference, on the
//! real weights.
//!
//! `inkling_forward.rs` holds the device to a llama.cpp capture, which has
//! to have been taken from the exact file under test. This needs only the
//! file: `llmcuda_kernels::inkling` runs the same rows on the host, and
//! every layer application, the final hidden state and the logits are
//! compared with it. It is what there is to run on a host with a model and
//! no capture, and for a file no capture was ever taken from.
//!
//! The reference is itself gated against llama.cpp by `inkling_reference.rs`
//! on the files that have captures; it reads the formats of the others by
//! the same `llmcuda_kernels::quant` readers.
//!
//! Needs a device and the model (`LLMCUDA_INKLING_MODEL`); skips without
//! either. The cache formats and the host embedding table follow
//! `LLMCUDA_CACHE_TYPE_K` / `_V` and `LLMCUDA_HOST_EMBEDDINGS`, as in
//! `inkling_forward.rs`.
#[allow(dead_code)]
mod inkling_common;

use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use std::sync::Arc;

use llmcuda_cuda::device::driver_available;
use llmcuda_engine::models::inkling2_loop::{InklingModel, InklingPass, InklingState, Segment};
use llmcuda_kernels::compare::compare;
use llmcuda_kernels::inkling;

/// Floors, the ones `inkling_forward.rs` holds the device to against
/// llama.cpp and for the reason given there: two correct evaluations of
/// this model differ where a router near-tie sends a token's eighth expert
/// elsewhere, and a wrong operator reads 0.3-0.8. The tight gates are the
/// kernel-level differential tests.
///
/// Measured on the HIP backend (Radeon RX 9070) with the low-VRAM file
/// (IQ2_S gate/up, Q2_0 and NVFP4 down), worst layer output / logits cosine
/// / logits max-abs: 0.99647 / 0.99993 / 0.36 with the binary16 cache, and
/// 0.99531 / 0.99975 / 0.73 with both caches q8_0, which the reference does
/// not model. The first two layer applications agree to 1e-7; that the
/// rest is rerouting is read from that pattern, not counted. Not run on a
/// CUDA device.
const L_OUT_COSINE: f32 = 0.995;
const LOGIT_COSINE: f32 = 0.999;
const LOGIT_MAX_ABS: f32 = 1.0;

/// Twelve token ids, none of them special. Which words they are does not
/// matter to a comparison of two evaluations of the same rows.
const TOKENS: [i32; 12] = [
    976, 4853, 19705, 68347, 65613, 1072, 290, 29082, 6446, 2613, 623, 4743,
];

fn argmax(x: &[f32]) -> usize {
    x.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0
}

#[test]
fn device_forward_matches_the_cpu_reference_at_every_layer_application() {
    let Some(file) = inkling_common::model() else {
        return;
    };
    if !driver_available() {
        println!("SKIPPED: no device driver");
        return;
    }
    let h = inkling_common::hparams(&file);
    let weights = inkling_common::FileWeights::new(&file);
    let rows = TOKENS.len();

    // The host side: every layer output by cache slot, then the head.
    let embeddings: Vec<f32> = TOKENS
        .iter()
        .flat_map(|t| {
            let row = inkling::Weights::part(&weights, "token_embd.weight", *t as usize, h.n_embd);
            row.as_ref().clone()
        })
        .collect();
    let mut reference: Vec<Option<Vec<f32>>> = vec![None; h.slots()];
    let mut keep = |name: &str, slot: usize, got: &[f32]| {
        if name == "l_out" {
            reference[slot] = Some(got.to_vec());
        }
    };
    let hidden = inkling::hidden_states(&h, &weights, &embeddings, &mut keep);
    let want_last = &hidden[(rows - 1) * h.n_embd..];
    let want_logits = inkling::logits(&h, &weights, want_last);

    // The device side.
    let ctx = Cuda::open(0).expect("device 0");
    let stream = Cuda::default_stream(&ctx);
    let mut model = InklingModel::load(&ctx, &stream, &file).expect("the model loads");
    let kv = llmcuda_model::KvCacheTypes::from_env().expect("cache types parse");
    model
        .set_kv_cache(kv)
        .expect("a cache format the model takes");
    if std::env::var_os("LLMCUDA_HOST_EMBEDDINGS").is_some() {
        model.keep_embeddings_on_host(&file).expect("the same file");
    }
    let model = Arc::new(model);
    let n = model.config().hidden_size as usize;

    let mut state = InklingState::new(&stream, &model, 64).expect("state");
    let mut pass = InklingPass::new(&model, &stream, rows).expect("pass");
    let mut failures = Vec::new();
    let mut seen = 0;
    let mut worst = 1.0f32;
    let mut tap = |slot: usize, got: Vec<f32>| {
        let want = reference[slot]
            .as_ref()
            .expect("the reference ran the slot");
        let r = compare(&got, want);
        seen += 1;
        worst = worst.min(r.cosine_similarity);
        println!(
            "l_out-{slot:<2} max_abs {:.3e} cos {:.8}",
            r.max_abs_error, r.cosine_similarity
        );
        if r.cosine_similarity < L_OUT_COSINE {
            failures.push(format!("l_out-{slot}: cosine {}", r.cosine_similarity));
        }
    };
    pass.run(
        &stream,
        &mut [Segment {
            state: &mut state,
            rows,
        }],
        &TOKENS,
        Some(&mut tap),
    )
    .expect("the pass runs");
    assert_eq!(seen, h.slots());
    println!("worst layer output cosine {worst:.8}");
    assert!(failures.is_empty(), "{failures:#?}");

    let every_row = Cuda::download(&stream, pass.hidden()).expect("read back");
    let norm = compare(&every_row[(rows - 1) * n..], want_last);
    println!(
        "result_norm max_abs {:.3e} cos {:.8}",
        norm.max_abs_error, norm.cosine_similarity
    );
    pass.logits(&stream, rows - 1, 1).expect("the head runs");
    let vocab = model.config().vocab_size as usize;
    let logits = Cuda::download(&stream, pass.head_logits()).expect("read back")[..vocab].to_vec();
    assert_eq!(logits.len(), want_logits.len());
    let r = compare(&logits, &want_logits);
    println!(
        "logits max_abs {:.3e} cos {:.8} argmax {} vs {}",
        r.max_abs_error,
        r.cosine_similarity,
        argmax(&logits),
        argmax(&want_logits)
    );
    assert_eq!(argmax(&logits), argmax(&want_logits));
    assert!(
        r.cosine_similarity > LOGIT_COSINE,
        "logit cosine {}",
        r.cosine_similarity
    );
    assert!(
        r.max_abs_error < LOGIT_MAX_ABS,
        "logit max-abs {}",
        r.max_abs_error
    );
}
