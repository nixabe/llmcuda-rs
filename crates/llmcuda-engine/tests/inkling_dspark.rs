//! The DSpark drafter for Inkling 2 on the device: the hidden states the
//! target keeps for it, and what its sliding context caches must not
//! change.
//!
//! - The taps. A pass keeps the residual stream entering layer visits 5,
//!   23 and 41 and the output norm's result (what the shipped drafter
//!   names). Against llama.cpp's capture of the same prompt those are the
//!   outputs of cache slots 4, 28 and 46 and `result_norm`: a tap one
//!   visit off, or indexed by slot instead of by visit, reads a different
//!   tensor. A decode step keeps the same four of its rows.
//! - The context caches. A sliding layer's cache is a short buffer that
//!   moves along the sequence, and the full-attention layer's can be
//!   bounded the same way. A drafter whose buffers have slid has to draft
//!   exactly what one whose buffers never moved drafts, wherever the
//!   bound does not cut off context the layer reads.
//!
//! What this does not show is that the drafter drafts what llama.cpp's
//! does: that takes llama.cpp's own drafts of the same prompt, compared by
//! hand (docs/TESTING.md).
//!
//! `LLMCUDA_INKLING_MODEL` / `LLMCUDA_INKLING_GOLDEN` as the other Inkling
//! tests; `LLMCUDA_DSPARK` names the drafter. SKIPS — reporting that it
//! skipped — without a driver, the model, its capture or the drafter.

// The engine these tests drive is the `cuda` feature.
#![cfg(feature = "cuda")]

#[allow(dead_code)]
mod inkling_common;

use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use std::path::PathBuf;
use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaStream};
use llmcuda_cuda::device::driver_available;
use llmcuda_engine::inkling::dspark::DSpark;
use llmcuda_engine::inkling::{InklingDecode, InklingModel, InklingPass, InklingState, Segment};
use llmcuda_gguf::GgufFile;
use llmcuda_kernels::compare::compare;
use llmcuda_kernels::rng::Xorshift64Star;
use llmcuda_model::DSparkConfig;

const DEFAULT_DRAFTER: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../models/Inkling-2-Mini-GGUF/dspark-Inkling-2-Mini-Q8_0.gguf"
);

/// Floor on a kept hidden state's cosine against llama.cpp's capture, the
/// forward test's floor for a layer output.
const TAP_COSINE: f32 = 0.995;

/// Floor on a decode step's kept hidden state against the pass's; the
/// forward test's floor for the two paths, and for its reasons.
const DECODE_COSINE: f32 = 0.995;

fn drafter() -> Option<GgufFile> {
    let path = std::env::var_os("LLMCUDA_DSPARK")
        .map_or_else(|| PathBuf::from(DEFAULT_DRAFTER), PathBuf::from);
    if !path.exists() {
        println!("SKIPPED: no DSpark drafter at {}", path.display());
        return None;
    }
    Some(GgufFile::open(&path).expect("the drafter parses"))
}

/// The target with the drafter's taps kept, and the drafter's shape.
fn load(
    ctx: &Arc<CudaContext>,
    stream: &Arc<CudaStream>,
    file: &GgufFile,
    drafter: &GgufFile,
) -> (Arc<InklingModel>, DSparkConfig) {
    let mut model = InklingModel::load(ctx, stream, file).expect("the model loads");
    let kv = llmcuda_model::KvCacheTypes::from_env().expect("cache types parse");
    model
        .set_kv_cache(kv)
        .expect("a cache format the model takes");
    let shape = DSparkConfig::from_gguf(drafter, model.config()).expect("a drafter for this model");
    model
        .keep_features(&shape.target_layers)
        .expect("taps inside the model");
    (Arc::new(model), shape)
}

#[test]
fn the_kept_hidden_states_are_the_ones_the_drafter_names() {
    let Some((file, golden)) = inkling_common::model_and_golden() else {
        return;
    };
    let Some(drafter) = drafter() else { return };
    if !driver_available() {
        println!("SKIPPED: no CUDA driver");
        return;
    }
    let ctx = Cuda::open(0).expect("device 0");
    let stream = Cuda::default_stream(&ctx);
    let (model, shape) = load(&ctx, &stream, &file, &drafter);
    assert_eq!(
        shape.target_layers,
        [5, 23, 41, 48],
        "the capture names below are for the shipped drafter's taps"
    );
    let tokens = golden.tokens().to_vec();
    let rows = tokens.len();
    let n = model.config().hidden_size as usize;
    let plane = rows * n;

    let mut state = InklingState::new(&stream, &model, 64).expect("state");
    let mut pass = InklingPass::new(&model, &stream, rows).expect("pass");
    pass.run(
        &stream,
        &mut [Segment {
            state: &mut state,
            rows,
        }],
        &tokens,
        None,
    )
    .expect("the pass runs");
    let kept = Cuda::download(&stream, pass.features().expect("the model keeps features"))
        .expect("read back");
    assert_eq!(kept.len(), 4 * plane);
    // The stream entering visit v is the output of visit v - 1; visits 22
    // and 40 are layers 10 and 16 on the second and third trip through the
    // loop, cache slots 24 + 4 and 24 + 12 + 10.
    for (tap, name) in ["l_out-4", "l_out-28", "l_out-46", "result_norm"]
        .iter()
        .enumerate()
    {
        // llama.cpp's graph keeps the norm's result for the last row only.
        let want = golden.f32(name);
        let got = &kept[tap * plane..][..plane];
        let got = if want.len() == n {
            &got[plane - n..]
        } else {
            got
        };
        let r = compare(got, want);
        println!(
            "tap {tap} vs {name}: max_abs {:.3e} cos {:.8}",
            r.max_abs_error, r.cosine_similarity
        );
        assert!(
            r.cosine_similarity >= TAP_COSINE,
            "tap {tap} is not {name}: cosine {}",
            r.cosine_similarity
        );
    }
    // And no neighbour reads as well: one visit either side of a tap is a
    // different tensor.
    for (tap, wrong) in [(0usize, "l_out-5"), (1, "l_out-27"), (2, "l_out-45")] {
        let near = compare(&kept[tap * plane..][..plane], golden.f32(wrong)).cosine_similarity;
        println!("tap {tap} vs {wrong}: cos {near:.8}");
        assert!(near < TAP_COSINE, "tap {tap} cannot be told from {wrong}");
    }

    // A decode step keeps the same hidden states of its row.
    let mut state = InklingState::new(&stream, &model, 64).expect("state");
    let mut step = InklingDecode::new(&model, &stream, 1).expect("step");
    let mut worst = 1.0f32;
    for (row, token) in tokens.iter().enumerate() {
        step.step(&stream, &mut [&mut state], &[*token])
            .expect("the step runs");
        let got = Cuda::download(&stream, step.features().expect("the model keeps features"))
            .expect("read back");
        for tap in 0..4 {
            let want = &kept[tap * plane + row * n..][..n];
            let c = compare(&got[tap * n..][..n], want).cosine_similarity;
            worst = worst.min(c);
            assert!(
                c >= DECODE_COSINE,
                "a step's tap {tap} at row {row}: cosine {c}"
            );
        }
    }
    println!("decode steps' taps vs the pass's: worst cosine {worst:.8}");
}

/// Feed `tokens` through passes of `chunk` rows, injecting into each
/// drafter's own context, and draft `n_draft` tokens with each at every
/// position of `at`. Returns the drafts, a drafter after another.
#[allow(clippy::too_many_arguments)]
fn drafts(
    stream: &Arc<CudaStream>,
    model: &Arc<InklingModel>,
    drafters: &mut [DSpark],
    tokens: &[i32],
    chunk: usize,
    at: &[usize],
    n_draft: usize,
    anchor: i32,
) -> Vec<Vec<Vec<i32>>> {
    let mut state = InklingState::bounded(stream, model, tokens.len() + 16, chunk).expect("state");
    let mut contexts: Vec<_> = drafters
        .iter()
        .map(|d| d.new_context(stream, tokens.len() + 16).expect("context"))
        .collect();
    let mut out = vec![Vec::new(); drafters.len()];
    let mut done = 0;
    let mut pass = InklingPass::new(model, stream, chunk).expect("pass");
    while done < tokens.len() {
        let rows = chunk.min(tokens.len() - done);
        if rows != chunk {
            pass = InklingPass::new(model, stream, rows).expect("pass");
        }
        pass.run(
            stream,
            &mut [Segment {
                state: &mut state,
                rows,
            }],
            &tokens[done..done + rows],
            None,
        )
        .expect("the pass runs");
        let planes = pass.features().expect("the model keeps features");
        for (d, context) in drafters.iter_mut().zip(&mut contexts) {
            d.inject(stream, model, planes, rows, 0, rows, context, done)
                .expect("the context is injected");
        }
        done += rows;
        if at.contains(&done) {
            for ((d, context), drafted) in drafters.iter_mut().zip(&mut contexts).zip(&mut out) {
                let mut block = Vec::new();
                d.draft(stream, model, context, anchor, n_draft, done, &mut block)
                    .expect("the drafter drafts");
                assert_eq!(block.len(), n_draft, "a draft of the length asked for");
                drafted.push(block);
            }
        }
    }
    out
}

#[test]
fn a_cache_that_slid_drafts_what_one_that_did_not_drafts() {
    let Some(file) = inkling_common::model() else {
        return;
    };
    let Some(drafter) = drafter() else { return };
    if !driver_available() {
        println!("SKIPPED: no CUDA driver");
        return;
    }
    let ctx = Cuda::open(0).expect("device 0");
    let stream = Cuda::default_stream(&ctx);
    let (model, shape) = load(&ctx, &stream, &file, &drafter);
    let n_draft = shape.max_draft_tokens() as usize;
    let window = shape.sliding_window as usize;
    assert!(
        shape.swa_pattern.iter().any(|s| *s) && shape.swa_pattern.iter().any(|s| !*s),
        "this test wants a drafter with both kinds of layer"
    );

    // Any tokens do: the comparison is between caches, not against text.
    let mut rng = Xorshift64Star::new(0x05ba_4c10);
    let vocab = model.config().vocab_size;
    // Long enough that the full-attention layer reads more keys than the
    // generic decode attention's depth switch (16,384), past which it runs
    // the tensor-core kernel: that kernel once did not return at this
    // drafter's three query heads a KV head (`attention_differential` has
    // the kernel's own test).
    let length = 16 * window + 1500;
    let tokens: Vec<i32> = (0..length)
        .map(|_| rng.next_u32_below(vocab) as i32)
        .collect();
    let anchor = tokens[7];
    let chunk = 256;
    // Before any buffer is full, after the sliding layers' have moved,
    // either side of 16,384 keys, and at the end with a ragged last pass.
    let at = [chunk, 4 * chunk, 12 * chunk, 63 * chunk, 65 * chunk, length];

    // Injections of at most `chunk` rows: the sliding layers' buffers hold
    // the window and a margin of twice that, and slide well inside this
    // sequence. Injections sized for the whole of it: nothing ever moves.
    // And the first again with the full-attention layer bounded to more
    // than the sequence, which bounds nothing it reads.
    let mut three = vec![
        DSpark::load(&ctx, &stream, &drafter, &model, chunk, None).expect("drafter"),
        DSpark::load(&ctx, &stream, &drafter, &model, length, None).expect("drafter"),
        DSpark::load(&ctx, &stream, &drafter, &model, chunk, Some(length + 64)).expect("drafter"),
    ];
    let slid = three[0].context_bytes(length);
    let whole = three[1].context_bytes(length);
    println!("context bytes: {slid} sliding, {whole} never moving");
    assert!(
        slid < whole,
        "the first drafter's buffers are the short ones"
    );

    let got = drafts(
        &stream, &model, &mut three, &tokens, chunk, &at, n_draft, anchor,
    );
    for (i, position) in at.iter().enumerate() {
        println!("after {position}: {:?}", got[0][i]);
        assert_eq!(
            got[0][i], got[1][i],
            "sliding caches changed the draft after {position}"
        );
        assert_eq!(
            got[0][i], got[2][i],
            "a bound past the sequence changed the draft after {position}"
        );
    }

    // A full-attention layer bounded below the sequence does slide, and
    // then reads less: the drafts may differ, and must still be drafts.
    let mut bounded =
        vec![DSpark::load(&ctx, &stream, &drafter, &model, chunk, Some(512)).expect("drafter")];
    assert!(bounded[0].context_bytes(length) < slid);
    let cut = drafts(
        &stream,
        &model,
        &mut bounded,
        &tokens,
        chunk,
        &at,
        n_draft,
        anchor,
    );
    assert_eq!(
        cut[0][0], got[0][0],
        "before the bound is reached nothing is cut off"
    );
    for block in &cut[0] {
        assert!(block.iter().all(|t| *t >= 0 && (*t as u32) < vocab));
    }
}
