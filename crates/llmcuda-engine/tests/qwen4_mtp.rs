//! `qwen4exp`'s MTP block on the CUDA forward, on a real file: the
//! plumbing that drafting rests on.
//!
//! A window of four rows is a pass of four with every row's logits kept,
//! its last row the pass's bit for bit, and its rows four steps' to the
//! rounding a pass and steps differ by; the block drafts the same from a
//! sequence that got there by steps as from one that got there by a window
//! and catch-up, to that rounding; and a draft chain leaves the sequence as
//! it found it, so that a second chain is the first again.
//!
//! Whether the drafts are any good is not held here: that is the fraction
//! of them a server's requests keep, which it logs.
//!
//! The same checks as the HIP forward's (`hip_qwen4_reference.rs`,
//! `a_window_and_a_draft_chain_leave_a_sequence_as_steps_do`).
//!
//! Needs the model (`LLMCUDA_QWEN4_MODEL`, the first shard, with its MTP
//! block) and a CUDA device; SKIPS without either.
#![cfg(feature = "cuda")]

#[allow(dead_code)]
mod qwen4_common;

use std::sync::Arc;

use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_cuda::device::driver_available;
use llmcuda_engine::models::qwen4exp::cuda::{EngramPlacement, Qwen4Model, Qwen4Pass};

/// Floor on a window row's logits against the step's: a pass of four and
/// four steps differ by their summation orders and the experts those flip.
const LOGIT_COSINE: f64 = 0.98;

#[test]
fn a_window_and_a_draft_chain_leave_a_sequence_as_steps_do() {
    let Some(file) = qwen4_common::model() else {
        return;
    };
    if !driver_available() {
        println!("SKIPPED: no CUDA driver present");
        return;
    }
    let ctx = match Cuda::open(0) {
        Ok(ctx) => ctx,
        Err(e) => {
            println!("SKIPPED: could not create a context on device 0: {e}");
            return;
        }
    };
    let (file, stream) = (Arc::new(file), Cuda::default_stream(&ctx));
    let model = match Qwen4Model::load_serving(
        &ctx,
        &stream,
        &file,
        EngramPlacement::Host,
        None,
        0,
        true,
    ) {
        Ok(model) => model,
        Err(error) => {
            println!("SKIPPED: the MTP block does not load: {error}");
            return;
        }
    };
    assert!(model.has_mtp());
    let vocab = model.config().vocab_size as usize;
    let wide = 32;
    let token = |i: u32, salt: u32| (i * 7919 + salt) % 150_000;
    let mut pass = Qwen4Pass::new(&ctx, &stream, &model, wide).expect("a pass");
    let mut four = Qwen4Pass::new(&ctx, &stream, &model, 4).expect("a window");
    four.prepare_rows(&stream, &model)
        .expect("the window's head");
    let mut step = Qwen4Pass::new(&ctx, &stream, &model, 1).expect("a step");
    let read = |logits: &_, row: usize| {
        let mut got = vec![0.0f32; vocab];
        Cuda::copy_to_host(&stream, logits, row * vocab, &mut got).expect("read back");
        Cuda::synchronize(&stream).expect("the device finishes");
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
    for p in [&mut four, &mut step] {
        p.reserve(&stream, &model, 512).expect("room");
    }
    pass.reserve(&stream, &model, 512).expect("room");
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
    let cos = cosine(&last, &plain);
    println!("window's last row against the pass's logits: cosine {cos:.9}");
    assert_eq!(
        argmax(&last),
        argmax(&plain),
        "the window's last row is not the pass's logits"
    );
    assert!(cos > 0.999_999, "the window's last row: cosine {cos}");
    let rows = four.row_logits().expect("the window's rows");
    for (row, want) in by_step.iter().enumerate() {
        let got = read(rows, row);
        let cos = cosine(&got, want);
        println!("window row {row} against its step: cosine {cos:.6}");
        assert!(cos >= LOGIT_COSINE, "window row {row}: cosine {cos}");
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
