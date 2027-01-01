//! `qwen4exp`'s prompts prefilled piece by piece on the CUDA forward, on a
//! real file: a piece nobody samples from, which is run without the head and
//! with the last layer stopped at what the sequence keeps, leaves the
//! sequence as one run whole does, bit for bit.
//!
//! The same check as the HIP forward's (`hip_qwen4_reference.rs`,
//! `a_piece_without_logits_leaves_the_same_state`).
//!
//! Needs the model (`LLMCUDA_QWEN4_MODEL`, the first shard) and a CUDA
//! device; SKIPS without either, and its second half without an MTP block.
#![cfg(feature = "cuda")]

#[allow(dead_code)]
mod qwen4_common;

use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaStream};
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_cuda::device::driver_available;
use llmcuda_engine::models::qwen4exp::cuda::{EngramPlacement, Qwen4Model, Qwen4Pass};
use llmcuda_gguf::GgufFile;

/// Single steps after the prompt.
const STEPS: usize = 4;

fn token(i: usize) -> u32 {
    ((i * 7919 + 13) % 150_000) as u32
}

/// A prompt prefilled as the server does it (`Qwen4Pass::run_piece`, logits
/// asked of the last piece alone) against one whose every piece was asked
/// for them: the last piece's logits and the steps after it are the same bit
/// for bit. So is a prompt of one piece against `Qwen4Pass::run`.
///
/// Deep enough that the later pieces, and every step, choose the blocks
/// they read, by the keys the last layer's indexer was left. In groups, in
/// whole passes, in part of a wide one, and in passes narrow enough for the
/// vector dots and the one-row recurrence.
#[test]
fn a_piece_without_logits_leaves_the_same_state() {
    with_model(false);
}

/// The same with the MTP block loaded, which reads the residual the last
/// layer leaves: a chain of its drafts is the same too.
#[test]
fn a_piece_without_logits_leaves_the_same_drafts() {
    with_model(true);
}

/// One copy of the model on the device at a time, whatever the harness runs
/// side by side.
static DEVICE: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn with_model(mtp: bool) {
    let _device = DEVICE
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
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
    let loaded = load(&ctx, &stream, &file, mtp);
    let model = match loaded {
        Ok(model) => model,
        Err(error) if mtp => {
            println!("SKIPPED: the MTP block does not load: {error}");
            return;
        }
        Err(error) => panic!("the model loads: {error}"),
    };
    check(&ctx, &stream, &model, mtp);
    only_the_last_runs_logits_are_read(&ctx, &stream, &model, mtp);
}

fn load(
    ctx: &Arc<CudaContext>,
    stream: &Arc<CudaStream>,
    file: &Arc<GgufFile>,
    mtp: bool,
) -> Result<Qwen4Model, String> {
    Qwen4Model::load_serving(ctx, stream, file, EngramPlacement::Mapped, None, 0, mtp)
        .map_err(|e| e.to_string())
}

/// A pass answers for the run that came last, and for no more than that one
/// made: its buffers hold an earlier run's logits, which are not handed out
/// as the later one's.
fn only_the_last_runs_logits_are_read(
    ctx: &Arc<CudaContext>,
    stream: &Arc<CudaStream>,
    model: &Qwen4Model,
    mtp: bool,
) {
    #[derive(Debug, PartialEq)]
    enum Made {
        Nothing,
        Last,
        Rows,
    }
    let max_seq = 64;
    let held = |pass: &mut Qwen4Pass, made: Made, after: &str| {
        let (last, rows) = (made == Made::Last, made == Made::Rows);
        assert_eq!(pass.logits().is_some(), last, "{after}: logits");
        assert_eq!(pass.greedy(stream).is_ok(), last, "{after}: greedy");
        assert_eq!(pass.row_logits().is_some(), rows, "{after}: row_logits");
        assert_eq!(pass.batch_logits().is_some(), rows, "{after}: batch_logits");
        let mut all = vec![0; pass.tokens()];
        let chosen = pass.greedy_batch(stream, &mut all);
        assert_eq!(chosen.is_ok(), rows, "{after}: greedy_batch");
        let mut short = vec![0; pass.tokens() - 1];
        assert!(pass.greedy_batch(stream, &mut short).is_err(), "{after}");
    };
    let mut pass = Qwen4Pass::new(ctx, stream, model, 2).expect("a pass");
    pass.reserve(stream, model, max_seq).expect("its scratch");
    held(&mut pass, Made::Nothing, "a new pass");
    pass.prepare_rows(stream, model).expect("its rows' head");
    held(&mut pass, Made::Nothing, "a new pass with a head a row");

    let mut state = pass.new_state(stream, model, max_seq).expect("a sequence");
    let two = [token(0), token(1)];
    pass.run(stream, model, &mut state, &two).expect("a pass");
    held(&mut pass, Made::Last, "a pass");
    pass.run_piece(stream, model, &mut state, &two, false)
        .expect("a piece");
    held(
        &mut pass,
        Made::Nothing,
        "a piece not read after one that was",
    );
    pass.run_rows(stream, model, &mut state, &two)
        .expect("a window");
    held(&mut pass, Made::Rows, "a window");
    if mtp {
        pass.catch_up(stream, model, &mut state, &two)
            .expect("its rows are kept");
        held(&mut pass, Made::Rows, "a window caught up with");
    }
    pass.run_piece(stream, model, &mut state, &two, false)
        .expect("a piece");
    held(&mut pass, Made::Nothing, "a piece not read after a window");
    pass.run_group(stream, model, &mut state, &[two, two].concat())
        .expect("a group");
    held(&mut pass, Made::Last, "a group");
    if !mtp {
        // A sequence the MTP block drafts for does not step in a batch.
        let mut other = pass.new_state(stream, model, max_seq).expect("a sequence");
        pass.run_batch(stream, model, &mut [&mut state, &mut other], &two)
            .expect("a step of two");
        held(&mut pass, Made::Rows, "a batched step");
    }
    pass.run(stream, model, &mut state, &two).expect("a pass");
    held(&mut pass, Made::Last, "a pass after rows");
    let outside = [token(0), model.config().vocab_size];
    pass.run_piece(stream, model, &mut state, &outside, true)
        .expect_err("a token there is none of");
    held(&mut pass, Made::Nothing, "a run that failed");
    pass.run_batch(stream, model, &mut [&mut state], &two)
        .expect_err("a sequence for two rows");
    held(&mut pass, Made::Nothing, "a step that failed");
}

fn check(ctx: &Arc<CudaContext>, stream: &Arc<CudaStream>, model: &Qwen4Model, mtp: bool) {
    let vocab = model.config().vocab_size as usize;
    let ix = model.indexer();
    // Rows a pass, and the rows of each piece given to it: groups past the
    // last position that reads every one before it, then narrower and
    // narrower.
    let (wide, group) = (512usize, 4usize);
    let mut cut = vec![(wide, wide * group); ix.keep * ix.block / (wide * group) + 1];
    cut.extend([(wide, 2 * wide), (wide, wide), (wide, 300)]);
    cut.extend([(32, 32), (8, 8), (1, 1), (32, 32)]);
    let depth: usize = cut.iter().map(|(_, rows)| rows).sum();
    let max_seq = depth + STEPS;
    assert!(!ix.is_dense(depth - 1), "the prompt ends reading sparsely");

    let mut passes = [wide, 32, 8, 1].map(|rows| {
        let mut pass = Qwen4Pass::new(ctx, stream, model, rows).expect("a pass");
        pass.reserve(stream, model, max_seq).expect("its scratch");
        (rows, pass)
    });
    let read = |logits: &_| {
        let mut got = vec![0.0f32; vocab];
        Cuda::copy_to_host(stream, logits, 0, &mut got).expect("read back");
        Cuda::synchronize(stream).expect("the device finishes");
        assert!(got.iter().all(|v| v.is_finite()), "non-finite logits");
        got
    };

    // The last piece's logits, two links' of a chain, a step's each.
    let mut run = |every_piece: bool, cut: &[(usize, usize)]| {
        let depth: usize = cut.iter().map(|(_, rows)| rows).sum();
        let mut state = passes[0]
            .1
            .new_state(stream, model, max_seq)
            .expect("a sequence");
        assert_eq!(state.mtp_live(), mtp);
        let mut out = Vec::new();
        let mut at = 0;
        for &(width, rows) in cut {
            let piece: Vec<u32> = (at..at + rows).map(token).collect();
            at += rows;
            let (_, pass) = passes
                .iter_mut()
                .find(|(of, _)| *of == width)
                .expect("a pass of each width");
            let last = at == depth;
            if every_piece && rows <= width {
                pass.run(stream, model, &mut state, &piece)
            } else {
                pass.run_piece(stream, model, &mut state, &piece, every_piece || last)
            }
            .expect("the piece runs");
            if last {
                out.push((
                    "the prompt's last position",
                    read(pass.logits().expect("the run's logits")),
                ));
            }
        }
        assert_eq!(state.position(), depth);
        let (_, step) = passes.last_mut().expect("the one-row pass");
        if mtp {
            for link in 0..2 {
                step.draft(stream, model, &mut state, token(depth + link), link)
                    .expect("the link runs");
                out.push(("a draft", read(step.logits().expect("the run's logits"))));
            }
            step.end_draft(stream, &mut state).expect("the chain ends");
        }
        for p in depth..depth + STEPS {
            step.run(stream, model, &mut state, &[token(p)])
                .expect("the step runs");
            out.push(("a step", read(step.logits().expect("the run's logits"))));
        }
        out
    };

    for cut in [&cut[..], &[(wide, 300)], &[(wide, wide), (wide, 64)]] {
        let whole = run(true, cut);
        let skipped = run(false, cut);
        assert_eq!(whole.len(), skipped.len());
        for (i, ((what, got), (_, want))) in skipped.iter().zip(&whole).enumerate() {
            let differ = got
                .iter()
                .zip(want)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            assert_eq!(
                differ,
                0,
                "output {i}, {what}, of a prompt in {} pieces: logits differ, MTP block {mtp}",
                cut.len()
            );
        }
        println!(
            "a prompt in {} pieces, {} outputs after it, MTP block {mtp}: the same bits",
            cut.len(),
            whole.len()
        );
    }
}
