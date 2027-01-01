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
                out.push(("the prompt's last position", read(pass.logits())));
            }
        }
        assert_eq!(state.position(), depth);
        let (_, step) = passes.last_mut().expect("the one-row pass");
        if mtp {
            for link in 0..2 {
                step.draft(stream, model, &mut state, token(depth + link), link)
                    .expect("the link runs");
                out.push(("a draft", read(step.logits())));
            }
            step.end_draft(stream, &mut state).expect("the chain ends");
        }
        for p in depth..depth + STEPS {
            step.run(stream, model, &mut state, &[token(p)])
                .expect("the step runs");
            out.push(("a step", read(step.logits())));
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
