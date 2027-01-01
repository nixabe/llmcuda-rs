//! What a piece nobody samples from leaves the MTP block, where the head's
//! mixer reads its streams in fp32: on a real file, whose own projections all
//! have an fp16 form, with the one of the head in a format that has none.
//!
//! The piece runs the head's mixer no further than the launch that adds the
//! last block's output to the residual, which rounds the sum one way where
//! the projections read fp16 and another where one does not. The block is
//! given that residual.
//!
//! `tests/qwen4_pieces.rs` holds the file's own formats to the same.
//!
//! Needs the model (`LLMCUDA_QWEN4_MODEL`, the first shard, with its MTP
//! block) and a CUDA device; SKIPS without either.

use std::sync::Arc;

use cudarc::driver::CudaStream;
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_cuda::device::driver_available;
use llmcuda_gguf::{GgmlType, GgufFile};
use llmcuda_kernels::quant;
use llmcuda_model::weights::Role;

use super::super::EngramPlacement;
use super::model::{Matrix, Proj};
use super::{Qwen4Model, Qwen4Pass, Qwen4State};

/// Every float the state carries and the MTP block's caches, as bits.
fn kept(stream: &Arc<CudaStream>, state: &Qwen4State) -> Vec<(&'static str, Vec<u32>)> {
    let bits = |v: Vec<f32>| v.into_iter().map(f32::to_bits).collect();
    let words = |v: Vec<u16>| v.into_iter().map(u32::from).collect();
    let download = |buffer: &_| bits(Cuda::download(stream, buffer).expect("read back"));
    let mut carried = Vec::new();
    state
        .each_carried(&mut |buffer| {
            carried.extend(download(buffer));
            Ok(())
        })
        .expect("read back");
    let cache = state.kv.last().expect("the block's cache");
    let (blocks, _) = state.index.last().expect("the block's indexer");
    vec![
        ("the carried floats", carried),
        (
            "the next row's residual",
            download(&state.mtp.as_ref().expect("the block").pending),
        ),
        (
            "the block's keys",
            words(Cuda::download(stream, &cache.k).expect("read back")),
        ),
        (
            "the block's values",
            words(Cuda::download(stream, &cache.v).expect("read back")),
        ),
        ("the block's indexer keys", download(blocks)),
    ]
}

#[test]
fn a_head_projection_with_no_fp16_form_leaves_the_block_the_same_residual() {
    let Some(path) = std::env::var_os("LLMCUDA_QWEN4_MODEL") else {
        println!("SKIPPED: set LLMCUDA_QWEN4_MODEL to the first shard of a qwen4exp GGUF");
        return;
    };
    if !driver_available() {
        println!("SKIPPED: no CUDA driver present");
        return;
    }
    let file = Arc::new(GgufFile::open(std::path::Path::new(&path)).expect("the model parses"));
    let config = llmcuda_model::ModelConfig::from_gguf(&file).expect("a supported architecture");
    if !config.mtp_available(&file) {
        println!("SKIPPED: the file has no MTP block");
        return;
    }
    let ctx = Cuda::open(0).expect("device 0 opens");
    let stream = Cuda::default_stream(&ctx);
    let placement = EngramPlacement::Mapped;
    let mut model = Qwen4Model::load_serving(&ctx, &stream, &file, placement, None, 0, true)
        .expect("the model and its MTP block load");

    // The head's down projection in Q4_0.
    let name = Role::HcHeadDown.suffix();
    let stored = file.tensors().iter().find(|t| t.name == name);
    let stored = stored.expect("the head's down projection");
    let bytes = file.tensor_bytes(name).expect("its bytes");
    let weights =
        quant::dequantize_tensor(stored.ggml_type, bytes).expect("a format the reference reads");
    let (blocks, rest) = weights.as_chunks::<32>();
    assert!(rest.is_empty(), "whole blocks");
    let bytes: Vec<u8> = blocks
        .iter()
        .flat_map(|block| quant::quantize_q4_0(block).to_bytes())
        .collect();
    assert!(model.head_mixer.reads_half(), "as the file stores it");
    model.head_mixer.down = Matrix::Stored(Proj {
        bytes: Cuda::upload(&stream, &bytes).expect("upload"),
        ty: GgmlType::Q4_0,
        half_exponent: 0,
    });
    assert!(!model.head_mixer.reads_half(), "Q4_0 has no fp16 form");

    let (wide, cut) = (256usize, [256usize, 256, 100]);
    let depth: usize = cut.iter().sum();
    let mut pass = Qwen4Pass::new(&ctx, &stream, &model, wide).expect("a pass");
    let mut step = Qwen4Pass::new(&ctx, &stream, &model, 1).expect("a step");
    let token = |i: usize| ((i * 7919 + 13) % 150_000) as u32;
    let mut run = |every_piece: bool| {
        let mut state = pass
            .new_state(&stream, &model, depth + 8)
            .expect("a sequence");
        assert!(state.mtp_live());
        let mut left = Vec::new();
        for rows in cut {
            let at = state.position();
            let piece: Vec<u32> = (at..at + rows).map(token).collect();
            pass.run_piece(&stream, &model, &mut state, &piece, every_piece)
                .expect("the piece runs");
            left.push(kept(&stream, &state));
        }
        step.draft(&stream, &model, &mut state, token(depth), 0)
            .expect("the link runs");
        let draft = Cuda::download(&stream, step.logits().expect("the link's")).expect("read back");
        let draft = draft.into_iter().map(f32::to_bits).collect();
        left.push(vec![("a draft's logits", draft)]);
        left
    };
    let (whole, skipped) = (run(true), run(false));
    for (piece, (got, want)) in skipped.iter().zip(&whole).enumerate() {
        for ((what, got), (_, want)) in got.iter().zip(want) {
            assert!(want.iter().any(|&bits| bits != 0), "{what}: all zeros");
            let differ = got.iter().zip(want).filter(|(a, b)| a != b).count();
            assert_eq!(
                (differ, got.len()),
                (0, want.len()),
                "{what} after piece {piece}"
            );
        }
    }
}
