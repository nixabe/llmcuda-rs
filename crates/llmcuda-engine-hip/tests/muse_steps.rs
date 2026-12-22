//! `muse-glimmer` on the HIP forward: what a row of a pass of a few rows
//! computes does not depend on the rows beside it.
//!
//! One sequence is prefilled and advanced a token a step. The same tokens
//! are then the rows of verify passes of 2, 3, 4 and 8, and of one pass of
//! 16 over two sequences, and the steps of the sequence decoded beside two
//! others: every row's logits are the plain step's, bit for bit. It is what
//! makes a drafted text, or a batched one, the plain one.
//!
//! It holds for a file whose matrices are all in formats the wide
//! vector-dot product reads (`native/gq_wide.h`), as UD-IQ3_M's are.
//!
//! Needs a device and the model (`LLMCUDA_MUSE_MODEL`, an absolute path);
//! SKIPS without them.

extern crate llmcuda_cuda as cudarc;
extern crate llmcuda_engine_hip as llmcuda_engine;

use std::sync::Arc;

use cudarc::driver::CudaStream;
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_engine::models::muse_glimmer::{MAX_VERIFY_ROWS, MuseModel, MusePass, MuseState};

const PROMPT: usize = 40;
const STEPS: usize = 8;
const MAX_SEQ: usize = 128;

fn token(i: usize) -> u32 {
    1_000 + (i as u32 * 7_919) % 90_000
}

/// The first `rows` rows of the pass's logits, by their bits.
fn logits(stream: &Arc<CudaStream>, model: &MuseModel, pass: &MusePass, rows: usize) -> Vec<u32> {
    let all = Cuda::download(stream, pass.logits()).expect("download");
    all[..rows * model.vocab()]
        .iter()
        .map(|v| v.to_bits())
        .collect()
}

/// How many values of `got` are not `want`'s, for a message shorter than
/// the values.
fn differing(got: &[u32], want: &[u32]) -> usize {
    assert_eq!(got.len(), want.len());
    got.iter().zip(want).filter(|(a, b)| a != b).count()
}

#[test]
fn a_row_is_the_same_bits_alone_drafted_and_batched() {
    let Some(path) = std::env::var_os("LLMCUDA_MUSE_MODEL") else {
        println!("SKIPPED: LLMCUDA_MUSE_MODEL is not set");
        return;
    };
    let file = Arc::new(llmcuda_gguf::GgufFile::open(&path).expect("the model parses"));
    let ctx = Cuda::open(0).expect("device 0");
    let stream = Cuda::default_stream(&ctx);
    let model = MuseModel::load(&ctx, &stream, &file).expect("the model loads");
    let mut pass =
        MusePass::with_rows(&stream, &model, 64, MAX_SEQ, MAX_VERIFY_ROWS).expect("scratch");
    let vocab = model.vocab();
    let start = |pass: &mut MusePass, first: usize, len: usize| {
        let mut state = MuseState::new(&stream, &model, MAX_SEQ).expect("caches");
        let prompt: Vec<u32> = (first..first + len).map(token).collect();
        pass.prefill(&stream, &model, &mut state, &prompt, false, None)
            .expect("prefill");
        state
    };
    let next: Vec<u32> = (0..STEPS).map(|i| token(PROMPT + i)).collect();

    // A token a step.
    let mut plain = Vec::new();
    let mut state = start(&mut pass, 0, PROMPT);
    for &t in &next {
        pass.decode(&stream, &model, &mut [&mut state], &[t])
            .expect("a step");
        plain.extend(logits(&stream, &model, &pass, 1));
    }

    // The rows of verify passes.
    for rows in [2usize, 3, 4, 8] {
        let mut state = start(&mut pass, 0, PROMPT);
        for (i, piece) in next.chunks_exact(rows).enumerate() {
            pass.verify(&stream, &model, &mut state, piece, None)
                .expect("a verify pass");
            let got = logits(&stream, &model, &pass, rows);
            let want = &plain[i * rows * vocab..][..rows * vocab];
            assert_eq!(differing(&got, want), 0, "pass {i} of {rows} rows");
        }
    }

    // Two sequences' eight rows each in one pass: the widest there is.
    let mut a = start(&mut pass, 0, PROMPT);
    let mut b = start(&mut pass, 500, 30);
    let mut tokens = next.clone();
    tokens.extend((530..538).map(token));
    pass.verify_many(
        &stream,
        &model,
        &mut [&mut a, &mut b],
        &tokens,
        &[8, 8],
        None,
    )
    .expect("a verify pass of two sequences");
    let got = logits(&stream, &model, &pass, STEPS);
    assert_eq!(differing(&got, &plain), 0, "sixteen rows of two sequences");

    // Steps beside two other sequences, of other depths.
    let mut a = start(&mut pass, 500, 30);
    let mut b = start(&mut pass, 0, PROMPT);
    let mut c = start(&mut pass, 900, 64);
    for (i, &t) in next.iter().enumerate() {
        pass.decode(
            &stream,
            &model,
            &mut [&mut a, &mut b, &mut c],
            &[token(530 + i), t, token(964 + i)],
        )
        .expect("a step of three");
        let got = logits(&stream, &model, &pass, 3);
        assert_eq!(
            differing(&got[vocab..2 * vocab], &plain[i * vocab..][..vocab]),
            0,
            "step {i} beside two others"
        );
    }
}
