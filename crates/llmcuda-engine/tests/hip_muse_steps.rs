//! `muse-glimmer` on the HIP forward: what a row of a pass of a few rows
//! computes does not depend on the rows beside it, nor what a prompt's
//! pieces leave on whether their logits were asked for.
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
//! A piece without logits stops the last layer at its caches, and a prompt
//! prefilled so gives the logits, and the steps after it, of one whose
//! every piece ran whole.
//!
//! Needs a device and the model (`LLMCUDA_MUSE_MODEL`, an absolute path);
//! SKIPS without them.

use std::sync::Arc;

use llmcuda_backend::Backend;
use llmcuda_engine::models::muse_glimmer::hip::{MAX_VERIFY_ROWS, MuseModel, MusePass, MuseState};
use llmcuda_hip::Cuda;
use llmcuda_hip::{HipBuffer, HipStream};
use llmcuda_model::MuseConfig;
use llmcuda_model::config::{KvCacheType, KvCacheTypes};

/// One test at a time on the device: each loads the 12 GiB model.
static DEVICE: std::sync::Mutex<()> = std::sync::Mutex::new(());

const PROMPT: usize = 40;
const STEPS: usize = 8;
const MAX_SEQ: usize = 128;

fn token(i: usize) -> u32 {
    1_000 + (i as u32 * 7_919) % 90_000
}

/// The first `rows` rows of the pass's logits, by their bits.
fn logits(stream: &Arc<HipStream>, model: &MuseModel, pass: &MusePass, rows: usize) -> Vec<u32> {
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
    let _device = DEVICE.lock().unwrap_or_else(|p| p.into_inner());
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

/// A prompt prefilled as the server does it, logits for its last piece
/// alone, against one whose every piece was asked for them: the last
/// piece's logits and the steps after it are the same bits, with either
/// format of the full layers' caches. The prompt runs past the rings' wrap,
/// and ends in pieces narrow enough for the vector dots, whose inputs'
/// copies the kernels before them write.
///
/// And a piece with a tap runs every layer whole, logits or none: a drafter
/// reads what the layers leave.
#[test]
fn a_piece_without_logits_leaves_the_same_state() {
    let _device = DEVICE.lock().unwrap_or_else(|p| p.into_inner());
    let Some(path) = std::env::var_os("LLMCUDA_MUSE_MODEL") else {
        println!("SKIPPED: LLMCUDA_MUSE_MODEL is not set");
        return;
    };
    let file = Arc::new(llmcuda_gguf::GgufFile::open(&path).expect("the model parses"));
    let ctx = Cuda::open(0).expect("device 0");
    let stream = Cuda::default_stream(&ctx);
    let mut model = MuseModel::load(&ctx, &stream, &file).expect("the model loads");
    let config = model.config();
    let (layers, hidden) = (config.num_layers as usize, config.hidden_size as usize);
    let ring = config
        .get::<MuseConfig>()
        .expect("muse-glimmer")
        .ring_rows() as usize;

    let wide = 512;
    let mut cut = vec![wide; ring / wide + 1];
    cut.extend([300, 7, 5, PROMPT]);
    let depth: usize = cut.iter().sum();
    let max_seq = depth + STEPS;
    let mut pass = MusePass::new(&stream, &model, wide, max_seq).expect("scratch");

    for kv in [KvCacheType::F16, KvCacheType::Q8_0] {
        model
            .set_kv_cache(KvCacheTypes { k: kv, v: kv })
            .expect("the format is served");
        // The last piece's logits, then a row a step.
        let mut run = |every_piece: bool| {
            let mut state = MuseState::new(&stream, &model, max_seq).expect("caches");
            let mut at = 0;
            for &rows in &cut {
                let piece: Vec<u32> = (at..at + rows).map(token).collect();
                at += rows;
                let wanted = every_piece || at == depth;
                pass.prefill(&stream, &model, &mut state, &piece, wanted, None)
                    .expect("prefill");
            }
            let mut out = vec![logits(&stream, &model, &pass, 1)];
            for i in 0..STEPS {
                pass.decode(&stream, &model, &mut [&mut state], &[token(depth + i)])
                    .expect("a step");
                out.push(logits(&stream, &model, &pass, 1));
            }
            out
        };
        let whole = run(true);
        let skipped = run(false);
        for (i, (got, want)) in skipped.iter().zip(&whole).enumerate() {
            assert_eq!(
                differing(got, want),
                0,
                "{kv} caches, {i} steps after {depth} positions"
            );
        }
        println!("{kv} caches: {depth} positions and {STEPS} steps, the same bits");
    }

    let mut tapped = |wanted: bool| {
        let mut state = MuseState::new(&stream, &model, max_seq).expect("caches");
        let prompt: Vec<u32> = (0..PROMPT).map(token).collect();
        let mut seen: Vec<Vec<u32>> = Vec::new();
        let mut tap = |_: usize, h: &HipBuffer<f32>| {
            let rows = Cuda::download(&stream, h).expect("download");
            seen.push(
                rows[..PROMPT * hidden]
                    .iter()
                    .map(|v| v.to_bits())
                    .collect(),
            );
            Ok(())
        };
        pass.prefill(&stream, &model, &mut state, &prompt, wanted, Some(&mut tap))
            .expect("prefill");
        seen
    };
    let whole = tapped(true);
    let without = tapped(false);
    assert_eq!(without.len(), layers, "a tap is shown every layer");
    for (layer, (got, want)) in without.iter().zip(&whole).enumerate() {
        assert_eq!(differing(got, want), 0, "the stream after layer {layer}");
    }
}
