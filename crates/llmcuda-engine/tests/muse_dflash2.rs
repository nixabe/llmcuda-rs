//! `muse-glimmer`'s verify pass, which a drafted step is checked by.
//!
//! **The verify pass is the decode step.** Rows `[token, drafts..]` of one
//! sequence through [`MusePass::verify`] give, row for row, the bits
//! decode steps at those positions give — logits and the keys left for the
//! next step — and a step after a window whose last rows were not kept is
//! the step that follows the kept ones.
//!
//! Every test loads the model, so they take turns (`RESIDENT_MODEL`).
//! Needs a device and the model; SKIPS without them.
#![cfg(feature = "cuda")]

use std::path::PathBuf;
use std::sync::Mutex;

use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_cuda::device::driver_available;
use llmcuda_engine::muse::{MuseModel, MusePass, MuseState};
use llmcuda_gguf::GgufFile;

const DEFAULT_MODEL: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../models/Muse-Glimmer-1.5-30B-GGUF/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf"
);

/// Held by each test while its model is resident.
static RESIDENT_MODEL: Mutex<()> = Mutex::new(());

fn path(var: &str, default: &str, what: &str) -> Option<PathBuf> {
    let path = std::env::var_os(var).map_or_else(|| default.into(), PathBuf::from);
    if !path.exists() {
        println!("SKIPPED: no {what} at {}", path.display());
        return None;
    }
    Some(path)
}

fn bits(x: &[f32]) -> Vec<u32> {
    x.iter().map(|v| v.to_bits()).collect()
}

/// Tokens that do not repeat, so no two rows of a pass are alike.
fn prompt(len: usize) -> Vec<u32> {
    (0..len)
        .map(|i| ((i * 7919 + 1234) % 100_000) as u32)
        .collect()
}

#[test]
fn a_verify_pass_is_the_decode_step_bit_for_bit() {
    let _resident = RESIDENT_MODEL.lock().unwrap_or_else(|e| e.into_inner());
    if !driver_available() {
        println!("SKIPPED: no CUDA driver present");
        return;
    }
    let Some(model_path) = path("LLMCUDA_MUSE_MODEL", DEFAULT_MODEL, "Muse model") else {
        return;
    };
    let file = GgufFile::open(&model_path).expect("the model parses");
    let ctx = Cuda::open(0).expect("device 0");
    let stream = Cuda::default_stream(&ctx);
    let model = MuseModel::load(&ctx, &stream, &file).expect("the model loads");
    let vocab = model.vocab();
    let mut pass = MusePass::new(&stream, &model, 512, 8192).unwrap();
    // Past the rings, so they have wrapped.
    let start = prompt(4400);
    let window: Vec<u32> = (0..8).map(|i| 4321 + 977 * i).collect();
    let fill = |state: &mut MuseState, pass: &mut MusePass| {
        for piece in start.chunks(512) {
            pass.prefill(&stream, &model, state, piece, false, None)
                .unwrap();
        }
    };

    // Decode steps, a row of logits each.
    let mut stepped = MuseState::new(&stream, &model, 8192).unwrap();
    fill(&mut stepped, &mut pass);
    let mut want = Vec::new();
    for &token in &window {
        pass.decode(&stream, &model, &mut [&mut stepped], &[token])
            .unwrap();
        let mut row = vec![0.0f32; vocab];
        Cuda::copy_to_host(&stream, pass.logits(), 0, &mut row).unwrap();
        want.push(row);
    }

    // The same rows as one verify pass, at every width.
    for width in [1, 2, 5, 8] {
        let mut verified = MuseState::new(&stream, &model, 8192).unwrap();
        fill(&mut verified, &mut pass);
        pass.verify(&stream, &model, &mut verified, &window[..width], None)
            .unwrap();
        assert_eq!(verified.position(), start.len() + width);
        let mut got = vec![0.0f32; width * vocab];
        Cuda::copy_to_host(&stream, pass.logits(), 0, &mut got).unwrap();
        for (row, want) in want.iter().enumerate().take(width) {
            assert_eq!(
                bits(&got[row * vocab..][..vocab]),
                bits(want),
                "row {row} of a verify pass of {width} is not the decode step's"
            );
        }
    }

    // A window of eight of which three are kept, then the steps after the
    // third: the rows written past the kept ones change nothing.
    let mut taken_back = MuseState::new(&stream, &model, 8192).unwrap();
    fill(&mut taken_back, &mut pass);
    let mut wrong = window.clone();
    for t in &mut wrong[3..] {
        *t += 11;
    }
    pass.verify(&stream, &model, &mut taken_back, &wrong, None)
        .unwrap();
    assert!(taken_back.rewind_in_place(&model, start.len() + 3));
    for (row, &token) in window.iter().enumerate().skip(3) {
        pass.decode(&stream, &model, &mut [&mut taken_back], &[token])
            .unwrap();
        let mut got = vec![0.0f32; vocab];
        Cuda::copy_to_host(&stream, pass.logits(), 0, &mut got).unwrap();
        assert_eq!(
            bits(&got),
            bits(&want[row]),
            "the step at row {row} after a taken-back window differs"
        );
    }
    println!(
        "verify passes of 1, 2, 5 and 8 rows and a taken-back window: every row the decode \
         step's bits"
    );
}
