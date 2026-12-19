//! The `muse-glimmer` device forward against a llama.cpp capture
//! (`tools/oracle/capture`, `.golden/muse-golden.bin`), and against itself
//! across the ways a prompt can be cut into passes and decode steps.
//!
//! Needs a device, the model and its capture; skips without them. To make
//! the capture:
//!
//! ```text
//! tools/oracle/capture models/Muse-Glimmer-1.5-30B-GGUF/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf \
//!     .golden/muse-golden.bin "The capital of France is Paris. The capital of Germany is \
//!     Berlin. The capital of Japan is" 'l_out-[0-9]+,result_output'
//! ```
#![cfg(feature = "cuda")]

#[path = "golden.rs"]
mod golden;

use std::path::PathBuf;
use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaStream};
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_cuda::device::driver_available;
use llmcuda_engine::muse::{MuseModel, MusePass, MuseState};
use llmcuda_gguf::GgufFile;
use llmcuda_kernels::compare::compare;

const DEFAULT_MODEL: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../models/Muse-Glimmer-1.5-30B-GGUF/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf"
);
const DEFAULT_GOLDEN: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../.golden/muse-golden.bin");

/// Floor on a layer's residual stream against llama.cpp's. Both sides
/// round activations before each product — llama.cpp to q8_1, this
/// forward to binary16 — so the streams part by quantization noise that
/// grows with depth. Measured on UD-Q4_K_XL: 0.99999 at layer 0, worst
/// 0.99989 at layer 50.
const L_OUT_COSINE: f32 = 0.9995;
/// Floor on the last position's logits. Measured: 0.999988, max-abs 0.22
/// on logits capped at 20. The argmax is asserted equal.
const LOGIT_COSINE: f32 = 0.9999;

struct Setup {
    ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    model: MuseModel,
    golden: golden::Golden,
}

fn setup() -> Option<Setup> {
    if !driver_available() {
        println!("SKIPPED: no CUDA driver present");
        return None;
    }
    let path =
        std::env::var_os("LLMCUDA_MUSE_MODEL").map_or_else(|| DEFAULT_MODEL.into(), PathBuf::from);
    if !path.exists() {
        println!("SKIPPED: no Muse model at {}", path.display());
        return None;
    }
    let gpath = std::env::var_os("LLMCUDA_MUSE_GOLDEN")
        .map_or_else(|| DEFAULT_GOLDEN.into(), PathBuf::from);
    if !gpath.exists() {
        println!("SKIPPED: no Muse capture at {}", gpath.display());
        return None;
    }
    let golden = golden::Golden::load(gpath).expect("the capture loads");
    let file = GgufFile::open(&path).expect("the model parses");
    let ctx = Cuda::open(0).expect("device 0");
    let stream = Cuda::default_stream(&ctx);
    let model = MuseModel::load(&ctx, &stream, &file).expect("the model loads");
    Some(Setup {
        ctx,
        stream,
        model,
        golden,
    })
}

fn argmax(x: &[f32]) -> usize {
    let mut best = 0;
    for (i, &v) in x.iter().enumerate() {
        if v > x[best] {
            best = i;
        }
    }
    best
}

fn logits(s: &Setup, pass: &MusePass, rows: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * s.model.vocab()];
    Cuda::copy_to_host(&s.stream, pass.logits(), 0, &mut out).unwrap();
    out
}

#[test]
fn the_forward_follows_llama_cpp_layer_by_layer() {
    let Some(s) = setup() else { return };
    let _ = &s.ctx;
    let tokens: Vec<u32> = s.golden.tokens().iter().map(|&t| t as u32).collect();
    let n = tokens.len();
    let hidden = s.model.config().hidden_size as usize;
    let mut pass = MusePass::new(&s.stream, &s.model, 64, 4096).unwrap();
    let mut state = MuseState::new(&s.stream, &s.model, 4096).unwrap();
    let mut worst = (1.0f32, 0usize);
    let golden = &s.golden;
    let stream = s.stream.clone();
    let mut tap = |layer: usize, h: &cudarc::driver::CudaSlice<f32>| {
        let mut got = vec![0.0f32; n * hidden];
        Cuda::copy_to_host(&stream, h, 0, &mut got).unwrap();
        let want = golden.f32(&format!("l_out-{layer}"));
        let c = compare(&got, &want[..n * hidden]);
        println!(
            "l_out-{layer}: cos {:.6} max_abs {:.3e}",
            c.cosine_similarity, c.max_abs_error
        );
        if c.cosine_similarity < worst.0 {
            worst = (c.cosine_similarity, layer);
        }
        Ok(())
    };
    pass.prefill(
        &s.stream,
        &s.model,
        &mut state,
        &tokens,
        true,
        Some(&mut tap),
    )
    .unwrap();
    println!("worst layer {} at cosine {:.6}", worst.1, worst.0);
    assert!(worst.0 >= L_OUT_COSINE, "layer {} at {}", worst.1, worst.0);
    let got = logits(&s, &pass, 1);
    let want = s.golden.f32("result_output");
    let c = compare(&got, want);
    println!(
        "logits: cos {:.6} max_abs {:.3e}, argmax {} (llama.cpp {})",
        c.cosine_similarity,
        c.max_abs_error,
        argmax(&got),
        argmax(want)
    );
    assert!(c.cosine_similarity >= LOGIT_COSINE);
    assert_eq!(argmax(&got), argmax(want));
}

#[test]
fn pieces_and_decode_steps_agree_with_one_pass() {
    let Some(s) = setup() else { return };
    let tokens: Vec<u32> = s.golden.tokens().iter().map(|&t| t as u32).collect();
    let n = tokens.len();
    let mut pass = MusePass::new(&s.stream, &s.model, 64, 4096).unwrap();
    let mut whole = MuseState::new(&s.stream, &s.model, 4096).unwrap();
    pass.prefill(&s.stream, &s.model, &mut whole, &tokens, true, None)
        .unwrap();
    let want = logits(&s, &pass, 1);

    // Three pieces.
    let mut cut = MuseState::new(&s.stream, &s.model, 4096).unwrap();
    pass.prefill(&s.stream, &s.model, &mut cut, &tokens[..7], false, None)
        .unwrap();
    pass.prefill(&s.stream, &s.model, &mut cut, &tokens[7..12], false, None)
        .unwrap();
    pass.prefill(&s.stream, &s.model, &mut cut, &tokens[12..], true, None)
        .unwrap();
    let got = logits(&s, &pass, 1);
    let c = compare(&got, &want);
    println!(
        "pieces: cos {:.7} max_abs {:.3e}",
        c.cosine_similarity, c.max_abs_error
    );
    assert!(c.cosine_similarity >= 0.9999);
    assert_eq!(argmax(&got), argmax(&want));

    // The last four tokens as decode steps.
    let mut stepped = MuseState::new(&s.stream, &s.model, 4096).unwrap();
    pass.prefill(
        &s.stream,
        &s.model,
        &mut stepped,
        &tokens[..n - 4],
        false,
        None,
    )
    .unwrap();
    for &t in &tokens[n - 4..] {
        pass.decode(&s.stream, &s.model, &mut [&mut stepped], &[t])
            .unwrap();
    }
    let got = logits(&s, &pass, 1);
    let c = compare(&got, &want);
    println!(
        "decode: cos {:.7} max_abs {:.3e}",
        c.cosine_similarity, c.max_abs_error
    );
    assert!(c.cosine_similarity >= 0.999);
    assert_eq!(argmax(&got), argmax(&want));
}

#[test]
fn a_decode_row_is_the_same_bits_batched_or_alone() {
    let Some(s) = setup() else { return };
    let tokens: Vec<u32> = s.golden.tokens().iter().map(|&t| t as u32).collect();
    let vocab = s.model.vocab();
    let mut pass = MusePass::new(&s.stream, &s.model, 64, 4096).unwrap();
    // Three sequences at different depths.
    let cuts = [tokens.len(), 9, 14];
    let mut states: Vec<MuseState> = cuts
        .iter()
        .map(|&c| {
            let mut st = MuseState::new(&s.stream, &s.model, 4096).unwrap();
            pass.prefill(&s.stream, &s.model, &mut st, &tokens[..c], false, None)
                .unwrap();
            st
        })
        .collect();
    let next = [40171u32, 13, 220];
    // Alone, each from a copy of its state's position.
    let mut alone = Vec::new();
    for (i, st) in states.iter_mut().enumerate() {
        pass.decode(&s.stream, &s.model, &mut [&mut *st], &next[i..i + 1])
            .unwrap();
        alone.push(logits(&s, &pass, 1));
        assert!(st.rewind_in_place(&s.model, cuts[i]));
    }
    // Together.
    {
        let mut refs: Vec<&mut MuseState> = states.iter_mut().collect();
        pass.decode(&s.stream, &s.model, &mut refs, &next).unwrap();
    }
    let together = logits(&s, &pass, 3);
    for (i, a) in alone.iter().enumerate() {
        let b = &together[i * vocab..][..vocab];
        assert!(
            a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()),
            "row {i} differs batched"
        );
    }
}
