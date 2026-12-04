//! The `qwen4exp` CPU reference against a llama.cpp capture.
//!
//! This gates the oracle itself: the device path for the architecture is
//! compared with `llmcuda_kernels::qwen4`, so that reference has to be shown
//! to compute what llama.cpp computes on the real weights first.
//!
//! Needs the model (`LLMCUDA_QWEN4_MODEL`, the first shard) and a capture
//! from that exact file (`LLMCUDA_QWEN4_GOLDEN`, default
//! `.golden/qwen4-q4km-golden.bin`); skips without either. No device.
//!
//! ## What agreement means here
//!
//! llama.cpp quantizes a projection's activations to int8 before contracting
//! them with a quantized weight, on its CPU backend as on its CUDA one; the
//! reference keeps them fp32. One projection differs by about a percent of
//! its largest output, and forty layers of that separate the two residuals
//! to a cosine near 0.995 — the same on a CPU capture as on a CUDA one, which
//! is what says the gap is that arithmetic and not this code.
//!
//! So each layer is also run **from llama.cpp's own input to it**, where the
//! difference cannot accumulate: a layer that computed something else would
//! stand out there at once, and that per-layer comparison is the gate.
//!
//! The capture's prompt is short, so every attention layer reads every
//! earlier position: this does not exercise the indexer's block selection.
#[allow(dead_code)]
mod qwen4_common;

use std::collections::HashMap;

use llmcuda_kernels::compare::compare;
use llmcuda_kernels::qwen4;

use qwen4_common::golden::Golden;

/// Floor on one layer's output residual from llama.cpp's own input to it.
///
/// Measured on UD-Q4_K_M, 19 tokens. Against a CUDA capture 35 of 40 layers
/// are above 0.9999 and the worst is 0.99970 (layer 17); against a CPU
/// capture (`LLMCUDA_CAPTURE_NGL=0`) the worst is 0.99946 (layer 22). The
/// outliers are different layers on the two backends, which is a token
/// rerouting to a different last-ranked expert under llama.cpp's own
/// activation rounding rather than anything a layer computes. A wrong
/// operator shows up as 0.3-0.9.
const LAYER_COSINE: f32 = 0.999;
/// Floor on the residual after every layer when the reference runs alone.
const FREE_RUNNING_COSINE: f32 = 0.99;
/// Floors on the last position's logits against llama.cpp, free-running.
/// Measured: cosine 0.99831 and max-abs 0.78 against the CUDA capture,
/// 0.99698 and 1.18 against the CPU one; the argmax is asserted equal.
const LOGIT_COSINE: f32 = 0.995;
const LOGIT_MAX_ABS: f32 = 2.0;

/// Compares each tapped node with the capture's record of the same name.
///
/// A layer names both of its mixers' nodes alike; the capture holds them in
/// graph order, which is the order the reference taps them in.
struct Checker<'g> {
    golden: &'g Golden,
    occurrence: HashMap<String, usize>,
    seen: usize,
    quiet: bool,
    /// `(name, cosine)` of every `l_last` compared.
    residuals: Vec<(String, f32)>,
    shape_errors: Vec<String>,
}

impl<'g> Checker<'g> {
    fn new(golden: &'g Golden, quiet: bool) -> Self {
        Self {
            golden,
            occurrence: HashMap::new(),
            seen: 0,
            quiet,
            residuals: Vec::new(),
            shape_errors: Vec::new(),
        }
    }

    fn tap(&mut self, name: &str, layer: usize, got: &[f32]) {
        let key = if layer == usize::MAX {
            name.to_owned()
        } else {
            format!("{name}-{layer}")
        };
        let nth = self.occurrence.entry(key.clone()).or_default();
        let records = self.golden.all(&key);
        let Some(want) = records.get(*nth) else {
            return;
        };
        *nth += 1;
        if want.f32_data.len() != got.len() {
            // `result_norm` is captured for the last position alone.
            if name != "result_norm" {
                self.shape_errors.push(format!(
                    "{key}: {} elements, capture has {:?}",
                    got.len(),
                    want.shape()
                ));
            }
            return;
        }
        let r = compare(got, &want.f32_data);
        self.seen += 1;
        if !self.quiet || name == "l_last" {
            println!(
                "{key:>22} max_abs {:.3e} cos {:.8}",
                r.max_abs_error, r.cosine_similarity
            );
        }
        if name == "l_last" {
            self.residuals.push((key, r.cosine_similarity));
        }
    }
}

#[test]
fn every_layer_matches_llama_cpp_from_llama_cpps_own_input() {
    let Some((file, golden)) = qwen4_common::model_and_golden() else {
        return;
    };
    let h = qwen4_common::hparams(&file);
    let weights = qwen4_common::FileWeights::new(&file);
    let tokens: Vec<u32> = golden.tokens().iter().map(|&t| t as u32).collect();
    let layers = h.config.num_layers as usize;

    let mut checker = Checker::new(&golden, true);
    let mut tap = |name: &str, layer: usize, got: &[f32]| checker.tap(name, layer, got);
    // Layer 0 reads the embedding, which the reader reproduces bit for bit.
    let mut residual = qwen4::embed(&h, &weights, &tokens, &mut tap);
    for layer in 0..layers {
        if layer > 0 {
            residual.copy_from_slice(golden.f32(&format!("l_last-{}", layer - 1)));
        }
        qwen4::layer(&h, &weights, layer, &tokens, &mut residual, &mut tap);
    }
    assert!(
        checker.shape_errors.is_empty(),
        "{:#?}",
        checker.shape_errors
    );
    assert_eq!(checker.residuals.len(), layers, "one residual per layer");
    let worst = checker
        .residuals
        .iter()
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .unwrap();
    println!("worst layer: {} at cosine {:.8}", worst.0, worst.1);
    let failures: Vec<_> = checker
        .residuals
        .iter()
        .filter(|(_, c)| *c < LAYER_COSINE)
        .collect();
    assert!(failures.is_empty(), "{failures:#?}");
}

#[test]
fn the_free_running_reference_reaches_llama_cpps_logits() {
    let Some((file, golden)) = qwen4_common::model_and_golden() else {
        return;
    };
    let h = qwen4_common::hparams(&file);
    let weights = qwen4_common::FileWeights::new(&file);
    let tokens: Vec<u32> = golden.tokens().iter().map(|&t| t as u32).collect();
    println!("{} tokens: {tokens:?}", tokens.len());

    let mut checker = Checker::new(&golden, false);
    let mut tap = |name: &str, layer: usize, got: &[f32]| checker.tap(name, layer, got);
    let hidden = qwen4::hidden_states(&h, &weights, &tokens, &mut tap);
    assert!(
        checker.shape_errors.is_empty(),
        "{:#?}",
        checker.shape_errors
    );
    assert!(
        checker.seen >= h.config.num_layers as usize,
        "only {} captured nodes were compared",
        checker.seen
    );
    let failures: Vec<_> = checker
        .residuals
        .iter()
        .filter(|(_, c)| *c < FREE_RUNNING_COSINE)
        .collect();
    assert!(failures.is_empty(), "{failures:#?}");

    let n = h.config.hidden_size as usize;
    let last = &hidden[(tokens.len() - 1) * n..];
    let norm = compare(last, golden.f32("result_norm"));
    println!(
        "result_norm max_abs {:.3e} cos {:.8}",
        norm.max_abs_error, norm.cosine_similarity
    );
    let logits = qwen4::logits(&h, &weights, last);
    let want = golden.logits();
    assert_eq!(logits.len(), want.len());
    let r = compare(&logits, want);
    let argmax = |x: &[f32]| {
        x.iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0
    };
    println!(
        "logits max_abs {:.3e} cos {:.8} argmax {} vs {}",
        r.max_abs_error,
        r.cosine_similarity,
        argmax(&logits),
        argmax(want)
    );
    assert_eq!(argmax(&logits), argmax(want));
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
