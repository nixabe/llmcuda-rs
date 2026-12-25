//! The `nemochonk` CPU reference against a llama.cpp capture of a short
//! prompt.
//!
//! This gates the oracle itself: the device path is compared with
//! `llmcuda_kernels::nemochonk`, so that has to be shown to compute what
//! llama.cpp computes on the real weights first. Needs the model and a
//! capture from that exact file (`docs/ORACLE.md`); skips without either.
//! No device.
//!
//! llama.cpp rounds a projection's activations to int8 before contracting
//! them with a quantized weight and the reference keeps them fp32, so the
//! two separate a little at every projection. Each layer is therefore also
//! run **from llama.cpp's own input to it**, where the difference cannot
//! accumulate; that comparison is the gate on what a layer computes.
//!
//! The prompt is short: this does not exercise the attention indexer.
#[allow(dead_code)]
mod nemochonk_common;

use llmcuda_kernels::compare::compare;
use llmcuda_kernels::nemochonk::forward;
use llmcuda_model::{ModelConfig, NemoConfig};

use nemochonk_common::{FileWeights, planar};

/// Floor on one layer's streams from llama.cpp's own input to it.
const LAYER_COSINE: f32 = 0.999;
/// Floor on the last position's logits when the reference runs alone.
const LOGIT_COSINE: f32 = 0.99;

fn argmax(x: &[f32]) -> usize {
    llmcuda_kernels::gemv::argmax(x)
}

#[test]
fn every_layer_matches_llama_cpp_from_llama_cpps_own_input() {
    let (Some(file), Some(golden)) = (nemochonk_common::model(), nemochonk_common::short()) else {
        return;
    };
    let c = ModelConfig::from_gguf(&file).unwrap();
    let streams_of = |layer: usize| {
        let nemo: &NemoConfig = c.get().unwrap();
        planar(
            golden.f32(&format!("l_out-{layer}")),
            c.hidden_size as usize,
            nemo.streams as usize,
        )
    };
    let weights = FileWeights::new(&file);
    let tokens: Vec<u32> = golden.tokens().iter().map(|&t| t as u32).collect();
    let mut failures = Vec::new();
    let mut input = forward::embed(&c, &weights, &tokens);
    for layer in 0..c.num_layers as usize {
        let mut streams = input;
        let mut tap = |name: &str, layer: usize, got: &[f32]| {
            let key = format!("{name}-{layer}");
            if name == "l_out" || golden.all(&key).len() != 1 {
                return;
            }
            let want = golden.f32(&key);
            if name == "ffn_moe_topk" {
                let same = got.iter().zip(want).filter(|(a, b)| a == b).count();
                println!("{key:>18} {same} of {} the same", want.len());
            } else if want.len() == got.len() {
                let r = compare(got, want);
                println!(
                    "{key:>18} max_abs {:.3e} cos {:.7}",
                    r.max_abs_error, r.cosine_similarity
                );
            }
        };
        forward::layer(&c, &weights, layer, &mut streams, &mut tap);
        input = streams_of(layer);
        let r = compare(&streams, &input);
        println!(
            "{:>18} max_abs {:.3e} cos {:.7}",
            format!("l_out-{layer}"),
            r.max_abs_error,
            r.cosine_similarity
        );
        if r.cosine_similarity < LAYER_COSINE {
            failures.push((layer, r.cosine_similarity));
        }
    }
    let hidden = forward::head_input(&c, &weights, &input);
    let last = &hidden[hidden.len() - c.hidden_size as usize..];
    let r = compare(last, golden.f32("result_norm"));
    println!("result_norm max_abs {:.3e}", r.max_abs_error);
    assert!(r.cosine_similarity > 0.99999, "the head's input");
    assert!(failures.is_empty(), "{failures:?}");
}

#[test]
fn the_free_running_reference_reaches_llama_cpps_logits() {
    let (Some(file), Some(golden)) = (nemochonk_common::model(), nemochonk_common::short()) else {
        return;
    };
    let c = ModelConfig::from_gguf(&file).unwrap();
    let weights = FileWeights::new(&file);
    let tokens: Vec<u32> = golden.tokens().iter().map(|&t| t as u32).collect();
    let hidden = forward::hidden_states(&c, &weights, &tokens, &mut |_, _, _| {});
    let last = &hidden[hidden.len() - c.hidden_size as usize..];
    let logits = forward::logits(&c, &weights, last);
    let want = golden.logits();
    let r = compare(&logits, want);
    println!(
        "logits max_abs {:.3e} cos {:.7} argmax {} against {}",
        r.max_abs_error,
        r.cosine_similarity,
        argmax(&logits),
        argmax(want)
    );
    assert_eq!(argmax(&logits), argmax(want));
    assert!(r.cosine_similarity > LOGIT_COSINE);
}
