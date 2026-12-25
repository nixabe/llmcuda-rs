//! `moe_low` over the expert stacks of a real file, Hy4.1-flash at IQ3_S:
//! one layer of every combination of formats it has, against the scalar
//! reference over the same bytes.
//!
//! `LLMCUDA_HY41_MODEL` names the first shard; without it the test looks
//! where this host keeps the file. `LLMCUDA_HY41_LAYER` has it run that layer
//! alone, seconds of a shared card and not two minutes. SKIPS, saying so,
//! without the file whole or without a device.

// Its stacks are the file's: what builds random ones goes unused.
#[allow(dead_code)]
mod moe_low;

use std::path::PathBuf;

use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_cuda::kernels::moe_low::{
    LowActivation, LowExperts, LowFormat, LowFormats, LowMatrix, LowShape, NARROW_TOKENS,
};
use llmcuda_gguf::GgufFile;
use llmcuda_kernels::compare::{Tolerance, assert_matches, compare};
use llmcuda_kernels::moe::{ExpertActivation, ExpertWeights, routed_token};
use llmcuda_kernels::rng::Xorshift64Star;
use moe_low::{Route, Uploaded, dequantize, device, inputs, parallel, run};

const MODEL: &str = "/home/nixabe/llmxabe/models/Hy4.1-flash-GGUF/\
                     Hy4.1-flash-IQ3_S-00001-of-00002.gguf";

const SHAPE: LowShape = LowShape {
    hidden: 1536,
    intermediate: 1536,
    output: 1536,
    num_experts: 512,
    top_k: 16,
};

/// Experts the rows are routed among, so that the test reads these from the
/// file, and dequantizes them, and not a layer's fourteen gigabytes.
const REACHED: usize = 40;

/// A stack's format and bytes, if the file has it whole.
fn stack<'a>(file: &'a GgufFile, layer: usize, name: &str) -> Option<(LowFormat, &'a [u8])> {
    let name = format!("blk.{layer}.ffn_{name}_exps.weight");
    let format = file.tensor(&name)?.ggml_type.name();
    let format = LowFormat::of_ggml_name(format)
        .unwrap_or_else(|| panic!("{name} is {format}, which these kernels do not read"));
    Some((format, file.tensor_bytes(&name)?))
}

#[test]
fn a_layer_of_every_combination_the_file_has() {
    let path = std::env::var_os("LLMCUDA_HY41_MODEL").map_or(PathBuf::from(MODEL), PathBuf::from);
    let file = match GgufFile::open(&path) {
        Ok(file) => file,
        Err(e) => {
            println!("SKIPPED: {}: {e}", path.display());
            return;
        }
    };
    let Some((ctx, stream)) = device() else {
        return;
    };
    let count = file
        .get_u32("hy_v4_flash.block_count")
        .expect("a layer count") as usize;
    let layers = match std::env::var("LLMCUDA_HY41_LAYER") {
        Ok(layer) => {
            let layer: usize = layer
                .parse()
                .expect("LLMCUDA_HY41_LAYER is a layer's number");
            assert!(layer < count, "the file has {count} layers");
            layer..layer + 1
        }
        Err(_) => 0..count,
    };
    let mut seen: Vec<LowFormats> = Vec::new();
    for layer in layers {
        let [Some(gate), Some(up), Some(down)] =
            ["gate", "up", "down"].map(|name| stack(&file, layer, name))
        else {
            continue;
        };
        let formats = LowFormats {
            gate: Some(gate.0),
            up: up.0,
            down: down.0,
        };
        if seen.contains(&formats) {
            continue;
        }
        seen.push(formats);

        let limit = 10.0;
        let clamp = LowActivation::SwigluClamp { limit };
        let experts = LowExperts::new(&ctx, &stream, SHAPE, clamp, &[formats]).expect("kernels");
        // The first and the last of the 512, and others between.
        let reached: Vec<usize> = (0..REACHED).map(|i| i * 511 / (REACHED - 1)).collect();
        // Only theirs are read: a layer's stacks whole are over a gigabyte.
        let put = |matrix, (format, bytes): (LowFormat, &[u8])| {
            let layout = SHAPE.layout(matrix, format, SHAPE.intermediate, 0);
            let (from, to) = (layout.file_expert_bytes(), layout.device_expert_bytes());
            let mut packed = vec![0u8; SHAPE.num_experts * to];
            for &e in &reached {
                layout
                    .pack_expert(&bytes[e * from..][..from], &mut packed[e * to..][..to])
                    .expect("packs");
            }
            Cuda::upload(&stream, &packed).expect("uploads")
        };
        let uploaded = Uploaded {
            formats,
            gate: Some(put(LowMatrix::Gate, gate)),
            up: put(LowMatrix::Up, up),
            down: put(LowMatrix::Down, down),
        };

        let mut weights = vec![
            ExpertWeights {
                gate: Vec::new(),
                up: Vec::new(),
                down: Vec::new(),
            };
            SHAPE.num_experts
        ];
        let read = parallel(REACHED, |i| {
            let of = |(format, bytes): (LowFormat, &[u8])| {
                let n = bytes.len() / SHAPE.num_experts;
                dequantize(format, &bytes[reached[i] * n..][..n])
            };
            ExpertWeights {
                gate: of(gate),
                up: of(up),
                down: of(down),
            }
        });
        for (&e, w) in reached.iter().zip(read) {
            weights[e] = w;
        }

        let mut buffers = experts.buffers(&stream, 48).expect("buffers");
        for tokens in [1usize, 3, 48] {
            let x = inputs(tokens, SHAPE.hidden, layer as u64 + 1);
            let mut rng = Xorshift64Star::new(tokens as u64);
            let mut ids = Vec::new();
            for _ in 0..tokens {
                let start = rng.next_u32_below(REACHED as u32) as usize;
                // Seven has no factor of forty: sixteen distinct.
                ids.extend((0..SHAPE.top_k).map(|k| reached[(start + 7 * k) % REACHED] as i32));
            }
            let route = Route {
                weights: rng.vec_f32(ids.len(), 0.0, 0.5),
                ids,
            };
            let got = run(&stream, &experts, &mut buffers, &uploaded, &x, &route);
            let want = parallel(tokens, |t| {
                routed_token(
                    &weights,
                    ExpertActivation::SwigluClamp { limit },
                    SHAPE.output,
                    &x[t * SHAPE.hidden..][..SHAPE.hidden],
                    &route.ids[t * SHAPE.top_k..][..SHAPE.top_k],
                    &route.weights[t * SHAPE.top_k..][..SHAPE.top_k],
                )
            })
            .concat();
            let peak = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            let (max_abs, cosine) = if tokens <= NARROW_TOKENS {
                (3e-6, 1.0 - 1e-7)
            } else {
                (2e-3, 1.0 - 1e-6)
            };
            let gate = Tolerance {
                max_abs_error: max_abs * peak,
                max_rel_error: f32::INFINITY,
                min_cosine_similarity: cosine,
                allow_non_finite: false,
            };
            println!(
                "layer {layer} {formats:?} T={tokens}: {}, peak {peak:.3e}",
                compare(&got, &want)
            );
            assert_matches(&got, &want, &gate);
        }
    }
    assert!(!seen.is_empty(), "the file has no expert stacks");
}
