//! A sparse and a window layer of the real file.
//!
//! The inputs are the model's own as far as one layer allows: rows of the
//! token embedding through the layer's input norm — exactly what layer 0
//! attends over, whose parallel streams are still copies of the embedding —
//! and the layer's projections of them, in fp32 on the host.
//!
//! `LLMCUDA_HY4_MODEL` names the file's first shard; without it or the
//! default the tests report a skip.

use std::path::PathBuf;

use llmcuda_cuda::kernels::hy4::{RowFormat, WINDOW, window_ring};
use llmcuda_gguf::{GgmlType, GgufFile};
use llmcuda_kernels::hy4::{INDEX_DIM, KEY, QUERY};
use llmcuda_kernels::mrope::MropePos;
use llmcuda_kernels::norm::rms_norm;
use llmcuda_kernels::quant::dequantize_tensor;
use llmcuda_kernels::rng::Xorshift64Star;

use crate::gate::{against_reference, each_row};
use crate::rig::{HostWeights, Inputs, Layer, limits, rig};

const DEFAULT: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../models/Hy4.1-flash-GGUF/Hy4.1-flash-IQ3_S-00001-of-00002.gguf"
);

fn model() -> Option<GgufFile> {
    let path = std::env::var_os("LLMCUDA_HY4_MODEL").map_or_else(|| DEFAULT.into(), PathBuf::from);
    if !path.exists() {
        println!("SKIPPED: no Hy4.1-flash file at {}", path.display());
        return None;
    }
    match GgufFile::open(&path) {
        Ok(file) => Some(file),
        Err(e) => {
            println!("SKIPPED: {} is not whole: {e}", path.display());
            None
        }
    }
}

fn values(file: &GgufFile, name: &str) -> Vec<f32> {
    let ty = file
        .tensor(name)
        .unwrap_or_else(|| panic!("no {name}"))
        .ggml_type;
    let bytes = file.tensor_bytes(name).expect("its bytes");
    dequantize_tensor(ty, bytes).expect("whole blocks")
}

/// `[rows][out]` from `w`, `[out][in]`, and `x`, `[rows][in]`.
fn project(w: &[f32], x: &[f32], input: usize) -> Vec<f32> {
    each_row(0..x.len() / input, |r| {
        let x = &x[r * input..][..input];
        w.chunks_exact(input)
            .map(|w| {
                let mut sums = [0.0f32; 16];
                for (w, x) in w.as_chunks::<16>().0.iter().zip(x.as_chunks::<16>().0) {
                    for i in 0..16 {
                        sums[i] += w[i] * x[i];
                    }
                }
                sums.iter().sum()
            })
            .collect()
    })
}

fn against_the_file(blk: usize, sparse: bool, n: usize, passes: &[(usize, usize)]) {
    let Some(rig) = rig() else { return };
    let Some(file) = model() else { return };
    let name = |what: &str| format!("blk.{blk}.{what}.weight");
    let get = |what: &str| values(&file, &name(what));
    let stack = |what: &str| {
        let info = file.tensor(&name(what)).expect("a per-head stack");
        assert_eq!(info.ggml_type, GgmlType::Q8_0, "{what}");
        let bytes = file.tensor_bytes(&name(what)).expect("its bytes").to_vec();
        (bytes, get(what))
    };
    let sinks = get("attn_sinks");
    let heads = sinks.len();
    assert_eq!(heads, if sparse { 32 } else { 64 });
    let eps = file
        .get_f32("hy_v4_flash.attention.layer_norm_rms_epsilon")
        .expect("the norms' epsilon");
    let indexer = if sparse {
        [
            "indexer.k_norm",
            "indexer_compressor_value",
            "indexer_compressor_gate",
            "indexer_compressor_ape",
            "indexer_compressor_norm",
        ]
        .map(get)
        .concat()
    } else {
        HostWeights::random(&mut Xorshift64Star::new(1), 1).indexer
    };
    let w = HostWeights {
        heads,
        eps,
        k_b: stack("attn_k_b"),
        v_b: stack("attn_v_b"),
        sinks,
        kv_norm: get("attn_kv_a_norm"),
        indexer,
    };

    // The input rows: tokens drawn from a text-sized part of the vocabulary,
    // with repeats, as text has them.
    let embedding = file.tensor("token_embd.weight").expect("the embedding");
    let width = embedding.dims[0] as usize;
    let bytes = file.tensor_bytes("token_embd.weight").expect("its bytes");
    let row = bytes.len() / embedding.dims[1] as usize;
    let norm = get("attn_norm");
    let mut rng = Xorshift64Star::new(77);
    let x: Vec<f32> = (0..n)
        .flat_map(|_| {
            let token = 1_000 + rng.next_u32_below(1_500) as usize;
            let row = dequantize_tensor(embedding.ggml_type, &bytes[token * row..][..row]);
            rms_norm(&row.expect("a row of whole blocks"), &norm, eps)
        })
        .collect();
    let lora = project(&get("attn_q_a"), &x, width);
    let rank = lora.len() / n;
    let lora_norm = get("attn_q_a_norm");
    let lora: Vec<f32> = lora
        .chunks_exact(rank)
        .flat_map(|r| rms_norm(r, &lora_norm, eps))
        .collect();
    let index = |what: &str, x: &[f32], input| match sparse {
        true => project(&get(what), x, input),
        false => Vec::new(),
    };
    let mut inputs = Inputs {
        heads,
        positions: (0..n as u32).map(MropePos::text).collect(),
        q: project(&get("attn_q_b"), &lora, rank),
        kv: project(&get("attn_kv_a_mqa"), &x, width),
        index_k: index("indexer.attn_k", &x, width),
        index_q: index("indexer.attn_q_b", &lora, rank),
        index_w: index("indexer.proj", &x, width),
    };
    if !sparse {
        inputs.index_k = vec![0.0; n * INDEX_DIM];
        inputs.index_q = vec![0.0; n * 16 * INDEX_DIM];
        inputs.index_w = vec![0.0; n * 16];
    }
    assert_eq!(inputs.q.len(), n * heads * QUERY);
    assert_eq!(inputs.kv.len(), n * KEY);

    let widest = passes.iter().map(|p| p.1).max().expect("a pass").max(700);
    let ring = if sparse {
        0
    } else {
        window_ring(WINDOW, widest, 0)
    };
    for format in [RowFormat::Half, RowFormat::Q8_0] {
        let l = limits(widest, heads, n);
        let mut layer = Layer::new(&rig, &w, sparse, format, ring, n, 1, l);
        let mut at = 0;
        for &(start, rows) in passes {
            while at < start {
                let feed = 700.min(start - at);
                layer.feed(&rig, &[(&inputs, 0, at, feed)]);
                at += feed;
            }
            let what = format!("real layer {blk}, {format:?}");
            against_reference(&rig, &mut layer, &w, &inputs, at, rows, &what);
            at += rows;
        }
    }
}

#[test]
fn a_real_sparse_layer_matches() {
    against_the_file(
        0,
        true,
        2_600,
        &[(0, 64), (2_040, 16), (2_301, 1), (2_310, 256)],
    );
}

#[test]
fn a_real_window_layer_matches() {
    against_the_file(2, false, 900, &[(0, 64), (505, 16), (600, 1), (601, 256)]);
}
