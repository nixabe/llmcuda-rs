//! The drafter's file in fp32.

use llmcuda_gguf::{GgmlType, GgufFile};
use llmcuda_model::DflyConfig;

use super::{Confidence, Correction, Fusion, Layer};
use crate::quant::{BlockQ8_0, dequantize_q8_0};

/// A tensor of the file, dequantized.
pub type Matrix = Vec<f32>;

/// The tensors of a layer, in the order [`Weights::layer`] names them.
const LAYER: [&str; 15] = [
    "attn_norm",
    "attn_q_a",
    "attn_q_a_norm",
    "attn_q_b",
    "attn_kv_a_mqa",
    "attn_kv_a_norm",
    "attn_k_b",
    "attn_v_b",
    "attn_sinks",
    "attn_gate",
    "attn_output",
    "post_attention_norm",
    "ffn_norm",
    "ffn_gate",
    "ffn_up",
];

/// Every weight of a drafter: some 3.4 GB of the released one.
pub struct Weights {
    heads: usize,
    layers: Vec<Vec<Matrix>>,
    fusion: [Matrix; 4],
    output_norm: Matrix,
    correction: [Matrix; 7],
    confidence: (Matrix, f32),
}

/// `name` in fp32.
fn read(file: &GgufFile, name: &str) -> Result<Matrix, String> {
    let info = file
        .tensor(name)
        .ok_or_else(|| format!("the file has no tensor `{name}`"))?;
    let bytes = file
        .tensor_bytes(name)
        .ok_or_else(|| format!("`{name}` runs past the end of the file"))?;
    Ok(match info.ggml_type {
        GgmlType::F32 => {
            let floats = bytes.as_chunks::<4>().0.iter();
            floats.map(|&b| f32::from_le_bytes(b)).collect()
        }
        GgmlType::Bf16 => {
            let halves = bytes.as_chunks::<2>().0.iter();
            let bits = halves.map(|&b| u32::from(u16::from_le_bytes(b)) << 16);
            bits.map(f32::from_bits).collect()
        }
        GgmlType::Q8_0 => {
            let mut out = Vec::with_capacity(bytes.len() / 34 * 32);
            for block in bytes.as_chunks::<34>().0 {
                let block = BlockQ8_0::from_bytes(block).expect("34 bytes");
                out.extend(dequantize_q8_0(&block));
            }
            out
        }
        other => return Err(format!("`{name}` is {}", other.name())),
    })
}

impl Weights {
    /// Read the drafter `config` describes.
    pub fn read(file: &GgufFile, config: &DflyConfig) -> Result<Self, String> {
        let one = |name: &str| read(file, name);
        let layer = |i: u32| -> Result<Vec<Matrix>, String> {
            let names = LAYER.iter().chain(&["ffn_down"]);
            names
                .map(|name| one(&format!("blk.{i}.{name}.weight")))
                .collect()
        };
        let layers = std::thread::scope(|scope| {
            let threads: Vec<_> = (0..config.num_layers)
                .map(|i| scope.spawn(move || layer(i)))
                .collect();
            let done = threads.into_iter();
            done.map(|t| t.join().expect("reading does not panic"))
                .collect::<Result<_, _>>()
        })?;
        Ok(Self {
            heads: config.heads as usize,
            layers,
            fusion: [
                one("fusion.enorm.weight")?,
                one("fusion.hnorm.weight")?,
                one("fusion.eh_proj.weight")?,
                one("fusion.gates.weight")?,
            ],
            output_norm: one("output_norm.weight")?,
            correction: [
                one("corr.hidden_norm.weight")?,
                one("corr.embed_norm.weight")?,
                one("corr.ffn_gate.weight")?,
                one("corr.ffn_up.weight")?,
                one("corr.ffn_down.weight")?,
                one("corr.output.weight")?,
                one("corr.slot_scale.weight")?,
            ],
            confidence: (one("confidence.weight")?, one("confidence.bias")?[0]),
        })
    }

    pub fn layer(&self, i: usize) -> Layer<'_> {
        let [
            attn_norm,
            q_a,
            q_a_norm,
            q_b,
            kv_a,
            kv_norm,
            k_b,
            v_b,
            sinks,
            gate,
            out,
            post_norm,
            ffn_norm,
            ffn_gate,
            ffn_up,
            ffn_down,
        ] = self.layers[i].as_slice()
        else {
            unreachable!("read with sixteen")
        };
        Layer {
            heads: self.heads,
            attn_norm,
            q_a,
            q_a_norm,
            q_b,
            kv_a,
            kv_norm,
            k_b,
            v_b,
            sinks,
            gate,
            out,
            post_norm,
            ffn_norm,
            ffn_gate,
            ffn_up,
            ffn_down,
        }
    }

    pub fn fusion(&self) -> Fusion<'_> {
        let [embed_norm, hidden_norm, project, gates] = &self.fusion;
        Fusion {
            embed_norm,
            hidden_norm,
            project,
            gates,
        }
    }

    /// The norm behind the last layer, `[n]`.
    pub fn output_norm(&self) -> &[f32] {
        &self.output_norm
    }

    pub fn correction(&self) -> Correction<'_> {
        let [hidden_norm, embed_norm, gate, up, down, out, scale] = &self.correction;
        Correction {
            hidden_norm,
            embed_norm,
            gate,
            up,
            down,
            out,
            scale,
        }
    }

    pub fn confidence(&self) -> Confidence<'_> {
        Confidence {
            weight: &self.confidence.0,
            bias: self.confidence.1,
        }
    }
}
