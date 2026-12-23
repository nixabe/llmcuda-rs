//! The head's weights on the device.

use std::cell::Cell;
use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream};
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_cuda::kernels::decision::RowNorm;
use llmcuda_gguf::GgufFile;
use llmcuda_kernels::decision::{Attention, HeadLayer, HeadWeights, LayerNorm, Linear};
use llmcuda_kernels::quant;
use llmcuda_model::ModelConfig;

use super::error::{DecisionHeadError, weights_err};
use super::scorer::DecisionHead;

/// The head's device allocations, counted as they are made.
pub(super) struct Alloc<'a> {
    pub(super) stream: &'a Arc<CudaStream>,
    pub(super) bytes: Cell<usize>,
}

impl Alloc<'_> {
    pub(super) fn add(&self, bytes: usize) {
        self.bytes.set(self.bytes.get() + bytes);
    }
}

/// One resident f32 buffer and its device address.
pub(super) struct Buf {
    pub(super) slice: CudaSlice<f32>,
    pub(super) ptr: u64,
}

impl Buf {
    pub(super) fn upload(al: &Alloc<'_>, data: &[f32]) -> Result<Self, DecisionHeadError> {
        let slice = Cuda::upload(al.stream, data)?;
        al.add(4 * slice.len());
        let ptr = Cuda::address(&slice, al.stream).raw();
        Ok(Self { slice, ptr })
    }

    pub(super) fn zeros(al: &Alloc<'_>, len: usize) -> Result<Self, DecisionHeadError> {
        let slice = Cuda::alloc_zeros::<f32>(al.stream, len.max(1))?;
        al.add(4 * slice.len());
        let ptr = Cuda::address(&slice, al.stream).raw();
        Ok(Self { slice, ptr })
    }
}

pub(super) struct DevNorm {
    pub(super) w: Buf,
    pub(super) b: Buf,
}

impl DevNorm {
    pub(super) fn upload(al: &Alloc<'_>, n: &LayerNorm) -> Result<Self, DecisionHeadError> {
        Ok(Self {
            w: Buf::upload(al, &n.weight)?,
            b: Buf::upload(al, &n.bias)?,
        })
    }

    pub(super) fn row(&self, stats: u64) -> RowNorm {
        RowNorm {
            stats,
            weight: self.w.ptr,
            bias: self.b.ptr,
        }
    }
}

/// `[out][inp]` row-major, optional bias.
pub(super) struct DevLinear {
    pub(super) w: Buf,
    pub(super) b: Option<Buf>,
    pub(super) out: usize,
    pub(super) inp: usize,
}

impl DevLinear {
    /// Several linears over the same input, stacked along the output.
    pub(super) fn stacked(al: &Alloc<'_>, parts: &[&Linear]) -> Result<Self, DecisionHeadError> {
        let inp = parts[0].inp;
        let out: usize = parts.iter().map(|l| l.out).sum();
        let mut w = Vec::with_capacity(out * inp);
        let mut b = Vec::with_capacity(out);
        let biased = parts.iter().any(|l| l.bias.is_some());
        for l in parts {
            debug_assert_eq!(l.inp, inp);
            w.extend_from_slice(&l.weight);
            match &l.bias {
                Some(v) => b.extend_from_slice(v),
                None => b.resize(b.len() + l.out, 0.0),
            }
        }
        Ok(Self {
            w: Buf::upload(al, &w)?,
            b: if biased {
                Some(Buf::upload(al, &b)?)
            } else {
                None
            },
            out,
            inp,
        })
    }

    pub(super) fn single(al: &Alloc<'_>, l: &Linear) -> Result<Self, DecisionHeadError> {
        Self::stacked(al, &[l])
    }

    /// Bias-free linears over concatenated inputs: row `n` is `[a[n] | b[n]]`.
    pub(super) fn side_by_side(
        al: &Alloc<'_>,
        a: &Linear,
        b: &Linear,
    ) -> Result<Self, DecisionHeadError> {
        debug_assert_eq!(a.out, b.out);
        let inp = a.inp + b.inp;
        let mut w = Vec::with_capacity(a.out * inp);
        for n in 0..a.out {
            w.extend_from_slice(&a.weight[n * a.inp..(n + 1) * a.inp]);
            w.extend_from_slice(&b.weight[n * b.inp..(n + 1) * b.inp]);
        }
        Ok(Self {
            w: Buf::upload(al, &w)?,
            b: None,
            out: a.out,
            inp,
        })
    }
}

pub(super) struct DevSelfAttn {
    pub(super) norm: DevNorm,
    /// q, k, v stacked: `[3 * width][width]`.
    pub(super) qkv: DevLinear,
    pub(super) o: DevLinear,
}

pub(super) struct DevLayer {
    pub(super) self_attn: Option<DevSelfAttn>,
    pub(super) cross_norm: DevNorm,
    pub(super) cross_norm_kv: Option<DevNorm>,
    pub(super) cross_q: DevLinear,
    /// k, v stacked: `[2 * width][width]`.
    pub(super) cross_kv: DevLinear,
    pub(super) cross_o: DevLinear,
    pub(super) ffn_norm: DevNorm,
    pub(super) ffn_up: DevLinear,
    pub(super) ffn_down: DevLinear,
}

/// Every resident tensor of the head.
pub(super) struct DevWeights {
    pub(super) hidden_norm: DevNorm,
    pub(super) proj_memory: DevLinear,
    /// `proj_question` then `proj_option_question`: `[2 * width][hidden]`.
    pub(super) proj_questions: DevLinear,
    /// `[proj_option_context | proj_option_lexical]`: `[width][2 * hidden]`.
    pub(super) proj_options: DevLinear,
    pub(super) proj_global: DevLinear,
    pub(super) type_embd: Buf,
    pub(super) layers: Vec<DevLayer>,
    pub(super) option_summary_norm: DevNorm,
    pub(super) field_norm: DevNorm,
    pub(super) option_norm: DevNorm,
    pub(super) scorer: DevLinear,
    pub(super) scorer_out: Buf,
    pub(super) scorer_out_bias: f32,
    pub(super) scales: [f32; 3],
}

impl DecisionHead {
    /// The head's weights dequantized to f32 on the host, in the layout the
    /// scalar reference takes.
    pub fn host_weights(
        file: &GgufFile,
        config: &ModelConfig,
    ) -> Result<HeadWeights, DecisionHeadError> {
        let decision = config
            .get::<llmcuda_model::DecisionConfig>()
            .copied()
            .ok_or_else(|| weights_err("the model declares no decision head"))?;
        let hidden = config.hidden_size as usize;
        let heads = decision.heads as usize;
        let routing = decision.routing_layers as usize;
        let joint = decision.joint_layers as usize;
        let eps = decision.layer_norm_eps();
        let width = file
            .tensor("decision.proj_memory.weight")
            .and_then(|t| t.dims.get(1).copied())
            .ok_or_else(|| weights_err("missing tensor decision.proj_memory.weight"))?
            as usize;
        let ff = if routing + joint > 0 {
            file.tensor("dec.blk.0.ffn_up.weight")
                .and_then(|t| t.dims.get(1).copied())
                .ok_or_else(|| weights_err("missing tensor dec.blk.0.ffn_up.weight"))?
                as usize
        } else {
            width
        };

        let norm = |name: &str, n: usize| -> Result<LayerNorm, DecisionHeadError> {
            Ok(LayerNorm {
                weight: tensor_f32(file, &format!("{name}.weight"), &[n])?,
                bias: tensor_f32(file, &format!("{name}.bias"), &[n])?,
            })
        };
        let linear = |name: &str, inp: usize, out: usize, bias: bool| {
            let weight = tensor_f32(file, &format!("{name}.weight"), &[inp, out])?;
            let bias = if bias {
                Some(tensor_f32(file, &format!("{name}.bias"), &[out])?)
            } else {
                None
            };
            Ok::<_, DecisionHeadError>(Linear {
                weight,
                bias,
                out,
                inp,
            })
        };
        let attention = |prefix: &str| -> Result<Attention, DecisionHeadError> {
            Ok(Attention {
                q: linear(&format!("{prefix}_q"), width, width, true)?,
                k: linear(&format!("{prefix}_k"), width, width, true)?,
                v: linear(&format!("{prefix}_v"), width, width, true)?,
                o: linear(&format!("{prefix}_o"), width, width, true)?,
            })
        };

        let mut layers = Vec::with_capacity(routing + joint);
        for il in 0..routing + joint {
            let p = format!("dec.blk.{il}");
            let is_routing = il < routing;
            layers.push(HeadLayer {
                self_attn: if is_routing {
                    None
                } else {
                    Some((
                        norm(&format!("{p}.attn_norm"), width)?,
                        attention(&format!("{p}.attn"))?,
                    ))
                },
                cross_norm: norm(&format!("{p}.cross_attn_norm"), width)?,
                cross_norm_kv: if is_routing {
                    Some(norm(&format!("{p}.cross_attn_norm_kv"), width)?)
                } else {
                    None
                },
                cross_attn: attention(&format!("{p}.cross_attn"))?,
                ffn_norm: norm(&format!("{p}.ffn_norm"), width)?,
                ffn_up: linear(&format!("{p}.ffn_up"), width, ff, true)?,
                ffn_down: linear(&format!("{p}.ffn_down"), ff, width, true)?,
            });
        }

        let scales = tensor_f32(file, "decision.scales", &[3])?;
        let w = HeadWeights {
            hidden,
            width,
            heads,
            eps,
            hidden_norm: norm("decision.hidden_norm", hidden)?,
            proj_memory: linear("decision.proj_memory", hidden, width, false)?,
            proj_question: linear("decision.proj_question", hidden, width, false)?,
            proj_option_question: linear("decision.proj_option_question", hidden, width, false)?,
            proj_global: linear("decision.proj_global", hidden, width, false)?,
            proj_option_context: linear("decision.proj_option_context", hidden, width, false)?,
            proj_option_lexical: linear("decision.proj_option_lexical", hidden, width, false)?,
            type_embd: tensor_f32(file, "token_types.weight", &[width, 3])?,
            layers,
            routing_layers: routing,
            option_summary_norm: norm("decision.option_summary_norm", width)?,
            field_norm: norm("decision.field_norm", width)?,
            option_norm: norm("decision.option_norm", width)?,
            scorer: linear("decision.scorer", 4 * width, width, true)?,
            scorer_out: linear("decision.scorer_out", width, 1, true)?,
            scales: [scales[0], scales[1], scales[2]],
        };
        check_geometry(&w)?;
        Ok(w)
    }
}

/// Geometry the kernels support.
pub(super) fn check_geometry(w: &HeadWeights) -> Result<(), DecisionHeadError> {
    let (h, width) = (w.hidden, w.width);
    if w.heads == 0 || !width.is_multiple_of(w.heads) {
        return Err(weights_err(format!(
            "width {width} is not divisible into {} heads",
            w.heads
        )));
    }
    let dh = width / w.heads;
    if !matches!(dh, 32 | 64 | 128) {
        return Err(weights_err(format!(
            "head dim {dh} (the attention kernel serves 32, 64 and 128)"
        )));
    }
    if !h.is_multiple_of(4) || !width.is_multiple_of(4) {
        return Err(weights_err(format!(
            "hidden {h} and width {width} must be multiples of 4"
        )));
    }
    if w.routing_layers > w.layers.len() {
        return Err(weights_err("more routing layers than layers"));
    }
    let ff = w.layers.first().map_or(width, |l| l.ffn_up.out);
    if !ff.is_multiple_of(4) {
        return Err(weights_err(format!(
            "feed-forward width {ff} must be a multiple of 4"
        )));
    }
    for (i, l) in w.layers.iter().enumerate() {
        let routing = i < w.routing_layers;
        if routing != l.cross_norm_kv.is_some() || routing == l.self_attn.is_some() {
            return Err(weights_err(format!(
                "layer {i} has the wrong shape for a {} layer",
                if routing { "routing" } else { "joint" }
            )));
        }
        if l.ffn_up.out != ff || l.ffn_down.inp != ff {
            return Err(weights_err(format!(
                "layer {i} feed-forward width differs from layer 0's {ff}"
            )));
        }
    }
    if w.scorer.inp != 4 * width || w.scorer.out != width || w.scorer_out.inp != width {
        return Err(weights_err("scorer shapes do not match the width"));
    }
    if w.type_embd.len() != 3 * width {
        return Err(weights_err("type embedding is not [3][width]"));
    }
    Ok(())
}

/// A tensor dequantized to f32, its GGUF dims checked against `dims`
/// (innermost first; trailing unit dims ignored).
fn tensor_f32(file: &GgufFile, name: &str, dims: &[usize]) -> Result<Vec<f32>, DecisionHeadError> {
    let info = file
        .tensor(name)
        .ok_or_else(|| weights_err(format!("missing tensor {name}")))?;
    let trim = |d: &[usize]| {
        let mut v = d.to_vec();
        while v.len() > 1 && v.last() == Some(&1) {
            v.pop();
        }
        v
    };
    let got: Vec<usize> = info.dims.iter().map(|&d| d as usize).collect();
    if trim(&got) != trim(dims) {
        return Err(weights_err(format!(
            "{name} has dims {got:?}, expected {dims:?}"
        )));
    }
    let bytes = file
        .tensor_bytes(name)
        .ok_or_else(|| weights_err(format!("missing tensor {name}")))?;
    let values = quant::dequantize_tensor(info.ggml_type, bytes)
        .map_err(|e| weights_err(format!("{name}: {e}")))?;
    let want: usize = dims.iter().product();
    if values.len() != want {
        return Err(weights_err(format!(
            "{name} dequantized to {} values, expected {want}",
            values.len()
        )));
    }
    Ok(values)
}
