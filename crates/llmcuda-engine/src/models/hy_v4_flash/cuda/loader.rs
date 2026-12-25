//! The file's tensors, cut and joined into the matrices the launches read.

use std::ops::Range;
use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream};
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_cuda::kernels::hy4::HeadStack;
use llmcuda_cuda::kernels::hy4_trunk::{Dense, Floats, Gate};
use llmcuda_cuda::kernels::moe_low::{LowFormat, LowFormats, LowMatrix, LowShape};
use llmcuda_gguf::{GgmlType, GgufFile};
use llmcuda_model::{Hy4Config, ModelConfig};

use super::share::Share;
use super::weights::{
    AttnWeights, EngramWeights, FfnWeights, HeadWeights, IndexerWeights, LayerWeights,
    RoutedWeights,
};
use super::{Res, err, experts_shape};

/// A bf16 or Q8_0 row's bytes.
const Q8_BLOCK: usize = 32;
const Q8_BLOCK_BYTES: usize = 34;

/// Contractions run 512 columns at a time.
pub(super) const COLUMNS: usize = 512;

/// Layers read from the disk ahead of the one being uploaded.
const LAYERS_AHEAD: usize = 2;

/// Rows of Q8_0 taken apart: int8 values and binary16 scales.
#[derive(Default)]
struct Split {
    quants: Vec<i8>,
    scales: Vec<u16>,
}

impl Split {
    fn push(&mut self, row: &[u8]) {
        for block in row.as_chunks::<Q8_BLOCK_BYTES>().0 {
            self.scales.push(u16::from_le_bytes([block[0], block[1]]));
            self.quants.extend(block[2..].iter().map(|&q| q as i8));
        }
    }

    /// Columns of zeros.
    fn pad(&mut self, columns: usize) {
        self.quants.resize(self.quants.len() + columns, 0);
        self.scales
            .resize(self.scales.len() + columns / Q8_BLOCK, 0);
    }
}

/// A Q8_0 matrix of the file, and the part of it wanted.
pub(super) struct Part<'a> {
    bytes: &'a [u8],
    columns: usize,
    rows: Range<usize>,
    keep: Range<usize>,
}

impl Part<'_> {
    fn row(&self, row: usize) -> &[u8] {
        let bytes = |columns: usize| columns / Q8_BLOCK * Q8_BLOCK_BYTES;
        let at = row * bytes(self.columns);
        &self.bytes[at + bytes(self.keep.start)..at + bytes(self.keep.end)]
    }
}

/// Read the tensors of `layer` into the file cache.
fn read_layer(file: &GgufFile, layer: usize) {
    let prefix = format!("blk.{layer}.");
    let own = file
        .tensors()
        .iter()
        .filter(|t| t.name.starts_with(&prefix));
    file.preload_all(own.filter_map(|t| file.tensor_bytes(&t.name)));
}

pub(super) struct Loader<'a> {
    pub stream: &'a Arc<CudaStream>,
    pub file: &'a GgufFile,
    pub config: &'a ModelConfig,
    pub hy: &'a Hy4Config,
    pub share: &'a Share,
}

impl<'a> Loader<'a> {
    /// The tensor `name`, which must be `ty` of exactly `dims`, the fastest
    /// dimension first.
    pub fn tensor(&self, name: &str, ty: GgmlType, dims: &[usize]) -> Res<&'a [u8]> {
        let info = self
            .file
            .tensor(name)
            .ok_or_else(|| err(format!("the file has no tensor `{name}`")))?;
        let found: Vec<usize> = info.dims.iter().map(|&d| d as usize).collect();
        let long = |dims: &[usize]| {
            let ones = dims.iter().rev().take_while(|&&d| d == 1).count();
            dims[..dims.len() - ones].to_vec()
        };
        if info.ggml_type != ty || long(&found) != long(dims) {
            return Err(err(format!(
                "`{name}` is {} {found:?}, and must be {} {dims:?}",
                info.ggml_type.name(),
                ty.name()
            )));
        }
        self.file
            .tensor_bytes(name)
            .ok_or_else(|| err(format!("`{name}` runs past the end of the file")))
    }

    pub fn host_floats(&self, name: &str, dims: &[usize]) -> Res<Vec<f32>> {
        let bytes = self.tensor(name, GgmlType::F32, dims)?;
        let floats = bytes.as_chunks::<4>().0;
        Ok(floats.iter().map(|&b| f32::from_le_bytes(b)).collect())
    }

    pub fn floats(&self, name: &str, dims: &[usize]) -> Res<CudaSlice<f32>> {
        let floats = self.host_floats(name, dims)?;
        Cuda::upload(self.stream, &floats).map_err(err)
    }

    /// A matrix of floats, in 16 bits each where that is all they have.
    fn matrix(&self, name: &str, dims: &[usize]) -> Res<Floats> {
        Floats::upload(self.stream, &self.host_floats(name, dims)?).map_err(err)
    }

    pub fn part(
        &self,
        name: &str,
        [rows, columns]: [usize; 2],
        keep_rows: Range<usize>,
        keep: Range<usize>,
    ) -> Res<Part<'a>> {
        Ok(Part {
            bytes: self.tensor(name, GgmlType::Q8_0, &[columns, rows])?,
            columns,
            rows: keep_rows,
            keep,
        })
    }

    /// The matrix whose rows are the parts' one after another.
    pub fn stacked(&self, parts: &[Part<'_>]) -> Res<Dense> {
        let (mut split, mut rows) = (Split::default(), 0);
        for part in parts {
            part.rows.clone().for_each(|row| split.push(part.row(row)));
            rows += part.rows.len();
        }
        let columns = parts[0].keep.len();
        let made = Dense::upload(self.stream, &split.quants, &split.scales, rows, columns);
        self.release(parts);
        made.map_err(err)
    }

    /// The matrix whose columns are the parts' side by side, then zeros up
    /// to a whole contraction.
    pub fn joined(&self, parts: &[Part<'_>]) -> Res<Dense> {
        let wide: usize = parts.iter().map(|p| p.keep.len()).sum();
        let columns = wide.next_multiple_of(COLUMNS);
        let rows = parts[0].rows.clone();
        let mut split = Split::default();
        for row in rows.clone() {
            parts.iter().for_each(|part| split.push(part.row(row)));
            split.pad(columns - wide);
        }
        let made = Dense::upload(
            self.stream,
            &split.quants,
            &split.scales,
            rows.len(),
            columns,
        );
        self.release(parts);
        made.map_err(err)
    }

    fn release(&self, parts: &[Part<'_>]) {
        for part in parts {
            self.file.release_range(part.bytes);
        }
    }

    /// The matrix `name` whole.
    pub fn dense(&self, name: &str, rows: usize, columns: usize) -> Res<Dense> {
        self.stacked(&[self.part(name, [rows, columns], 0..rows, 0..columns)?])
    }

    /// A gate over the streams: `outputs` rows, over `halves` scales.
    fn gate(&self, name: &str, halves: usize) -> Res<Gate> {
        let streams = self.hy.streams as usize;
        let hidden = self.config.hidden_size as usize;
        let rows = halves * streams;
        Ok(Gate {
            mix: self.floats(&format!("{name}_fn.weight"), &[streams * hidden, rows])?,
            base: self.floats(&format!("{name}_base.weight"), &[rows])?,
            scale: self.floats(&format!("{name}_scale.weight"), &[halves])?,
        })
    }

    /// The card's layers, in order.
    ///
    /// Each is read whole while the ones before it are taken apart and
    /// uploaded. Read as it is touched it would come off the disk one small
    /// transfer after another.
    pub fn layers(&self) -> Res<Vec<LayerWeights>> {
        let (file, layers) = (self.file, self.share.layers.clone());
        std::thread::scope(|scope| {
            // A layer of room each way: the reader waits for the loader that
            // far ahead of it, and no more of the file is in memory.
            let (done, read) = std::sync::mpsc::sync_channel(LAYERS_AHEAD - 1);
            let ahead = layers.clone();
            scope.spawn(move || {
                for layer in ahead {
                    read_layer(file, layer);
                    // The loader stopped at an error.
                    if done.send(()).is_err() {
                        return;
                    }
                }
            });
            let load = |layer| {
                // Without its reader a layer is read as it is touched.
                let _ = read.recv();
                self.layer(layer)
            };
            let loaded = layers.map(load).collect();
            drop(read);
            loaded
        })
    }

    fn layer(&self, layer: usize) -> Res<LayerWeights> {
        let hidden = self.config.hidden_size as usize;
        let name = |suffix: &str| format!("blk.{layer}.{suffix}");
        let norm = |suffix: &str| self.floats(&name(suffix), &[hidden]);
        Ok(LayerWeights {
            engram: self.engram(layer)?,
            attn_gate: self.gate(&name("hc_attn"), 2)?,
            attn_norm: norm("attn_norm.weight")?,
            attn_post_norm: norm("post_attention_norm.weight")?,
            attn: self.attention(layer)?,
            ffn_gate: self.gate(&name("hc_ffn"), 2)?,
            ffn_norm: norm("ffn_norm.weight")?,
            ffn_post_norm: norm("post_ffw_norm.weight")?,
            ffn: self.feed_forward(layer)?,
        })
    }

    fn engram(&self, layer: usize) -> Res<Option<EngramWeights>> {
        let Some(engram) = &self.hy.engram else {
            return Ok(None);
        };
        let Some(module) = engram.module(layer as u32) else {
            return Ok(None);
        };
        let name = |suffix: &str| format!("blk.{layer}.engram_{suffix}.weight");
        let hidden = self.config.hidden_size as usize;
        let streams = self.hy.streams as usize;
        let (heads, row) = (engram.heads(), engram.row_dim as usize);
        let rows = (streams + 1) * hidden;
        Ok(Some(EngramWeights {
            module,
            row_norm: self.floats(&name("lookup_norm"), &[row, heads])?,
            key_value: self.dense(&name("kv"), rows, engram.width())?,
            bias: self.floats(&name("kv_b"), &[hidden, streams + 1])?,
            gate: self.floats(&name("gate"), &[hidden, streams])?,
            value_scale: self.floats(&name("pre_gamma"), &[hidden])?,
            stream_scale: self.floats(&name("hc_scale"), &[hidden, streams])?,
        }))
    }

    fn attention(&self, layer: usize) -> Res<AttnWeights> {
        let (config, hy) = (self.config, self.hy);
        let hidden = config.hidden_size as usize;
        let (q_rank, kv_rank) = (hy.q_rank as usize, hy.kv_rank as usize);
        let head = config.attention.head_dim as usize;
        let rope = config.attention.rope_dim as usize;
        let value = hy.value_dim as usize;
        let total = hy.heads(config, layer as u32) as usize;
        let heads = self.share.heads(total);
        let name = |suffix: &str| format!("blk.{layer}.{suffix}.weight");
        let of_heads = |width: usize| heads.start * width..heads.end * width;
        let stack = |suffix: &str, output: usize, input: usize| -> Res<HeadStack> {
            let bytes = self.tensor(&name(suffix), GgmlType::Q8_0, &[input, output, total])?;
            let each = output * input / Q8_BLOCK * Q8_BLOCK_BYTES;
            let kept = &bytes[of_heads(each)];
            HeadStack::upload(self.stream, kept, heads.len(), output, input).map_err(err)
        };
        let sinks = self.host_floats(&name("attn_sinks"), &[total])?;
        Ok(AttnWeights {
            sliding: hy.is_sliding(layer as u32),
            q_a: self.dense(&name("attn_q_a"), q_rank, hidden)?,
            q_a_norm: self.floats(&name("attn_q_a_norm"), &[q_rank])?,
            kv_a: self.dense(&name("attn_kv_a_mqa"), kv_rank + rope, hidden)?,
            kv_norm: self.floats(&name("attn_kv_a_norm"), &[kv_rank])?,
            gate: self.stacked(&[self.part(
                &name("attn_gate"),
                [total * value, hidden],
                of_heads(value),
                0..hidden,
            )?])?,
            q_b: self.stacked(&[self.part(
                &name("attn_q_b"),
                [total * head, q_rank],
                of_heads(head),
                0..q_rank,
            )?])?,
            k_b: stack("attn_k_b", kv_rank, head - rope)?,
            v_b: stack("attn_v_b", value, kv_rank)?,
            sinks: Cuda::upload(self.stream, &sinks[heads.clone()]).map_err(err)?,
            out: self.joined(&[self.part(
                &name("attn_output"),
                [hidden, total * value],
                0..hidden,
                of_heads(value),
            )?])?,
            indexer: match hy.is_sliding(layer as u32) {
                true => None,
                false => Some(self.indexer(layer)?),
            },
        })
    }

    fn indexer(&self, layer: usize) -> Res<IndexerWeights> {
        let hy = self.hy;
        let hidden = self.config.hidden_size as usize;
        let (heads, dim) = (hy.indexer_heads as usize, hy.indexer_dim as usize);
        let name = |suffix: &str| format!("blk.{layer}.{suffix}.weight");
        let mut keys = self.host_floats(&name("indexer.k_norm"), &[dim])?;
        for (suffix, dims) in [
            ("indexer_compressor_value", [dim, dim]),
            ("indexer_compressor_gate", [dim, dim]),
            ("indexer_compressor_ape", [dim, hy.pool as usize]),
            ("indexer_compressor_norm", [dim, 1]),
        ] {
            keys.extend(self.host_floats(&name(suffix), &dims)?);
        }
        Ok(IndexerWeights {
            k: self.dense(&name("indexer.attn_k"), dim, hidden)?,
            q_b: self.dense(&name("indexer.attn_q_b"), heads * dim, hy.q_rank as usize)?,
            head_weights: self.matrix(&name("indexer.proj"), &[hidden, heads])?,
            keys: Cuda::upload(self.stream, &keys).map_err(err)?,
        })
    }

    fn feed_forward(&self, layer: usize) -> Res<FfnWeights> {
        let hidden = self.config.hidden_size as usize;
        let name = |suffix: &str| format!("blk.{layer}.{suffix}.weight");
        let routed = layer >= self.hy.leading_dense as usize;
        let (gate, up, down, width) = if routed {
            let width = self.moe()?.expert_intermediate as usize;
            ("ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp", width)
        } else {
            let width = self.hy.dense_intermediate as usize;
            ("ffn_gate", "ffn_up", "ffn_down", width)
        };
        let ff = self.share.ff(width);
        let rows = |suffix: &str| self.part(&name(suffix), [width, hidden], ff.clone(), 0..hidden);
        let gate_up = self.stacked(&[rows(gate)?, rows(up)?])?;
        let mut columns = vec![self.part(&name(down), [hidden, width], 0..hidden, ff.clone())?];
        if routed {
            let latent = self.hy.latent as usize;
            columns.push(self.part(
                &name("ffn_routed_up"),
                [hidden, latent],
                0..hidden,
                0..latent,
            )?);
        }
        Ok(FfnWeights {
            width: ff.len(),
            gate_up,
            down: self.joined(&columns)?,
            routed: match routed {
                true => Some(self.routed(layer)?),
                false => None,
            },
        })
    }

    fn moe(&self) -> Res<llmcuda_model::config::MoeConfig> {
        match self.config.ffn {
            llmcuda_model::config::FfnConfig::Moe(moe) => Ok(moe),
            _ => Err(err("the model has no routed experts")),
        }
    }

    /// The formats of a routed layer's stacks.
    pub fn formats(&self, layer: usize) -> Res<LowFormats> {
        let of = |suffix: &str| -> Res<LowFormat> {
            let name = format!("blk.{layer}.{suffix}.weight");
            let info = self
                .file
                .tensor(&name)
                .ok_or_else(|| err(format!("the file has no tensor `{name}`")))?;
            LowFormat::of_ggml_name(info.ggml_type.name()).ok_or_else(|| {
                err(format!(
                    "`{name}` is {}, which no expert kernel reads",
                    info.ggml_type.name()
                ))
            })
        };
        Ok(LowFormats {
            gate: Some(of("ffn_gate_exps")?),
            up: of("ffn_up_exps")?,
            down: of("ffn_down_exps")?,
        })
    }

    fn routed(&self, layer: usize) -> Res<RoutedWeights> {
        let moe = self.moe()?;
        let hidden = self.config.hidden_size as usize;
        let experts = moe.num_experts as usize;
        let latent = self.hy.latent as usize;
        let ff_total = moe.expert_intermediate as usize;
        let ff = self.share.ff(ff_total);
        let shape: LowShape = experts_shape(self.config, self.hy, self.share)?;
        let formats = self.formats(layer)?;
        let name = |suffix: &str| format!("blk.{layer}.{suffix}");
        let stack = |suffix: &str, matrix: LowMatrix, format: LowFormat| -> Res<CudaSlice<u8>> {
            let name = name(suffix);
            let ty = self.file.tensor(&name).map(|t| t.ggml_type);
            let ty = ty.ok_or_else(|| err(format!("the file has no tensor `{name}`")))?;
            let dims = match matrix {
                LowMatrix::Gate | LowMatrix::Up => [latent, ff_total, experts],
                LowMatrix::Down => [ff_total, latent, experts],
            };
            let bytes = self.tensor(&name, ty, &dims)?;
            let layout = shape.layout(matrix, format, ff_total, ff.start);
            let packed = layout.pack(bytes).map_err(err)?;
            self.file.release_range(bytes);
            Cuda::upload(self.stream, &packed).map_err(err)
        };
        let gate = formats.gate.expect("made with one");
        Ok(RoutedWeights {
            router: self.matrix(&name("ffn_gate_inp.weight"), &[hidden, experts])?,
            bias: self.floats(&name("exp_probs_b.bias"), &[experts])?,
            into_latent: self.dense(&name("ffn_routed_down.weight"), latent, hidden)?,
            gate: stack("ffn_gate_exps.weight", LowMatrix::Gate, gate)?,
            up: stack("ffn_up_exps.weight", LowMatrix::Up, formats.up)?,
            down: stack("ffn_down_exps.weight", LowMatrix::Down, formats.down)?,
            formats,
        })
    }

    pub fn head(&self) -> Res<HeadWeights> {
        let hidden = self.config.hidden_size as usize;
        let total = self.config.vocab_size as usize;
        let vocab = self.share.vocab(total);
        let bytes = self.tensor("output.weight", GgmlType::Bf16, &[hidden, total])?;
        let row = 2 * hidden;
        let output = Cuda::upload(self.stream, &bytes[vocab.start * row..vocab.end * row]);
        self.file.release_range(bytes);
        Ok(HeadWeights {
            gate: self.gate("output_hc", 1)?,
            norm: self.floats("output_norm.weight", &[hidden])?,
            vocab,
            output: output.map_err(err)?,
        })
    }
}
