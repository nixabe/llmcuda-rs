//! The model's weights on the device.

use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaSlice, CudaStream};
use llmcuda_cuda::kernels::hgemm::HgemmKernels;
use llmcuda_cuda::kernels::muse::{AttnShape, HEAD_DIM, MuseKernels, QkShape, QkvLayout};
use llmcuda_gguf::GgufFile;
use llmcuda_model::config::KvCacheTypes;
use llmcuda_model::{ModelConfig, MuseConfig};

use super::super::{Res, err};
use super::weights::{Layer, Matrix, f32_tensor, q4k_stack, stack};

/// The model's weights on one device, and the kernels that run it.
pub struct MuseModel {
    pub(super) config: ModelConfig,
    pub(super) muse: MuseConfig,
    pub(super) kernels: MuseKernels,
    pub(super) hgemm: HgemmKernels,
    pub(super) embed: CudaSlice<u8>,
    pub(super) output: Matrix,
    pub(super) output_norm: CudaSlice<f32>,
    pub(super) layers: Vec<Layer>,
    pub(super) hidden: usize,
    pub(super) q_heads: usize,
    pub(super) kv_heads: usize,
    pub(super) ffn: usize,
    pub(super) vocab: usize,
    pub(super) weight_bytes: usize,
}

impl MuseModel {
    /// Read the model's weights onto the device `stream` is on.
    pub fn load(ctx: &Arc<CudaContext>, stream: &Arc<CudaStream>, file: &GgufFile) -> Res<Self> {
        let config = ModelConfig::from_gguf(file).map_err(err)?;
        let muse = config
            .get::<llmcuda_model::MuseConfig>()
            .copied()
            .ok_or_else(|| err("the file is not muse-glimmer"))?;
        let hidden = config.hidden_size as usize;
        let q_heads = config.attention.q_heads as usize;
        let kv_heads = config.attention.kv_heads as usize;
        let head_dim = config.attention.head_dim as usize;
        let ffn = config
            .ffn
            .dense()
            .ok_or_else(|| err("no dense FFN"))?
            .intermediate as usize;
        let vocab = config.vocab_size as usize;
        if head_dim != HEAD_DIM {
            return Err(err(format!(
                "head_dim {head_dim}; the kernels are built for {HEAD_DIM}"
            )));
        }
        let kernels = MuseKernels::new(ctx).map_err(err)?;
        let hgemm = HgemmKernels::new(ctx).map_err(err)?;
        let q_rows = q_heads * head_dim;
        let kv_rows = kv_heads * head_dim;
        let mut layers = Vec::with_capacity(config.num_layers as usize);
        for l in 0..config.num_layers as usize {
            let n = |s: &str| format!("blk.{l}.{s}.weight");
            layers.push(Layer {
                attn_norm: f32_tensor(stream, file, &n("attn_norm"), hidden)?,
                q_norm: f32_tensor(stream, file, &n("attn_q_norm"), head_dim)?,
                k_norm: f32_tensor(stream, file, &n("attn_k_norm"), head_dim)?,
                post_attn_norm: f32_tensor(stream, file, &n("post_attention_norm"), hidden)?,
                ffn_norm: f32_tensor(stream, file, &n("ffn_norm"), hidden)?,
                post_ffw_norm: f32_tensor(stream, file, &n("post_ffw_norm"), hidden)?,
                qkvg: stack(
                    stream,
                    file,
                    &[
                        (&n("attn_q"), q_rows),
                        (&n("attn_gate"), q_rows),
                        (&n("attn_k"), kv_rows),
                        (&n("attn_v"), kv_rows),
                    ],
                    hidden,
                )?,
                o: stack(stream, file, &[(&n("attn_output"), hidden)], q_rows)?,
                gate_up: stack(
                    stream,
                    file,
                    &[(&n("ffn_gate"), ffn), (&n("ffn_up"), ffn)],
                    hidden,
                )?,
                down: stack(stream, file, &[(&n("ffn_down"), hidden)], ffn)?,
            });
        }
        let embed = q4k_stack(stream, file, &[("token_embd.weight", vocab)], hidden)?;
        let output = stack(stream, file, &[("output.weight", vocab)], hidden)?;
        let output_norm = f32_tensor(stream, file, "output_norm.weight", hidden)?;
        let weight_bytes = embed.len()
            + output.len()
            + layers
                .iter()
                .map(|l| l.qkvg.len() + l.o.len() + l.gate_up.len() + l.down.len())
                .sum::<usize>();
        Ok(Self {
            config,
            muse,
            kernels,
            hgemm,
            embed,
            output,
            output_norm,
            layers,
            hidden,
            q_heads,
            kv_heads,
            ffn,
            vocab,
            weight_bytes,
        })
    }

    /// The configuration the file describes.
    pub fn config(&self) -> &ModelConfig {
        &self.config
    }

    /// Whether this forward keeps caches in `kv`: binary16 only, a q8_0
    /// cache refused.
    pub fn check_kv_cache(kv: KvCacheTypes) -> Res<()> {
        if kv.is_quantized() {
            return Err(err("a q8_0 cache; this forward's caches are f16"));
        }
        Ok(())
    }

    /// Hold the caches of every sequence made from here on in `kv`, as
    /// [`Self::check_kv_cache`] allows: binary16, as they are.
    pub fn set_kv_cache(&mut self, kv: KvCacheTypes) -> Res<()> {
        Self::check_kv_cache(kv)
    }

    /// Bytes of the matrices on the device.
    pub fn weight_bytes(&self) -> usize {
        self.weight_bytes
    }

    /// Vocabulary rows of the head.
    pub fn vocab(&self) -> usize {
        self.vocab
    }

    pub(super) fn layer_count(&self) -> usize {
        self.layers.len()
    }

    pub(super) fn kv_row(&self) -> usize {
        self.kv_heads * HEAD_DIM
    }

    /// Floats a row of the fused attention projection.
    pub(super) fn qkvg_rows(&self) -> usize {
        2 * self.q_heads * HEAD_DIM + 2 * self.kv_row()
    }

    pub(super) fn layout(&self) -> QkvLayout {
        let q = self.q_heads * HEAD_DIM;
        QkvLayout {
            stride: self.qkvg_rows(),
            q: 0,
            k: 2 * q,
            v: 2 * q + self.kv_row(),
        }
    }

    pub(super) fn gate_offset(&self) -> usize {
        self.q_heads * HEAD_DIM
    }

    fn mask(&self, layer: usize) -> i32 {
        if self.muse.is_sliding(layer as u32) {
            self.muse.ring_rows() as i32 - 1
        } else {
            -1
        }
    }

    pub(super) fn attn_shape(&self, layer: usize) -> AttnShape {
        AttnShape {
            q_heads: self.q_heads,
            kv_heads: self.kv_heads,
            window: if self.muse.is_sliding(layer as u32) {
                self.muse.sliding_window as usize
            } else {
                0
            },
            mask: self.mask(layer),
            scale: 1.0 / (HEAD_DIM as f32).sqrt(),
        }
    }

    pub(super) fn qk_shape(&self, layer: usize) -> QkShape {
        QkShape {
            q_heads: self.q_heads,
            kv_heads: self.kv_heads,
            rope: self.muse.is_sliding(layer as u32),
            base: self.muse.rope_base(),
            eps: self.muse.rms_eps(),
            mask: self.mask(layer),
        }
    }

    /// Positions a sequence can read past a point and still go back to it
    /// with its rings as they stand: the ring less the window.
    pub fn ring_slack(&self) -> usize {
        (self.muse.ring_rows() - self.muse.sliding_window) as usize
    }

    /// Floats a [`MuseCheckpoint`](super::state::MuseCheckpoint) holds: each sliding layer's window of
    /// keys and values.
    pub fn checkpoint_halves(&self) -> usize {
        let sliding = self.muse.sliding_count(self.layer_count() as u32) as usize;
        sliding * 2 * self.muse.sliding_window as usize * self.kv_row()
    }
}
