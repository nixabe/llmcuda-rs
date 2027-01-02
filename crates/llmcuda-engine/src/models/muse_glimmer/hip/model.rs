//! The model's weights on the device.

use std::sync::Arc;

use llmcuda_gguf::{GgmlType, GgufFile};
use llmcuda_hip::kernels::gq::{
    Format, GqKernels, GqMuse, MUSE_HEAD, MUSE_MAX_GROUP, MuseAttn, WideFormats,
};
use llmcuda_hip::{Hip, HipBuffer, HipDevice, HipStream};
use llmcuda_kernels::quant;
use llmcuda_model::config::{KvCacheType, KvCacheTypes};
use llmcuda_model::{ModelConfig, MuseConfig};

use super::super::{Res, err};
use super::dflash2::MuseDflash2;
use super::pass::MusePass;
use super::weights::{Layer, Mat, f32_tensor, matrix, stacked};
use crate::device::room::has_free;
use crate::serving::runtime::RuntimeConfig;

/// The model's weights on one device, and the kernels that run it.
pub struct MuseModel {
    pub(super) config: ModelConfig,
    pub(super) muse: MuseConfig,
    pub(super) file: Arc<GgufFile>,
    pub(super) gq: GqKernels,
    pub(super) k: GqMuse,
    /// The token embedding's format; its rows are read from `file`.
    embed_ty: GgmlType,
    pub(super) output: Mat,
    pub(super) output_norm: HipBuffer<f32>,
    pub(super) layers: Vec<Layer>,
    pub(super) hidden: usize,
    pub(super) q_heads: usize,
    pub(super) kv_heads: usize,
    pub(super) ffn: usize,
    pub(super) vocab: usize,
    /// The full layers' caches are q8_0.
    kv_q8: bool,
    pub(super) weight_bytes: usize,
}

impl MuseModel {
    /// Read the model's weights onto the device `stream` is on. The file
    /// stays open: the token embedding is read from it on every pass.
    pub fn load(ctx: &Arc<HipDevice>, stream: &Arc<HipStream>, file: &Arc<GgufFile>) -> Res<Self> {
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
        if head_dim != MUSE_HEAD {
            return Err(err(format!(
                "head_dim {head_dim}; the kernels are built for {MUSE_HEAD}"
            )));
        }
        if kv_heads == 0 || !q_heads.is_multiple_of(kv_heads) || q_heads / kv_heads > MUSE_MAX_GROUP
        {
            return Err(err(format!(
                "{q_heads} query heads over {kv_heads}; a group is at most {MUSE_MAX_GROUP}"
            )));
        }
        let embed = file
            .tensor("token_embd.weight")
            .ok_or_else(|| err("tensor token_embd.weight missing"))?;
        let embed_ty = embed.ggml_type;
        if embed.dims.first().copied() != Some(hidden as u64)
            || !hidden.is_multiple_of(embed_ty.block_size() as usize)
        {
            return Err(err(format!(
                "token_embd.weight: {:?} of {}",
                embed.dims,
                embed_ty.name()
            )));
        }
        let q_rows = q_heads * head_dim;
        let kv_rows = kv_heads * head_dim;
        let mut layers = Vec::with_capacity(config.num_layers as usize);
        for l in 0..config.num_layers as usize {
            let n = |s: &str| format!("blk.{l}.{s}.weight");
            let m = |s: &str, rows: usize, cols: usize| matrix(stream, file, &n(s), rows, cols);
            let f = |s: &str, len: usize| f32_tensor(stream, file, &n(s), len);
            layers.push(Layer {
                attn_norm: f("attn_norm", hidden)?,
                q_norm: f("attn_q_norm", head_dim)?,
                k_norm: f("attn_k_norm", head_dim)?,
                post_attn_norm: f("post_attention_norm", hidden)?,
                ffn_norm: f("ffn_norm", hidden)?,
                post_ffw_norm: f("post_ffw_norm", hidden)?,
                inputs: stacked(
                    stream,
                    file,
                    &[
                        (n("attn_q"), q_rows),
                        (n("attn_k"), kv_rows),
                        (n("attn_v"), kv_rows),
                        (n("attn_gate"), q_rows),
                    ],
                    hidden,
                )?,
                o: m("attn_output", hidden, q_rows)?,
                gate_up: stacked(
                    stream,
                    file,
                    &[(n("ffn_gate"), ffn), (n("ffn_up"), ffn)],
                    hidden,
                )?,
                ffn_down: m("ffn_down", hidden, ffn)?,
            });
        }
        let output = matrix(stream, file, "output.weight", vocab, hidden)?;
        let output_norm = f32_tensor(stream, file, "output_norm.weight", hidden)?;
        let mut formats: Vec<Format> = Vec::new();
        let mut note = |m: &Mat| {
            let f = Format(m.ty as u32);
            if !m.is_float() && !formats.contains(&f) {
                formats.push(f);
            }
        };
        for layer in &layers {
            layer.matrices().for_each(&mut note);
        }
        note(&output);
        // A verify pass's rows are to have their decode steps' bits, in a
        // file of any mix of formats.
        let gq = GqKernels::with_wide(ctx, &formats, &[], WideFormats::All).map_err(err)?;
        let k = GqMuse::new(ctx).map_err(err)?;
        let weight_bytes = output.len()
            + layers
                .iter()
                .flat_map(Layer::matrices)
                .map(Mat::len)
                .sum::<usize>();
        Ok(Self {
            config,
            muse,
            file: Arc::clone(file),
            gq,
            k,
            embed_ty,
            output,
            output_norm,
            layers,
            hidden,
            q_heads,
            kv_heads,
            ffn,
            vocab,
            kv_q8: false,
            weight_bytes,
        })
    }

    /// The configuration the file describes, with the cache formats
    /// [`Self::set_kv_cache`] chose.
    pub fn config(&self) -> &ModelConfig {
        &self.config
    }

    /// Whether this forward keeps caches in `kv`: binary16, or q8_0 for
    /// both halves of the full layers' caches.
    pub fn check_kv_cache(kv: KvCacheTypes) -> Res<()> {
        if kv.k != kv.v {
            return Err(err(format!(
                "the caches are both f16 or both q8_0, not K {} and V {}",
                kv.k, kv.v
            )));
        }
        if !matches!(kv.k, KvCacheType::F16 | KvCacheType::Q8_0) {
            return Err(err(format!("a {} cache; f16 or q8_0", kv.k)));
        }
        Ok(())
    }

    /// Hold the full layers' caches of every sequence made from here on in
    /// `kv`: binary16 (the default), or q8_0. The rings stay binary16. A
    /// sequence keeps the format it was made with.
    pub fn set_kv_cache(&mut self, kv: KvCacheTypes) -> Res<()> {
        Self::check_kv_cache(kv)?;
        self.kv_q8 = kv.k == KvCacheType::Q8_0;
        self.config.kv_cache = kv;
        Ok(())
    }

    /// The CUDA forward keeps matrices in binary16 for its library in the
    /// memory a server's slots leave free. This one's products read the
    /// file's blocks at every width, so nothing is kept.
    pub(crate) fn keep_spare(
        &mut self,
        _stream: &Arc<HipStream>,
        _pass: &MusePass,
        _config: &ModelConfig,
        _runtime: &RuntimeConfig,
        _drafter: Option<&MuseDflash2>,
    ) -> Res<usize> {
        Ok(0)
    }

    /// Bytes of what is kept: none.
    pub fn kept_bytes(&self) -> usize {
        0
    }

    /// Whether the card would give out `bytes` more for a request.
    pub(crate) fn has_free(&self, stream: &Arc<HipStream>, bytes: usize) -> bool {
        has_free::<Hip>(stream, bytes)
    }

    /// Nothing is kept that would have to make way for a sequence.
    pub(crate) fn make_way(
        &mut self,
        _stream: &Arc<HipStream>,
        _max_seq: usize,
        _growth: usize,
        _drafter: Option<&MuseDflash2>,
    ) -> Res<bool> {
        Ok(true)
    }

    /// Nor for the rows of images, which are in host memory here.
    pub(crate) fn make_way_for_rows(
        &mut self,
        _stream: &Arc<HipStream>,
        _rows: usize,
    ) -> Res<bool> {
        Ok(true)
    }

    /// The CUDA forward's bench and tests ask for it by room. Nothing is kept
    /// here, whatever there is.
    pub fn keep_halves(&mut self, _stream: &Arc<HipStream>, _room: usize) -> Res<usize> {
        Ok(0)
    }

    /// Bytes of the matrices on the device: every one but the embedding's,
    /// which is read from the file's mapping.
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
        self.kv_heads * MUSE_HEAD
    }

    /// Floats a row of the attention projections' outputs: queries, keys,
    /// values, gate ([`Layer::inputs`]' order).
    pub(super) fn qkvg_rows(&self) -> usize {
        2 * self.q_heads * MUSE_HEAD + 2 * self.kv_row()
    }

    /// Where the queries, keys and values sit in a row of `qkvg`.
    pub(super) fn qkv_offsets(&self) -> (usize, usize, usize) {
        let q = self.q_heads * MUSE_HEAD;
        (0, q, q + self.kv_row())
    }

    pub(super) fn gate_offset(&self) -> usize {
        self.q_heads * MUSE_HEAD + 2 * self.kv_row()
    }

    pub(super) fn is_sliding(&self, layer: usize) -> bool {
        self.muse.is_sliding(layer as u32)
    }

    pub(super) fn attn(&self, layer: usize) -> MuseAttn {
        let sliding = self.is_sliding(layer);
        MuseAttn {
            q_heads: self.q_heads,
            kv_heads: self.kv_heads,
            window: if sliding {
                self.muse.sliding_window as usize
            } else {
                0
            },
            mask: if sliding {
                self.muse.ring_rows() as i32 - 1
            } else {
                -1
            },
            q8: !sliding && self.kv_q8,
        }
    }

    /// Positions a sequence can read past a point and still go back to it
    /// with its rings as they stand: the ring less the window.
    pub fn ring_slack(&self) -> usize {
        (self.muse.ring_rows() - self.muse.sliding_window) as usize
    }

    /// binary16 values a [`MuseCheckpoint`](super::state::MuseCheckpoint) holds: each sliding layer's
    /// window of keys and values.
    pub fn checkpoint_halves(&self) -> usize {
        let sliding = self.muse.sliding_count(self.layer_count() as u32) as usize;
        sliding * 2 * self.muse.sliding_window as usize * self.kv_row()
    }

    /// Rows `tokens` of the embedding, dequantized on the host into `out`.
    pub(super) fn embed_rows(&self, tokens: &[u32], out: &mut Vec<f32>) -> Res<()> {
        let table = self
            .file
            .tensor_bytes("token_embd.weight")
            .ok_or_else(|| err("the token embedding is missing"))?;
        let ty = self.embed_ty;
        let row_bytes = self.hidden / ty.block_size() as usize * ty.type_size() as usize;
        out.clear();
        for &t in tokens {
            if t as usize >= self.vocab {
                return Err(err(format!("token {t} of a vocabulary of {}", self.vocab)));
            }
            let bytes = &table[t as usize * row_bytes..][..row_bytes];
            if ty == GgmlType::Q4K {
                for block in bytes.as_chunks::<{ quant::BLOCK_Q4_K_BYTES }>().0 {
                    let b = quant::BlockQ4K::from_bytes(block).map_err(err)?;
                    out.extend_from_slice(&quant::dequantize_q4_k(&b));
                }
            } else {
                out.extend(quant::dequantize_tensor(ty, bytes).map_err(err)?);
            }
        }
        Ok(())
    }
}
