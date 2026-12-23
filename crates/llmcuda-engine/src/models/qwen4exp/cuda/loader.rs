//! One tensor at a time out of the file, in the layout its kernels read.

use std::borrow::Cow;
use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaSlice, CudaStream};
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_cuda::kernels::hgemm::bf16_half_exponent;
use llmcuda_cuda::kernels::lm_head::HeadFormat;
use llmcuda_cuda::kernels::qwen4::{EngramShape, Indexer, Streams};
use llmcuda_gguf::{GgmlType, GgufFile};
use llmcuda_kernels::quant;
use llmcuda_model::ModelConfig;
use llmcuda_model::config::LayerKind;
use llmcuda_model::weights::{Directory, Role, WeightSchema};

use super::super::{EngramPlacement, Qwen4Error, err};
use super::model::{
    EngramTable, EngramWeights, IndexerWeights, Matrix, MixerWeights, Proj, Qwen4Model, Split,
};
use super::mtp;
use super::widths::WIDE_PASS;
use crate::models::qwen35moe::block::attention::{AttentionKernelSet, GatedAttentionBlock};
use crate::models::qwen35moe::block::gdn::{
    GdnBlock, GdnGeometry, GdnLayerInt8, GdnLayerWeights, ProjQuant,
};
use crate::models::qwen35moe::block::moe::{MoeBlock, MoeLayerWeights};
use crate::models::qwen35moe::forward::{RMS_EPS_SUFFIX, ROPE_FREQ_BASE_SUFFIX, moe_block_size};
use crate::models::qwen35moe::weights::DeviceWeights;

impl Qwen4Model {
    /// As [`Self::load`], with a configuration the caller has already read
    /// from `file` and may have set serving choices on. A test narrows the
    /// indexer's budget here, so that a short prompt reads sparsely.
    pub fn load_with(
        ctx: &Arc<CudaContext>,
        stream: &Arc<CudaStream>,
        file: &Arc<GgufFile>,
        config: ModelConfig,
        placement: EngramPlacement,
    ) -> Result<Self, Qwen4Error> {
        let q4 = config
            .get::<llmcuda_model::Qwen4Config>()
            .copied()
            .ok_or_else(|| err(format!("`{}` is not qwen4exp", config.architecture)))?;
        // The MTP block is loaded only when it is to draft: its weights and
        // its own caches are nothing the trunk reads.
        let with_mtp = q4.mtp_block;
        if with_mtp && config.mtp_layers() != 1 {
            return Err(err(format!(
                "the file has {} MTP blocks, and drafting needs its one",
                config.mtp_layers()
            )));
        }
        let schema = if with_mtp {
            WeightSchema::with_mtp(&config)
        } else {
            WeightSchema::new(&config)
        };
        let directory = schema
            .resolve(file)
            .map_err(|e| err(format!("{} tensors do not match the schema", e.len())))?;
        let get_f32 = |suffix: &str| {
            let key = config.hparam_key(suffix);
            file.get_f32(&key)
                .ok_or_else(|| err(format!("GGUF `{key}` is missing")))
        };
        let eps = get_f32(RMS_EPS_SUFFIX)?;
        let rope_theta = get_f32(ROPE_FREQ_BASE_SUFFIX)?;

        let hidden = config.hidden_size as usize;
        let streams = Streams {
            hidden,
            streams: q4.streams as usize,
            rank: q4.mixer_rank as usize,
        };
        let wide = streams.wide();

        // The MTP block drafts and nothing else, so its projections give up
        // the file's K-quant values for the Q8_0 kernels the trunk runs.
        let mtp_q8_0 = with_mtp && !mtp_as_stored();
        let loader = Loader {
            stream,
            file,
            directory: &directory,
            as_q8_0: mtp_q8_0.then_some(config.num_layers),
        };

        // --- the globals --------------------------------------------------
        let token_embd = loader.proj(Role::TokenEmbedding, None)?;
        let lm = loader.proj(Role::LmHead, None)?;
        let lm_head_format = match lm.ty {
            GgmlType::Q8_0 => HeadFormat::Q8_0,
            GgmlType::Bf16 => HeadFormat::Bf16,
            GgmlType::Q6K => HeadFormat::Q6K,
            GgmlType::F16 => HeadFormat::F16,
            GgmlType::Q4_0 => HeadFormat::Q4_0,
            GgmlType::Q4K => HeadFormat::Q4K,
            GgmlType::Q5K => HeadFormat::Q5K,
            ty => return Err(err(format!("no LM head kernel reads {}", ty.name()))),
        };
        // Compiled for its repacker; the passes build their own.
        let repacker =
            GdnBlock::new(ctx, GdnGeometry::from_config(&config, 1, eps)).map_err(err)?;
        let up_of = |role: Role, layer: Option<u32>| -> Result<(Proj, Option<Split>), Qwen4Error> {
            let up = loader.proj(role, layer)?;
            let split = match up.ty {
                GgmlType::Q8_0 => {
                    let (q, s) = repacker
                        .repack_q8_0(stream, &up.bytes, wide * streams.rank)
                        .map_err(err)?;
                    Some(Split { q, s })
                }
                _ => None,
            };
            Ok((up, split))
        };
        let head_mixer = {
            let (bytes, ty) = loader.raw(Role::HcHeadDown, None)?;
            let (up, up_split) = up_of(Role::HcHeadUp, None)?;
            MixerWeights {
                norm: loader.floats(Role::HcHeadNorm, None)?,
                down: Matrix::load(&repacker, stream, &bytes, ty, streams.rank * wide)?,
                inject: None,
                up,
                up_split,
            }
        };

        // --- the layers ---------------------------------------------------
        let (arena, _) = DeviceWeights::load_where(ctx, stream, file, &directory, |role| {
            matches!(role, Role::AttnQNorm | Role::AttnKNorm)
        })
        .map_err(err)?;
        let attn_kernels = Arc::new(AttentionKernelSet::new(ctx, &config, 1).map_err(err)?);
        let moe_geometry = MoeBlock::geometry_for(&config, moe_block_size(WIDE_PASS), WIDE_PASS)
            .ok_or_else(|| err("qwen4exp without a routed feed-forward is not supported"))?;

        let (mut mixers, mut gdn, mut attention, mut moe) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let mut gdn_int8 = Vec::new();
        let mut indexers = Vec::new();
        let indexer = Indexer {
            heads: q4.indexer_heads as usize,
            dim: q4.indexer_head_dim as usize,
            block: q4.sparse_block as usize,
            keep: (q4.sparse_budget / q4.sparse_block) as usize,
            rope_dim: config.attention.rope_dim as usize,
            theta: rope_theta,
            eps,
        };
        // The MTP block's own layer follows the trunk's: an attention layer.
        for layer in 0..config.num_layers + u32::from(with_mtp) {
            let l = Some(layer);
            let mixer = |norm, down_inject, up| -> Result<MixerWeights, Qwen4Error> {
                // `down_inject` is the bottleneck rows followed by one row a
                // stream; a row is whole quantization blocks, so each half is
                // a byte range.
                let (bytes, ty) = loader.raw(down_inject, l)?;
                let row = bytes.len() / streams.bottleneck_row();
                if bytes.len() != row * streams.bottleneck_row() {
                    return Err(err(format!("blk.{layer} {down_inject} is not whole rows")));
                }
                let split = streams.rank * row;
                let (up, up_split) = up_of(up, l)?;
                Ok(MixerWeights {
                    norm: loader.floats(norm, l)?,
                    down: Matrix::load(
                        &repacker,
                        stream,
                        &bytes[..split],
                        ty,
                        streams.rank * wide,
                    )?,
                    inject: Some(Matrix::load(
                        &repacker,
                        stream,
                        &bytes[split..],
                        ty,
                        streams.streams * wide,
                    )?),
                    up,
                    up_split,
                })
            };
            mixers.push([
                mixer(Role::HcAttnNorm, Role::HcAttnDownInject, Role::HcAttnUp)?,
                mixer(Role::HcFfnNorm, Role::HcFfnDownInject, Role::HcFfnUp)?,
            ]);
            let kind = if layer < config.num_layers {
                config.layer_kind(layer)
            } else {
                LayerKind::GatedAttention
            };
            match kind {
                LayerKind::GatedDeltaNet => {
                    type SplitPair = (CudaSlice<i8>, CudaSlice<u16>);
                    let mut w =
                        GdnLayerWeights::upload(stream, file, &directory, layer).map_err(err)?;
                    let repack_one = |role: Role,
                                      slot: &mut Option<CudaSlice<u8>>,
                                      fmt: ProjQuant|
                     -> Result<Option<SplitPair>, Qwen4Error> {
                        if fmt != ProjQuant::Q8_0 {
                            return Ok(None);
                        }
                        let raw = slot.as_ref().expect("uploaded above");
                        let repacked = repacker
                            .repack_projection(stream, role, raw, fmt)
                            .map_err(err)?;
                        // Every width reads the repack; the file's layout is
                        // not kept beside it.
                        *slot = None;
                        Ok(Some(repacked))
                    };
                    let qkv = repack_one(Role::GdnQkv, &mut w.qkv, w.qkv_fmt)?;
                    let gate = repack_one(Role::GdnGate, &mut w.gate, w.gate_fmt)?;
                    let out = repack_one(Role::GdnOut, &mut w.out, w.out_fmt)?;
                    gdn_int8.push(GdnLayerInt8::from_options(qkv, gate, out));
                    gdn.push(w)
                }
                LayerKind::GatedAttention => {
                    let largest = loader
                        .host_floats(Role::IndexerKNorm, l)?
                        .iter()
                        .fold(0.0f32, |m, w| m.max(w.abs()));
                    indexers.push(IndexerWeights {
                        q_proj: loader.proj(Role::IndexerQProj, l)?,
                        k_proj: loader.proj(Role::IndexerKProj, l)?,
                        q_norm: loader.floats(Role::IndexerQNorm, l)?,
                        k_norm: loader.floats(Role::IndexerKNorm, l)?,
                        key_bound: largest * (indexer.dim as f32).sqrt() * 1.0001,
                    });
                    let build = if mtp_q8_0 && layer == config.num_layers {
                        GatedAttentionBlock::new_as_q8_0
                    } else {
                        GatedAttentionBlock::new
                    };
                    attention.push(
                        build(
                            Arc::clone(&attn_kernels),
                            stream,
                            &arena,
                            file,
                            &directory,
                            &config,
                            layer,
                            1,
                            eps,
                            rope_theta,
                        )
                        .map_err(err)?
                        .shared_weights(),
                    )
                }
            }
            moe.push(
                MoeLayerWeights::upload(stream, file, &directory, layer, &moe_geometry)
                    .map_err(err)?,
            );
        }

        // --- the n-gram embedding -----------------------------------------
        let engram = match q4.engram {
            None => None,
            Some(e) => {
                let l = Some(e.layer);
                let shape = EngramShape {
                    row_dim: e.row_dim as usize,
                    heads: e.heads() as usize,
                    kernel: e.conv_kernel as usize,
                    dilation: e.ngram as usize,
                };
                let (table_bytes, table_ty) = loader.raw(Role::EngramTable, None)?;
                let table_bytes: &[u8] = &table_bytes;
                if table_ty != GgmlType::Iq4Nl
                    || table_bytes.len() as u64 != e.table_rows * shape.row_bytes() as u64
                {
                    return Err(err(format!(
                        "the n-gram table is {}, {} bytes; only IQ4_NL is read",
                        table_ty.name(),
                        table_bytes.len()
                    )));
                }
                let table = match placement {
                    EngramPlacement::Device => {
                        EngramTable::Device(Cuda::upload(stream, table_bytes).map_err(err)?)
                    }
                    EngramPlacement::Host => {
                        // SAFETY: every byte is written by the copy below
                        // before the buffer is read.
                        let mut pinned = unsafe { Cuda::alloc_host::<u8>(ctx, table_bytes.len()) }
                            .map_err(err)?;
                        Cuda::host_slice_mut(&mut pinned)
                            .map_err(err)?
                            .copy_from_slice(table_bytes);
                        EngramTable::Host(pinned)
                    }
                    EngramPlacement::Mapped => EngramTable::Mapped(Arc::clone(file)),
                };
                // The kernel is stored `[kernel, wide]` in whatever float
                // type the converter kept; the convolution reads fp32.
                let (conv_bytes, conv_ty) = loader.raw(Role::EngramConv1d, l)?;
                let conv = quant::dequantize_tensor(conv_ty, &conv_bytes).map_err(err)?;
                if conv.len() != wide * shape.kernel {
                    return Err(err("the n-gram convolution kernel has the wrong shape"));
                }
                Some(EngramWeights {
                    config: e,
                    shape,
                    table,
                    key: loader.proj(Role::EngramKey, l)?,
                    value: loader.proj(Role::EngramValue, l)?,
                    norm_key: loader.floats(Role::EngramNormKey, l)?,
                    norm_query: loader.floats(Role::EngramNormQuery, l)?,
                    norm_conv: loader.floats(Role::EngramNormConv, l)?,
                    conv: Cuda::upload(stream, &conv).map_err(err)?,
                })
            }
        };

        let mtp = if with_mtp {
            let l = Some(config.num_layers);
            let (bytes, ty) = loader.raw(Role::MtpHcHeadDown, l)?;
            let (up, up_split) = up_of(Role::MtpHcHeadUp, l)?;
            let (eh_bytes, eh_ty) = loader.raw(Role::MtpEhProj, l)?;
            let eh_proj = Matrix::load(&repacker, stream, &eh_bytes, eh_ty, hidden * 2 * hidden)?;
            if let Matrix::Stored(stored) = &eh_proj {
                // The projection reads it through the GEMV's view.
                stored.view()?;
            }
            Some(mtp::MtpWeights {
                eh_proj,
                enorm: loader.floats(Role::MtpENorm, l)?,
                hnorm: loader.floats(Role::MtpHNorm, l)?,
                head: MixerWeights {
                    norm: loader.floats(Role::MtpHcHeadNorm, l)?,
                    down: Matrix::load(&repacker, stream, &bytes, ty, streams.rank * wide)?,
                    inject: None,
                    up,
                    up_split,
                },
            })
        } else {
            None
        };

        Ok(Self {
            config,
            eps,
            rope_theta,
            streams,
            _arena: arena,
            token_embd,
            lm_head: lm.bytes,
            lm_head_format,
            head_mixer,
            mixers,
            gdn,
            gdn_int8,
            attention,
            indexers,
            indexer,
            moe,
            engram,
            mtp,
        })
    }
}

struct Loader<'a> {
    pub(super) stream: &'a Arc<CudaStream>,
    pub(super) file: &'a GgufFile,
    directory: &'a Directory<'a>,
    /// The layer whose quantized projections are encoded again as Q8_0 as
    /// they are read: the MTP block's, unless it is kept as stored
    /// ([`mtp_as_stored`]).
    as_q8_0: Option<u32>,
}

/// `LLMCUDA_QWEN4_MTP_EXACT=1`: read the MTP block's projections in the
/// formats the file stores them in, for A/B against the Q8_0 encoding.
fn mtp_as_stored() -> bool {
    std::env::var("LLMCUDA_QWEN4_MTP_EXACT").as_deref() == Ok("1")
}

impl<'a> Loader<'a> {
    /// A tensor's bytes and format: the file's, or for a quantized
    /// projection of the layer in `as_q8_0`, Q8_0
    /// (`quant::requantize_q8_0`).
    pub(super) fn raw(
        &self,
        role: Role,
        layer: Option<u32>,
    ) -> Result<(Cow<'a, [u8]>, GgmlType), Qwen4Error> {
        let missing = || err(format!("missing tensor {role} (layer {layer:?})"));
        let entry = self.directory.find(role, layer).ok_or_else(missing)?;
        let bytes = self
            .file
            .tensor_bytes(&entry.spec.name)
            .ok_or_else(missing)?;
        let ty = entry.info.ggml_type;
        let dense = matches!(
            ty,
            GgmlType::Q8_0 | GgmlType::F32 | GgmlType::F16 | GgmlType::Bf16
        );
        if layer.is_some() && layer == self.as_q8_0 && !dense {
            let q8 = quant::requantize_q8_0(ty, bytes)
                .map_err(|e| err(format!("{role} (layer {layer:?}) as Q8_0: {e}")))?;
            return Ok((Cow::Owned(q8), GgmlType::Q8_0));
        }
        Ok((Cow::Borrowed(bytes), ty))
    }

    fn proj(&self, role: Role, layer: Option<u32>) -> Result<Proj, Qwen4Error> {
        let (bytes, ty) = self.raw(role, layer)?;
        Ok(Proj {
            bytes: Cuda::upload(self.stream, &bytes[..]).map_err(err)?,
            ty,
            half_exponent: if ty == GgmlType::Bf16 {
                bf16_half_exponent(&bytes)
            } else {
                0
            },
        })
    }

    fn host_floats(&self, role: Role, layer: Option<u32>) -> Result<Vec<f32>, Qwen4Error> {
        let (bytes, ty) = self.raw(role, layer)?;
        if ty != GgmlType::F32 {
            return Err(err(format!("{role} is {}, expected f32", ty.name())));
        }
        Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes)
            .collect())
    }

    pub(super) fn floats(
        &self,
        role: Role,
        layer: Option<u32>,
    ) -> Result<CudaSlice<f32>, Qwen4Error> {
        Cuda::upload(self.stream, &self.host_floats(role, layer)?).map_err(err)
    }
}
