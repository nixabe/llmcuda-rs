//! The model's weights on the device, and what they are loaded with.

use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaSlice, CudaStream};
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_cuda::kernels::hgemm::{HalfWeight, bf16_half_exponent};
use llmcuda_cuda::kernels::lm_head::HeadFormat;
use llmcuda_cuda::kernels::qwen4::{EngramShape, Indexer, Streams};
use llmcuda_cuda::kernels::qwen4_step::SplitMatrix;
use llmcuda_gguf::{GgmlType, GgufFile, LockWhen};
use llmcuda_kernels::quant;
use llmcuda_model::weights::Role;
use llmcuda_model::{EngramConfig, ModelConfig};

use super::super::{EngramPlacement, Qwen4Error, err};
use super::mtp;
use crate::models::qwen35moe::block::attention::AttentionLayerWeights;
use crate::models::qwen35moe::block::gdn::{
    GdnBlock, GdnLayerInt8, GdnLayerWeights, ProjQuant, Projection,
};
use crate::models::qwen35moe::block::moe::MoeLayerWeights;
use crate::models::qwen35moe::weights::DeviceWeights;

pub(super) enum EngramTable {
    Device(CudaSlice<u8>),
    Host(<Cuda as Backend>::HostBuffer<u8>),
    Mapped(Arc<GgufFile>),
}

pub(super) struct Proj {
    pub(super) bytes: CudaSlice<u8>,
    pub(super) ty: GgmlType,
    /// The power of two a bf16 tensor is scaled by on its way to the fp16
    /// tensor cores (`bf16_half_exponent`); zero for every other format.
    pub(super) half_exponent: i32,
}

impl Proj {
    /// The tensor as the fp16 GEMM reads it, for bf16 or K-quant weights.
    pub(super) fn half(&self) -> Option<HalfWeight<'_>> {
        match self.ty {
            GgmlType::Bf16 => Some(HalfWeight::Bf16 {
                bytes: &self.bytes,
                exponent: self.half_exponent,
            }),
            GgmlType::Q6K if llmcuda_cuda::kernels::hgemm::K_QUANTS => {
                Some(HalfWeight::Q6K { bytes: &self.bytes })
            }
            GgmlType::Q5K if llmcuda_cuda::kernels::hgemm::K_QUANTS => {
                Some(HalfWeight::Q5K { bytes: &self.bytes })
            }
            GgmlType::Q4K if llmcuda_cuda::kernels::hgemm::K_QUANTS => {
                Some(HalfWeight::Q4K { bytes: &self.bytes })
            }
            _ => None,
        }
    }

    pub(super) fn view(&self) -> Result<Projection<'_>, Qwen4Error> {
        Ok(match self.ty {
            GgmlType::Q8_0 => Projection::Q8_0(&self.bytes),
            ty => Projection::Quant(
                &self.bytes,
                ProjQuant::from_ggml(ty)
                    .ok_or_else(|| err(format!("no projection kernel reads {}", ty.name())))?,
            ),
        })
    }
}

/// A Q8_0 matrix in the split int8 layout: the quants contiguous, one fp16
/// scale a 32-element block beside them. The same bytes as the file's
/// layout, which is not kept. See [`GdnLayerInt8`].
pub(super) struct Split {
    pub(super) q: CudaSlice<i8>,
    pub(super) s: CudaSlice<u16>,
}

/// A mixer projection whose input is the wide residual: repacked when the
/// file stores it Q8_0, and otherwise as stored.
pub(super) enum Matrix {
    Split(Split),
    Stored(Proj),
}

impl Split {
    pub(super) fn matrix(&self) -> SplitMatrix<'_> {
        SplitMatrix {
            quants: &self.q,
            scales: &self.s,
        }
    }
}

impl Matrix {
    pub(super) fn load(
        gdn: &GdnBlock,
        stream: &Arc<CudaStream>,
        bytes: &[u8],
        ty: GgmlType,
        elements: usize,
    ) -> Result<Self, Qwen4Error> {
        let stored = Cuda::upload(stream, bytes).map_err(err)?;
        Ok(if ty == GgmlType::Q8_0 {
            let (q, s) = gdn.repack_q8_0(stream, &stored, elements).map_err(err)?;
            Self::Split(Split { q, s })
        } else {
            Self::Stored(Proj {
                bytes: stored,
                ty,
                half_exponent: if ty == GgmlType::Bf16 {
                    bf16_half_exponent(bytes)
                } else {
                    0
                },
            })
        })
    }
}

/// One stream mixer's weights.
pub(super) struct MixerWeights {
    /// `[streams][hidden]` gains.
    pub(super) norm: CudaSlice<f32>,
    /// `[rank][wide]`.
    pub(super) down: Matrix,
    /// `[streams][wide]`: the injection rows, absent for the head's mixer.
    pub(super) inject: Option<Matrix>,
    /// `[wide][rank]`, as stored: what a narrow pass reads, its 256-wide
    /// input being narrower than the split GEMV's step.
    pub(super) up: Proj,
    /// `up` repacked for the tensor cores, when it is Q8_0.
    pub(super) up_split: Option<Split>,
}

impl MixerWeights {
    /// Whether everything that contracts the normalized streams contracts
    /// them in fp16 where a pass is wide enough for the tensor cores: what
    /// decides if the norm's launch writes them in fp16 alone, and with it
    /// how the residual it adds to is rounded.
    pub(super) fn reads_half(&self) -> bool {
        [Some(&self.down), self.inject.as_ref()]
            .into_iter()
            .flatten()
            .all(|m| match m {
                Matrix::Split(_) => true,
                Matrix::Stored(m) => m.half().is_some(),
            })
    }
}

pub(super) struct EngramWeights {
    pub(super) config: EngramConfig,
    pub(super) shape: EngramShape,
    pub(super) table: EngramTable,
    pub(super) key: Proj,
    pub(super) value: Proj,
    pub(super) norm_key: CudaSlice<f32>,
    pub(super) norm_query: CudaSlice<f32>,
    pub(super) norm_conv: CudaSlice<f32>,
    /// `[wide][kernel]`, oldest tap first.
    pub(super) conv: CudaSlice<f32>,
}

/// One attention layer's indexer weights.
pub(super) struct IndexerWeights {
    /// `[heads * dim][hidden]`.
    pub(super) q_proj: Proj,
    /// `[dim][hidden]`.
    pub(super) k_proj: Proj,
    pub(super) q_norm: CudaSlice<f32>,
    pub(super) k_norm: CudaSlice<f32>,
    /// At least every block key's Euclidean norm: a key is normalized to a
    /// root mean square of one and scaled by `k_norm`, then rotated.
    pub(super) key_bound: f32,
}

/// One device's Qwen4 weights.
pub struct Qwen4Model {
    pub(super) config: ModelConfig,
    pub(super) eps: f32,
    pub(super) rope_theta: f32,
    pub(super) streams: Streams,
    /// The per-head attention norms. Never read here: the attention layers'
    /// weights alias it, so it has to live as long as they do.
    pub(super) _arena: DeviceWeights,
    pub(super) token_embd: Proj,
    pub(super) lm_head: CudaSlice<u8>,
    pub(super) lm_head_format: HeadFormat,
    pub(super) head_mixer: MixerWeights,
    /// `[layer]`: the mixer before the token mixer, then the one before the
    /// feed-forward.
    pub(super) mixers: Vec<[MixerWeights; 2]>,
    pub(super) gdn: Vec<GdnLayerWeights>,
    /// A Gated DeltaNet layer's three projections repacked, when the file
    /// stores all three Q8_0; they are then resident in no other form.
    pub(super) gdn_int8: Vec<Option<GdnLayerInt8>>,
    pub(super) attention: Vec<Arc<AttentionLayerWeights>>,
    /// One an attention layer, in layer order.
    pub(super) indexers: Vec<IndexerWeights>,
    pub(super) indexer: Indexer,
    pub(super) moe: Vec<MoeLayerWeights>,
    pub(super) engram: Option<EngramWeights>,
    /// The MTP block's own weights, when it was loaded to draft with; its
    /// layer's are the last of `mixers`, `attention`, `indexers` and `moe`.
    pub(super) mtp: Option<mtp::MtpWeights>,
}

/// The table and the host experts are the HIP build's forward's.
fn refuse_hip_only(
    table: Option<&Arc<GgufFile>>,
    host_expert_layers: usize,
) -> Result<(), Qwen4Error> {
    if table.is_some() {
        return Err(err(
            "this build reads the n-gram table from the model file only",
        ));
    }
    if host_expert_layers > 0 {
        return Err(err("this build holds every routed expert on the device"));
    }
    Ok(())
}

impl Qwen4Model {
    /// [`Self::load_with_table`] for a server: with `mtp`, the MTP block is
    /// loaded too, to draft with ([`Qwen4Pass::draft`](super::pass::Qwen4Pass::draft)).
    pub fn load_serving(
        ctx: &Arc<CudaContext>,
        stream: &Arc<CudaStream>,
        file: &Arc<GgufFile>,
        placement: EngramPlacement,
        table: Option<&Arc<GgufFile>>,
        host_expert_layers: usize,
        mtp: bool,
    ) -> Result<Self, Qwen4Error> {
        refuse_hip_only(table, host_expert_layers)?;
        let mut config = ModelConfig::from_gguf(file).map_err(err)?;
        if let Some(q4) = config.get_mut::<llmcuda_model::Qwen4Config>() {
            q4.mtp_block = mtp;
        }
        Self::load_with(ctx, stream, file, config, placement)
    }

    /// Whether this build's forward takes a sequence's images: it does
    /// (`images.rs`).
    pub const SERVES_IMAGES: bool = true;

    /// Upload every tensor the trunk reads.
    ///
    /// `file` is the first shard of a `qwen4exp` GGUF. `placement` says where
    /// the n-gram table goes; see [`EngramPlacement`].
    pub fn load(
        ctx: &Arc<CudaContext>,
        stream: &Arc<CudaStream>,
        file: &Arc<GgufFile>,
        placement: EngramPlacement,
    ) -> Result<Self, Qwen4Error> {
        let config = ModelConfig::from_gguf(file).map_err(err)?;
        Self::load_with(ctx, stream, file, config, placement)
    }

    /// As [`Self::load`], with the n-gram table read from `table` in place of
    /// `file` when one is given, and the routed experts of the first
    /// `host_expert_layers` layers in host memory. This build reads the table
    /// from the model file only and holds every expert on the device, and
    /// refuses either.
    pub fn load_with_table(
        ctx: &Arc<CudaContext>,
        stream: &Arc<CudaStream>,
        file: &Arc<GgufFile>,
        placement: EngramPlacement,
        table: Option<&Arc<GgufFile>>,
        host_expert_layers: usize,
    ) -> Result<Self, Qwen4Error> {
        refuse_hip_only(table, host_expert_layers)?;
        Self::load(ctx, stream, file, placement)
    }

    /// A cache of the experts held in host memory, which this build has
    /// none of: nothing is made, whatever `slots` asks.
    pub fn cache_host_experts(
        &mut self,
        _stream: &Arc<CudaStream>,
        _slots: usize,
    ) -> Result<usize, Qwen4Error> {
        Ok(0)
    }

    /// The attention caches' format. This build holds them in binary16
    /// only, and refuses another.
    pub fn set_kv_cache(
        &mut self,
        kv: llmcuda_model::config::KvCacheTypes,
    ) -> Result<(), Qwen4Error> {
        if kv != llmcuda_model::config::KvCacheTypes::F16 {
            return Err(err(format!(
                "this build holds the attention caches in f16 only, not K {} and V {}",
                kv.k, kv.v
            )));
        }
        Ok(())
    }

    /// The model's geometry.
    pub fn config(&self) -> &ModelConfig {
        &self.config
    }

    /// The residual's geometry.
    pub fn streams(&self) -> Streams {
        self.streams
    }

    /// The sparse-attention indexer's geometry.
    pub fn indexer(&self) -> Indexer {
        self.indexer
    }

    /// The n-gram embedding's configuration and shape, for the code both
    /// forwards share.
    pub(crate) fn engram_geometry(&self) -> Option<(EngramConfig, EngramShape)> {
        self.engram.as_ref().map(|e| (e.config, e.shape))
    }

    /// Read an n-gram table held in the file's mapping
    /// ([`EngramPlacement::Mapped`]) into the OS's file cache now, where the
    /// first passes would otherwise read it from the disk a row at a time
    /// (`GgufFile::preload`). Returns the bytes read: none for a table held
    /// any other way, or a model without one.
    pub fn preload_engram(&self) -> u64 {
        let Some((file, table)) = self.mapped_engram() else {
            return 0;
        };
        file.preload(table);
        table.len() as u64
    }

    /// Keep that table in memory while the model lives (`GgufFile::lock`).
    pub fn lock_engram(&self, when: LockWhen) -> Result<(), Qwen4Error> {
        self.mapped_engram()
            .map_or(Ok(()), |(file, table)| file.lock(table, when).map_err(err))
    }

    /// The n-gram table that is read through its file's mapping, and the
    /// file.
    fn mapped_engram(&self) -> Option<(&GgufFile, &[u8])> {
        let EngramTable::Mapped(file) = &self.engram.as_ref()?.table else {
            return None;
        };
        let table = file.tensor_bytes(Role::EngramTable.suffix());
        Some((file, table.expect("checked at load")))
    }

    /// One position's gathered n-gram embedding rows, dequantized on the
    /// host, appended to `out`.
    pub(super) fn host_rows(&self, e: &EngramWeights, rows: &[u32], out: &mut Vec<f32>) {
        let row_bytes = e.shape.row_bytes();
        let table: &[u8] = match &e.table {
            EngramTable::Host(pinned) => {
                Cuda::host_slice(pinned).expect("no copy is pending on the table")
            }
            EngramTable::Mapped(file) => file
                .tensor_bytes(Role::EngramTable.suffix())
                .expect("checked at load"),
            EngramTable::Device(_) => unreachable!("device rows are gathered by a kernel"),
        };
        for &r in rows {
            let bytes = &table[r as usize * row_bytes..][..row_bytes];
            quant::append_row_iq4_nl(bytes, out).expect("whole blocks");
        }
    }
}
