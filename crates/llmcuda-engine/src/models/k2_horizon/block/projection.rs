//! One projection, dense or an expert mixture.

use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream};
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_cuda::kernels::attention::{AttnDecodeScratch, STEP_SLOTS};
use llmcuda_cuda::kernels::k2::{K2Dispatch, K2Kernels};
use llmcuda_cuda::kernels::k2_gemm::{K2Gemm, K2Prepared};
use llmcuda_cuda::kernels::k2_rope::K2Rope;
use llmcuda_cuda::kernels::layer_ops::LayerOpsKernels;
use llmcuda_cuda::kernels::moe::{ExpertQuant, to_device_layout};
use llmcuda_gguf::{GgmlType, GgufFile};
use llmcuda_model::{Directory, K2Config, ModelConfig, Role};

use crate::models::qwen35moe::block::attention::AttentionBlockError;
use crate::models::qwen35moe::block::moe::{MoeBlockError, dense_tensor, quantized_tensor};

/// Copy `host` to a device buffer allocated outside the stream-ordered pool,
/// run `f` on it, and free it before returning.
///
/// Every quantized projection is uploaded in GGUF layout and repacked into a
/// new, wider record. Taking that transient copy from the same pool as the
/// resident weights left a hole behind each one that the next, larger record
/// could not reuse, and that `cuMemPoolTrimTo` cannot hand back because each
/// hole shares a chunk with live weights: on Q6_K the pool held 34.81 GiB to
/// serve 32.00 GiB. `cuMemAlloc` memory returns to the driver on free, so the
/// pool only ever holds what stays resident.
fn with_unpooled_upload<T>(
    stream: &Arc<CudaStream>,
    host: &[u8],
    f: impl FnOnce(&CudaSlice<u8>) -> Result<T, MoeBlockError>,
) -> Result<T, MoeBlockError> {
    use cudarc::driver::result::{free_sync, malloc_sync};
    Cuda::stream_device(stream).bind_to_thread()?;
    // SAFETY: a fresh allocation of exactly `host.len()` bytes, every one of
    // which the copy below writes before anything reads it.
    let ptr = unsafe { malloc_sync(host.len().max(1)) }?;
    // SAFETY: `ptr` holds `host.len()` bytes, and `leak` below takes it back
    // before the slice's drop could release it into the pool.
    let mut source = unsafe { stream.upgrade_device_ptr::<u8>(ptr, host.len()) };
    let result = Cuda::copy_from_host(stream, host, &mut source, 0)
        .map_err(MoeBlockError::from)
        .and_then(|()| f(&source));
    // `f` enqueues reads of `source`; they must finish before it is freed.
    let synced = Cuda::synchronize(stream);
    let ptr = source.leak();
    // SAFETY: allocated by `malloc_sync` above, no longer referenced by any
    // pending work after the synchronize.
    unsafe { free_sync(ptr) }?;
    synced?;
    result
}

/// A projection with its own format; Q6_K uses the MoE padded device layout.
pub struct Projection {
    pub(super) bytes: CudaSlice<u8>,
    pub(super) quant: Option<ExpertQuant>,
    pub(super) inner: usize,
    pub(super) rows: usize,
    pub(super) experts: usize,
}

impl Projection {
    pub(super) fn upload(
        stream: &Arc<CudaStream>,
        file: &GgufFile,
        directory: &Directory<'_>,
        role: Role,
        layer: u32,
    ) -> Result<Self, MoeBlockError> {
        let entry = directory
            .find(role, Some(layer))
            .ok_or(MoeBlockError::MissingTensor { role, layer })?;
        let dims = &entry.info.dims;
        let inner = dims[0] as usize;
        let rows = dims[1] as usize;
        let experts = dims.get(2).copied().unwrap_or(1) as usize;
        let elems = inner * rows * experts;
        let (bytes, quant) = if entry.info.ggml_type == GgmlType::F32 {
            let src = file.tensor_bytes(&entry.spec.name).ok_or_else(|| {
                MoeBlockError::UnreadableTensor {
                    name: entry.spec.name.clone(),
                }
            })?;
            (Cuda::upload(stream, src)?, None)
        } else {
            let (src, q) = quantized_tensor(file, directory, role, layer, elems)?;
            let host = to_device_layout(q, src);
            let packed = with_unpooled_upload(stream, &host, |source| {
                Ok(K2Gemm::repack(
                    Cuda::stream_device(stream),
                    stream,
                    source,
                    q,
                    inner,
                    rows,
                    experts,
                )?)
            })?;
            (packed, Some(q))
        };
        Ok(Self {
            bytes,
            quant,
            inner,
            rows,
            experts,
        })
    }
    pub(super) fn prefill(
        &self,
        ops: &K2Kernels,
        stream: &Arc<CudaStream>,
        x: &CudaSlice<f32>,
        ids: &CudaSlice<i32>,
        out: &mut CudaSlice<f32>,
        gemm: &mut K2Gemm,
    ) -> Result<(), MoeBlockError> {
        if let Some(q) = self.quant {
            gemm.project(
                stream,
                &self.bytes,
                q,
                x,
                out,
                self.inner,
                self.rows,
                self.experts,
                None,
                false,
            )?;
        } else {
            self.forward(ops, stream, x, ids, out, 1, false)?;
        }
        Ok(())
    }
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prefill_prepared(
        &self,
        ops: &K2Kernels,
        stream: &Arc<CudaStream>,
        x: &CudaSlice<f32>,
        ids: &CudaSlice<i32>,
        out: &mut CudaSlice<f32>,
        gemm: &mut K2Gemm,
        prepared: K2Prepared,
    ) -> Result<(), MoeBlockError> {
        if let Some(q) = self.quant {
            gemm.project_prepared(
                stream,
                &self.bytes,
                q,
                prepared,
                out,
                self.inner,
                self.rows,
                self.experts,
                None,
                false,
            )?;
        } else {
            self.forward(ops, stream, x, ids, out, 1, false)?;
        }
        Ok(())
    }
    /// `prefill` of `silu(gate) * up`. Quantized weights quantize the product
    /// straight from `gate` and `up`, bit for bit as after a separate SwiGLU;
    /// F32 weights materialize it in `inter`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prefill_swiglu(
        &self,
        ops: &K2Kernels,
        layer_ops: &LayerOpsKernels,
        stream: &Arc<CudaStream>,
        gate: &CudaSlice<f32>,
        up: &CudaSlice<f32>,
        inter: &mut CudaSlice<f32>,
        ids: &CudaSlice<i32>,
        out: &mut CudaSlice<f32>,
        gemm: &mut K2Gemm,
    ) -> Result<(), MoeBlockError> {
        if let Some(q) = self.quant {
            let prepared =
                gemm.prepare_swiglu(stream, gate, up, self.inner, q == ExpertQuant::Q4K)?;
            gemm.project_prepared(
                stream,
                &self.bytes,
                q,
                prepared,
                out,
                self.inner,
                self.rows,
                self.experts,
                None,
                false,
            )?;
        } else {
            layer_ops.swiglu(stream, gate, up, inter, gate.len())?;
            self.forward(ops, stream, inter, ids, out, 1, false)?;
        }
        Ok(())
    }
    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward(
        &self,
        ops: &K2Kernels,
        stream: &Arc<CudaStream>,
        x: &CudaSlice<f32>,
        ids: &CudaSlice<i32>,
        out: &mut CudaSlice<f32>,
        topk: usize,
        routed: bool,
    ) -> Result<(), MoeBlockError> {
        ops.project(
            stream,
            &self.bytes,
            self.quant,
            x,
            ids,
            out,
            self.inner,
            self.rows,
            self.experts,
            topk,
            routed,
        )?;
        Ok(())
    }
}

pub(super) fn vector(
    stream: &Arc<CudaStream>,
    file: &GgufFile,
    d: &Directory<'_>,
    role: Role,
    layer: u32,
    n: usize,
) -> Result<CudaSlice<f32>, MoeBlockError> {
    let (v, _) = dense_tensor(file, d, role, layer, n)?;
    Ok(Cuda::upload(stream, &v)?)
}

pub(crate) struct K2ValueScratch {
    pub(super) rotary: K2Rope,
    pub(super) dispatch: K2Dispatch,
    pub(super) batch_decode: Option<AttnDecodeScratch>,
    pub(super) gemm: K2Gemm,
    pub(super) logits: CudaSlice<f32>,
    pub(super) ids: CudaSlice<i32>,
    pub(super) weights: CudaSlice<f32>,
    pub(super) projections: CudaSlice<f32>,
}

impl K2ValueScratch {
    pub(crate) fn new(
        stream: &Arc<CudaStream>,
        c: &ModelConfig,
        t: usize,
    ) -> Result<Self, AttentionBlockError> {
        let k = c.get::<K2Config>().copied().expect("K2 config");
        let top = k.values_per_token as usize;
        let rows = (c.attention.kv_heads * c.attention.head_dim) as usize;
        Ok(Self {
            rotary: K2Rope::with_kv_formats(
                Cuda::stream_device(stream),
                stream,
                t,
                c.attention.head_dim as usize,
                c.attention.rope_dim as usize,
                crate::models::qwen35moe::block::attention::kv_formats(c),
            )?,
            dispatch: K2Dispatch::new_gemm(stream, t, top, k.value_experts as usize)?,
            batch_decode: if t <= STEP_SLOTS {
                Some(AttnDecodeScratch::new_batch(
                    stream,
                    c.attention.q_heads as usize,
                    c.attention.head_dim as usize,
                    t,
                )?)
            } else {
                None
            },
            gemm: K2Gemm::new(
                Cuda::stream_device(stream),
                stream,
                t,
                top,
                k.value_experts as usize,
                (k.value_experts as usize * c.hidden_size as usize * rows).max(
                    c.hidden_size as usize
                        * c.attention.q_heads as usize
                        * c.attention.head_dim as usize,
                ),
                (c.hidden_size as usize)
                    .max(c.attention.q_heads as usize * c.attention.head_dim as usize),
                (c.hidden_size as usize)
                    .max(c.attention.q_heads as usize * c.attention.head_dim as usize),
            )?,
            logits: Cuda::alloc_zeros::<f32>(stream, t * k.value_experts as usize)?,
            ids: Cuda::alloc_zeros::<i32>(stream, t * top)?,
            weights: Cuda::alloc_zeros::<f32>(stream, t * top)?,
            projections: Cuda::alloc_zeros::<f32>(stream, t * top * rows)?,
        })
    }
}
