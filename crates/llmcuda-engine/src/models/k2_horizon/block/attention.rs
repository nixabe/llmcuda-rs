//! The attention block.

use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaSlice, CudaStream};
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_cuda::kernels::attention::{AttentionKernels, AttnDecodeScratch, STEP_SLOTS};
use llmcuda_cuda::kernels::k2::K2Kernels;
use llmcuda_cuda::kernels::k2_gemm::K2DenseTarget;
use llmcuda_cuda::kernels::k2_rope::K2Rope;
use llmcuda_cuda::kernels::layer_ops::LayerOpsKernels;
use llmcuda_cuda::kernels::moe::ExpertQuant;
use llmcuda_gguf::GgufFile;
use llmcuda_model::{Directory, K2Config, ModelConfig, Role};

use super::projection::{Projection, vector};
use crate::models::qwen35moe::block::attention::{
    AttentionBlockError, AttnScratch, KvCache, RopeSource,
};
use crate::models::qwen35moe::block::moe::MoeBlockError;

pub(crate) struct K2AttentionWeights {
    pub(super) layer: u32,
    pub(super) norm: CudaSlice<f32>,
    pub(super) q: Projection,
    k: Projection,
    v: Projection,
    pub(super) gate: Projection,
    pub(super) out: Projection,
    pub(super) router: Option<(Projection, CudaSlice<f32>)>,
}

impl K2AttentionWeights {
    pub(crate) fn upload(
        stream: &Arc<CudaStream>,
        file: &GgufFile,
        d: &Directory<'_>,
        c: &ModelConfig,
        layer: u32,
    ) -> Result<Self, MoeBlockError> {
        let k = c.get::<K2Config>().copied().expect("K2 config");
        let p = |r| Projection::upload(stream, file, d, r, layer);
        let router = if layer >= k.leading_dense_layers {
            Some((
                p(Role::AttnValueRouter)?,
                vector(
                    stream,
                    file,
                    d,
                    Role::AttnValueBias,
                    layer,
                    k.value_experts as usize,
                )?,
            ))
        } else {
            None
        };
        Ok(Self {
            layer,
            norm: vector(
                stream,
                file,
                d,
                Role::InputNorm,
                layer,
                c.hidden_size as usize,
            )?,
            q: p(Role::AttnQ)?,
            k: p(Role::AttnK)?,
            v: p(if router.is_some() {
                Role::AttnValueExps
            } else {
                Role::AttnV
            })?,
            gate: p(Role::AttnGate)?,
            out: p(Role::AttnOut)?,
            router,
        })
    }
    pub(crate) fn bytes(&self) -> usize {
        self.norm.len() * 4
            + [&self.q, &self.k, &self.v, &self.gate, &self.out]
                .iter()
                .map(|p| p.bytes.len())
                .sum::<usize>()
            + self
                .router
                .as_ref()
                .map_or(0, |(p, b)| p.bytes.len() + b.len() * 4)
    }
}

pub(crate) struct K2AttentionKernels {
    pub ops: Arc<K2Kernels>,
    pub attention: AttentionKernels,
    pub(super) add: LayerOpsKernels,
}

impl K2AttentionKernels {
    pub(crate) fn new(
        ctx: &Arc<CudaContext>,
        c: &ModelConfig,
    ) -> Result<Self, AttentionBlockError> {
        Ok(Self {
            ops: Arc::new(K2Kernels::new(ctx)?),
            attention: AttentionKernels::with_kv_formats(
                ctx,
                c.attention.q_heads as usize,
                c.attention.kv_heads as usize,
                c.attention.head_dim as usize,
                crate::models::qwen35moe::block::attention::kv_formats(c),
            )?,
            add: LayerOpsKernels::new(ctx)?,
        })
    }
}

pub(crate) struct K2AttentionBlock {
    pub kernels: Arc<K2AttentionKernels>,
    pub weights: Arc<K2AttentionWeights>,
    pub(super) config: ModelConfig,
    pub(super) tokens: usize,
    pub(super) eps: f32,
    theta: f32,
}

impl K2AttentionBlock {
    pub(crate) fn new(
        kernels: Arc<K2AttentionKernels>,
        weights: Arc<K2AttentionWeights>,
        config: &ModelConfig,
        tokens: usize,
        eps: f32,
        theta: f32,
    ) -> Self {
        Self {
            kernels,
            weights,
            config: config.clone(),
            tokens,
            eps,
            theta,
        }
    }
    pub(super) fn projections(
        &self,
        stream: &Arc<CudaStream>,
        sc: &mut AttnScratch,
        x: &CudaSlice<f32>,
    ) -> Result<(), AttentionBlockError> {
        let c = &self.config;
        let k = c.get::<K2Config>().copied().unwrap();
        let ops = &self.kernels.ops;
        let w = &self.weights;
        ops.norm(
            stream,
            x,
            &w.norm,
            &mut sc.normed,
            c.hidden_size as usize,
            k.norm_groups as usize,
            self.eps,
        )?;
        let vs = sc.k2.as_mut().expect("K2 scratch allocated at startup");
        let prepared = vs.gemm.prepare(
            stream,
            &sc.normed,
            c.hidden_size as usize,
            [&w.q, &w.k, &w.gate, &w.v]
                .iter()
                .any(|p| p.quant == Some(ExpertQuant::Q4K))
                || w.router
                    .as_ref()
                    .is_some_and(|(p, _)| p.quant == Some(ExpertQuant::Q4K)),
        )?;
        let quant = w.q.quant;
        if let Some(q) = quant
            && [&w.k, &w.gate].iter().all(|p| p.quant == quant)
            && [&w.q, &w.k, &w.gate].iter().all(|p| p.experts == 1)
        {
            vs.gemm.project_prepared_dense_group(
                stream,
                q,
                prepared,
                &mut [
                    K2DenseTarget {
                        w: &w.q.bytes,
                        out: &mut sc.query,
                        rows: w.q.rows,
                    },
                    K2DenseTarget {
                        w: &w.gate.bytes,
                        out: &mut sc.gate,
                        rows: w.gate.rows,
                    },
                    K2DenseTarget {
                        w: &w.k.bytes,
                        out: &mut sc.key,
                        rows: w.k.rows,
                    },
                ],
                c.hidden_size as usize,
            )?;
        } else {
            w.q.prefill_prepared(
                ops,
                stream,
                &sc.normed,
                &vs.ids,
                &mut sc.query,
                &mut vs.gemm,
                prepared,
            )?;
            w.k.prefill_prepared(
                ops,
                stream,
                &sc.normed,
                &vs.ids,
                &mut sc.key,
                &mut vs.gemm,
                prepared,
            )?;
            w.gate.prefill_prepared(
                ops,
                stream,
                &sc.normed,
                &vs.ids,
                &mut sc.gate,
                &mut vs.gemm,
                prepared,
            )?;
        }
        if let Some((router, bias)) = &w.router {
            router.prefill_prepared(
                ops,
                stream,
                &sc.normed,
                &vs.ids,
                &mut vs.logits,
                &mut vs.gemm,
                prepared,
            )?;
            ops.route(
                stream,
                &vs.logits,
                bias,
                &mut vs.ids,
                &mut vs.weights,
                k.values_per_token as usize,
                k.route_scale(),
            )?;
            {
                ops.dispatch_gemm(stream, &vs.ids, &mut vs.dispatch)?;
                vs.gemm.project_prepared(
                    stream,
                    &w.v.bytes,
                    w.v.quant.unwrap(),
                    prepared,
                    &mut vs.projections,
                    w.v.inner,
                    w.v.rows,
                    w.v.experts,
                    Some(&vs.dispatch),
                    false,
                )?;
            }
            ops.values(
                stream,
                &vs.projections,
                &vs.weights,
                &mut sc.value,
                w.v.rows,
                k.values_per_token as usize,
            )?;
        } else {
            w.v.prefill_prepared(
                ops,
                stream,
                &sc.normed,
                &vs.ids,
                &mut sc.value,
                &mut vs.gemm,
                prepared,
            )?;
        }
        Ok(())
    }
    fn finish(
        &self,
        stream: &Arc<CudaStream>,
        sc: &mut AttnScratch,
        x: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
    ) -> Result<(), AttentionBlockError> {
        let ops = &self.kernels.ops;
        ops.gate(stream, &sc.pregate, &sc.gate, &mut sc.gated)?;
        let vs = sc.k2.as_mut().unwrap();
        self.weights.out.prefill(
            ops,
            stream,
            &sc.gated,
            &vs.ids,
            &mut sc.projected,
            &mut vs.gemm,
        )?;
        self.kernels
            .add
            .add(stream, &sc.projected, x, out, out.len())?;
        Ok(())
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward(
        &self,
        stream: &Arc<CudaStream>,
        sc: &mut AttnScratch,
        x: &CudaSlice<f32>,
        cache: &mut KvCache,
        offset: usize,
        position: &CudaSlice<i32>,
        rope: RopeSource<'_>,
        out: &mut CudaSlice<f32>,
    ) -> Result<(), AttentionBlockError> {
        if offset + self.tokens > cache.max_seq() {
            return Err(AttentionBlockError::CacheExhausted {
                position: offset,
                tokens: self.tokens,
                max_seq: cache.max_seq(),
            });
        }
        self.projections(stream, sc, x)?;
        let RopeSource::Scalar(rope) = rope else {
            return Err(AttentionBlockError::BufferShape {
                what: "K2 text rotary position",
                expected: 1,
                actual: 3,
            });
        };
        if self.weights.layer == 0 {
            if rope.len() != 1 {
                return Err(AttentionBlockError::BufferShape {
                    what: "K2 rotary position",
                    expected: 1,
                    actual: rope.len(),
                });
            }
            let pointer = Cuda::address(rope, stream).raw();
            // SAFETY: the checked scalar remains live on this pass's stream.
            unsafe {
                sc.k2.as_mut().unwrap().rotary.prepare_raw(
                    stream,
                    &[pointer],
                    self.tokens,
                    0,
                    self.theta,
                )?;
            }
        }
        self.attend(
            stream,
            &sc.query,
            &sc.key,
            &sc.value,
            &mut sc.query_roped,
            &mut sc.key_roped,
            &mut sc.pregate,
            &mut sc.decode[0],
            cache,
            self.tokens,
            offset,
            position,
            &sc.k2.as_ref().unwrap().rotary,
            0,
        )?;
        self.finish(stream, sc, x, out)
    }
    #[allow(clippy::too_many_arguments)]
    fn attend(
        &self,
        stream: &Arc<CudaStream>,
        q: &CudaSlice<f32>,
        key: &CudaSlice<f32>,
        value: &CudaSlice<f32>,
        qr: &mut CudaSlice<f32>,
        kr: &mut CudaSlice<f32>,
        result: &mut CudaSlice<f32>,
        decode: &mut AttnDecodeScratch,
        cache: &mut KvCache,
        t: usize,
        offset: usize,
        position: &CudaSlice<i32>,
        rotary: &K2Rope,
        rotary_offset: usize,
    ) -> Result<(), AttentionBlockError> {
        let c = &self.config;
        let a = &self.kernels.attention;
        rotary.apply(stream, q, qr, c.attention.q_heads as usize, rotary_offset)?;
        rotary.apply(
            stream,
            key,
            kr,
            c.attention.kv_heads as usize,
            rotary_offset,
        )?;
        a.append_kv(
            stream,
            kr,
            value,
            &mut cache.k,
            &mut cache.v,
            t,
            cache.max_seq,
            position,
        )?;
        a.forward_k2(
            stream,
            decode,
            qr,
            &cache.k,
            &cache.v,
            result,
            t,
            cache.max_seq,
            offset + t,
            position,
        )?;
        Ok(())
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn batch(
        &self,
        stream: &Arc<CudaStream>,
        sc: &mut AttnScratch,
        x: &CudaSlice<f32>,
        caches: &mut [&mut KvCache],
        chunk: usize,
        offsets: &[usize],
        positions: &[&CudaSlice<i32>],
        rope: &[&CudaSlice<i32>],
        out: &mut CudaSlice<f32>,
    ) -> Result<(), AttentionBlockError> {
        let n = caches.len();
        if n * chunk != self.tokens
            || offsets.len() != n
            || positions.len() != n
            || rope.len() != n
            || chunk == 0
        {
            return Err(AttentionBlockError::BufferShape {
                what: "K2 batch geometry",
                expected: self.tokens,
                actual: n * chunk,
            });
        }
        for (cache, &offset) in caches.iter().zip(offsets) {
            if offset + chunk > cache.max_seq() {
                return Err(AttentionBlockError::CacheExhausted {
                    position: offset,
                    tokens: chunk,
                    max_seq: cache.max_seq(),
                });
            }
        }
        self.projections(stream, sc, x)?;
        let qdim = (self.config.attention.q_heads * self.config.attention.head_dim) as usize;
        let vdim = (self.config.attention.kv_heads * self.config.attention.head_dim) as usize;
        if self.weights.layer == 0 {
            for (batch, positions) in rope.chunks(STEP_SLOTS).enumerate() {
                let mut pointers = [0u64; STEP_SLOTS];
                for (i, position) in positions.iter().enumerate() {
                    if position.len() != 1 {
                        return Err(AttentionBlockError::BufferShape {
                            what: "K2 rotary position",
                            expected: 1,
                            actual: position.len(),
                        });
                    }
                    pointers[i] = Cuda::address(position, stream).raw();
                }
                // SAFETY: checked scalar slots are live through this launch.
                unsafe {
                    sc.k2.as_mut().unwrap().rotary.prepare_raw(
                        stream,
                        &pointers[..positions.len()],
                        chunk,
                        batch * STEP_SLOTS * chunk,
                        self.theta,
                    )?;
                }
            }
        }
        if chunk == 1 && n <= STEP_SLOTS {
            let a = &self.kernels.attention;
            let (mut ap, mut kc, mut vc) =
                ([0u64; STEP_SLOTS], [0u64; STEP_SLOTS], [0u64; STEP_SLOTS]);
            for i in 0..n {
                if positions[i].len() != 1 || rope[i].len() != 1 {
                    return Err(AttentionBlockError::BufferShape {
                        what: "K2 batch positions",
                        expected: 1,
                        actual: positions[i].len().max(rope[i].len()),
                    });
                }
                ap[i] = Cuda::address(positions[i], stream).raw();
                kc[i] = Cuda::address(&caches[i].k, stream).raw();
                vc[i] = Cuda::address(&caches[i].v, stream).raw();
            }
            // SAFETY: checked cache capacity and distinct sequence caches are
            // borrowed exclusively above; the slots are live for this launch.
            unsafe {
                sc.k2.as_ref().unwrap().rotary.append_raw(
                    stream,
                    &sc.query,
                    &mut sc.query_roped,
                    &sc.key,
                    &mut sc.key_roped,
                    &sc.value,
                    &ap[..n],
                    &kc[..n],
                    &vc[..n],
                    self.config.attention.q_heads as usize,
                    self.config.attention.kv_heads as usize,
                )
            }?;
            let mma = a.k2_decode_mma_wpo(offsets[0] + 1).filter(|wpo| {
                offsets
                    .iter()
                    .all(|o| a.k2_decode_mma_wpo(o + 1) == Some(*wpo))
            });
            if let Some(wpo) = mma
                && n > 1
            {
                // SAFETY: checked independent cache slots and fixed batch scratch
                // remain live through the launch, just as for scalar attention.
                unsafe {
                    a.decode_batch_k2_mma_raw(
                        stream,
                        sc.k2.as_mut().unwrap().batch_decode.as_mut().unwrap(),
                        &sc.query_roped,
                        &mut sc.pregate,
                        &ap[..n],
                        &kc[..n],
                        &vc[..n],
                        wpo,
                    )
                }?;
            } else if offsets.iter().all(|o| a.k2_batch_uses_warp(o + 1)) {
                // SAFETY: the same checked slots, with one independent window
                // per sequence; scratch was allocated for this physical width.
                unsafe {
                    a.decode_batch_k2_raw(
                        stream,
                        sc.k2.as_mut().unwrap().batch_decode.as_mut().unwrap(),
                        &sc.query_roped,
                        &mut sc.pregate,
                        &ap[..n],
                        &kc[..n],
                        &vc[..n],
                    )
                }?;
            } else {
                for i in 0..n {
                    // SAFETY: sequence slices are disjoint and inside the
                    // validated physical activation buffers.
                    let q = unsafe {
                        crate::device::cuda::viewslice::subslice(
                            stream,
                            &sc.query_roped,
                            i * qdim,
                            qdim,
                        )
                    };
                    let mut y = unsafe {
                        crate::device::cuda::viewslice::subslice(
                            stream,
                            &sc.pregate,
                            i * qdim,
                            qdim,
                        )
                    };
                    a.forward_k2(
                        stream,
                        &mut sc.decode[0],
                        &q,
                        &caches[i].k,
                        &caches[i].v,
                        &mut y,
                        1,
                        caches[i].max_seq,
                        offsets[i] + 1,
                        positions[i],
                    )?;
                }
            }
            return self.finish(stream, sc, x, out);
        }
        for i in 0..n {
            // SAFETY: all flattened buffers are shape-sized, and i < sequences.
            let q = unsafe {
                crate::device::cuda::viewslice::subslice(
                    stream,
                    &sc.query,
                    i * chunk * qdim,
                    chunk * qdim,
                )
            };
            let key = unsafe {
                crate::device::cuda::viewslice::subslice(
                    stream,
                    &sc.key,
                    i * chunk * vdim,
                    chunk * vdim,
                )
            };
            let v = unsafe {
                crate::device::cuda::viewslice::subslice(
                    stream,
                    &sc.value,
                    i * chunk * vdim,
                    chunk * vdim,
                )
            };
            let mut qr = unsafe {
                crate::device::cuda::viewslice::subslice(
                    stream,
                    &sc.query_roped,
                    i * chunk * qdim,
                    chunk * qdim,
                )
            };
            let mut kr = unsafe {
                crate::device::cuda::viewslice::subslice(
                    stream,
                    &sc.key_roped,
                    i * chunk * vdim,
                    chunk * vdim,
                )
            };
            let mut y = unsafe {
                crate::device::cuda::viewslice::subslice(
                    stream,
                    &sc.pregate,
                    i * chunk * qdim,
                    chunk * qdim,
                )
            };
            self.attend(
                stream,
                &q,
                &key,
                &v,
                &mut qr,
                &mut kr,
                &mut y,
                &mut sc.decode[0],
                caches[i],
                chunk,
                offsets[i],
                positions[i],
                &sc.k2.as_ref().unwrap().rotary,
                i * chunk,
            )?;
        }
        self.finish(stream, sc, x, out)
    }
}
