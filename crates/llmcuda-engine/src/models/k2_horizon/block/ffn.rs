//! The feed-forward block.

use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaSlice, CudaStream};
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_cuda::kernels::k2::{K2Dispatch, K2Kernels};
use llmcuda_cuda::kernels::k2_gemm::K2Gemm;
use llmcuda_cuda::kernels::layer_ops::LayerOpsKernels;
use llmcuda_cuda::kernels::moe::{ExpertQuant, MoeGeometry};
use llmcuda_gguf::GgufFile;
use llmcuda_model::{Directory, K2Config, ModelConfig, Role};

use super::projection::{Projection, vector};
use crate::models::qwen35moe::block::moe::MoeBlockError;

/// Resident K2 FFN tensors for one dense or MoE layer.
pub struct K2FfnWeights {
    pub(super) layer: u32,
    pub(super) norm: CudaSlice<f32>,
    pub(super) gate: Projection,
    pub(super) up: Projection,
    down: Projection,
    pub(super) router: Option<(Projection, CudaSlice<f32>)>,
    shared: Option<(Projection, Projection, Projection)>,
}

impl K2FfnWeights {
    pub fn upload(
        stream: &Arc<CudaStream>,
        file: &GgufFile,
        d: &Directory<'_>,
        c: &ModelConfig,
        layer: u32,
    ) -> Result<Self, MoeBlockError> {
        let p = |r| Projection::upload(stream, file, d, r, layer);
        let routed = c.ffn_for_layer(layer).moe().is_some();
        let (gate, up, down, router, shared) = if routed {
            let m = c.moe().unwrap();
            (
                p(Role::MoeGateExps)?,
                p(Role::MoeUpExps)?,
                p(Role::MoeDownExps)?,
                Some((
                    p(Role::MoeRouter)?,
                    vector(
                        stream,
                        file,
                        d,
                        Role::MoeRouterBias,
                        layer,
                        m.num_experts as usize,
                    )?,
                )),
                Some((
                    p(Role::MoeSharedGate)?,
                    p(Role::MoeSharedUp)?,
                    p(Role::MoeSharedDown)?,
                )),
            )
        } else {
            (
                p(Role::FfnGate)?,
                p(Role::FfnUp)?,
                p(Role::FfnDown)?,
                None,
                None,
            )
        };
        Ok(Self {
            layer,
            norm: vector(
                stream,
                file,
                d,
                Role::K2FfnNorm,
                layer,
                c.hidden_size as usize,
            )?,
            gate,
            up,
            down,
            router,
            shared,
        })
    }
    pub fn layer(&self) -> u32 {
        self.layer
    }
    pub fn bytes(&self) -> usize {
        self.norm.len() * 4
            + [&self.gate, &self.up, &self.down]
                .iter()
                .map(|p| p.bytes.len())
                .sum::<usize>()
            + self
                .router
                .as_ref()
                .map_or(0, |(p, b)| p.bytes.len() + b.len() * 4)
            + self
                .shared
                .as_ref()
                .map_or(0, |(g, u, d)| g.bytes.len() + u.bytes.len() + d.bytes.len())
    }
}

/// Fixed scratch and device routing for the mixed K2 feed-forward layers.
pub(super) struct K2FfnGemmScratch {
    pub(super) dispatch: K2Dispatch,
    pub(super) gemm: K2Gemm,
    dense_gemm: K2Gemm,
    pub(super) gate: CudaSlice<f32>,
    pub(super) up: CudaSlice<f32>,
    partial: CudaSlice<f32>,
    shared_gate: CudaSlice<f32>,
    shared_up: CudaSlice<f32>,
    shared_inter: CudaSlice<f32>,
}

pub struct K2FfnBlock {
    pub(super) ops: K2Kernels,
    geometry: MoeGeometry,
    pub(super) ids: CudaSlice<i32>,
    pub(super) weights: CudaSlice<f32>,
    pub(super) gemm: K2FfnGemmScratch,
    pub(super) layer_ops: LayerOpsKernels,
    pub(super) config: ModelConfig,
    pub(super) eps: f32,
    pub(super) normed: CudaSlice<f32>,
    pub(super) logits: CudaSlice<f32>,
    shared: CudaSlice<f32>,
    dense_gate: CudaSlice<f32>,
    dense_up: CudaSlice<f32>,
    dense_inter: CudaSlice<f32>,
}

impl K2FfnBlock {
    pub fn new(
        ctx: &Arc<CudaContext>,
        stream: &Arc<CudaStream>,
        c: &ModelConfig,
        g: MoeGeometry,
        eps: f32,
    ) -> Result<Self, MoeBlockError> {
        let dense = c.get::<K2Config>().unwrap().dense_intermediate as usize;
        Ok(Self {
            ops: K2Kernels::new(ctx)?,
            geometry: g,
            ids: Cuda::alloc_zeros::<i32>(stream, g.max_tokens * g.experts_per_token)?,
            weights: Cuda::alloc_zeros::<f32>(stream, g.max_tokens * g.experts_per_token)?,
            gemm: K2FfnGemmScratch {
                dispatch: K2Dispatch::new_gemm(
                    stream,
                    g.max_tokens,
                    g.experts_per_token,
                    g.num_experts,
                )?,
                gemm: K2Gemm::new_with_activation_bits(
                    ctx,
                    stream,
                    g.max_tokens,
                    g.experts_per_token,
                    g.num_experts,
                    (g.num_experts * g.hidden * g.intermediate).max(g.hidden * dense),
                    g.hidden.max(g.intermediate),
                    g.hidden.max(g.intermediate),
                    16,
                )?,
                dense_gemm: K2Gemm::new_with_activation_bits(
                    ctx,
                    stream,
                    g.max_tokens,
                    1,
                    1,
                    g.hidden * dense,
                    g.hidden.max(dense),
                    g.hidden.max(dense),
                    16,
                )?,
                gate: Cuda::alloc_zeros::<f32>(
                    stream,
                    g.max_tokens * g.experts_per_token * g.intermediate,
                )?,
                up: Cuda::alloc_zeros::<f32>(
                    stream,
                    g.max_tokens * g.experts_per_token * g.intermediate,
                )?,
                shared_gate: Cuda::alloc_zeros::<f32>(stream, g.max_tokens * g.intermediate)?,
                shared_up: Cuda::alloc_zeros::<f32>(stream, g.max_tokens * g.intermediate)?,
                shared_inter: Cuda::alloc_zeros::<f32>(stream, g.max_tokens * g.intermediate)?,
                partial: Cuda::alloc_zeros::<f32>(
                    stream,
                    g.max_tokens * g.experts_per_token * g.hidden,
                )?,
            },
            layer_ops: LayerOpsKernels::new(ctx)?,
            config: c.clone(),
            eps,
            normed: Cuda::alloc_zeros::<f32>(stream, g.max_tokens * g.hidden)?,
            logits: Cuda::alloc_zeros::<f32>(stream, g.max_tokens * g.num_experts)?,
            shared: Cuda::alloc_zeros::<f32>(stream, g.max_tokens * g.hidden)?,
            dense_gate: Cuda::alloc_zeros::<f32>(stream, g.max_tokens * dense)?,
            dense_up: Cuda::alloc_zeros::<f32>(stream, g.max_tokens * dense)?,
            dense_inter: Cuda::alloc_zeros::<f32>(stream, g.max_tokens * dense)?,
        })
    }
    pub fn geometry(&self) -> MoeGeometry {
        self.geometry
    }
    pub fn normed(&self) -> &CudaSlice<f32> {
        &self.normed
    }
    pub fn publish_tokens(
        &mut self,
        stream: &Arc<CudaStream>,
        tokens: usize,
    ) -> Result<(), MoeBlockError> {
        let _ = stream;
        if tokens > self.geometry.max_tokens {
            return Err(MoeBlockError::FfnKindMismatch {
                block: "K2 token capacity",
                weights: "too many tokens",
            });
        }
        Ok(())
    }
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &mut self,
        stream: &Arc<CudaStream>,
        w: &K2FfnWeights,
        x: &CudaSlice<f32>,
        tokens: usize,
        ffn: &mut CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
    ) -> Result<(), MoeBlockError> {
        let c = &self.config;
        let k = c.get::<K2Config>().copied().unwrap();
        let g = self.geometry;
        if tokens != g.max_tokens {
            return Err(MoeBlockError::FfnKindMismatch {
                block: "fixed K2 token shape",
                weights: "different token shape",
            });
        }
        self.ops.norm(
            stream,
            x,
            &w.norm,
            &mut self.normed,
            c.hidden_size as usize,
            k.norm_groups as usize,
            self.eps,
        )?;
        if let Some((router, bias)) = &w.router {
            router.forward(
                &self.ops,
                stream,
                &self.normed,
                &self.ids,
                &mut self.logits,
                1,
                false,
            )?;
            let (ids, weights) = (&mut self.ids, &mut self.weights);
            self.ops.route(
                stream,
                &self.logits,
                bias,
                ids,
                weights,
                g.experts_per_token,
                k.route_scale(),
            )?;
            let (sg, su, sd) = w.shared.as_ref().unwrap();
            let sc = &mut self.gemm;
            self.ops
                .dispatch_gemm(stream, &self.ids, &mut sc.dispatch)?;
            // The routed and shared gate/up projections share one
            // quantization of the normed input.
            let prepared = sc.gemm.prepare(
                stream,
                &self.normed,
                g.hidden,
                [w.gate.quant, w.up.quant, sg.quant, su.quant].contains(&Some(ExpertQuant::Q4K)),
            )?;
            sc.gemm.project_prepared(
                stream,
                &w.gate.bytes,
                w.gate.quant.unwrap(),
                prepared,
                &mut sc.gate,
                g.hidden,
                g.intermediate,
                g.num_experts,
                Some(&sc.dispatch),
                false,
            )?;
            sc.gemm.project_prepared(
                stream,
                &w.up.bytes,
                w.up.quant.unwrap(),
                prepared,
                &mut sc.up,
                g.hidden,
                g.intermediate,
                g.num_experts,
                Some(&sc.dispatch),
                false,
            )?;
            sg.prefill_prepared(
                &self.ops,
                stream,
                &self.normed,
                &self.ids,
                &mut sc.shared_gate,
                &mut sc.gemm,
                prepared,
            )?;
            su.prefill_prepared(
                &self.ops,
                stream,
                &self.normed,
                &self.ids,
                &mut sc.shared_up,
                &mut sc.gemm,
                prepared,
            )?;
            let prepared = sc.gemm.prepare_swiglu(
                stream,
                &sc.gate,
                &sc.up,
                g.intermediate,
                w.down.quant == Some(ExpertQuant::Q4K),
            )?;
            sc.gemm.project_prepared(
                stream,
                &w.down.bytes,
                w.down.quant.unwrap(),
                prepared,
                &mut sc.partial,
                g.intermediate,
                g.hidden,
                g.num_experts,
                Some(&sc.dispatch),
                true,
            )?;
            sd.prefill_swiglu(
                &self.ops,
                &self.layer_ops,
                stream,
                &sc.shared_gate,
                &sc.shared_up,
                &mut sc.shared_inter,
                &self.ids,
                &mut self.shared,
                &mut sc.dense_gemm,
            )?;
            // Routed plus shared, then the residual: one pass over the
            // outputs instead of a combine and two adds.
            self.ops.combine_residual(
                stream,
                &sc.partial,
                &self.weights,
                &self.shared,
                x,
                ffn,
                out,
                g.hidden,
                g.experts_per_token,
            )?;
        } else {
            let prepared = self.gemm.dense_gemm.prepare(
                stream,
                &self.normed,
                g.hidden,
                w.gate.quant == Some(ExpertQuant::Q4K) || w.up.quant == Some(ExpertQuant::Q4K),
            )?;
            w.gate.prefill_prepared(
                &self.ops,
                stream,
                &self.normed,
                &self.ids,
                &mut self.dense_gate,
                &mut self.gemm.dense_gemm,
                prepared,
            )?;
            w.up.prefill_prepared(
                &self.ops,
                stream,
                &self.normed,
                &self.ids,
                &mut self.dense_up,
                &mut self.gemm.dense_gemm,
                prepared,
            )?;
            w.down.prefill_swiglu(
                &self.ops,
                &self.layer_ops,
                stream,
                &self.dense_gate,
                &self.dense_up,
                &mut self.dense_inter,
                &self.ids,
                ffn,
                &mut self.gemm.dense_gemm,
            )?;
            self.layer_ops.add(stream, x, ffn, out, out.len())?;
        }
        Ok(())
    }
}
