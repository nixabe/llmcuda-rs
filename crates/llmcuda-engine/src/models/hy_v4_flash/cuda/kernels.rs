//! The kernels of one card, and a product by several matrices at once.

use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream};
use llmcuda_cuda::comm::Rank;
use llmcuda_cuda::kernels::hgemm::{HalfWeight, HgemmKernels};
use llmcuda_cuda::kernels::hy4::Hy4Kernels;
use llmcuda_cuda::kernels::hy4_trunk::{Floats, GEMV_MAX_ROWS, Input, Run, TrunkKernels};
use llmcuda_cuda::kernels::lm_head::{LmHeadGeometry, LmHeadKernels};
use llmcuda_cuda::kernels::moe_low::{LowActivation, LowExperts, LowFormats};
use llmcuda_model::{Hy4Config, ModelConfig};

use super::scratch::{Acts, MAX_OUTPUTS};
use super::share::Share;
use super::{Res, err, experts_shape};

pub(super) struct Kernels {
    pub trunk: TrunkKernels,
    pub attention: Hy4Kernels,
    pub experts: LowExperts,
    gemm: HgemmKernels,
    /// On the card with the last layer.
    pub head: Option<LmHeadKernels>,
}

impl Kernels {
    /// `formats` are those of the card's routed layers.
    pub fn new(
        rank: &Rank,
        config: &ModelConfig,
        hy: &Hy4Config,
        share: &Share,
        formats: &[LowFormats],
    ) -> Res<Self> {
        let (ctx, stream) = (&rank.device, &rank.stream);
        let trunk = match share.is_partial() {
            true => TrunkKernels::joined(ctx, &rank.comm),
            false => TrunkKernels::new(ctx),
        };
        let activation = LowActivation::SwigluClamp {
            limit: hy.expert_clamp(),
        };
        let shape = experts_shape(config, hy, share)?;
        let geometry = LmHeadGeometry {
            hidden: config.hidden_size as usize,
            vocab: share.vocab(config.vocab_size as usize).len(),
            max_tokens: MAX_OUTPUTS,
        };
        let last = share.layers.end == config.num_layers as usize;
        Ok(Self {
            trunk: trunk.map_err(err)?,
            attention: Hy4Kernels::new(ctx).map_err(err)?,
            experts: LowExperts::new(ctx, stream, shape, activation, formats).map_err(err)?,
            gemm: HgemmKernels::new(ctx).map_err(err)?,
            head: match last {
                true => Some(LmHeadKernels::new(ctx, geometry).map_err(err)?),
                false => None,
            },
        })
    }

    /// Floats [`Self::multiply`] wants for passes of up to `rows` rows by
    /// matrices of these shapes, rows by columns.
    pub fn partial_sums(&self, rows: usize, shapes: &[(usize, usize)]) -> usize {
        let of = |&(n, k): &(usize, usize)| self.gemm.workspace_elems(rows, n, k);
        shapes.iter().map(of).max().unwrap_or(0)
    }

    /// The products of a pass's `x` by every matrix of `runs`: on the GEMV,
    /// all in one launch, for a pass of a few rows, and on the tensor cores,
    /// a launch each, for a wider one.
    pub fn multiply(
        &self,
        stream: &Arc<CudaStream>,
        x: &Acts,
        runs: &mut [Run<'_>],
        partial: &mut CudaSlice<f32>,
        rows: usize,
    ) -> Res<()> {
        if rows <= GEMV_MAX_ROWS {
            let done = self.trunk.gemv(stream, Input::Rows(&x.full), runs, rows);
            return done.map_err(err);
        }
        for run in runs {
            let weight = HalfWeight::Q8_0 {
                q: &run.w.quants,
                scales: &run.w.scales,
            };
            self.gemm
                .gemm(
                    stream,
                    weight,
                    &x.half,
                    run.to,
                    Some(partial),
                    rows,
                    run.w.rows,
                    run.w.k,
                    run.stride,
                    false,
                )
                .map_err(err)?;
        }
        Ok(())
    }

    /// `to[row] = w x[row]` of a matrix of floats, `n` by `k`: on the GEMV
    /// for a pass of a few rows, and for one in fp32; on the tensor cores for
    /// a wider pass by one in bf16, whose values binary16 has.
    #[allow(clippy::too_many_arguments)]
    pub fn multiply_floats(
        &self,
        stream: &Arc<CudaStream>,
        w: &Floats,
        x: &Acts,
        to: &mut CudaSlice<f32>,
        partial: &mut CudaSlice<f32>,
        (n, k): (usize, usize),
        rows: usize,
    ) -> Res<()> {
        match *w {
            Floats::Brain {
                ref bytes,
                exponent,
            } if rows > GEMV_MAX_ROWS => {
                let weight = HalfWeight::Bf16 { bytes, exponent };
                let partial = Some(partial);
                self.gemm
                    .gemm(stream, weight, &x.half, to, partial, rows, n, k, n, false)
                    .map_err(err)
            }
            _ => {
                let done = self.trunk.gemv_float(stream, w, &x.full, to, n, k, rows);
                done.map_err(err)
            }
        }
    }
}
