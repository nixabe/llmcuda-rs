//! The kernels of one card, and a product by several matrices at once.

use std::ops::Range;
use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream};
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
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
use crate::device::cuda::library::{self, LibraryGemm};

pub(super) struct Kernels {
    pub trunk: TrunkKernels,
    pub attention: Hy4Kernels,
    pub experts: LowExperts,
    gemm: HgemmKernels,
    /// On the card with the last layer.
    pub head: Option<LmHeadKernels>,
}

/// What the tensor-core products of a pass need beside their operands.
pub(super) struct Products {
    /// Partial sums.
    partial: CudaSlice<f32>,
    /// `None` where no pass is wide enough for it.
    library: Option<LibraryGemm>,
}

impl Products {
    /// For passes of up to `rows` rows: `partial` floats of partial sums, and
    /// `dense` the shapes, rows by columns, of the Q8_0 matrices.
    pub fn new(
        stream: &Arc<CudaStream>,
        partial: usize,
        rows: usize,
        dense: &[(usize, usize)],
    ) -> Res<Self> {
        let projections: Vec<_> = dense.iter().map(|&(n, k)| (n, k, 1)).collect();
        Ok(Self {
            partial: Cuda::alloc_zeros(stream, partial.max(1)).map_err(err)?,
            library: LibraryGemm::new(stream, rows, &projections).map_err(err)?,
        })
    }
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
    /// one after another, for a wider one: by the library if it is wide.
    pub fn multiply(
        &self,
        stream: &Arc<CudaStream>,
        x: &Acts,
        runs: &mut [Run<'_>],
        products: &mut Products,
        rows: usize,
    ) -> Res<()> {
        if rows <= GEMV_MAX_ROWS {
            let done = self.trunk.gemv(stream, Input::Rows(&x.full), runs, rows);
            return done.map_err(err);
        }
        for run in runs {
            if let Some(library) = &mut products.library
                && rows >= library::MIN_ROWS
            {
                let (w, k) = (run.w, run.w.k);
                let half = |some: Range<usize>, to: &mut CudaSlice<u16>| {
                    let done = self.trunk.dense_half(stream, w, some, to);
                    done.map_err(|e| e.to_string())
                };
                library
                    .project(stream, half, 1, &x.half, run.to, rows, w.rows, k)
                    .map_err(err)?;
                continue;
            }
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
                    Some(&mut products.partial),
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
        products: &mut Products,
        (n, k): (usize, usize),
        rows: usize,
    ) -> Res<()> {
        match *w {
            Floats::Brain {
                ref bytes,
                exponent,
            } if rows > GEMV_MAX_ROWS => {
                let weight = HalfWeight::Bf16 { bytes, exponent };
                let partial = Some(&mut products.partial);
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
