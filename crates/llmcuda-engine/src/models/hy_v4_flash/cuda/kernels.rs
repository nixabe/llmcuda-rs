//! The kernels of one card, and a product by several matrices at once.

use std::collections::VecDeque;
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

use super::divided::Divided;
use super::scratch::{Acts, MAX_OUTPUTS};
use super::share::Share;
use super::{Res, err, experts_shape};
use crate::device::cuda::beside::Beside;
use crate::device::cuda::library::{self, Halves, LibraryGemm};

/// Runs of a sum on their way while the next is computed.
const AHEAD: usize = 2;

/// What a card has of a block's output.
#[derive(Clone, Copy)]
pub(super) enum Kept<'a> {
    Whole,
    /// Its part of each value, to be summed over the cards.
    Part,
    /// Its own rows whole, and of the others nothing.
    Rows(&'a Divided),
}

pub(super) struct Kernels {
    pub beside: Beside,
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
    /// A card's part of a block's output in binary16, where the cards sum it
    /// by runs.
    parts: Option<CudaSlice<u16>>,
}

impl Products {
    /// For passes of up to `rows` rows: `partial` floats of partial sums, and
    /// `dense` the shapes, rows by columns, of the Q8_0 matrices. Those of
    /// `summed` rows make a part of a block's output, if there is such.
    pub fn new(
        stream: &Arc<CudaStream>,
        partial: usize,
        rows: usize,
        dense: &[(usize, usize)],
        summed: Option<usize>,
    ) -> Res<Self> {
        let projections: Vec<_> = dense.iter().map(|&(n, k)| (n, k, 1)).collect();
        let mut library = LibraryGemm::new(stream, rows, &projections).map_err(err)?;
        let mut parts = None;
        if let (Some(library), Some(n)) = (&mut library, summed)
            && rows >= library::RUNS_FROM
        {
            let last: Vec<_> = dense.iter().copied().filter(|d| d.0 == n).collect();
            library.plan_runs(&last).map_err(err)?;
            parts = Some(Cuda::alloc_zeros(stream, rows * n).map_err(err)?);
        }
        Ok(Self {
            partial: Cuda::alloc_zeros(stream, partial.max(1)).map_err(err)?,
            library,
            parts,
        })
    }

    /// What it takes to sum a block's output by runs, if there is such.
    pub(super) fn by_runs(&mut self) -> Option<(&mut LibraryGemm, &mut CudaSlice<u16>)> {
        Some((self.library.as_mut()?, self.parts.as_mut()?))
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
            beside: Beside::new(ctx)?,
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
                    .project(
                        stream,
                        Halves::Made(half),
                        1,
                        &x.half,
                        run.to,
                        rows,
                        w.rows,
                        k,
                    )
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

    /// A block's last product, whose rows are its output, of which the card
    /// is to have `kept`. What it has.
    ///
    /// A long pass's is summed on the way, a run of rows at a time: the parts
    /// of one go to the other cards while the next is computed.
    pub fn finish<'a>(
        &self,
        rank: &Rank,
        x: &Acts,
        mut run: Run<'_>,
        products: &mut Products,
        rows: usize,
        kept: Kept<'a>,
    ) -> Res<Kept<'a>> {
        match kept {
            Kept::Rows(divided) => {
                self.multiply_divided(rank, x, run, products, divided)?;
                return Ok(kept);
            }
            Kept::Part if rows >= library::RUNS_FROM => {
                if let Some(by_runs) = products.by_runs() {
                    self.multiply_by_runs(rank, x, &mut run, by_runs, rows)?;
                    return Ok(Kept::Whole);
                }
            }
            Kept::Part | Kept::Whole => {}
        }
        self.multiply(&rank.stream, x, &mut [run], products, rows)?;
        Ok(kept)
    }

    fn multiply_by_runs(
        &self,
        rank: &Rank,
        x: &Acts,
        run: &mut Run<'_>,
        (library, parts): (&mut LibraryGemm, &mut CudaSlice<u16>),
        rows: usize,
    ) -> Res<()> {
        let (stream, comm) = (&rank.stream, &rank.comm);
        let (w, to, n) = (run.w, &mut *run.to, run.w.rows);
        let text = |e: llmcuda_cuda::comm::CommError| e.to_string();
        let mut take = |parts: &CudaSlice<u16>, some: Range<usize>| {
            let (at, len) = (some.start * n, some.len() * n);
            comm.take_run(parts, at, to, at, len).map_err(text)
        };
        let half = |some: Range<usize>, to: &mut CudaSlice<u16>| {
            let done = self.trunk.dense_half(stream, w, some, to);
            done.map_err(|e| e.to_string())
        };
        let mut sent = VecDeque::with_capacity(AHEAD);
        library
            .project_runs(
                stream,
                Halves::Made(half),
                &x.half,
                parts,
                library::runs_of(rows),
                (n, w.k),
                |parts, some| {
                    if sent.len() == AHEAD
                        && let Some(first) = sent.pop_front()
                    {
                        take(parts, first)?;
                    }
                    let done = comm.send_run(parts, some.start * n, some.len() * n);
                    sent.push_back(some);
                    done.map_err(text)
                },
            )
            .map_err(err)?;
        for some in sent {
            take(parts, some).map_err(err)?;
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
