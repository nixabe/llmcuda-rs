//! The kernels of one card, and a product by several matrices at once.

use std::collections::VecDeque;
use std::ops::Range;
use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream};
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_cuda::comm::{RUNS_AHEAD, Rank};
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

/// A second stream of the card, for a product that nothing on the first
/// needs yet: the two run side by side.
pub(super) struct Beside {
    pub stream: Arc<CudaStream>,
    forked: <Cuda as Backend>::Event,
    joined: <Cuda as Backend>::Event,
    pub which: usize,
    turns: (Vec<usize>, usize, usize),
}

impl Beside {
    fn new(ctx: &Arc<cudarc::driver::CudaContext>) -> Res<Self> {
        let event = || Cuda::new_event(ctx, llmcuda_backend::EventKind::Marker).map_err(err);
        Ok(Self {
            stream: ctx.new_stream().map_err(err)?,
            forked: event()?,
            joined: event()?,
            which: 3,
            turns: (
                std::env::var("LLMCUDA_BESIDE").map_or(vec![3], |v| {
                    v.split(',').map(|v| v.parse().unwrap()).collect()
                }),
                std::env::var("LLMCUDA_BESIDE_EVERY").map_or(1, |v| v.parse().unwrap()),
                0,
            ),
        })
    }

    pub fn pass(&mut self) {
        let (list, every, n) = &mut self.turns;
        self.which = list[(*n / *every) % list.len()];
        *n += 1;
    }

    /// What is given to the second stream next comes after what `stream`
    /// has been given so far.
    pub fn fork(&self, stream: &Arc<CudaStream>) -> Res<()> {
        Cuda::record_event(&self.forked, stream).map_err(err)?;
        Cuda::wait_event(&self.stream, &self.forked).map_err(err)
    }

    pub fn done(&self) -> Res<()> {
        Cuda::record_event(&self.joined, &self.stream).map_err(err)
    }

    /// What `stream` is given next comes after what the second has.
    pub fn join(&self, stream: &Arc<CudaStream>) -> Res<()> {
        Cuda::wait_event(stream, &self.joined).map_err(err)
    }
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

    /// The product of a wide pass that is this card's part of a block's
    /// output, and its sum over the cards: a run of rows at a time, whose
    /// parts are on their way while the next is computed. `None` if the pass
    /// or the team is not for it, with nothing done.
    pub fn multiply_summed(
        &self,
        rank: &Rank,
        x: &Acts,
        run: &mut Run<'_>,
        products: &mut Products,
        rows: usize,
    ) -> Res<Option<()>> {
        let (Some(library), Some(parts)) = (&mut products.library, &mut products.parts) else {
            return Ok(None);
        };
        if rows < library::RUNS_FROM {
            return Ok(None);
        }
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
        let mut sent = VecDeque::with_capacity(RUNS_AHEAD as usize);
        library
            .project_runs(stream, half, &x.half, parts, rows, (n, w.k), |parts, some| {
                if sent.len() == RUNS_AHEAD as usize
                    && let Some(first) = sent.pop_front()
                {
                    take(parts, first)?;
                }
                let done = comm.send_run(parts, some.start * n, some.len() * n);
                sent.push_back(some);
                done.map_err(text)
            })
            .map_err(err)?;
        for some in sent {
            take(parts, some).map_err(err)?;
        }
        Ok(Some(()))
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

pub(super) static MARKS: std::sync::Mutex<Vec<(&'static str, <Cuda as Backend>::Event)>> = std::sync::Mutex::new(Vec::new());
pub(super) static ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
pub(super) fn mark(name: &'static str, stream: &Arc<CudaStream>) {
    if !ON.load(std::sync::atomic::Ordering::Relaxed) || stream.context().ordinal() != 0 { return; }
    let e = Cuda::new_event(stream.context(), llmcuda_backend::EventKind::Timing).unwrap();
    Cuda::record_event(&e, stream).unwrap();
    MARKS.lock().unwrap().push((name, e));
}
pub(super) fn show(stream: &Arc<CudaStream>) {
    let mut m = MARKS.lock().unwrap();
    if m.is_empty() || stream.context().ordinal() != 0 { return; }
    stream.context().synchronize().unwrap();
    let mut line = String::new();
    for (n, e) in m.iter() { line += &format!("{n} {:.1}  ", 1e3 * Cuda::elapsed_ms(&m[0].1, e).unwrap()); }
    eprintln!("MARKS {line}");
    m.clear();
}
