//! What one card does of an image's encode ([`super::encode`]).

use core::ops::Range;
use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream};
use half::f16;
use llmcuda_backend::{Backend, DType, DeviceAddress, Element, Gemm, GemmOperand, GemmSpec};
use llmcuda_cuda::Cuda;
use llmcuda_cuda::kernels::pixtral::SWIGLU_UNIT;
use llmcuda_model::PixtralConfig;

use super::super::{Res, err};
use super::weights::Matrix;
use super::{Parts, Place, Side};
use crate::cache::buffer::Buffer;

/// Plans kept before they are all made again: more shapes than a server's
/// images settle on.
const PLANS: usize = 1024;

/// One contraction's shape: `C[n][m] = B[n][k] A[m][k]^T`, `A` the weights of
/// a projection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct Product {
    m: usize,
    n: usize,
    k: usize,
    into: Into,
}

/// What becomes of a contraction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Into {
    Half,
    Full,
    /// Added in fp32 to what is there.
    Sum,
    /// The same, of a `B` in units of [`SWIGLU_UNIT`].
    SumOfUnits,
}

/// The two steps of a block.
#[derive(Debug, Clone, Copy)]
pub(super) enum Step {
    Attend,
    FeedForward,
}

impl Step {
    /// What the input of its last product is in units of.
    pub(super) fn unit(self) -> f32 {
        match self {
            Self::Attend => 1.0,
            Self::FeedForward => SWIGLU_UNIT,
        }
    }
}

/// A step's last product, `[rows][k]` at `from` with the weights at `w`.
#[derive(Clone, Copy)]
pub(super) struct Last {
    w: DeviceAddress,
    from: DeviceAddress,
    k: usize,
}

/// An image on its way.
#[derive(Clone, Copy)]
pub(super) struct Work<'a> {
    pub(super) cfg: &'a PixtralConfig,
    pub(super) parts: &'a Parts,
    /// Its patches, and the width of their grid.
    pub(super) n: usize,
    pub(super) grid_w: usize,
}

/// The address `at` elements into a buffer.
fn at<T: Element>(stream: &Arc<CudaStream>, of: &CudaSlice<T>, at: usize) -> DeviceAddress {
    Cuda::address(of, stream).element::<T>(at)
}

impl Side {
    /// One contraction, planned the first time its shape comes.
    fn gemm(
        &mut self,
        shape: Product,
        a: DeviceAddress,
        b: DeviceAddress,
        c: DeviceAddress,
    ) -> Res<()> {
        if !self.plans.contains_key(&shape) {
            if self.plans.len() >= PLANS {
                self.plans.clear();
            }
            let operand = |transpose, leading_dim| GemmOperand {
                dtype: DType::F16,
                transpose,
                leading_dim,
            };
            let spec = GemmSpec {
                m: shape.m,
                n: shape.n,
                k: shape.k,
                a: operand(true, shape.k),
                b: operand(false, shape.k),
                c_dtype: match shape.into {
                    Into::Half => DType::F16,
                    Into::Full | Into::Sum | Into::SumOfUnits => DType::F32,
                },
                c_leading_dim: shape.m,
                alpha: match shape.into {
                    Into::SumOfUnits => SWIGLU_UNIT,
                    _ => 1.0,
                },
                beta: match shape.into {
                    Into::Sum | Into::SumOfUnits => 1.0,
                    _ => 0.0,
                },
            };
            let plan = Cuda::gemm_plan(&self.library, &spec).map_err(err)?;
            self.plans.insert(shape, plan);
        }
        let plan = &self.plans[&shape];
        // SAFETY: the callers' operands lie in the parts and the weights
        // that were laid out for these shapes and no smaller, and stay there
        // until the stream has run what it is given: the scratch and the
        // tower outlive the encode, which waits for every card's stream, and
        // so does whoever clears up after one that failed.
        unsafe { Cuda::gemm(&mut self.library, plan, &self.stream, a, b, c) }.map_err(err)
    }

    /// `pixels` in binary16 to the residual stream.
    pub(super) fn enter(&mut self, work: &Work<'_>, place: &Place<'_>, pixels: &[f16]) -> Res<()> {
        let (stream, parts) = (&Arc::clone(&self.stream), work.parts);
        let (h, n) = (work.cfg.hidden_size as usize, work.n);
        let mut held = place.scratch.get(stream, &parts.pixels);
        let mut embedded = place.scratch.get(stream, &parts.embedded);
        let mut x = place.scratch.get(stream, &parts.x);
        Cuda::copy_from_host(stream, pixels, &mut held, 0).map_err(err)?;
        let whole = Product {
            m: h,
            n,
            k: pixels.len() / n,
            into: Into::Full,
        };
        let patch = at(stream, &self.weights.entry.patch, 0);
        self.gemm(whole, patch, at(stream, &held, 0), at(stream, &embedded, 0))?;
        let (w, eps) = (&self.weights.entry.pre_norm, work.cfg.norm_eps);
        (self.kernels).norm(
            stream,
            &mut embedded,
            None,
            w,
            None,
            Some(&mut x),
            n,
            h,
            eps,
        )?;
        Ok(())
    }

    /// The norm `w` of the residual stream, for what reads it next; to which
    /// first goes the sum of the step before, if one is left, in units of
    /// `unit`.
    fn norm(
        &self,
        work: &Work<'_>,
        place: &Place<'_>,
        w: &CudaSlice<f32>,
        unit: Option<f32>,
    ) -> Res<()> {
        let (stream, parts) = (&self.stream, work.parts);
        let mut x = place.scratch.get(stream, &parts.x);
        let mut normed = place.scratch.get(stream, &parts.normed);
        let summed = place.scratch.get(stream, &parts.summed);
        let sum = unit.map(|unit| (&*summed, unit));
        let (h, n, eps) = (work.cfg.hidden_size as usize, work.n, work.cfg.norm_eps);
        (self.kernels).norm(stream, &mut x, sum, w, Some(&mut normed), None, n, h, eps)?;
        Ok(())
    }

    /// The matrix `m` of block `l` in binary16, where it is: `slot` of the
    /// two there is room for, or where it is held.
    fn halved(
        &self,
        work: &Work<'_>,
        place: &Place<'_>,
        l: usize,
        m: Matrix,
        slot: usize,
    ) -> Res<DeviceAddress> {
        let (stream, parts) = (&self.stream, work.parts);
        let bytes = match &self.weights.blocks[l].held {
            Buffer::Device(held) => at(stream, held, m.at),
            host => {
                let mut staged = place.scratch.get(stream, &parts.staged);
                host.restore(stream, m.at, &mut staged, m.at, m.bytes)
                    .map_err(err)?;
                at(stream, &staged, m.at)
            }
        };
        if !m.q8 {
            return Ok(bytes);
        }
        // SAFETY: the matrix's bytes in the block's memory, which outlives
        // the launch.
        let held = unsafe { Cuda::borrow_address::<u8>(stream, bytes, m.bytes) };
        let mut half = place.scratch.get(stream, &parts.halves[slot]);
        (self.kernels).q8_half(stream, &held, &mut half, m.rows * m.k)?;
        Ok(at(stream, &half, 0))
    }

    /// `step` of block `l` up to its last product.
    pub(super) fn make(
        &mut self,
        work: &Work<'_>,
        place: &Place<'_>,
        step: Step,
        l: usize,
        unit: Option<f32>,
    ) -> Res<Last> {
        self.norm(
            work,
            place,
            &self.weights.blocks[l].norms[step as usize],
            unit,
        )?;
        match step {
            Step::Attend => self.attend(work, place, l),
            Step::FeedForward => self.feed_forward(work, place, l),
        }
    }

    /// The heads' outputs, of this card's heads.
    fn attend(&mut self, work: &Work<'_>, place: &Place<'_>, l: usize) -> Res<Last> {
        let (stream, parts) = (&Arc::clone(&self.stream), work.parts);
        let [qkv_w, out_w, ..] = self.weights.matrices;
        let (n, own) = (work.n, out_w.k);
        let normed = place.scratch.get(stream, &parts.normed);
        let mut qkv = place.scratch.get(stream, &parts.qkv);
        let mut mixed = place.scratch.get(stream, &parts.mixed);
        let w = self.halved(work, place, l, qkv_w, 0)?;
        let fused = Product {
            m: qkv_w.rows,
            n,
            k: qkv_w.k,
            into: Into::Half,
        };
        self.gemm(fused, w, at(stream, &normed, 0), at(stream, &qkv, 0))?;
        let theta = work.cfg.rope_theta;
        (self.kernels).rope(stream, &mut qkv, n, own, work.grid_w, theta)?;
        self.attention
            .lay_out(stream, &mut self.whole, &[n])
            .map_err(err)?;
        self.attention
            .run(&self.vision, stream, &mut self.whole, &qkv, &mut mixed)
            .map_err(err)?;
        Ok(Last {
            w: self.halved(work, place, l, out_w, 1)?,
            from: at(stream, &mixed, 0),
            k: own,
        })
    }

    /// `silu(gate(normed)) * up(normed)`, of this card's columns.
    ///
    /// All rows in one product, whose output is binary16: a wide one is what
    /// the library is fast at.
    fn feed_forward(&mut self, work: &Work<'_>, place: &Place<'_>, l: usize) -> Res<Last> {
        let (stream, parts) = (&Arc::clone(&self.stream), work.parts);
        let [.., both_w, down_w] = self.weights.matrices;
        let (n, f) = (work.n, down_w.k);
        let normed = place.scratch.get(stream, &parts.normed);
        let gated = place.scratch.get(stream, &parts.gated);
        let mut inner = place.scratch.get(stream, &parts.inner);
        let w = self.halved(work, place, l, both_w, 0)?;
        let both = Product {
            m: both_w.rows,
            n,
            k: both_w.k,
            into: Into::Half,
        };
        self.gemm(both, w, at(stream, &normed, 0), at(stream, &gated, 0))?;
        self.kernels.swiglu(stream, &gated, &mut inner, n, f)?;
        Ok(Last {
            w: self.halved(work, place, l, down_w, 1)?,
            from: at(stream, &inner, 0),
            k: f,
        })
    }

    /// `last` of `step`, added to the residual stream: for one card.
    pub(super) fn add(
        &mut self,
        work: &Work<'_>,
        place: &Place<'_>,
        step: Step,
        last: Last,
    ) -> Res<()> {
        let x = place.scratch.get(&self.stream, &work.parts.x);
        let to = at(&self.stream, &x, 0);
        let whole = Product {
            m: work.cfg.hidden_size as usize,
            n: work.n,
            k: last.k,
            into: match step {
                Step::Attend => Into::Sum,
                Step::FeedForward => Into::SumOfUnits,
            },
        };
        self.gemm(whole, last.w, last.from, to)
    }

    /// `last` for the rows of each of `runs`, on their way to the other card.
    pub(super) fn send(
        &mut self,
        work: &Work<'_>,
        place: &Place<'_>,
        last: Last,
        runs: &[Range<usize>],
    ) -> Res<()> {
        let comm = place.comm.ok_or_else(|| err("a card by itself"))?;
        let made = place.scratch.get(&self.stream, &work.parts.made);
        let h = work.cfg.hidden_size as usize;
        for run in runs {
            let some = Product {
                m: h,
                n: run.len(),
                k: last.k,
                into: Into::Half,
            };
            let from = last.from.element::<f16>(run.start * last.k);
            let to = at(&self.stream, &made, run.start * h);
            self.gemm(some, last.w, from, to)?;
            comm.send_run(&made, run.start * h, run.len() * h)
                .map_err(err)?;
        }
        Ok(())
    }

    /// The sum of both cards' parts of `runs`.
    pub(super) fn take(
        &mut self,
        work: &Work<'_>,
        place: &Place<'_>,
        runs: &[Range<usize>],
    ) -> Res<()> {
        let comm = place.comm.ok_or_else(|| err("a card by itself"))?;
        let made = place.scratch.get(&self.stream, &work.parts.made);
        let mut summed = place.scratch.get(&self.stream, &work.parts.summed);
        let h = work.cfg.hidden_size as usize;
        for run in runs {
            let from = run.start * h;
            comm.take_run(&made, from, &mut summed, from, run.len() * h)
                .map_err(err)?;
        }
        Ok(())
    }

    /// The merger's and the adapter's rows on the host; or the residual
    /// stream as it is, if that is `tapped`.
    pub(super) fn leave(
        &mut self,
        work: &Work<'_>,
        place: &Place<'_>,
        unit: Option<f32>,
        tapped: bool,
    ) -> Res<Vec<f32>> {
        let (stream, parts) = (&Arc::clone(&self.stream), work.parts);
        let (h, p) = (
            work.cfg.hidden_size as usize,
            work.cfg.projection_dim as usize,
        );
        let exit = self.weights.exit.as_ref();
        let exit = exit.ok_or_else(|| err("the tower's end is on another card"))?;
        let (merger, up, down) = (
            at(stream, &exit.merger, 0),
            at(stream, &exit.up, 0),
            at(stream, &exit.down, 0),
        );
        self.norm(work, place, &exit.input_norm, unit)?;
        if tapped {
            let x = place.scratch.get(stream, &parts.x);
            let mut host = vec![0.0; work.n * h];
            Cuda::copy_to_host(stream, &x, 0, &mut host).map_err(err)?;
            return Ok(host);
        }
        let normed = at(stream, &place.scratch.get(stream, &parts.normed), 0);
        let merged = at(stream, &place.scratch.get(stream, &parts.merged), 0);
        let mut adapted = place.scratch.get(stream, &parts.adapted);
        let out = place.scratch.get(stream, &parts.out);
        let n = work.n / 4;
        let product = |m, k, into| Product { m, n, k, into };
        self.gemm(product(h, 4 * h, Into::Half), merger, normed, merged)?;
        let to = at(stream, &adapted, 0);
        self.gemm(product(p, h, Into::Half), up, merged, to)?;
        (self.vision)
            .gelu(stream, &mut adapted, n * p)
            .map_err(err)?;
        let (from, to) = (at(stream, &adapted, 0), at(stream, &out, 0));
        self.gemm(product(p, p, Into::Full), down, from, to)?;
        let mut host = vec![0.0; n * p];
        Cuda::copy_to_host(stream, &out, 0, &mut host).map_err(err)?;
        Ok(host)
    }
}
