//! An image through the tower.

use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream};
use half::f16;
use llmcuda_backend::{Backend, DType, DeviceAddress, Element, Gemm, GemmOperand, GemmSpec};
use llmcuda_cuda::Cuda;
use llmcuda_cuda::kernels::muse::MuseKernels;
use llmcuda_cuda::kernels::pixtral::SWIGLU_UNIT;
use llmcuda_kernels::vision::PreprocessedImage;

use super::super::scratch::Scratch;
use super::super::{Res, err};
use super::weights::Matrix;
use super::{NemoVision, RUN, Workspace};
use crate::cache::buffer::Buffer;

/// Plans kept before they are all made again: more shapes than a server's
/// images settle on.
const PLANS: usize = 1024;

/// One contraction's shape: `C[n][m] = A B`, `A` transposed or not.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct Product {
    m: usize,
    n: usize,
    k: usize,
    /// `A` as the weights of a projection or a head's keys are held.
    turned: bool,
    lda: usize,
    ldb: usize,
    ldc: usize,
    /// The sum in fp32 and added to what `C` holds, or in binary16.
    into: Into,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Into {
    Half,
    /// Scaled by what a head's scores are.
    Scores,
    Full,
    /// Added to what is there.
    Sum,
    /// The same, of a `B` in units of [`SWIGLU_UNIT`].
    SumOfUnits,
}

impl Product {
    /// `C[n][m] = B[n][k] W[m][k]^T`.
    fn projection(m: usize, n: usize, k: usize, into: Into) -> Self {
        Self {
            m,
            n,
            k,
            turned: true,
            lda: k,
            ldb: k,
            ldc: m,
            into,
        }
    }
}

/// The address `at` elements into a buffer.
fn at<T: Element>(stream: &Arc<CudaStream>, of: &CudaSlice<T>, at: usize) -> DeviceAddress {
    Cuda::address(of, stream).element::<T>(at)
}

impl NemoVision {
    /// The rows of `image`, `[cells][projection]` in raster order, worked
    /// out in `scratch`.
    pub(in crate::models::nemochonk::cuda) fn encode(
        &mut self,
        stream: &Arc<CudaStream>,
        rows: &MuseKernels,
        scratch: &Scratch,
        image: &PreprocessedImage,
    ) -> Res<Vec<f32>> {
        self.run(stream, rows, scratch, image, None)
    }

    /// [`Self::encode`] in memory of its own, and with `blocks` the residual
    /// stream after that many of them, `[patches][hidden]` in raster order:
    /// what a test holds to the reference.
    #[doc(hidden)]
    pub fn encode_in(
        &mut self,
        stream: &Arc<CudaStream>,
        rows: &MuseKernels,
        scratch: &Workspace,
        image: &PreprocessedImage,
        blocks: Option<usize>,
    ) -> Res<Vec<f32>> {
        self.run(stream, rows, &scratch.0, image, blocks)
    }

    fn run(
        &mut self,
        stream: &Arc<CudaStream>,
        norms: &MuseKernels,
        scratch: &Scratch,
        image: &PreprocessedImage,
        blocks: Option<usize>,
    ) -> Res<Vec<f32>> {
        let cfg = self.cfg;
        let (h, d) = (cfg.hidden_size as usize, cfg.head_dim() as usize);
        let (elems, eps) = (cfg.patch_elems() as usize, cfg.norm_eps);
        let (gw, gh) = (image.grid_w as usize, image.grid_h as usize);
        let n = gw * gh;
        if n == 0 || gw % 2 + gh % 2 != 0 || image.patches.len() != n * elems {
            return Err(err(format!("an image of {gw} x {gh} patches")));
        }
        if n > self.parts.patches || scratch.bytes() < self.scratch_bytes {
            return Err(err(format!(
                "{n} patches in a tower for {}",
                self.parts.patches
            )));
        }
        // The raster index of each device row.
        let order = move |row: usize| {
            let (cell, across) = (row / 4, gw / 2);
            let (y, x) = (2 * (cell / across), 2 * (cell % across));
            (y + row / 2 % 2) * gw + x + row % 2
        };
        self.staged.clear();
        for row in 0..n {
            let patch = &image.patches[order(row) * elems..][..elems];
            let half = patch.iter().map(|&v| f16::from_f32(v).to_bits());
            self.staged.extend(half);
        }
        let mut pixels = scratch.get(stream, &self.parts.pixels);
        Cuda::copy_from_host(stream, &self.staged, &mut pixels, 0).map_err(err)?;

        let mut x = scratch.get(stream, &self.parts.x);
        let mut normed = scratch.get(stream, &self.parts.normed);
        let embedded = scratch.get(stream, &self.parts.embedded);
        let patch = at(stream, &self.weights.ends.patch, 0);
        let whole = Product::projection(h, n, elems, Into::Full);
        self.gemm(
            stream,
            whole,
            patch,
            at(stream, &pixels, 0),
            at(stream, &embedded, 0),
        )?;
        let pre = &self.weights.ends.pre_norm;
        norms.norm(stream, &embedded, pre, None, Some(&mut x), n, h, eps)?;

        for l in 0..blocks.unwrap_or(self.weights.blocks.len()) {
            let w = &self.weights.blocks[l].norms[0];
            norms.norm(stream, &x, w, Some(&mut normed), None, n, h, eps)?;
            self.attention(stream, scratch, l, n, gw, d)?;
            let w = &self.weights.blocks[l].norms[1];
            norms.norm(stream, &x, w, Some(&mut normed), None, n, h, eps)?;
            self.feed_forward(stream, scratch, l, n)?;
        }
        if blocks.is_some() {
            let mut host = vec![0.0; n * h];
            Cuda::copy_to_host(stream, &x, 0, &mut host).map_err(err)?;
            let mut raster = vec![0.0; n * h];
            for (row, values) in host.chunks_exact(h).enumerate() {
                raster[order(row) * h..][..h].copy_from_slice(values);
            }
            return Ok(raster);
        }
        let w = &self.weights.ends.input_norm;
        norms.norm(stream, &x, w, Some(&mut normed), None, n, h, eps)?;
        self.adapt(stream, scratch, n / 4)
    }

    /// One contraction, planned the first time its shape comes.
    fn gemm(
        &mut self,
        stream: &Arc<CudaStream>,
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
                a: operand(shape.turned, shape.lda),
                b: operand(false, shape.ldb),
                c_dtype: match shape.into {
                    Into::Half | Into::Scores => DType::F16,
                    Into::Full | Into::Sum | Into::SumOfUnits => DType::F32,
                },
                c_leading_dim: shape.ldc,
                alpha: match shape.into {
                    Into::Scores => 1.0 / (shape.k as f32).sqrt(),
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
        // tower outlive the call, whose last step waits for the stream.
        unsafe { Cuda::gemm(&mut self.library, plan, stream, a, b, c) }.map_err(err)
    }

    /// The matrix `m` of block `l` in binary16, where it is: `slot` of the
    /// two there is room for, or where it is held.
    fn halved(
        &self,
        stream: &Arc<CudaStream>,
        scratch: &Scratch,
        l: usize,
        m: Matrix,
        slot: usize,
    ) -> Res<DeviceAddress> {
        let bytes = match &self.weights.blocks[l].held {
            Buffer::Device(held) => at(stream, held, m.at),
            host => {
                let mut staged = scratch.get(stream, &self.parts.staged);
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
        let mut half = scratch.get(stream, &self.parts.halves[slot]);
        self.kernels
            .q8_half(stream, &held, &mut half, m.rows * m.k)?;
        Ok(at(stream, &half, 0))
    }

    /// `x += attention(normed)` of block `l`.
    fn attention(
        &mut self,
        stream: &Arc<CudaStream>,
        scratch: &Scratch,
        l: usize,
        n: usize,
        grid_w: usize,
        d: usize,
    ) -> Res<()> {
        let [qkv_w, out_w, ..] = self.weights.matrices;
        let (h, stride) = (qkv_w.k, qkv_w.rows);
        let normed = at(stream, &scratch.get(stream, &self.parts.normed), 0);
        let mut qkv = scratch.get(stream, &self.parts.qkv);
        let w = self.halved(stream, scratch, l, qkv_w, 0)?;
        let to = at(stream, &qkv, 0);
        let fused = Product::projection(stride, n, h, Into::Half);
        self.gemm(stream, fused, w, normed, to)?;
        self.kernels
            .rope(stream, &mut qkv, n, h, grid_w, self.cfg.rope_theta)?;

        let mixed = scratch.get(stream, &self.parts.mixed);
        let mut scores = scratch.get(stream, &self.parts.scores);
        // A head's rows are keys turned and queries, then values and
        // probabilities, each where it lies among the others'.
        let score = Product {
            m: n,
            n,
            k: d,
            turned: true,
            lda: stride,
            ldb: stride,
            ldc: n,
            into: Into::Scores,
        };
        let mix = Product {
            m: d,
            n,
            k: n,
            turned: false,
            lda: stride,
            ldb: n,
            ldc: h,
            into: Into::Half,
        };
        let at_once = (scores.len() / (n * n)).max(1);
        for heads in (0..h / d).step_by(at_once) {
            let some = heads..(heads + at_once).min(h / d);
            for (i, head) in some.clone().enumerate() {
                let (q, k) = (head * d, h + head * d);
                let (q, k) = (at(stream, &qkv, q), at(stream, &qkv, k));
                self.gemm(stream, score, k, q, at(stream, &scores, i * n * n))?;
            }
            self.vision
                .softmax_rows(stream, &mut scores, some.len() * n, n)
                .map_err(err)?;
            for (i, head) in some.enumerate() {
                let v = at(stream, &qkv, 2 * h + head * d);
                let (p, out) = (at(stream, &scores, i * n * n), at(stream, &mixed, head * d));
                self.gemm(stream, mix, v, p, out)?;
            }
        }
        let w = self.halved(stream, scratch, l, out_w, 1)?;
        let x = at(stream, &scratch.get(stream, &self.parts.x), 0);
        let out = Product::projection(h, n, h, Into::Sum);
        self.gemm(stream, out, w, at(stream, &mixed, 0), x)
    }

    /// `x += down(silu(gate(normed)) * up(normed))` of block `l`, some rows
    /// at a time.
    fn feed_forward(
        &mut self,
        stream: &Arc<CudaStream>,
        scratch: &Scratch,
        l: usize,
        n: usize,
    ) -> Res<()> {
        let [.., both_w, down_w] = self.weights.matrices;
        let (h, f) = (down_w.rows, down_w.k);
        let normed = scratch.get(stream, &self.parts.normed);
        let x = scratch.get(stream, &self.parts.x);
        let gated = scratch.get(stream, &self.parts.gated);
        let mut inner = scratch.get(stream, &self.parts.inner);
        let both_w = self.halved(stream, scratch, l, both_w, 0)?;
        let down_w = self.halved(stream, scratch, l, down_w, 1)?;
        for from in (0..n).step_by(RUN) {
            let run = RUN.min(n - from);
            let both = Product::projection(2 * f, run, h, Into::Full);
            let (some, to) = (at(stream, &normed, from * h), at(stream, &gated, 0));
            self.gemm(stream, both, both_w, some, to)?;
            self.kernels.swiglu(stream, &gated, &mut inner, run, f)?;
            let down = Product::projection(h, run, f, Into::SumOfUnits);
            let (some, to) = (at(stream, &inner, 0), at(stream, &x, from * h));
            self.gemm(stream, down, down_w, some, to)?;
        }
        Ok(())
    }

    /// The merger and the adapter over `cells` cells, and their rows on the
    /// host.
    fn adapt(
        &mut self,
        stream: &Arc<CudaStream>,
        scratch: &Scratch,
        cells: usize,
    ) -> Res<Vec<f32>> {
        let (h, p) = (
            self.cfg.hidden_size as usize,
            self.cfg.projection_dim as usize,
        );
        let normed = at(stream, &scratch.get(stream, &self.parts.normed), 0);
        let merged = at(stream, &scratch.get(stream, &self.parts.merged), 0);
        let mut adapted = scratch.get(stream, &self.parts.adapted);
        let out = scratch.get(stream, &self.parts.out);
        let ends = &self.weights.ends;
        let (merger, up, down) = (
            at(stream, &ends.merger, 0),
            at(stream, &ends.up, 0),
            at(stream, &ends.down, 0),
        );
        let to = Product::projection(h, cells, 4 * h, Into::Half);
        self.gemm(stream, to, merger, normed, merged)?;
        let to = Product::projection(p, cells, h, Into::Half);
        self.gemm(stream, to, up, merged, at(stream, &adapted, 0))?;
        self.vision
            .gelu(stream, &mut adapted, cells * p)
            .map_err(err)?;
        let to = Product::projection(p, cells, p, Into::Full);
        let from = at(stream, &adapted, 0);
        self.gemm(stream, to, down, from, at(stream, &out, 0))?;
        let mut host = vec![0.0; cells * p];
        Cuda::copy_to_host(stream, &out, 0, &mut host).map_err(err)?;
        Ok(host)
    }
}
