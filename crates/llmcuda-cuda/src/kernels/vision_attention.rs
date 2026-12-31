//! An image encoder's attention: every row of a run over every row of it,
//! without a mask.
//!
//! Reference: `llmcuda_kernels::inkling_vision::attention`.
//!
//! One kernel where the backend has one for the heads' size
//! (`vision_attention.cuh`, on CUDA's tensor cores): it keeps scores and
//! probabilities in registers. Otherwise the three steps of
//! [`VisionKernels`]: a product that writes every score, a softmax over them
//! and a product that reads them, some heads at a time in a buffer of
//! `heads * rows²`.

use std::sync::Arc;

use half::f16;
use llmcuda_backend::{Backend, KernelLaunch, LaunchDims, PushArg};

use super::vision::{VisionError, VisionKernels};
use super::vision_gemm::fused_attention;
use crate::dev::{Cuda, CudaContext, CudaFunction, CudaSlice, CudaStream};

/// Heads whose scores are held at once where they are written down.
const HEADS_AT_ONCE: usize = 4;
/// Threads of a block of the fused kernel.
const THREADS: u32 = 256;

/// The runs of rows that attend to each other, all rows or an encoder's
/// windows one after the other, and what their attention works in. Made by
/// [`VisionAttention::room`].
pub struct RowRuns {
    lens: Vec<usize>,
    /// `{first query row, how many, its run's first row, its run's end}` of
    /// each row of blocks of the fused kernel.
    tiles: CudaSlice<i32>,
    staged: Vec<i32>,
    /// For the three steps.
    scores: Option<CudaSlice<f16>>,
    max_rows: usize,
}

impl RowRuns {
    /// Rows of all runs.
    pub fn rows(&self) -> usize {
        self.lens.iter().sum()
    }
}

/// The attention of an encoder of `heads` heads of `head_dim` dimensions.
pub struct VisionAttention {
    heads: usize,
    head_dim: usize,
    /// The one kernel, and the query rows of a block of it.
    fused: Option<(CudaFunction, usize)>,
}

impl VisionAttention {
    pub fn new(ctx: &Arc<CudaContext>, heads: usize, head_dim: usize) -> Result<Self, VisionError> {
        let fused = match fused_attention(head_dim) {
            Some((source, rows)) => {
                let image = Cuda::compile(ctx, &source, "vision attention")
                    .map_err(|why| VisionError::Build(format!("vision_attention: {why}")))?;
                let kernel = Cuda::kernel(&Cuda::load(ctx, &image)?, "vision_attention")?;
                Some((kernel, rows))
            }
            None => None,
        };
        Ok(Self {
            heads,
            head_dim,
            fused,
        })
    }

    /// Room for runs of up to `max_rows` rows together, one run included.
    pub fn room(&self, stream: &Arc<CudaStream>, max_rows: usize) -> Result<RowRuns, VisionError> {
        let scores = match self.fused {
            Some(_) => None,
            None => {
                let heads = HEADS_AT_ONCE.min(self.heads);
                Some(Cuda::alloc_zeros(stream, heads * max_rows * max_rows)?)
            }
        };
        Ok(RowRuns {
            lens: Vec::new(),
            tiles: Cuda::alloc_zeros(stream, 4 * max_rows.max(1))?,
            staged: Vec::with_capacity(4 * max_rows),
            scores,
            max_rows,
        })
    }

    /// Bytes of the device that [`Self::room`] takes.
    pub fn room_bytes(heads: usize, head_dim: usize, max_rows: usize) -> usize {
        let scores = match fused_attention(head_dim) {
            Some(_) => 0,
            None => HEADS_AT_ONCE.min(heads) * max_rows * max_rows,
        };
        4 * max_rows * size_of::<i32>() + scores * size_of::<f16>()
    }

    /// Make `runs` those of `lens` rows, one after the other. Nothing is
    /// uploaded when they are already.
    pub fn lay_out(
        &self,
        stream: &Arc<CudaStream>,
        runs: &mut RowRuns,
        lens: &[usize],
    ) -> Result<(), VisionError> {
        let rows: usize = lens.iter().sum();
        if rows > runs.max_rows {
            return Err(VisionError::WrongLength {
                name: "rows of runs",
                expected: runs.max_rows,
                got: rows,
            });
        }
        if runs.lens == lens {
            return Ok(());
        }
        runs.lens.clear();
        runs.lens.extend_from_slice(lens);
        let Some((_, block)) = self.fused else {
            return Ok(());
        };
        runs.staged.clear();
        let mut from = 0;
        for &len in lens {
            for row in (0..len).step_by(block) {
                let tile = [from + row, block.min(len - row), from, from + len];
                runs.staged.extend(tile.map(|v| v as i32));
            }
            from += len;
        }
        Cuda::copy_from_host(stream, &runs.staged, &mut runs.tiles, 0)?;
        Ok(())
    }

    /// `out[r] = sum_j softmax_j(Q[r] . K[j] / sqrt(head_dim)) V[j]` a head,
    /// `j` over the run of row `r`. `qkv` is `[rows][queries, keys, values]`,
    /// `heads * head_dim` wide each, and `out` `[rows][heads * head_dim]`.
    pub fn run(
        &self,
        kernels: &VisionKernels,
        stream: &Arc<CudaStream>,
        runs: &mut RowRuns,
        qkv: &CudaSlice<f16>,
        out: &mut CudaSlice<f16>,
    ) -> Result<(), VisionError> {
        let (heads, d) = (self.heads, self.head_dim);
        let hidden = heads * d;
        let rows = runs.rows();
        for (name, expected, got) in [
            ("attention qkv", rows * 3 * hidden, qkv.len()),
            ("attention out", rows * hidden, out.len()),
        ] {
            if got < expected {
                return Err(VisionError::WrongLength {
                    name,
                    expected,
                    got,
                });
            }
        }
        if rows == 0 {
            return Ok(());
        }
        let scale = 1.0 / (d as f32).sqrt();
        if let Some((kernel, _)) = &self.fused {
            let count = heads as i32;
            let mut launch = Cuda::launch(stream, kernel);
            launch.arg(qkv).arg(&mut *out).arg(&runs.tiles);
            launch.arg(&count).arg(&scale);
            let dims = LaunchDims {
                grid_dim: ((runs.staged.len() / 4) as u32, heads as u32, 1),
                block_dim: (THREADS, 1, 1),
                shared_mem_bytes: 0,
            };
            // SAFETY: a block a tile and head; `lay_out` wrote as many
            // tiles, whose rows and runs lie below `rows`, for which both
            // buffers were checked to have room.
            unsafe { launch.launch(dims) }?;
            return Ok(());
        }
        let scores = runs.scores.as_mut().expect("`room` made them");
        let mut from = 0;
        for &len in &runs.lens {
            for head in (0..heads).step_by(HEADS_AT_ONCE) {
                let some = HEADS_AT_ONCE.min(heads - head);
                let at = from * 3 * hidden + head * d;
                let (keys, values) = (at + hidden, at + 2 * hidden);
                kernels.attn_scores(qkv, at, keys, scores, len, 3 * hidden, d, some, scale)?;
                kernels.softmax_rows(stream, scores, some * len, len)?;
                let to = from * hidden + head * d;
                kernels.attn_output(
                    scores,
                    qkv,
                    values,
                    out,
                    to,
                    len,
                    3 * hidden,
                    hidden,
                    d,
                    some,
                )?;
            }
            from += len;
        }
        Ok(())
    }
}
