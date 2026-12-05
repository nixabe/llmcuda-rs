//! The stream mixers' elementwise steps around their two products, several
//! to a launch (`native/gq_mixer.h`): what a decode step, which pays for a
//! launch more than for its work, runs in place of the shared `qwen4`
//! kernels and [`GqKernels::quantize`].

use std::sync::Arc;

use llmcuda_backend::{Backend, DeviceAddress, KernelLaunch, PushArg};

use super::{GqError, GqKernels, Q8_1_BLOCK, Q8_1_BYTES, Span, grid, strided};
use crate::dev::{Cuda, CudaStream};

/// A block's output on its way into the residual: what
/// [`GqKernels::mix_in`] adds to every stream before it normalizes.
#[derive(Clone, Copy, Debug)]
pub struct Injection<'a> {
    /// The block's output, `[positions][hidden]`.
    pub output: Span<'a>,
    /// The mixer's bottleneck rows, `[positions][stride]`, a stream's
    /// injection weight at `offset + stream` of its position's row.
    pub weights: Span<'a>,
    /// Values a bottleneck row.
    pub stride: usize,
    /// Where a row's injection weights start.
    pub offset: usize,
}

impl GqKernels {
    /// A mixer's input from the residual, `[positions][streams][hidden]`:
    /// with `combine`, the layer's combine first (the residual gains the
    /// block's output, weighted by stream, and is stored), then each
    /// stream's RMSNorm with its row of `gain` (`[streams][hidden]`) into
    /// `normalized`, and with `q8` the q8_1 copy of that
    /// (`[positions][streams * hidden / 32]` blocks of [`Q8_1_BYTES`]).
    ///
    /// The arithmetic is that of the shared `qwen4` kernels' `combine` and
    /// `stream_norm` and of [`Self::quantize`], bit for bit.
    #[allow(clippy::too_many_arguments)]
    pub fn mix_in(
        &self,
        stream: &Arc<CudaStream>,
        residual: Span<'_>,
        combine: Option<Injection<'_>>,
        gain: Span<'_>,
        normalized: Span<'_>,
        q8: Option<Span<'_>>,
        positions: usize,
        (hidden, streams): (usize, usize),
        eps: f32,
    ) -> Result<(), GqError> {
        if hidden == 0 || streams == 0 || (q8.is_some() && !hidden.is_multiple_of(Q8_1_BLOCK)) {
            return Err(GqError::Shape(format!(
                "mix_in: {streams} streams of {hidden}"
            )));
        }
        if positions == 0 {
            return Ok(());
        }
        let wide = hidden * streams;
        let null = DeviceAddress::from_raw(0);
        let residual = residual.floats("mix_in: the residual", positions * wide)?;
        let gain = gain.floats("mix_in: the gains", wide)?;
        let normalized = normalized.floats("mix_in: the normalized residual", positions * wide)?;
        let (output, inject, stride, offset) = match combine {
            Some(c) => (
                c.output
                    .floats("mix_in: the block's output", positions * hidden)?,
                c.weights.floats(
                    "mix_in: the injection weights",
                    strided(positions, c.stride, c.offset + streams),
                )?,
                c.stride as i64,
                c.offset as i32,
            ),
            None => (null, null, 0, 0),
        };
        let q8 = match q8 {
            Some(y) => y.hold::<u8>(
                "mix_in: the q8_1 blocks",
                positions * (wide / Q8_1_BLOCK) * Q8_1_BYTES,
            )?,
            None => null,
        };
        let (h, s) = (hidden as i32, streams as i32);
        let mut l = Cuda::launch(stream, &self.mix_in);
        l.arg(&residual)
            .arg(&output)
            .arg(&inject)
            .arg(&stride)
            .arg(&offset)
            .arg(&gain)
            .arg(&normalized)
            .arg(&q8)
            .arg(&h)
            .arg(&s)
            .arg(&eps);
        // The shared kernel's block, which fixes the order its sum of
        // squares is taken in.
        let block = hidden.next_multiple_of(32).min(1024);
        // SAFETY: eleven arguments in the kernel's order; a block a
        // (position, stream) row below `positions * streams`, reading and
        // writing that row of the wide buffers, its position's row of the
        // output and its injection weight, and writing its q8_1 blocks: the
        // extents checked above.
        unsafe { l.launch(grid(positions * streams, 1, 1, block, 0)) }?;
        Ok(())
    }

    /// A mixer's bottleneck, in place, and its q8_1 copy: every element of
    /// `[positions][row]` scaled by `scale`, the first `rank` of a row then
    /// through a SiLU and quantized into `q8`, `[positions][rank / 32]`
    /// blocks of [`Q8_1_BYTES`].
    ///
    /// The arithmetic is that of the shared `qwen4` kernels'
    /// `mix_bottleneck` and of [`Self::quantize`], bit for bit.
    pub fn mix_bottleneck_q8(
        &self,
        stream: &Arc<CudaStream>,
        bottleneck: Span<'_>,
        q8: Span<'_>,
        positions: usize,
        (row, rank): (usize, usize),
        scale: f32,
    ) -> Result<(), GqError> {
        if rank == 0
            || rank > 1024
            || !rank.is_multiple_of(Q8_1_BLOCK)
            || row < rank
            || row - rank > rank
        {
            return Err(GqError::Shape(format!(
                "mix_bottleneck: rows of {row}, a bottleneck of {rank}"
            )));
        }
        if positions == 0 {
            return Ok(());
        }
        let bottleneck = bottleneck.floats("mix_bottleneck: the rows", positions * row)?;
        let q8 = q8.hold::<u8>(
            "mix_bottleneck: the q8_1 blocks",
            positions * (rank / Q8_1_BLOCK) * Q8_1_BYTES,
        )?;
        let (row32, rank32) = (row as i32, rank as i32);
        let mut l = Cuda::launch(stream, &self.mix_bottleneck_q8);
        l.arg(&bottleneck)
            .arg(&q8)
            .arg(&row32)
            .arg(&rank32)
            .arg(&scale);
        // SAFETY: five arguments in the kernel's order; a block a position
        // below `positions`, a thread an element of its bottleneck, the
        // first `row - rank` threads its injection weights too: the extents
        // checked above.
        unsafe { l.launch(grid(positions, 1, 1, rank, 0)) }?;
        Ok(())
    }
}

impl GqKernels {
    /// The MTP block's input before its projection: for each position and
    /// stream, the position's token embedding (`embedding`,
    /// `[positions][hidden]`) RMS-normalized with `enorm`, then that
    /// stream's part of the position's trunk residual (`h`,
    /// `[positions][streams][hidden]`), which is RMS-normalized whole with
    /// `hnorm` (`[streams][hidden]`). `out` is
    /// `[positions][streams][2 * hidden]`: the columns of the projection.
    /// `llmcuda_kernels::qwen4::mtp_input` is the reference.
    #[allow(clippy::too_many_arguments)]
    pub fn mtp_input(
        &self,
        stream: &Arc<CudaStream>,
        embedding: Span<'_>,
        h: Span<'_>,
        enorm: Span<'_>,
        hnorm: Span<'_>,
        out: Span<'_>,
        positions: usize,
        (hidden, streams): (usize, usize),
        eps: f32,
    ) -> Result<(), GqError> {
        if hidden == 0 || streams == 0 {
            return Err(GqError::Shape(format!(
                "mtp_input: {streams} streams of {hidden}"
            )));
        }
        if positions == 0 {
            return Ok(());
        }
        let wide = hidden * streams;
        let embedding = embedding.floats("mtp_input: the embeddings", positions * hidden)?;
        let h = h.floats("mtp_input: the residual", positions * wide)?;
        let enorm = enorm.floats("mtp_input: the embedding's gains", hidden)?;
        let hnorm = hnorm.floats("mtp_input: the residual's gains", wide)?;
        let out = out.floats("mtp_input: the columns", positions * 2 * wide)?;
        let (hd, s) = (hidden as i32, streams as i32);
        let mut l = Cuda::launch(stream, &self.mtp_input);
        l.arg(&embedding)
            .arg(&h)
            .arg(&enorm)
            .arg(&hnorm)
            .arg(&out)
            .arg(&hd)
            .arg(&s)
            .arg(&eps);
        let block = hidden.next_multiple_of(32).min(1024);
        // SAFETY: eight arguments in the kernel's order; a block a
        // (position, stream) row below `positions * streams`, reading its
        // position's embedding and residual and the gains and writing its
        // `2 * hidden` of the output: the extents checked above.
        unsafe { l.launch(grid(positions * streams, 1, 1, block, 0)) }?;
        Ok(())
    }
}
