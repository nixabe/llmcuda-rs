//! What the drafter keeps of a sequence.

use std::sync::Arc;

use llmcuda_backend::Backend;

use super::super::device::viewslice::subslice;
use super::super::device::{Buffer, Device, Stream};
use super::super::{InklingModel, InklingPass, Res, bad};
use super::drafter::DSpark;

/// One drafter layer's keys and values over a run of positions.
pub(super) struct Window {
    pub(super) k: Buffer<u16>,
    pub(super) v: Buffer<u16>,
    /// Positions the buffers hold.
    pub(super) cap: usize,
    /// Positions kept behind a write when the buffers slide.
    keep: usize,
    /// The position of row 0.
    pub(super) base: usize,
    /// Whether a block reads only `keep` positions behind it.
    pub(super) sliding: bool,
}

impl Window {
    /// Room for rows `[pos, pos + rows)`: when they would not fit, the
    /// `keep` rows before `pos` move to the front and everything older is
    /// dropped.
    pub(super) fn make_room(
        &mut self,
        stream: &Arc<Stream>,
        pos: usize,
        rows: usize,
        kv: usize,
    ) -> Res {
        let rel = pos
            .checked_sub(self.base)
            .ok_or_else(|| bad("a drafter cache write behind its window"))?;
        if rel + rows <= self.cap {
            return Ok(());
        }
        let keep = self.keep.min(rel);
        let shift = rel - keep;
        if shift == 0 || keep + rows > self.cap {
            return Err(bad("a drafter cache is too small for its window"));
        }
        // Front to back in pieces no longer than the distance moved, so no
        // copy overlaps itself.
        let mut moved = 0;
        while moved < keep {
            let piece = shift.min(keep - moved);
            for buf in [&self.k, &self.v] {
                // SAFETY: both ranges are inside the buffer and disjoint.
                let src = unsafe { subslice(stream, buf, (shift + moved) * kv, piece * kv) };
                let mut dst = unsafe { subslice(stream, buf, moved * kv, piece * kv) };
                Device::copy_all(stream, &*src, &mut *dst)?;
            }
            moved += piece;
        }
        self.base += shift;
        Ok(())
    }
}

/// One sequence's drafter state: a cache a drafter layer, and the Markov
/// head's context row.
pub struct DSparkContext {
    pub(super) layers: Vec<Window>,
    pub(super) f_rnn: Buffer<f32>,
    /// Positions `[start, end)` hold injected context.
    pub(super) start: usize,
    pub(super) end: usize,
    /// One past the position `f_rnn` was made from: `end`, but after a
    /// [`Self::rewind`].
    pub(super) rnn_end: usize,
}

impl DSparkContext {
    /// One past the last injected position.
    pub fn end(&self) -> usize {
        self.end
    }

    /// Forget everything and expect context from `position` on: what a
    /// sequence restored from a snapshot does, whose earlier positions no
    /// pass of this sequence computed.
    pub fn restart(&mut self, position: usize) {
        for w in &mut self.layers {
            w.base = position;
        }
        self.start = position;
        self.end = position;
        self.rnn_end = position;
    }

    /// Go back to `position`, keeping the context before it: for a sequence
    /// that begins as the one this context was last given did, up to there.
    /// False, and nothing changed, when the context does not hold the
    /// positions before `position` — it never reached it, or a layer's
    /// window has slid past it. A layer whose window has slid part of the
    /// way reads what it still holds.
    ///
    /// The Markov head's row is the last position's and is not kept a
    /// position, so nothing is drafted until the next injection.
    pub fn rewind(&mut self, position: usize) -> bool {
        if position <= self.start
            || position > self.end
            || self.layers.iter().any(|w| w.base >= position)
        {
            return false;
        }
        self.end = position;
        true
    }

    /// Whether the buffers are the ones [`DSpark::new_context`] would make
    /// for `positions`.
    fn fits(&self, shapes: impl Iterator<Item = (usize, usize)>) -> bool {
        let mut layers = self.layers.iter();
        let same = shapes
            .zip(layers.by_ref())
            .all(|((cap, keep), w)| w.cap == cap && w.keep == keep);
        same && layers.next().is_none()
    }

    /// Device bytes held.
    pub fn bytes(&self) -> usize {
        self.layers
            .iter()
            .map(|w| (w.k.len() + w.v.len()) * 2)
            .sum::<usize>()
            + self.f_rnn.len() * 4
    }
}

impl DSpark {
    /// Device bytes [`Self::new_context`] takes for a sequence of
    /// `positions`.
    pub fn context_bytes(&self, positions: usize) -> u64 {
        self.config
            .context_bytes(positions, self.max_rows, self.full_keep)
    }

    /// A fresh context for a sequence of at most `positions` positions.
    pub fn new_context(&self, stream: &Arc<Stream>, positions: usize) -> Res<DSparkContext> {
        let kv = self.config.kv_dim() as usize;
        let capacity = positions + self.config.block_size as usize;
        let mut layers = Vec::with_capacity(self.layers.len());
        for l in 0..self.layers.len() {
            let (cap, keep) = self
                .config
                .cache_shape(l, capacity, self.max_rows, self.full_keep);
            layers.push(Window {
                k: Device::alloc_zeros::<u16>(stream, cap * kv)?,
                v: Device::alloc_zeros::<u16>(stream, cap * kv)?,
                cap,
                keep,
                base: 0,
                sliding: self.config.swa_pattern[l],
            });
        }
        Ok(DSparkContext {
            layers,
            f_rnn: Device::alloc_zeros::<f32>(stream, self.config.hidden_size as usize)?,
            start: 0,
            end: 0,
            rnn_end: 0,
        })
    }

    /// Whether `ctx` can serve a sequence of at most `positions` positions
    /// as it is: its buffers are the ones [`Self::new_context`] would make.
    pub fn context_fits(&self, ctx: &DSparkContext, positions: usize) -> bool {
        let capacity = positions + self.config.block_size as usize;
        ctx.fits((0..self.layers.len()).map(|l| {
            self.config
                .cache_shape(l, capacity, self.max_rows, self.full_keep)
        }))
    }

    /// Rows `[row0, row0 + rows)` of the target's taps become the context
    /// of positions `[pos, pos + rows)`. `planes` is `[taps][plane_rows][n]`
    /// in the drafter's tap order, as a target pass keeps them; `pos` is
    /// where the context ends.
    #[allow(clippy::too_many_arguments)]
    pub fn inject(
        &mut self,
        stream: &Arc<Stream>,
        model: &InklingModel,
        planes: &Buffer<f32>,
        plane_rows: usize,
        row0: usize,
        rows: usize,
        ctx: &mut DSparkContext,
        pos: usize,
    ) -> Res {
        if rows == 0 {
            return Ok(());
        }
        if pos != ctx.end {
            return Err(bad("drafter context is injected in order, without gaps"));
        }
        if rows > self.max_rows {
            return Err(bad("more rows than one drafter injection takes"));
        }
        let c = &self.config;
        let n = c.hidden_size as usize;
        let (kv_heads, dim, kv) = (
            c.num_kv_heads as usize,
            c.head_dim as usize,
            c.kv_dim() as usize,
        );
        let taps = c.target_layers.len();
        let eps = c.rms_eps;
        let theta = c.rope_theta;

        self.host_positions[0] = pos as i32;
        for (l, w) in ctx.layers.iter_mut().enumerate() {
            w.make_room(stream, pos, rows, kv)?;
            self.host_positions[1 + l] = (pos - w.base) as i32;
        }
        Device::copy_from_host(stream, &self.host_positions, &mut self.positions, 0)?;
        // SAFETY (every view below): a prefix or an element range of a
        // buffer this struct owns, sized at construction for `max_rows`.
        let at = unsafe { subslice(stream, &self.positions, 0, 1) };

        for (l, layer) in self.layers.iter().enumerate() {
            let mix = unsafe { subslice(stream, &self.mixes, l * taps, taps) };
            self.kernels.ctx_mix(
                stream,
                planes,
                &mix,
                &mut self.mixed,
                plane_rows,
                n,
                row0,
                rows,
            )?;
            {
                let src = unsafe { subslice(stream, &self.mixed, 0, rows * n) };
                let mut dst = unsafe { subslice(stream, &self.ctx_normed, 0, rows * n) };
                model
                    .ops
                    .rms_norm(stream, &src, &layer.ctx_norm, &mut dst, rows, n, eps)?;
            }
            model
                .hg
                .to_half(stream, &self.ctx_normed, &mut self.half, rows * n)?;
            InklingPass::gemm(
                model,
                stream,
                &layer.wk_ctx,
                &self.half,
                &mut self.ctx_k,
                rows,
            )?;
            InklingPass::gemm(
                model,
                stream,
                &layer.wv_ctx,
                &self.half,
                &mut self.ctx_v,
                rows,
            )?;
            {
                let src = unsafe { subslice(stream, &self.ctx_k, 0, rows * kv) };
                let mut dst = unsafe { subslice(stream, &self.ctx_k_normed, 0, rows * kv) };
                model.ops.rms_norm(
                    stream,
                    &src,
                    &layer.k_ctx_norm,
                    &mut dst,
                    rows * kv_heads,
                    dim,
                    eps,
                )?;
            }
            {
                let src = unsafe { subslice(stream, &self.ctx_k_normed, 0, rows * kv) };
                let mut dst = unsafe { subslice(stream, &self.ctx_k_roped, 0, rows * kv) };
                self.attn
                    .rope(stream, &src, &mut dst, rows, kv_heads, dim, &at, theta)
                    .map_err(|e| bad(e.to_string()))?;
            }
            let key = unsafe { subslice(stream, &self.ctx_k_roped, 0, rows * kv) };
            let value = unsafe { subslice(stream, &self.ctx_v, 0, rows * kv) };
            let row = unsafe { subslice(stream, &self.positions, 1 + l, 1) };
            let w = &mut ctx.layers[l];
            self.attn
                .append_kv(stream, &key, &value, &mut w.k, &mut w.v, rows, w.cap, &row)
                .map_err(|e| bad(e.to_string()))?;
        }

        // The Markov head reads the mix of the last committed position.
        let mix = unsafe { subslice(stream, &self.mixes, self.layers.len() * taps, taps) };
        self.kernels.ctx_mix(
            stream,
            planes,
            &mix,
            &mut self.mixed,
            plane_rows,
            n,
            row0 + rows - 1,
            1,
        )?;
        let src = unsafe { subslice(stream, &self.mixed, 0, n) };
        model.ops.rms_norm(
            stream,
            &src,
            &self.markov_ctx_norm,
            &mut ctx.f_rnn,
            1,
            n,
            eps,
        )?;
        ctx.end = pos + rows;
        ctx.rnn_end = ctx.end;
        Ok(())
    }
}
