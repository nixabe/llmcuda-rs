//! What the drafter keeps of a sequence.

use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream};
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_cuda::kernels::hgemm::HalfWeight;
use llmcuda_cuda::kernels::muse::MMA_MAX_ROWS;

use super::super::{MuseModel, Res, err};
use super::load::MuseDflash2;
use crate::device::cuda::viewslice::subslice;

/// One sequence's drafter state: every layer's keys and values over one
/// run of positions.
pub struct MuseDraftContext {
    /// A layer's keys and values, binary16, `cap` rows of `[kv_heads][dim]`.
    pub(super) layers: Vec<(CudaSlice<u16>, CudaSlice<u16>)>,
    /// Positions the buffers hold.
    pub(super) cap: usize,
    /// Positions kept behind a write when the buffers slide.
    keep: usize,
    /// The position of row 0.
    pub(super) base: usize,
    /// Positions `[start, end)` hold injected context.
    pub(super) start: usize,
    end: usize,
}

impl MuseDraftContext {
    /// One past the last injected position.
    pub fn end(&self) -> usize {
        self.end
    }

    /// Whether the context reaches `position` with something behind it: a
    /// block can be drafted there.
    pub fn reaches(&self, position: usize) -> bool {
        self.end == position && self.end > self.start
    }

    /// Forget everything and expect context from `position` on: what a
    /// sequence does whose earlier positions were not tapped.
    pub fn restart(&mut self, position: usize) {
        self.base = position;
        self.start = position;
        self.end = position;
    }

    /// Go back to `position`, keeping the context before it. False, and
    /// nothing changed, when the context does not hold the positions before
    /// `position`.
    pub fn rewind(&mut self, position: usize) -> bool {
        if position <= self.start.max(self.base) || position > self.end {
            return false;
        }
        self.end = position;
        true
    }

    /// Device bytes held.
    pub fn bytes(&self) -> usize {
        self.layers
            .iter()
            .map(|(k, v)| (k.len() + v.len()) * 2)
            .sum()
    }

    /// Room for rows `[pos, pos + rows)`: when they would not fit, the
    /// `keep` rows before `pos` move to the front and everything older is
    /// dropped.
    pub(super) fn make_room(
        &mut self,
        stream: &Arc<CudaStream>,
        pos: usize,
        rows: usize,
        kv: usize,
    ) -> Res<()> {
        let rel = pos
            .checked_sub(self.base)
            .ok_or_else(|| err("a drafter cache write behind its window"))?;
        if rel + rows <= self.cap {
            return Ok(());
        }
        let keep = self.keep.min(rel);
        let shift = rel - keep;
        if shift == 0 || keep + rows > self.cap {
            return Err(err("a drafter cache is too small for its window"));
        }
        // Front to back in pieces no longer than the distance moved, so no
        // copy overlaps itself.
        for (k, v) in &self.layers {
            let mut moved = 0;
            while moved < keep {
                let piece = shift.min(keep - moved);
                for buf in [k, v] {
                    // SAFETY: both ranges are inside the buffer and disjoint.
                    let src = unsafe { subslice(stream, buf, (shift + moved) * kv, piece * kv) };
                    let mut dst = unsafe { subslice(stream, buf, moved * kv, piece * kv) };
                    Cuda::copy_all(stream, &*src, &mut *dst).map_err(err)?;
                }
                moved += piece;
            }
        }
        self.base += shift;
        Ok(())
    }
}

/// Most sequences one injection or one draft pass serves.
pub const MAX_RUNS: usize = MMA_MAX_ROWS;

/// A run of a pass's feature rows given to one sequence's context
/// ([`MuseDflash2::inject_many`]).
pub struct Injection<'a> {
    /// The sequence's context.
    pub ctx: &'a mut MuseDraftContext,
    /// The run's first feature row.
    pub first: usize,
    /// Its rows; none gives nothing.
    pub rows: usize,
    /// The position of its first row: where `ctx` ends.
    pub pos: usize,
}

impl MuseDflash2 {
    /// Device bytes [`Self::new_context`] takes.
    pub fn context_bytes(&self) -> u64 {
        self.config.context_bytes(self.max_rows)
    }

    /// A fresh context for a sequence.
    pub fn new_context(&self, stream: &Arc<CudaStream>) -> Res<MuseDraftContext> {
        let kv = self.config.kv_dim() as usize;
        let cap = self.config.cache_rows(self.max_rows);
        let mut layers = Vec::with_capacity(self.layers.len());
        for _ in 0..self.layers.len() {
            layers.push((
                Cuda::alloc_zeros::<u16>(stream, cap * kv).map_err(err)?,
                Cuda::alloc_zeros::<u16>(stream, cap * kv).map_err(err)?,
            ));
        }
        Ok(MuseDraftContext {
            layers,
            cap,
            keep: self.config.sliding_window as usize - 1,
            base: 0,
            start: 0,
            end: 0,
        })
    }

    /// Whether the trunk's layer `layer` is followed by a tap.
    pub fn taps_after(&self, layer: usize) -> bool {
        self.fc.iter().any(|&(after, _)| after == layer)
    }

    /// Rows `[skip, skip + rows)` of `h`, the residual stream after the
    /// trunk's layer `layer`, into the feature rows: the first tap of a
    /// pass sets them, each later one adds its projection. Nothing when no
    /// tap is taken after `layer`.
    pub fn tap(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &MuseModel,
        layer: usize,
        h: &CudaSlice<f32>,
        skip: usize,
        rows: usize,
    ) -> Res<()> {
        let Some(at) = self.fc.iter().position(|&(after, _)| after == layer) else {
            return Ok(());
        };
        let n = self.config.hidden_size as usize;
        if rows == 0 || rows > self.max_rows || (skip + rows) * n > h.len() {
            return Err(err(
                "tapped rows outside the pass or wider than a tap takes",
            ));
        }
        // SAFETY: a range of `h`, checked above.
        let x = unsafe { subslice(stream, h, skip * n, rows * n) };
        if rows > MMA_MAX_ROWS {
            model
                .hgemm
                .to_half(stream, &x, &mut self.h16, rows * n)
                .map_err(err)?;
            return model
                .hgemm
                .gemm(
                    stream,
                    HalfWeight::Q4K {
                        bytes: &self.fc[at].1,
                    },
                    &self.h16,
                    &mut self.features,
                    Some(&mut self.hg_ws),
                    rows,
                    n,
                    n,
                    n,
                    at > 0,
                )
                .map_err(err);
        }
        // A verify pass's few rows: the integer product, at a few rows a
        // tenth of what the fp16 GEMM's tiles cost.
        let k = &model.kernels;
        k.quantize(stream, &x, &mut self.act, rows, n)
            .map_err(err)?;
        if at == 0 {
            return k
                .mma(
                    stream,
                    &self.fc[at].1,
                    &self.act,
                    &mut self.features,
                    rows,
                    n,
                    n,
                )
                .map_err(err);
        }
        k.mma(
            stream,
            &self.fc[at].1,
            &self.act,
            &mut self.proj,
            rows,
            n,
            n,
        )
        .map_err(err)?;
        // SAFETY: prefixes of two buffers sized for at least `rows` rows.
        let p = unsafe { subslice(stream, &self.proj, 0, rows * n) };
        let a = unsafe { subslice(stream, &self.features, 0, rows * n) };
        let mut b = unsafe { subslice(stream, &self.features, 0, rows * n) };
        self.ops.add(stream, &p, &a, &mut b, rows * n).map_err(err)
    }

    /// The feature rows the last pass's taps left — `rows` of them —
    /// become the context of positions `[pos, pos + rows)`; `pos` is where
    /// the context ends.
    pub fn inject(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &MuseModel,
        ctx: &mut MuseDraftContext,
        rows: usize,
        pos: usize,
    ) -> Res<()> {
        self.inject_many(
            stream,
            model,
            &mut [Injection {
                ctx,
                first: 0,
                rows,
                pos,
            }],
        )
    }

    /// [`Self::inject`] for several sequences at once: each run's feature
    /// rows become its own context, every matrix applied to all the runs'
    /// rows in one product. At most [`MAX_RUNS`] runs.
    pub fn inject_many(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &MuseModel,
        runs: &mut [Injection<'_>],
    ) -> Res<()> {
        let total = runs
            .iter()
            .filter(|r| r.rows > 0)
            .map(|r| r.first + r.rows)
            .max()
            .unwrap_or(0);
        if total == 0 {
            return Ok(());
        }
        if total > self.max_rows || runs.len() > MAX_RUNS {
            return Err(err("more rows or runs than one drafter injection takes"));
        }
        if runs.iter().any(|r| r.rows > 0 && r.pos != r.ctx.end) {
            return Err(err("drafter context is injected in order, without gaps"));
        }
        let c = &self.config;
        let n = c.hidden_size as usize;
        let (kv_heads, dim, kv) = (
            c.num_kv_heads as usize,
            c.head_dim as usize,
            c.kv_dim() as usize,
        );
        let (eps, theta) = (c.rms_eps, c.rope_theta);

        for (i, r) in runs.iter_mut().enumerate() {
            if r.rows == 0 {
                continue;
            }
            r.ctx.make_room(stream, r.pos, r.rows, kv)?;
            self.host_positions[2 * i] = r.pos as i32;
            self.host_positions[2 * i + 1] = (r.pos - r.ctx.base) as i32;
        }
        Cuda::copy_from_host(
            stream,
            &self.host_positions[..2 * runs.len()],
            &mut self.positions,
            0,
        )
        .map_err(err)?;
        // A prefill piece's rows through the fp16 GEMM, a verify pass's
        // few through the integer product.
        let narrow = total <= MMA_MAX_ROWS;
        let k = &model.kernels;
        if narrow {
            k.norm(
                stream,
                &self.features,
                &self.enc_norm,
                None,
                Some(&mut self.normed),
                total,
                n,
                eps,
            )
            .map_err(err)?;
            // SAFETY: a prefix of a buffer sized for a whole block.
            let g = unsafe { subslice(stream, &self.normed, 0, total * n) };
            k.quantize(stream, &g, &mut self.act, total, n)
                .map_err(err)?;
        } else {
            k.norm(
                stream,
                &self.features,
                &self.enc_norm,
                Some(&mut self.g16),
                None,
                total,
                n,
                eps,
            )
            .map_err(err)?;
        }
        let hg = &model.hgemm;
        for (li, layer) in self.layers.iter().enumerate() {
            for (w, out) in [(&layer.wk, &mut self.ctx_k), (&layer.wv, &mut self.ctx_v)] {
                if narrow {
                    k.mma(stream, w, &self.act, out, total, kv, n)
                        .map_err(err)?;
                    continue;
                }
                hg.gemm(
                    stream,
                    HalfWeight::Q4K { bytes: w },
                    &self.g16,
                    out,
                    Some(&mut self.hg_ws),
                    total,
                    kv,
                    n,
                    kv,
                    false,
                )
                .map_err(err)?;
            }
            // SAFETY (every view below): a range of a buffer this struct
            // owns, sized for `max_rows` rows, or an element of
            // `positions`, sized for `MAX_RUNS` runs.
            {
                let src = unsafe { subslice(stream, &self.ctx_k, 0, total * kv) };
                let mut dst = unsafe { subslice(stream, &self.ctx_k_normed, 0, total * kv) };
                self.ops
                    .rms_norm(
                        stream,
                        &src,
                        &layer.k_norm,
                        &mut dst,
                        total * kv_heads,
                        dim,
                        eps,
                    )
                    .map_err(err)?;
            }
            for (i, r) in runs.iter_mut().enumerate() {
                if r.rows == 0 {
                    continue;
                }
                let at = unsafe { subslice(stream, &self.positions, 2 * i, 1) };
                let row = unsafe { subslice(stream, &self.positions, 2 * i + 1, 1) };
                let normed =
                    unsafe { subslice(stream, &self.ctx_k_normed, r.first * kv, r.rows * kv) };
                let mut roped =
                    unsafe { subslice(stream, &self.ctx_k_roped, r.first * kv, r.rows * kv) };
                self.attn
                    .rope(
                        stream, &normed, &mut roped, r.rows, kv_heads, dim, &at, theta,
                    )
                    .map_err(err)?;
                let value = unsafe { subslice(stream, &self.ctx_v, r.first * kv, r.rows * kv) };
                let cap = r.ctx.cap;
                let (k_cache, v_cache) = &mut r.ctx.layers[li];
                self.attn
                    .append_kv(stream, &roped, &value, k_cache, v_cache, r.rows, cap, &row)
                    .map_err(err)?;
            }
        }
        for r in runs.iter_mut().filter(|r| r.rows > 0) {
            r.ctx.end = r.pos + r.rows;
        }
        Ok(())
    }
}
