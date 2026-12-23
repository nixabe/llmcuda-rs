//! What the drafter keeps of a sequence.

use std::sync::Arc;

use llmcuda_backend::Backend;
use llmcuda_hip::kernels::gq::Span;
use llmcuda_hip::{Hip, HipBuffer, HipStream};

use super::super::{Input, Qwen4Error, Qwen4Model, err};
use super::load::{Dflash2, product};
use crate::device::hip::viewslice::subslice;

/// One sequence's drafter state: every layer's keys and values over one
/// run of positions.
pub struct Dflash2Context {
    /// A layer's keys and values, binary16, `cap` rows of `[kv_heads][dim]`.
    pub(super) layers: Vec<(HipBuffer<u16>, HipBuffer<u16>)>,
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

impl Dflash2Context {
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
    /// sequence does whose earlier positions were not tapped — a prompt's
    /// start, which no draft's window reaches, or a resumed sequence's.
    pub fn restart(&mut self, position: usize) {
        self.base = position;
        self.start = position;
        self.end = position;
    }

    /// Go back to `position`, keeping the context before it: for a sequence
    /// that begins as the one this context was given did, up to there.
    /// False, and nothing changed, when the context does not hold the
    /// positions before `position`: it never reached it, or its window has
    /// slid past it. A window that slid part of the way is read as far as
    /// it goes.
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
        stream: &Arc<HipStream>,
        pos: usize,
        rows: usize,
        kv: usize,
    ) -> Result<(), Qwen4Error> {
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
                    Hip::copy_all(stream, &*src, &mut *dst).map_err(err)?;
                }
                moved += piece;
            }
        }
        self.base += shift;
        Ok(())
    }
}

impl Dflash2 {
    /// Device bytes [`Self::new_context`] takes.
    pub fn context_bytes(&self) -> u64 {
        self.config.context_bytes(self.max_rows)
    }

    /// A fresh context for a sequence.
    pub fn new_context(&self, stream: &Arc<HipStream>) -> Result<Dflash2Context, Qwen4Error> {
        let kv = self.config.kv_dim() as usize;
        let cap = self.config.cache_rows(self.max_rows);
        let mut layers = Vec::with_capacity(self.layers.len());
        for _ in 0..self.layers.len() {
            layers.push((
                Hip::alloc_zeros::<u16>(stream, cap * kv).map_err(err)?,
                Hip::alloc_zeros::<u16>(stream, cap * kv).map_err(err)?,
            ));
        }
        Ok(Dflash2Context {
            layers,
            cap,
            keep: self.config.sliding_window as usize - 1,
            base: 0,
            start: 0,
            end: 0,
        })
    }

    /// The feature rows `model`'s last pass kept — pass `pass` of a group,
    /// `rows` positions each — become the context of positions
    /// `[pos, pos + rows)`; `pos` is where the context ends. The pass ran
    /// with [`Qwen4Model::want_features`] on.
    pub fn inject(
        &mut self,
        stream: &Arc<HipStream>,
        model: &Qwen4Model,
        pass: usize,
        rows: usize,
        ctx: &mut Dflash2Context,
        pos: usize,
    ) -> Result<(), Qwen4Error> {
        if rows == 0 {
            return Ok(());
        }
        if pos != ctx.end {
            return Err(err("drafter context is injected in order, without gaps"));
        }
        if rows > self.max_rows {
            return Err(err("more rows than one drafter injection takes"));
        }
        let c = &self.config;
        let n = c.hidden_size as usize;
        let (kv_heads, dim, kv) = (
            c.num_kv_heads as usize,
            c.head_dim as usize,
            c.kv_dim() as usize,
        );
        let (eps, theta) = (c.rms_eps, c.rope_theta);

        ctx.make_room(stream, pos, rows, kv)?;
        self.host_positions[0] = pos as i32;
        self.host_positions[1] = (pos - ctx.base) as i32;
        Hip::copy_from_host(stream, &self.host_positions[..2], &mut self.positions, 0)
            .map_err(err)?;
        // SAFETY (every view below): a prefix or an element range of a
        // buffer this struct or the model's scratch owns, sized for
        // `max_rows` rows.
        let at = unsafe { subslice(stream, &self.positions, 0, 1) };
        let row = unsafe { subslice(stream, &self.positions, 1, 1) };

        {
            let slot = model.scratch.borrow();
            let s = slot.as_ref().ok_or_else(|| err("no pass has run"))?;
            if (pass + 1) * rows * n > s.features.len() {
                return Err(err("the pass kept no such feature rows"));
            }
            let src = unsafe { subslice(stream, &s.features, pass * rows * n, rows * n) };
            let mut dst = unsafe { subslice(stream, &self.features, 0, rows * n) };
            self.ops
                .rms_norm(stream, &src, &self.enc_norm, &mut dst, rows, n, eps)
                .map_err(err)?;
        }
        let input = Input::new(
            Span::of(&self.features, stream),
            n,
            n,
            Span::of(&self.copy, stream),
        );
        for (layer, (k_cache, v_cache)) in self.layers.iter().zip(&mut ctx.layers) {
            product(
                &self.gq,
                stream,
                &layer.wk,
                &input,
                rows,
                Span::of(&self.ctx_k, stream),
                false,
            )?;
            product(
                &self.gq,
                stream,
                &layer.wv,
                &input,
                rows,
                Span::of(&self.ctx_v, stream),
                false,
            )?;
            {
                let src = unsafe { subslice(stream, &self.ctx_k, 0, rows * kv) };
                let mut dst = unsafe { subslice(stream, &self.ctx_k_normed, 0, rows * kv) };
                self.ops
                    .rms_norm(
                        stream,
                        &src,
                        &layer.k_norm,
                        &mut dst,
                        rows * kv_heads,
                        dim,
                        eps,
                    )
                    .map_err(err)?;
            }
            {
                let src = unsafe { subslice(stream, &self.ctx_k_normed, 0, rows * kv) };
                let mut dst = unsafe { subslice(stream, &self.ctx_k_roped, 0, rows * kv) };
                self.attn
                    .rope(stream, &src, &mut dst, rows, kv_heads, dim, &at, theta)
                    .map_err(err)?;
            }
            let key = unsafe { subslice(stream, &self.ctx_k_roped, 0, rows * kv) };
            let value = unsafe { subslice(stream, &self.ctx_v, 0, rows * kv) };
            self.attn
                .append_kv(stream, &key, &value, k_cache, v_cache, rows, ctx.cap, &row)
                .map_err(err)?;
        }
        ctx.end = pos + rows;
        Ok(())
    }
}
