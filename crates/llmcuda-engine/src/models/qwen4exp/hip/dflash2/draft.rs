//! A block of drafts.

use std::sync::Arc;

use llmcuda_backend::Backend;
use llmcuda_hip::kernels::gq::Span;
use llmcuda_hip::{Hip, HipStream};
use llmcuda_kernels::quant;
use llmcuda_model::weights::Role;

use super::super::{Input, Qwen4Error, Qwen4Model, err};
use super::context::Dflash2Context;
use super::load::{Dflash2, product};
use crate::device::hip::viewslice::subslice;
use crate::drafting::dflash2::DraftSizes;

/// Rows this path lays out at most.
pub(super) const MAX_ROWS: usize = 64;

impl Dflash2 {
    /// Draft up to `n_draft` tokens to follow `id_last`, the token at
    /// `position`, into `out`. Leaves `out` empty when the context does not
    /// reach `position`. With `p_min` above zero the block ends before the
    /// first token the selector gives less than that.
    #[allow(clippy::too_many_arguments)]
    pub fn draft(
        &mut self,
        stream: &Arc<HipStream>,
        model: &Qwen4Model,
        ctx: &mut Dflash2Context,
        id_last: i32,
        n_draft: usize,
        position: usize,
        p_min: f32,
        out: &mut Vec<i32>,
    ) -> Result<(), Qwen4Error> {
        out.clear();
        let t = n_draft + 1;
        let c = &self.config;
        if n_draft == 0 || t > c.block_size as usize {
            return Err(err("a draft is between one token and the block less one"));
        }
        if !ctx.reaches(position) {
            return Ok(());
        }
        if id_last < 0 || id_last as u32 >= c.vocab_size {
            return Err(err("the committed token is outside the vocabulary"));
        }
        let sizes = &DraftSizes::new(c);
        let starts = self.place(stream, ctx, position, t, sizes)?;
        self.embed(stream, model, id_last, t, sizes)?;
        for li in 0..self.layers.len() {
            self.attention(stream, li, ctx, position, t, &starts, sizes)?;
            self.feed_forward(stream, li, t, sizes)?;
        }
        self.candidates(stream, model, n_draft, sizes)?;
        self.select(id_last, n_draft, sizes, p_min, out)
    }

    /// Where the block's rows go, and for each row where its keys start,
    /// which this gives, and its deepest key from there: a row reads the
    /// `window` positions that end with it.
    fn place(
        &mut self,
        stream: &Arc<HipStream>,
        ctx: &mut Dflash2Context,
        position: usize,
        t: usize,
        sizes: &DraftSizes,
    ) -> Result<[usize; MAX_ROWS], Qwen4Error> {
        let DraftSizes { kv, window, .. } = *sizes;
        ctx.make_room(stream, position, t, kv)?;
        self.host_positions[0] = position as i32;
        self.host_positions[1] = (position - ctx.base) as i32;
        let mut starts = [0usize; MAX_ROWS];
        if t > starts.len() {
            return Err(err("a wider block than this path lays out"));
        }
        for (j, start) in starts.iter_mut().enumerate().take(t) {
            *start = ctx
                .start
                .max(ctx.base)
                .max((position + j + 1).saturating_sub(window));
            self.host_positions[2 + j] = (position + j - *start) as i32;
        }
        Hip::copy_from_host(
            stream,
            &self.host_positions[..2 + t],
            &mut self.positions,
            0,
        )
        .map_err(err)?;
        Ok(starts)
    }

    /// The committed token's embedding, then the mask's a slot.
    fn embed(
        &mut self,
        stream: &Arc<HipStream>,
        model: &Qwen4Model,
        id_last: i32,
        t: usize,
        sizes: &DraftSizes,
    ) -> Result<(), Qwen4Error> {
        let DraftSizes { n, .. } = *sizes;
        let table = model
            .file
            .tensor_bytes(Role::TokenEmbedding.suffix())
            .ok_or_else(|| err("the token embedding is missing"))?;
        self.host_embd.clear();
        Qwen4Model::host_rows(
            table,
            model.embd_ty,
            n,
            &[id_last as u32],
            &mut self.host_embd,
        );
        Hip::copy_from_host(stream, &self.host_embd, &mut self.x, 0).map_err(err)?;
        for slot in 1..t {
            Hip::copy(stream, &self.mask_embd, 0, &mut self.x, slot * n, n).map_err(err)?;
        }
        Ok(())
    }

    /// The output norm, then over the masked rows the trunk's head, the
    /// selector's gate and the head's largest candidates, brought to the
    /// host.
    fn candidates(
        &mut self,
        stream: &Arc<HipStream>,
        model: &Qwen4Model,
        n_draft: usize,
        sizes: &DraftSizes,
    ) -> Result<(), Qwen4Error> {
        let DraftSizes {
            n,
            top_k,
            vocab,
            eps,
            ..
        } = *sizes;
        let t = n_draft + 1;
        let gq = &self.gq;
        let copy = Span::of(&self.copy, stream);
        // SAFETY: a prefix of buffers sized for a whole block.
        {
            let x = unsafe { subslice(stream, &self.x, 0, t * n) };
            let mut normed = unsafe { subslice(stream, &self.normed, 0, t * n) };
            self.ops
                .rms_norm(stream, &x, &self.output_norm, &mut normed, t, n, eps)
                .map_err(err)?;
        }
        let masked = Input::new(Span::of(&self.normed, stream).skip::<f32>(n), n, n, copy);
        product(
            &model.kernels.gq,
            stream,
            &model.lm_head,
            &masked,
            n_draft,
            Span::of(&self.logits, stream),
            false,
        )?;
        let masked = Input::new(Span::of(&self.normed, stream).skip::<f32>(n), n, n, copy);
        product(
            gq,
            stream,
            &self.selector_hidden,
            &masked,
            n_draft,
            Span::of(&self.selector_gate, stream),
            false,
        )?;
        self.glue
            .top_k(
                stream,
                &self.logits,
                n_draft,
                vocab,
                top_k,
                &mut self.top_ids,
                &mut self.top_values,
            )
            .map_err(err)?;
        Hip::copy_to_host(stream, &self.top_ids, 0, &mut self.host_ids).map_err(err)?;
        Hip::copy_to_host(stream, &self.top_values, 0, &mut self.host_values).map_err(err)?;
        Hip::copy_to_host(stream, &self.selector_gate, 0, &mut self.host_gate).map_err(err)?;
        Hip::synchronize(stream).map_err(err)?;
        Ok(())
    }

    /// The selector's walk: a candidate's logit and its pairing with the
    /// token chosen before it.
    fn select(
        &mut self,
        id_last: i32,
        n_draft: usize,
        sizes: &DraftSizes,
        p_min: f32,
        out: &mut Vec<i32>,
    ) -> Result<(), Qwen4Error> {
        let DraftSizes { rank, top_k, .. } = *sizes;
        self.host_candidates.clear();
        self.host_candidates
            .extend(self.host_ids[..n_draft * top_k].iter().map(|&id| id as u32));
        let ty = self.selector_ty;
        let row_bytes = rank / ty.block_size() as usize * ty.type_size() as usize;
        let table = |name: &str| {
            self.file
                .tensor_bytes(name)
                .ok_or_else(|| err(format!("the drafter has no {name}")))
        };
        let (prev, next) = (
            table("selector_predecessor.weight")?,
            table("selector_successor.weight")?,
        );
        let read = |table: &[u8], token: u32, into: &mut [f32]| {
            let bytes = &table[token as usize * row_bytes..][..row_bytes];
            into.copy_from_slice(&quant::dequantize_tensor(ty, bytes).expect("whole blocks"));
        };
        self.picked.clear();
        llmcuda_kernels::dflash2::select(
            id_last as u32,
            &self.host_candidates,
            &self.host_values[..n_draft * top_k],
            &self.host_gate[..n_draft * rank],
            top_k,
            rank,
            &mut |token, into| read(prev, token, into),
            &mut |token, into| read(next, token, into),
            p_min,
            &mut self.picked,
        );
        out.extend(self.picked.iter().map(|&token| token as i32));
        Ok(())
    }
}
