//! A block of drafts for each of several sequences.

use std::sync::Arc;

use llmcuda_backend::Backend;
use llmcuda_hip::kernels::gq::Span;
use llmcuda_hip::{Hip, HipStream};
use smallvec::SmallVec;

use super::super::{Input, MuseModel, Res, err, product};
use super::context::MuseDraftContext;
use super::load::{MuseDflash2, selector_row};
use crate::device::hip::viewslice::subslice;
use crate::drafting::dflash2::{BlockLayout, DraftSizes, MAX_BLOCK_ROWS, WantedBlock};

/// One sequence's block in [`MuseDflash2::draft_many`].
pub struct DraftBlock<'a> {
    /// The sequence's context.
    pub ctx: &'a mut MuseDraftContext,
    /// The committed token: the block's first row.
    pub id_last: i32,
    /// Its position.
    pub position: usize,
    /// Tokens to draft after it, fewer than a block; none drafts nothing.
    pub n_draft: usize,
}

impl MuseDflash2 {
    /// Draft up to `n_draft` tokens to follow `id_last`, the token at
    /// `position`, into `out`. Leaves `out` empty when the context does not
    /// reach `position`. With `p_min` above zero the block ends before the
    /// first token the selector gives less than that.
    #[allow(clippy::too_many_arguments)]
    pub fn draft(
        &mut self,
        stream: &Arc<HipStream>,
        model: &MuseModel,
        ctx: &mut MuseDraftContext,
        id_last: i32,
        n_draft: usize,
        position: usize,
        p_min: f32,
        out: &mut Vec<i32>,
    ) -> Res<()> {
        if n_draft == 0 || n_draft >= self.config.block_size as usize {
            return Err(err("a draft is between one token and the block less one"));
        }
        let mut outs = [std::mem::take(out)];
        let drafted = self.draft_many(
            stream,
            model,
            &mut [DraftBlock {
                ctx,
                id_last,
                position,
                n_draft,
            }],
            p_min,
            &mut outs,
        );
        *out = std::mem::take(&mut outs[0]);
        drafted
    }

    /// [`Self::draft`] for several sequences in one pass: block `b`'s
    /// drafts into `outs[b]`, every matrix applied to all the blocks' rows
    /// in one product and each block's rows read its own context and one
    /// another. A block whose context does not reach its position, or that
    /// asks for nothing, drafts nothing. The blocks' rows, a token and its
    /// drafts each, are at most a block's.
    pub fn draft_many(
        &mut self,
        stream: &Arc<HipStream>,
        model: &MuseModel,
        blocks: &mut [DraftBlock<'_>],
        p_min: f32,
        outs: &mut [Vec<i32>],
    ) -> Res<()> {
        if outs.len() != blocks.len() {
            return Err(err("a draft output a block"));
        }
        for out in outs.iter_mut() {
            out.clear();
        }
        let layout = BlockLayout::new(
            &self.config,
            blocks.iter().map(|block| WantedBlock {
                id_last: block.id_last,
                n_draft: block.n_draft,
                reached: block.ctx.reaches(block.position),
            }),
        )
        .map_err(err)?;
        if layout.blocks().is_empty() {
            return Ok(());
        }
        let sizes = &DraftSizes::new(&self.config);
        let starts = self.place(stream, blocks, &layout, sizes)?;
        self.embed(stream, model, blocks, &layout)?;
        for li in 0..self.layers.len() {
            self.attention(stream, li, blocks, &layout, &starts, sizes)?;
            self.feed_forward(stream, li, &layout, sizes)?;
        }
        self.candidates(stream, model, &layout, sizes)?;
        self.select(blocks, &layout, sizes, p_min, outs)
    }

    /// Where each block's rows go, and for each row where its keys start,
    /// which this gives, and its deepest key from there: a row reads the
    /// context its window reaches and every row of its block. Positions hold
    /// a block's position and write row, then a row's deepest key.
    fn place(
        &mut self,
        stream: &Arc<HipStream>,
        blocks: &mut [DraftBlock<'_>],
        layout: &BlockLayout,
        sizes: &DraftSizes,
    ) -> Res<[usize; MAX_BLOCK_ROWS]> {
        let DraftSizes { kv, window, .. } = *sizes;
        let live = layout.blocks();
        let mut starts = [0usize; MAX_BLOCK_ROWS];
        for (a, at) in live.iter().enumerate() {
            let block = &mut blocks[at.index];
            let rows = at.rows;
            block.ctx.make_room(stream, block.position, rows, kv)?;
            self.host_positions[2 * a] = block.position as i32;
            self.host_positions[2 * a + 1] = (block.position - block.ctx.base) as i32;
            for j in 0..rows {
                let r = at.first + j;
                starts[r] = block
                    .ctx
                    .start
                    .max(block.ctx.base)
                    .max((block.position + j + 1).saturating_sub(window));
                self.host_positions[2 * live.len() + r] =
                    (block.position + rows - 1 - starts[r]) as i32;
            }
        }
        Hip::copy_from_host(
            stream,
            &self.host_positions[..2 * live.len() + layout.rows],
            &mut self.positions,
            0,
        )
        .map_err(err)?;
        Ok(starts)
    }

    /// Each block's committed token's embedding, then the mask's a slot, in
    /// one copy: the live blocks' rows follow one another.
    fn embed(
        &mut self,
        stream: &Arc<HipStream>,
        model: &MuseModel,
        blocks: &[DraftBlock<'_>],
        layout: &BlockLayout,
    ) -> Res<()> {
        let mut tokens: SmallVec<[u32; MAX_BLOCK_ROWS]> = SmallVec::new();
        for at in layout.blocks() {
            tokens.push(blocks[at.index].id_last as u32);
            tokens.resize(at.first + at.rows, self.config.mask_token);
        }
        model.embed_rows(&tokens, &mut self.host_embd)?;
        Hip::copy_from_host(stream, &self.host_embd, &mut self.x, 0).map_err(err)?;
        Ok(())
    }

    /// The output norm; each block's masked rows gathered, the committed
    /// tokens' left out; over them the trunk's head, raw, the selector's gate
    /// and the head's largest candidates, brought to the host.
    fn candidates(
        &mut self,
        stream: &Arc<HipStream>,
        model: &MuseModel,
        layout: &BlockLayout,
        sizes: &DraftSizes,
    ) -> Res<()> {
        let DraftSizes {
            n,
            rank,
            top_k,
            vocab,
            eps,
            ..
        } = *sizes;
        let t = layout.rows;
        let gq = &self.gq;
        let copy = Span::of(&self.copy, stream);
        // SAFETY: a prefix of a buffer sized for a whole block.
        {
            let x = unsafe { subslice(stream, &self.x, 0, t * n) };
            let mut normed = unsafe { subslice(stream, &self.normed, 0, t * n) };
            self.ops
                .rms_norm(stream, &x, &self.output_norm, &mut normed, t, n, eps)
                .map_err(err)?;
        }
        let mut masked = 0;
        for block in layout.blocks() {
            let rows = block.rows - 1;
            Hip::copy(
                stream,
                &self.normed,
                (block.first + 1) * n,
                &mut self.conv_out,
                masked * n,
                rows * n,
            )
            .map_err(err)?;
            masked += rows;
        }
        let rows = Input::new(Span::of(&self.conv_out, stream), n, copy);
        product(
            &model.gq,
            stream,
            &model.output,
            &rows,
            masked,
            Span::of(&self.logits, stream),
            vocab,
        )?;
        product(
            gq,
            stream,
            &self.selector_hidden,
            &rows,
            masked,
            Span::of(&self.selector_gate, stream),
            rank,
        )?;
        model
            .k
            .top_k(
                stream,
                Span::of(&self.logits, stream),
                masked,
                vocab,
                top_k,
                Span::of(&self.top_scratch, stream),
                Span::of(&self.top_ids, stream),
                Some(Span::of(&self.top_values, stream)),
            )
            .map_err(err)?;
        Hip::copy_to_host(stream, &self.top_ids, 0, &mut self.host_ids).map_err(err)?;
        Hip::copy_to_host(stream, &self.top_values, 0, &mut self.host_values).map_err(err)?;
        Hip::copy_to_host(stream, &self.selector_gate, 0, &mut self.host_gate).map_err(err)?;
        Hip::synchronize(stream).map_err(err)?;
        Ok(())
    }

    /// Each block's selector walk: a candidate's logit and its pairing with
    /// the token chosen before it.
    fn select(
        &mut self,
        blocks: &[DraftBlock<'_>],
        layout: &BlockLayout,
        sizes: &DraftSizes,
        p_min: f32,
        outs: &mut [Vec<i32>],
    ) -> Res<()> {
        let DraftSizes { rank, top_k, .. } = *sizes;
        let table = |name: &str| {
            self.file
                .tensor_bytes(name)
                .ok_or_else(|| err(format!("the drafter has no {name}")))
        };
        let (prev, next) = (
            table("selector_predecessor.weight")?,
            table("selector_successor.weight")?,
        );
        let mut from = 0;
        for block in layout.blocks() {
            let b = block.index;
            let to = from + block.rows - 1;
            self.host_candidates.clear();
            self.host_candidates.extend(
                self.host_ids[from * top_k..to * top_k]
                    .iter()
                    .map(|&id| id as u32),
            );
            self.picked.clear();
            llmcuda_kernels::dflash2::select(
                blocks[b].id_last as u32,
                &self.host_candidates,
                &self.host_values[from * top_k..to * top_k],
                &self.host_gate[from * rank..to * rank],
                top_k,
                rank,
                &mut |token, into| selector_row(prev, token, into),
                &mut |token, into| selector_row(next, token, into),
                p_min,
                &mut self.picked,
            );
            outs[b].extend(self.picked.iter().map(|&token| token as i32));
            from = to;
        }
        Ok(())
    }
}
