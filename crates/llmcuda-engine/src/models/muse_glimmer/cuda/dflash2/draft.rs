//! A block of drafts for each of several sequences.

use std::sync::Arc;

use cudarc::driver::CudaStream;
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;

use super::super::{MuseModel, Res, err};
use super::context::MuseDraftContext;
use super::load::{MuseDflash2, embedding_row, selector_row};
use crate::device::cuda::viewslice::subslice;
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
        stream: &Arc<CudaStream>,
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
        stream: &Arc<CudaStream>,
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
        self.embed(stream, blocks, &layout, sizes)?;
        for li in 0..self.layers.len() {
            self.attention(stream, model, li, blocks, &layout, &starts, sizes)?;
            self.feed_forward(stream, model, li, &layout, sizes)?;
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
        stream: &Arc<CudaStream>,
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
        Cuda::copy_from_host(
            stream,
            &self.host_positions[..2 * live.len() + layout.rows],
            &mut self.positions,
            0,
        )
        .map_err(err)?;
        Ok(starts)
    }

    /// Each block's committed token's embedding, then the mask's a slot: the
    /// trunk's table, raw.
    fn embed(
        &mut self,
        stream: &Arc<CudaStream>,
        blocks: &[DraftBlock<'_>],
        layout: &BlockLayout,
        sizes: &DraftSizes,
    ) -> Res<()> {
        let n = sizes.n;
        let table = self
            .target
            .tensor_bytes("token_embd.weight")
            .ok_or_else(|| err("the trunk's token embedding is missing"))?;
        for at in layout.blocks() {
            embedding_row(
                table,
                n,
                blocks[at.index].id_last as u32,
                &mut self.host_embd,
            )?;
            Cuda::copy_from_host(stream, &self.host_embd, &mut self.x, at.first * n)
                .map_err(err)?;
            for slot in 1..at.rows {
                Cuda::copy(
                    stream,
                    &self.mask_embd,
                    0,
                    &mut self.x,
                    (at.first + slot) * n,
                    n,
                )
                .map_err(err)?;
            }
        }
        Ok(())
    }

    /// The output norm; each block's masked rows gathered, the committed
    /// tokens' left out; over them the trunk's head, raw, the selector's gate
    /// and the head's largest candidates, brought to the host.
    fn candidates(
        &mut self,
        stream: &Arc<CudaStream>,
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
        let k = &model.kernels;
        let hg = &model.hgemm;
        k.norm(
            stream,
            &self.x,
            &self.output_norm,
            Some(&mut self.normed16),
            Some(&mut self.normed),
            t,
            n,
            eps,
        )
        .map_err(err)?;
        let mut masked = 0;
        for block in layout.blocks() {
            let rows = block.rows - 1;
            let from = (block.first + 1) * n;
            Cuda::copy(
                stream,
                &self.normed,
                from,
                &mut self.conv_out,
                masked * n,
                rows * n,
            )
            .map_err(err)?;
            Cuda::copy(
                stream,
                &self.normed16,
                from,
                &mut self.g16,
                masked * n,
                rows * n,
            )
            .map_err(err)?;
            masked += rows;
        }
        {
            // SAFETY: a prefix of a buffer sized for a whole block.
            let x = unsafe { subslice(stream, &self.conv_out, 0, masked * n) };
            k.quantize(stream, &x, &mut self.act, masked, n)
                .map_err(err)?;
            k.mma(
                stream,
                &model.output,
                &self.act,
                &mut self.logits,
                masked,
                vocab,
                n,
            )
            .map_err(err)?;
            hg.gemm(
                stream,
                self.selector_hidden.weight(),
                &self.g16,
                &mut self.selector_gate,
                Some(&mut self.hg_ws),
                masked,
                rank,
                n,
                rank,
                false,
            )
            .map_err(err)?;
        }
        k.top_k(
            stream,
            &self.logits,
            masked,
            vocab,
            top_k,
            &mut self.top_scratch_values,
            &mut self.top_scratch_ids,
            &mut self.top_ids,
            &mut self.top_values,
        )
        .map_err(err)?;
        Cuda::copy_to_host(stream, &self.top_ids, 0, &mut self.host_ids).map_err(err)?;
        Cuda::copy_to_host(stream, &self.top_values, 0, &mut self.host_values).map_err(err)?;
        Cuda::copy_to_host(stream, &self.selector_gate, 0, &mut self.host_gate).map_err(err)?;
        Cuda::synchronize(stream).map_err(err)?;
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
