//! A block of drafts for each of several sequences.

use std::sync::Arc;

use cudarc::driver::CudaStream;
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;

use super::super::{MuseModel, Res, err};
use super::context::MuseDraftContext;
use super::load::{MuseDflash2, drafts_for, selector_row};
use crate::device::cuda::viewslice::subslice;
use crate::drafting::Wanted;
use crate::drafting::dflash2::{BlockLayout, DraftSizes, MAX_BLOCK_ROWS, WantedBlock};

/// One sequence's block in [`MuseDflash2::draft_many`].
pub(super) type DraftBlock<'a> = Wanted<'a, MuseDraftContext>;

impl MuseDflash2 {
    /// Draft for several sequences in one pass: up to `most` tokens to
    /// follow each one's `last`, the token at its `position`, every matrix
    /// applied to all the blocks' rows in one product and each block's rows
    /// read its own context and one another. A block whose context does not
    /// reach its position, or that asks for nothing, drafts nothing. The
    /// blocks' rows, a token and its drafts each, are at most a block's.
    /// With `p_min` above zero a block ends before the first token the
    /// selector gives less than that. `model` must be a trunk of the width
    /// and the vocabulary this was loaded for.
    pub fn draft_many(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &MuseModel,
        blocks: &mut [DraftBlock<'_>],
        p_min: f32,
    ) -> Res<()> {
        for block in blocks.iter_mut() {
            block.drafts.clear();
        }
        drafts_for(&self.config, model)?;
        let layout = BlockLayout::new(
            &self.config,
            blocks.iter().map(|block| WantedBlock {
                id_last: block.last,
                n_draft: block.most,
                reached: block.context.reaches(block.position),
            }),
        )
        .map_err(err)?;
        if layout.blocks().is_empty() {
            return Ok(());
        }
        let sizes = &DraftSizes::new(&self.config);
        let starts = self.place(stream, model, blocks, &layout, sizes)?;
        for li in 0..self.layers.len() {
            self.attention(stream, model, li, blocks, &layout, &starts, sizes)?;
            self.feed_forward(stream, model, li, &layout, sizes)?;
        }
        self.candidates(stream, model, &layout, sizes)?;
        self.select(blocks, &layout, sizes, p_min)
    }

    /// Where each block's rows go, and for each row where its keys start,
    /// which this gives, and its deepest key from there: a row reads the
    /// context its window reaches and every row of its block. Positions hold
    /// a block's position and write row, then a row's deepest key, then a
    /// row's token: each block's committed one and the mask's a slot, whose
    /// embeddings are the trunk's, raw.
    fn place(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &MuseModel,
        blocks: &mut [DraftBlock<'_>],
        layout: &BlockLayout,
        sizes: &DraftSizes,
    ) -> Res<[usize; MAX_BLOCK_ROWS]> {
        let DraftSizes { n, kv, window, .. } = *sizes;
        let live = layout.blocks();
        let tokens = 2 * live.len() + layout.rows;
        let mut starts = [0usize; MAX_BLOCK_ROWS];
        for (a, at) in live.iter().enumerate() {
            let block = &mut blocks[at.index];
            let rows = at.rows;
            block.context.make_room(stream, block.position, rows, kv)?;
            self.host_positions[2 * a] = block.position as i32;
            self.host_positions[2 * a + 1] = (block.position - block.context.held.base) as i32;
            if block.last as u32 as usize >= model.vocab {
                return Err(err("a token outside the embedding table"));
            }
            for j in 0..rows {
                let r = at.first + j;
                self.host_positions[tokens + r] = match j {
                    0 => block.last,
                    _ => self.config.mask_token as i32,
                };
                starts[r] = block
                    .context
                    .held
                    .first()
                    .max((block.position + j + 1).saturating_sub(window));
                self.host_positions[2 * live.len() + r] =
                    (block.position + rows - 1 - starts[r]) as i32;
            }
        }
        Cuda::copy_from_host(
            stream,
            &self.host_positions[..tokens + layout.rows],
            &mut self.positions,
            0,
        )
        .map_err(err)?;
        // SAFETY: the tokens just copied, inside `positions`, each a row of
        // the trunk's table: the mask's was held at load to a vocabulary that
        // `draft_many` found to be this trunk's.
        unsafe {
            let tokens = subslice(stream, &self.positions, tokens, layout.rows);
            (model.kernels).gather(stream, &model.embed, &tokens, &mut self.x, layout.rows, n)
        }
        .map_err(err)?;
        Ok(starts)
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
        // One wait for the three, which land in page-locked memory.
        let (picks, gates) = (masked * top_k, masked * rank);
        Cuda::copy_to_pinned(stream, &self.top_ids, 0, &mut self.host_ids, 0, picks)
            .and_then(|()| {
                Cuda::copy_to_pinned(stream, &self.top_values, 0, &mut self.host_values, 0, picks)
            })
            .and_then(|()| {
                Cuda::copy_to_pinned(
                    stream,
                    &self.selector_gate,
                    0,
                    &mut self.host_gate,
                    0,
                    gates,
                )
            })
            .and_then(|()| Cuda::synchronize(stream))
            .map_err(err)
    }

    /// Each block's selector walk: a candidate's logit and its pairing with
    /// the token chosen before it.
    fn select(
        &mut self,
        blocks: &mut [DraftBlock<'_>],
        layout: &BlockLayout,
        sizes: &DraftSizes,
        p_min: f32,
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
        let ids = Cuda::host_slice(&self.host_ids).map_err(err)?;
        let values = Cuda::host_slice(&self.host_values).map_err(err)?;
        let gate = Cuda::host_slice(&self.host_gate).map_err(err)?;
        let mut from = 0;
        for block in layout.blocks() {
            let wanted = &mut blocks[block.index];
            let to = from + block.rows - 1;
            self.host_candidates.clear();
            self.host_candidates
                .extend(ids[from * top_k..to * top_k].iter().map(|&id| id as u32));
            self.picked.clear();
            llmcuda_kernels::dflash2::select(
                wanted.last as u32,
                &self.host_candidates,
                &values[from * top_k..to * top_k],
                &gate[from * rank..to * rank],
                top_k,
                rank,
                &mut |token, into| selector_row(prev, token, into),
                &mut |token, into| selector_row(next, token, into),
                p_min,
                &mut self.picked,
            );
            wanted
                .drafts
                .extend(self.picked.iter().map(|&token| token as i32));
            from = to;
        }
        Ok(())
    }
}
