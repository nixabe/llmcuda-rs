//! A sequence's images: where they sit, the rows the vision tower made of
//! them, and the rotary positions they give every row of the sequence.
//!
//! An image is a run of positions whose input is the tower's rows in place
//! of a token's embedding, and whose rotary position is two-dimensional:
//! the `(t, h, w)` of `llmcuda_kernels::mrope`, an image advancing time by
//! the longer side of its grid while it takes a cache row a token. The
//! text after one is therefore at a position behind its cache row. A cache
//! row, an indexer block and the n-gram window are by row as they are for
//! text — the n-gram embedding reads an image position as the token the
//! prompt holds there, the file's `ple.image_token_id`
//! (llama.cpp `qwen4exp.cpp`, `llm_graph_input_qwen4exp_ple::set_input`).
//! Only what is rotated changes: the attention's queries and keys, the
//! indexer's queries, and a block key, which goes to its first member's
//! position (`build_rope(pooled_new, new_pool_pos)` there).

use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream};
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_cuda::kernels::gq::{Mrope, Span};
use llmcuda_kernels::mrope::QWEN3_6_SECTIONS;

use super::{MAX_GROUP, Qwen4Error, Qwen4Model, Qwen4State, err};
use crate::image::{ImagePlacement, fill_mrope_triples};

/// The model's rotary sections: Qwen3.6's, which the file repeats
/// (`rope.dimension_sections`).
const SECTIONS: [u32; 3] = QWEN3_6_SECTIONS;

/// One sequence's images.
pub(super) struct Images {
    placements: Vec<ImagePlacement>,
    /// Their rows end to end in placement order, `[tokens][hidden]`.
    rows: CudaSlice<f32>,
    /// A group's passes' triples, `stride` `i32`s a pass: its rows', then
    /// those of the blocks it completes.
    d_mrope: CudaSlice<i32>,
    host: Vec<i32>,
    piece: Vec<i32>,
    stride: usize,
}

impl Qwen4State {
    /// Give the sequence its images: `rows` holds the vision tower's
    /// output for each of `placements` in order, `[tokens][hidden]`.
    /// `widest` is the most positions a pass of this sequence runs. Before
    /// any position an image or anything after it is at; a sequence taken
    /// back to a checkpoint is given them again.
    pub fn set_images(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &Qwen4Model,
        placements: Vec<ImagePlacement>,
        rows: CudaSlice<f32>,
        widest: usize,
    ) -> Result<(), Qwen4Error> {
        let pairs = SECTIONS.iter().sum::<u32>() as usize;
        let (attention, indexer) = (
            model.config.attention.rope_dim as usize,
            model.indexer.rope_dim,
        );
        if attention != 2 * pairs || indexer != 2 * pairs {
            return Err(err(format!(
                "images need {pairs} rotary pairs: the attention rotates {attention} dimensions \
                 and the indexer {indexer}"
            )));
        }
        let tokens: usize = placements.iter().map(ImagePlacement::tokens).sum();
        if rows.len() != tokens * model.streams.hidden {
            return Err(err(format!(
                "{} floats of image rows for {tokens} image positions of {}",
                rows.len(),
                model.streams.hidden
            )));
        }
        if placements.is_empty() {
            self.images = None;
            return Ok(());
        }
        // The MTP block is not given a sequence with images.
        if let Some(mtp) = self.mtp.as_mut() {
            mtp.retire();
        }
        let stride = 3 * (widest + widest / model.indexer.block + 1);
        self.images = Some(Images {
            placements,
            rows,
            d_mrope: Cuda::alloc_zeros::<i32>(stream, stride * MAX_GROUP).map_err(err)?,
            host: Vec::with_capacity(stride * MAX_GROUP),
            piece: Vec::with_capacity(3 * widest),
            stride,
        });
        Ok(())
    }

    /// Make the sequence text alone again.
    pub fn clear_images(&mut self) {
        self.images = None;
    }

    /// The sequence's images' placements, none for a text sequence.
    pub fn image_placements(&self) -> &[ImagePlacement] {
        self.images.as_ref().map_or(&[], |i| &i.placements)
    }
}

impl Images {
    /// Upload the triples of `group` passes of `t` positions from `base`.
    pub(super) fn place(
        &mut self,
        stream: &Arc<CudaStream>,
        base: usize,
        t: usize,
        group: usize,
        block: usize,
    ) -> Result<(), Qwen4Error> {
        let blocks_most = t / block + 1;
        if 3 * (t + blocks_most) > self.stride || group > MAX_GROUP {
            return Err(err(format!(
                "the sequence's images were set for narrower passes than {t} positions"
            )));
        }
        self.host.clear();
        for g in 0..group {
            let at = base + g * t;
            fill_mrope_triples(&self.placements, at, t, &mut self.piece);
            self.host.extend_from_slice(&self.piece);
            // The blocks this pass completes, each at its first member's.
            for b in at / block..(at + t) / block {
                fill_mrope_triples(&self.placements, b * block, 1, &mut self.piece);
                self.host.extend_from_slice(&self.piece);
            }
            self.host.resize((g + 1) * self.stride, 0);
        }
        Cuda::copy_from_host(stream, &self.host, &mut self.d_mrope, 0).map_err(err)
    }

    /// Pass `pass`'s rows' positions, `t` of them.
    pub(super) fn rows_mrope<'a>(&'a self, stream: &'a Arc<CudaStream>, pass: usize) -> Mrope<'a> {
        Mrope {
            triples: Span::of(&self.d_mrope, stream).skip::<i32>(pass * self.stride),
            sections: SECTIONS,
        }
    }

    /// The positions of the blocks pass `pass`, of `t` positions, completes.
    pub(super) fn blocks_mrope<'a>(
        &'a self,
        stream: &'a Arc<CudaStream>,
        pass: usize,
        t: usize,
    ) -> Mrope<'a> {
        Mrope {
            triples: Span::of(&self.d_mrope, stream).skip::<i32>(pass * self.stride + 3 * t),
            sections: SECTIONS,
        }
    }

    /// Put the image rows of positions `at..at + t` over those rows of
    /// `embedding`, `[t][hidden]`.
    pub(super) fn inject(
        &self,
        stream: &Arc<CudaStream>,
        embedding: &mut CudaSlice<f32>,
        at: usize,
        t: usize,
        hidden: usize,
    ) -> Result<(), Qwen4Error> {
        let mut first_row = 0usize;
        for image in &self.placements {
            let (from, to) = (image.start.max(at), image.end().min(at + t));
            if from < to {
                Cuda::copy(
                    stream,
                    &self.rows,
                    (first_row + from - image.start) * hidden,
                    embedding,
                    (from - at) * hidden,
                    (to - from) * hidden,
                )
                .map_err(err)?;
            }
            first_row += image.tokens();
        }
        Ok(())
    }
}
