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

use llmcuda_backend::Backend;
use llmcuda_hip::Hip;
use llmcuda_hip::kernels::gq::{Mrope, Span};
use llmcuda_hip::{HipBuffer, HipStream};

use super::placements::SECTIONS;
use super::{MAX_GROUP, Qwen4Error, Qwen4Model, Qwen4State, err};
use crate::image::{ImagePlacement, fill_mrope_triples};

/// One sequence's images.
pub(super) struct Images {
    placements: Vec<ImagePlacement>,
    /// Which of them is the first with rows: those before it were read.
    first: usize,
    /// The rows of the rest end to end in placement order,
    /// `[tokens][hidden]`; none if they were all read.
    rows: Option<HipBuffer<f32>>,
    /// A group's passes' triples, `stride` `i32`s a pass: its rows', then
    /// those of the blocks it completes.
    d_mrope: HipBuffer<i32>,
    host: Vec<i32>,
    piece: Vec<i32>,
    stride: usize,
}

impl Qwen4State {
    /// Give the sequence its images: `rows` holds the vision tower's
    /// output for each of `placements` that ends after position `read`, in
    /// order, `[tokens][hidden]`; the sequence runs nothing before `read`.
    /// `widest` is the most positions a pass of this sequence runs. Before
    /// any position an image or anything after it is at; a sequence taken
    /// back to a checkpoint is given them again.
    pub fn set_images(
        &mut self,
        stream: &Arc<HipStream>,
        model: &Qwen4Model,
        placements: Vec<ImagePlacement>,
        read: usize,
        rows: Option<HipBuffer<f32>>,
        widest: usize,
    ) -> Result<(), Qwen4Error> {
        let floats = rows.as_ref().map_or(0, |rows| rows.len());
        let Some(first) = self.accept_images(model, &placements, read, floats)? else {
            self.images = None;
            return Ok(());
        };
        let stride = 3 * (widest + widest / model.indexer.block + 1);
        self.images = Some(Images {
            placements,
            first,
            rows,
            d_mrope: Hip::alloc_zeros::<i32>(stream, stride * MAX_GROUP).map_err(err)?,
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
        stream: &Arc<HipStream>,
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
        Hip::copy_from_host(stream, &self.host, &mut self.d_mrope, 0).map_err(err)
    }

    /// Pass `pass`'s rows' positions, `t` of them.
    pub(super) fn rows_mrope<'a>(&'a self, stream: &'a Arc<HipStream>, pass: usize) -> Mrope<'a> {
        Mrope {
            triples: Span::of(&self.d_mrope, stream).skip::<i32>(pass * self.stride),
            sections: SECTIONS,
        }
    }

    /// The positions of the blocks pass `pass`, of `t` positions, completes.
    pub(super) fn blocks_mrope<'a>(
        &'a self,
        stream: &'a Arc<HipStream>,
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
        stream: &Arc<HipStream>,
        embedding: &mut HipBuffer<f32>,
        at: usize,
        t: usize,
        hidden: usize,
    ) -> Result<(), Qwen4Error> {
        let Some(rows) = &self.rows else {
            return Ok(());
        };
        let mut first_row = 0usize;
        for image in &self.placements[self.first..] {
            let (from, to) = (image.start.max(at), image.end().min(at + t));
            if from < to {
                Hip::copy(
                    stream,
                    rows,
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
