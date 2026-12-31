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
//! Only what is rotated changes: the attention's queries and keys (the
//! attention block's own `RopeSource::PerToken`), the indexer's queries,
//! and a block key, which goes to its first member's position
//! (`build_rope(pooled_new, new_pool_pos)` there). The indexer's kernels
//! normalize those without rotating, and `q4s_mrope_rotate` turns them.
//!
//! The same design as the HIP forward's (`qwen4exp/hip/images.rs`). A text
//! sequence has none of this and runs the launches it always did.

use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream};
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;

use super::{Qwen4Error, Qwen4Model, Qwen4State, err};
use crate::image::{ImagePlacement, fill_mrope_triples};

/// One sequence's images.
pub(super) struct Images {
    placements: Vec<ImagePlacement>,
    /// Which of them is the first with rows: those before it were read.
    first: usize,
    /// The rows of the rest end to end in placement order,
    /// `[tokens][hidden]`; none if they were all read.
    rows: Option<CudaSlice<f32>>,
    /// The running pass's rows' triples, `[widest][3]`.
    pub(super) d_rows: CudaSlice<i32>,
    /// The triples of the blocks the running pass completes, each its
    /// first member's, `[widest / block + 1][3]`.
    pub(super) d_blocks: CudaSlice<i32>,
    /// How many blocks the running pass completes, and the first.
    pub(super) blocks: usize,
    pub(super) first_block: usize,
    host: Vec<i32>,
    piece: Vec<i32>,
    widest: usize,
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
        stream: &Arc<CudaStream>,
        model: &Qwen4Model,
        placements: Vec<ImagePlacement>,
        read: usize,
        rows: Option<CudaSlice<f32>>,
        widest: usize,
    ) -> Result<(), Qwen4Error> {
        let floats = rows.as_ref().map_or(0, |rows| rows.len());
        let Some(first) = self.accept_images(model, &placements, read, floats)? else {
            self.images = None;
            return Ok(());
        };
        let blocks_most = widest / model.indexer.block + 1;
        self.images = Some(Images {
            placements,
            first,
            rows,
            d_rows: Cuda::alloc_zeros::<i32>(stream, 3 * widest).map_err(err)?,
            d_blocks: Cuda::alloc_zeros::<i32>(stream, 3 * blocks_most).map_err(err)?,
            blocks: 0,
            first_block: 0,
            host: Vec::with_capacity(3 * (widest + blocks_most)),
            piece: Vec::with_capacity(3 * widest),
            widest,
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
    /// Upload the triples of a pass of `t` positions from `at`: its rows',
    /// and those of the blocks of `block` positions it completes.
    pub(super) fn place(
        &mut self,
        stream: &Arc<CudaStream>,
        at: usize,
        t: usize,
        block: usize,
    ) -> Result<(), Qwen4Error> {
        if t > self.widest {
            return Err(err(format!(
                "the sequence's images were set for passes of up to {} positions, not {t}",
                self.widest
            )));
        }
        fill_mrope_triples(&self.placements, at, t, &mut self.piece);
        Cuda::copy_from_host(stream, &self.piece, &mut self.d_rows, 0).map_err(err)?;
        self.first_block = at / block;
        self.blocks = (at + t) / block - self.first_block;
        self.host.clear();
        for b in self.first_block..self.first_block + self.blocks {
            fill_mrope_triples(&self.placements, b * block, 1, &mut self.piece);
            self.host.extend_from_slice(&self.piece);
        }
        if !self.host.is_empty() {
            Cuda::copy_from_host(stream, &self.host, &mut self.d_blocks, 0).map_err(err)?;
        }
        Ok(())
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
        let Some(rows) = &self.rows else {
            return Ok(());
        };
        let mut first_row = 0usize;
        for image in &self.placements[self.first..] {
            let (from, to) = (image.start.max(at), image.end().min(at + t));
            if from < to {
                Cuda::copy(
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
