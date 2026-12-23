//! What the runtime keeps of a sequence.

use std::sync::Arc;

use super::super::device::Stream;
use super::super::dflash2::MuseDraftContext;
use super::super::images::EncodedImages;
use super::super::{MuseCheckpoint, MuseModel, MuseState};
use super::load::MuseGlimmerRuntime;
use crate::cache::residents::Residents;
use crate::image::ImagePlacement;
use crate::sampling::picker::{Output, TokenPicker};
use crate::serving::runtime::RuntimeError;

pub(super) struct Sequence {
    pub(super) state: MuseState,
    /// The prompt, then every decoded token the state has consumed.
    pub(super) tokens: Vec<i32>,
    pub(super) prompt_len: usize,
    pub(super) prefilled: usize,
    pub(super) output: Output,
    pub(super) picker: TokenPicker,
    /// Where this sequence can be resumed, ascending.
    pub(super) checkpoints: Vec<MuseCheckpoint>,
    /// The drafter's context, with a drafter.
    pub(super) dflash: Option<MuseDraftContext>,
    /// Tokens drafted for this sequence, how many of them the trunk chose
    /// too, and the windows they were verified in.
    pub(super) drafted: u32,
    pub(super) accepted: u32,
    pub(super) windows: u32,
    /// Where the prompt's images are.
    pub(super) images: Vec<ImagePlacement>,
    /// Those still to prefill, encoded.
    pub(super) image_rows: Option<EncodedImages>,
}

impl MuseGlimmerRuntime {
    /// Keep an ended sequence for a request that begins as it did.
    pub(super) fn retire(&mut self, seq: Sequence) {
        self.residents.keep(
            self.sequences.len(),
            seq.state,
            seq.tokens,
            seq.images,
            seq.checkpoints,
            None,
        );
    }

    /// Save `seq`'s carried state when it stands on a retention boundary.
    pub(super) fn checkpoint(
        stream: &Arc<Stream>,
        model: &MuseModel,
        residents: &mut Residents<MuseState>,
        seq: &mut Sequence,
    ) -> Result<(), RuntimeError> {
        residents.checkpoint(&seq.state, (stream, model), &mut seq.checkpoints)?;
        Ok(())
    }
}
