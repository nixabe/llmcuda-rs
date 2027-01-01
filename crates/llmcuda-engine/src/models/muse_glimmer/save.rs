//! What a sequence's checkpoint is to the shared cache code, over either
//! forward.

use std::sync::Arc;

use super::device::Stream;
use super::dflash2::MuseDraftContext;
use super::{MuseCheckpoint, MuseError, MuseModel, MuseState, err};
use crate::cache::residents::Footprint;
use crate::cache::{Saved, SequenceSave};

impl Footprint for MuseState {
    fn per_position(&self, _: usize) -> usize {
        self.position_bytes()
    }

    fn besides(&self, _: usize) -> usize {
        self.bytes() - self.position_bytes() * MuseState::max_seq(self)
    }
}

impl Footprint for MuseDraftContext {
    fn per_position(&self, _: usize) -> usize {
        0
    }

    fn besides(&self, _: usize) -> usize {
        self.bytes()
    }
}

impl SequenceSave for MuseState {
    type With<'a> = (&'a Arc<Stream>, &'a MuseModel);
    type Saved = MuseCheckpoint;
    type Error = MuseError;

    fn position(&self) -> usize {
        MuseState::position(self)
    }

    fn max_seq(&self) -> usize {
        MuseState::max_seq(self)
    }

    fn save(
        &self,
        (stream, model): Self::With<'_>,
        into: &mut MuseCheckpoint,
    ) -> Result<(), MuseError> {
        MuseState::save(self, stream, model, into)
    }

    fn restore(
        &mut self,
        (stream, model): Self::With<'_>,
        from: &MuseCheckpoint,
    ) -> Result<(), MuseError> {
        self.rewind(stream, model, from)
    }

    /// Within the rings' slack.
    fn go_back(&mut self, (_, model): Self::With<'_>, position: usize) -> Result<(), MuseError> {
        if self.rewind_in_place(model, position) {
            Ok(())
        } else {
            Err(err("a resume past the rings' slack"))
        }
    }
}

impl Saved for MuseCheckpoint {
    fn position(&self) -> usize {
        MuseCheckpoint::position(self)
    }
}
