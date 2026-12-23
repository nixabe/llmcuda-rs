//! The DFlash2 drafter in a decode step.

use std::sync::Arc;

use super::super::MuseModel;
use super::super::device::Stream;
use super::super::dflash2::{MuseDflash2, MuseDraftContext};
use crate::drafting::{Drafter, Kept, Wanted};
use crate::serving::runtime::RuntimeError;

impl Drafter for MuseDflash2 {
    type Context = MuseDraftContext;
    type Trunk<'a> = (&'a Arc<Stream>, &'a MuseModel);
    /// The pass's taps took its rows in as it ran.
    type Rows<'a> = ();

    fn propose(
        &mut self,
        (stream, model): Self::Trunk<'_>,
        wanted: &mut [Wanted<'_, MuseDraftContext>],
        p_min: f32,
    ) -> Result<(), RuntimeError> {
        Ok(self.draft_many(stream, model, wanted, p_min)?)
    }

    /// A context that does not reach its run starts over there.
    fn keep(
        &mut self,
        (stream, model): Self::Trunk<'_>,
        (): (),
        kept: &mut [Kept<'_, MuseDraftContext>],
    ) -> Result<(), RuntimeError> {
        for run in kept.iter_mut() {
            if run.context.end() != run.position {
                run.context.restart(run.position);
            }
        }
        Ok(self.inject_many(stream, model, kept)?)
    }
}
