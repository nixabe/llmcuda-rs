//! The DSpark drafter in a decode step.

use std::sync::Arc;

use super::super::InklingModel;
use super::super::device::{Buffer, Stream};
use super::super::dspark::{DSpark, DSparkContext};
use crate::drafting::{Drafter, Kept, Wanted};
use crate::serving::runtime::RuntimeError;

impl Drafter for DSpark {
    type Context = DSparkContext;
    type Trunk<'a> = (&'a Arc<Stream>, &'a InklingModel);
    /// The taps a pass kept, `[taps][rows][hidden]`, and its rows.
    type Rows<'a> = (&'a Buffer<f32>, usize);

    /// How long a draft is worth making is the sequence's policy's to say;
    /// `p_min` is not read.
    fn propose(
        &mut self,
        (stream, model): Self::Trunk<'_>,
        wanted: &mut [Wanted<'_, DSparkContext>],
        _p_min: f32,
    ) -> Result<(), RuntimeError> {
        for block in wanted {
            block.drafts.clear();
            if block.most > 0 {
                self.draft(
                    stream,
                    model,
                    block.context,
                    block.last,
                    block.most,
                    block.position,
                    block.drafts,
                )?;
            }
        }
        Ok(())
    }

    fn keep(
        &mut self,
        (stream, model): Self::Trunk<'_>,
        (planes, rows): Self::Rows<'_>,
        kept: &mut [Kept<'_, DSparkContext>],
    ) -> Result<(), RuntimeError> {
        for run in kept {
            self.inject(
                stream,
                model,
                planes,
                rows,
                run.first,
                run.rows,
                run.context,
                run.position,
            )?;
        }
        Ok(())
    }
}
