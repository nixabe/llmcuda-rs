//! The two drafters of a decode step: a DFlash2 file's, and the model's own
//! MTP block.

use std::sync::Arc;

use super::super::device::{Device, Stream};
use super::super::{Dflash2, Dflash2Context, Qwen4Model, Qwen4Pass, Qwen4State, err};
use super::sequence::read_row;
use crate::drafting::{Drafter, Kept, Wanted};
use crate::sampling::HostRow;
use crate::sampling::picker::argmax;
use crate::serving::runtime::RuntimeError;

impl Drafter for Dflash2 {
    type Context = Dflash2Context;
    type Trunk<'a> = (&'a Arc<Stream>, &'a Qwen4Model);
    /// Which pass of the group just run kept the features.
    type Rows<'a> = usize;

    fn propose(
        &mut self,
        (stream, model): Self::Trunk<'_>,
        wanted: &mut [Wanted<'_, Dflash2Context>],
        p_min: f32,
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
                    p_min,
                    block.drafts,
                )?;
            }
        }
        Ok(())
    }

    /// Runs start at a pass's first row. A context that does not reach its
    /// run starts over there: what is behind it was not kept.
    fn keep(
        &mut self,
        (stream, model): Self::Trunk<'_>,
        pass: usize,
        kept: &mut [Kept<'_, Dflash2Context>],
    ) -> Result<(), RuntimeError> {
        for run in kept {
            debug_assert_eq!(run.first, 0);
            if run.context.end() != run.position {
                run.context.restart(run.position);
            }
            self.inject(stream, model, pass, run.rows, run.context, run.position)?;
        }
        Ok(())
    }
}

/// The model's MTP block, for one step. Its caches are in the sequence's
/// state, and it runs on the trunk's passes: a chain of one-row calls, each
/// link's most likely token the next link's.
pub(super) struct MtpBlock<'a> {
    /// The trunk's passes, the narrowest one row.
    pub(super) passes: &'a mut [(usize, Qwen4Pass)],
    /// A row of logits on the host, for a link asked how sure it is.
    pub(super) host_logits: &'a mut HostRow<Device>,
}

impl Drafter for MtpBlock<'_> {
    type Context = Qwen4State;
    type Trunk<'a> = (&'a Arc<Stream>, &'a Qwen4Model);
    /// The tokens of the window the trunk has just run, all of them kept.
    type Rows<'a> = &'a [u32];

    fn propose(
        &mut self,
        (stream, model): Self::Trunk<'_>,
        wanted: &mut [Wanted<'_, Qwen4State>],
        p_min: f32,
    ) -> Result<(), RuntimeError> {
        let step = &mut self
            .passes
            .last_mut()
            .expect("the narrowest pass is one row")
            .1;
        for block in wanted {
            block.drafts.clear();
            for link in 0..block.most {
                let fed = block.drafts.last().copied().unwrap_or(block.last);
                step.draft(stream, model, block.context, fed as u32, link)?;
                // The block's most likely token. Where no probability is
                // asked of it the device chooses, and the row stays there.
                let draft = if Qwen4Pass::CHOOSES_GREEDY && p_min <= 0.0 {
                    step.greedy(stream)?
                } else {
                    let logits = step
                        .logits()
                        .ok_or_else(|| err("the link left no logits"))?;
                    let logits = read_row(self.host_logits, stream, logits, 0)?;
                    let draft = argmax(logits);
                    // A link the block is unsure of ends the chain: what
                    // follows it would be drafted from a guess.
                    if p_min > 0.0 {
                        let top = logits[draft as usize];
                        let mass: f32 = logits.iter().map(|&l| (l - top).exp()).sum();
                        if mass.recip() < p_min {
                            break;
                        }
                    }
                    draft
                };
                block.drafts.push(draft);
            }
            step.end_draft(stream, block.context)?;
        }
        Ok(())
    }

    /// For a window that stood whole. One that did not is taken back and its
    /// kept rows run again, which gives them to the block as any pass does.
    fn keep(
        &mut self,
        (stream, model): Self::Trunk<'_>,
        window: &[u32],
        kept: &mut [Kept<'_, Qwen4State>],
    ) -> Result<(), RuntimeError> {
        let (_, pass) = self
            .passes
            .iter_mut()
            .find(|(rows, _)| *rows == window.len())
            .expect("a window is a pass's rows");
        for run in kept {
            debug_assert_eq!((run.first, run.rows), (0, window.len()));
            pass.catch_up(stream, model, run.context, window)?;
        }
        Ok(())
    }
}
