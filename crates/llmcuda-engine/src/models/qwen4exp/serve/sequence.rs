//! What the runtime keeps of a sequence.

use std::sync::Arc;

use llmcuda_backend::Backend;

use super::super::device::{Device, Stream};
use super::super::{Dflash2Context, Qwen4Checkpoint, Qwen4Model, Qwen4Pass, Qwen4State};
use super::load::Qwen4ExpRuntime;
use crate::cache::residents::Residents;
use crate::image::ImagePlacement;
use crate::sampling::picker::{Output, TokenPicker};
use crate::serving::runtime::RuntimeError;

pub(super) struct Sequence {
    pub(super) state: Qwen4State,
    /// The prompt, then every decoded token the state has consumed.
    pub(super) tokens: Vec<i32>,
    pub(super) prompt_len: usize,
    /// Where the prompt's images are.
    pub(super) images: Vec<ImagePlacement>,
    pub(super) prefilled: usize,
    pub(super) output: Output,
    pub(super) picker: TokenPicker,
    /// Where this sequence can be resumed, ascending.
    pub(super) checkpoints: Vec<Qwen4Checkpoint>,
    /// Tokens drafted for this sequence, how many of them the trunk chose
    /// too, and the windows they were verified in.
    pub(super) drafted: u32,
    pub(super) accepted: u32,
    pub(super) windows: u32,
    /// With a DFlash2 drafter, for a sequence of text: its context.
    pub(super) dflash: Option<Dflash2Context>,
}

impl Sequence {
    /// Whether this sequence takes the likeliest token of the unmasked row,
    /// which the device can choose without the row crossing to the host —
    /// on a forward that chooses there ([`Qwen4Pass::CHOOSES_GREEDY`]).
    pub(super) fn greedy(&self) -> bool {
        Qwen4Pass::CHOOSES_GREEDY && self.picker.greedy()
    }
}

impl Qwen4ExpRuntime {
    /// Keep an ended sequence for a request that begins as it did.
    pub(super) fn retire(&mut self, seq: Sequence) {
        self.residents.keep(
            self.sequences.len(),
            seq.state,
            seq.tokens,
            seq.images,
            seq.checkpoints,
            seq.dflash,
        );
    }

    /// Save `seq`'s carried state when it stands on a retention boundary.
    pub(super) fn checkpoint(
        stream: &Arc<Stream>,
        residents: &mut Residents<Qwen4State, Dflash2Context>,
        seq: &mut Sequence,
    ) -> Result<(), RuntimeError> {
        residents.checkpoint(&seq.state, stream, &mut seq.checkpoints)?;
        Ok(())
    }

    /// Run `tokens` through the pass built for exactly that many — or for a
    /// whole fraction of them, as a group — and when `choose`, pick the
    /// token that follows them.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn advance(
        stream: &Arc<Stream>,
        model: &Qwen4Model,
        pass: &mut Qwen4Pass,
        pass_tokens: &mut Vec<u32>,
        host_logits: &mut [f32],
        scratch: &mut Vec<(f32, u32)>,
        seq: &mut Sequence,
        tokens: &[i32],
        choose: bool,
    ) -> Result<Option<i32>, RuntimeError> {
        pass_tokens.clear();
        pass_tokens.extend(tokens.iter().map(|&t| t as u32));
        if tokens.len() > pass.tokens() {
            pass.run_group(stream, model, &mut seq.state, pass_tokens)?;
        } else {
            pass.run(stream, model, &mut seq.state, pass_tokens)?;
        }
        if !choose {
            return Ok(None);
        }
        if seq.greedy() {
            return Ok(Some(pass.greedy(stream)?));
        }
        Device::copy_to_host(stream, pass.logits(), 0, host_logits)?;
        Ok(Some(seq.picker.pick(host_logits, scratch)))
    }
}
