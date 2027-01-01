//! What the runtime keeps of a sequence.

use std::sync::Arc;

use llmcuda_sched::request::RequestId;
use smallvec::SmallVec;

use super::super::device::{Buffer, Device, Stream};
use super::super::share::Shared;
use super::super::{Dflash2Context, Qwen4Checkpoint, Qwen4Model, Qwen4Pass, Qwen4State, err};
use super::load::Qwen4ExpRuntime;
use crate::cache::residents::Residents;
use crate::cache::snapshots::{SequenceSnapshot, SnapshotArena};
use crate::cache::trail::Trail;
use crate::drafting::DraftTally;
use crate::image::ImagePlacement;
use crate::sampling::HostRow;
use crate::sampling::picker::{Output, TokenPicker};
use crate::serving::runtime::RuntimeError;

/// Snapshots a step took, for the engine to file.
pub(super) type Retained = SmallVec<[(RequestId, Arc<SequenceSnapshot>); 8]>;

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
    /// The snapshots it leaves for any card.
    pub(super) trail: Trail,
    /// The first token, for a request whose whole prompt a snapshot held.
    pub(super) first: Option<i32>,
    pub(super) tally: DraftTally,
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

/// Row `row` of `logits` on the host, in `room`.
pub(super) fn read_row<'a>(
    room: &'a mut HostRow<Device>,
    stream: &Arc<Stream>,
    logits: &Buffer<f32>,
    row: usize,
) -> Result<&'a mut [f32], RuntimeError> {
    room.read(stream, logits, row)
        .map_err(|e| RuntimeError::Driver(Box::new(e)))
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

    /// Save `seq` when it stands on a retention boundary: its carried state
    /// for this card, or all of it into the arena for every card. After a
    /// step's token was emitted, which a snapshot records if any request
    /// that ends there would choose it too.
    pub(super) fn checkpoint(
        stream: &Arc<Stream>,
        model: &Qwen4Model,
        arena: &SnapshotArena,
        residents: &mut Residents<Qwen4State, Dflash2Context>,
        id: RequestId,
        seq: &mut Sequence,
        retained: &mut Retained,
    ) -> Result<(), RuntimeError> {
        residents.checkpoint(&seq.state, stream, &mut seq.checkpoints)?;
        let position = seq.state.position();
        if seq.trail.due(position) {
            let next = seq
                .output
                .next_token()
                .filter(|_| position >= seq.prompt_len && seq.picker.greedy());
            let state = Shared::new(&mut seq.state, model, &seq.tokens);
            let taken = seq.trail.take(&state, stream, arena, next)?;
            retained.extend(taken.map(|snapshot| (id, snapshot)));
        }
        Ok(())
    }

    /// Run `tokens` through the pass built for exactly that many — or for a
    /// whole fraction of them, as a group — and when `choose`, pick the
    /// token that follows them. Without, no logits are asked of the pass.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn advance(
        stream: &Arc<Stream>,
        model: &Qwen4Model,
        pass: &mut Qwen4Pass,
        pass_tokens: &mut Vec<u32>,
        host_logits: &mut HostRow<Device>,
        scratch: &mut Vec<(f32, u32)>,
        seq: &mut Sequence,
        tokens: &[i32],
        choose: bool,
    ) -> Result<Option<i32>, RuntimeError> {
        pass_tokens.clear();
        pass_tokens.extend(tokens.iter().map(|&t| t as u32));
        pass.run_piece(stream, model, &mut seq.state, pass_tokens, choose)?;
        if !choose {
            return Ok(None);
        }
        if seq.greedy() {
            return Ok(Some(pass.greedy(stream)?));
        }
        let logits = pass
            .logits()
            .ok_or_else(|| err("the piece left no logits"))?;
        let logits = read_row(host_logits, stream, logits, 0)?;
        Ok(Some(seq.picker.pick(logits, scratch)))
    }
}
