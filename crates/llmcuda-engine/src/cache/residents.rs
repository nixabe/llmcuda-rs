//! Ended sequences whose caches stay on the device, and the checkpoints a
//! later request resumes one at.
//!
//! A model whose caches are written a position at a time and never revised
//! can go back to an earlier position with little more than what it carries
//! from one position to the next: that is a checkpoint, saved in host memory
//! or a part of the card's own at every retention boundary a sequence passes. A request whose prompt
//! begins as an ended sequence did takes that sequence's caches over, goes
//! back to the furthest position the two share that can be restored, and
//! prefills the rest. At most the checkpoints leave the device, and a
//! sequence is found only on the card that ran it.
//!
//! This is the bookkeeping alone, and touches no device: what a state or a
//! checkpoint holds, and how one is copied to the other, is the model's.

use std::sync::Arc;

use llmcuda_sched::request::RequestId;
use parking_lot::RwLock;

use super::{Held, PrefixCache, Prompt, Saved, SequenceSave};
use crate::image::ImagePlacement;

/// How many positions two sequences of tokens and images begin with alike.
///
/// An image is the same token at every one of its positions whatever the
/// picture, so the two share nothing from the first image that is not in
/// both, at the same place, with the same content.
fn shared(
    (tokens, images): (&[i32], &[ImagePlacement]),
    (other_tokens, other_images): (&[i32], &[ImagePlacement]),
) -> usize {
    let shared = tokens
        .iter()
        .zip(other_tokens)
        .take_while(|(a, b)| a == b)
        .count();
    for at in 0..images.len().max(other_images.len()) {
        let (a, b) = (images.get(at), other_images.get(at));
        if a != b {
            let starts = a.into_iter().chain(b).map(|image| image.start);
            return shared.min(starts.min().unwrap_or(shared));
        }
    }
    shared
}

/// What a request is held against to find an ended sequence: all of it but
/// what is on the device.
#[derive(Debug)]
struct Name {
    /// The tokens the state consumed, one a position.
    tokens: Vec<i32>,
    images: Vec<ImagePlacement>,
    /// Positions it has a checkpoint at, ascending.
    checkpoints: Vec<usize>,
    /// Positions its state can hold.
    max_seq: usize,
}

impl Name {
    /// How many positions it shares with `prompt`, for a request of `full`
    /// positions in all. None that its state cannot hold.
    fn shared(&self, prompt: Prompt<'_>, full: usize) -> usize {
        if self.max_seq < full {
            return 0;
        }
        shared((&self.tokens, &self.images), (prompt.tokens, prompt.images))
    }

    /// Where a request for `prompt`, of `full` positions in all, resumes it.
    fn resume(
        &self,
        prompt: Prompt<'_>,
        full: usize,
        in_place: Option<usize>,
    ) -> Option<ResumePoint> {
        if self.max_seq < full {
            return None;
        }
        resume_point(
            (&self.tokens, &self.images),
            (prompt.tokens, prompt.images),
            self.checkpoints.iter().copied(),
            in_place,
        )
    }
}

/// The names of a card's ended sequences, for a thread other than the one
/// that has the device: the router asks every card what it holds of a
/// prompt, and must not wait out a pass for the answer.
#[derive(Debug)]
pub(crate) struct ResidentIndex {
    in_place: Option<usize>,
    names: RwLock<Vec<Arc<Name>>>,
}

impl PrefixCache for ResidentIndex {
    fn held(&self, prompt: Prompt<'_>, full: usize) -> Held {
        let names = self.names.read();
        let resume = names
            .iter()
            .filter_map(|name| name.resume(prompt, full, self.in_place))
            .map(|at| at.position);
        Held {
            matched: names
                .iter()
                .map(|name| name.shared(prompt, full))
                .max()
                .unwrap_or(0),
            resume: resume.max().unwrap_or(0),
        }
    }
}

/// An ended sequence, its state still on the device for a request that
/// begins as it did.
pub(crate) struct Resident<S: SequenceSave, D> {
    pub state: S,
    name: Arc<Name>,
    /// Where it can be resumed, ascending.
    pub checkpoints: Vec<S::Saved>,
    /// Its drafter's context, for a model whose drafter can go back too.
    pub drafter: Option<D>,
    /// When it ended, on the runtime's clock: the oldest gives way first.
    retired: u64,
}

/// Where a request may resume a resident: at one of its checkpoints or, with
/// none, in place, at a position its state still covers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ResumePoint {
    checkpoint: Option<usize>,
    position: usize,
}

/// A resident a request may resume, and at which position.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Found {
    resident: usize,
    checkpoint: Option<usize>,
    pub position: usize,
}

/// How a runtime keeps sequences.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Retention {
    /// Positions between checkpoints. Zero takes none.
    pub interval: usize,
    /// Sequences the device holds caches for at once, live and ended.
    pub width: usize,
    /// Positions a kept sequence's caches are made for: a slot's share of
    /// the context, so that any request the slot admits can take it over.
    pub ceiling: usize,
    /// Positions a state can go back in place, without a checkpoint. `None`
    /// for a model that cannot, whose sequences are kept only with one.
    pub in_place: Option<usize>,
    /// Whether the model also files snapshots of its sequences where every
    /// card finds them ([`Residents::take_sharing`]). A sequence is then
    /// kept without a checkpoint of its own.
    pub snapshots: bool,
}

/// What a sequence takes of its device's memory, so that room for one more is
/// made only where there can be enough. Of several devices that have a part of
/// it each may have another: the layers of one may attend more often.
pub(crate) trait Footprint {
    /// On how many devices it is.
    fn devices(&self) -> usize {
        1
    }

    /// Bytes of `device` for each position it is made for.
    fn per_position(&self, device: usize) -> usize;

    /// Bytes of `device` besides, whatever its length.
    fn besides(&self, device: usize) -> usize;

    /// Bytes of `device` for one like it made for `positions`.
    fn made_for(&self, device: usize, positions: usize) -> usize {
        self.besides(device) + self.per_position(device) * positions
    }
}

/// No drafter.
impl Footprint for () {
    fn per_position(&self, _: usize) -> usize {
        0
    }

    fn besides(&self, _: usize) -> usize {
        0
    }
}

/// The device has no room for a sequence, whichever of the kept ones went.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct NoRoom;

/// A card's ended sequences and its checkpoint buffers.
///
/// With the live sequences, which the runtime holds, never more than
/// [`Retention::width`]: each has a whole sequence's caches.
pub(crate) struct Residents<S: SequenceSave, D = ()> {
    retention: Retention,
    kept: Vec<Resident<S, D>>,
    /// The names of `kept`, as it is.
    index: Arc<ResidentIndex>,
    /// Checkpoint buffers no sequence holds.
    spare: Vec<S::Saved>,
    /// Most checkpoints one sequence takes before it thins its own.
    per_sequence: usize,
    clock: u64,
}

/// Which of a sequence's checkpoints, at `positions` ascending, gives way to
/// a new one at `incoming` when there is no buffer free: the one whose
/// neighbours are closest together, the earliest of equals.
///
/// What is left is spaced evenly, at twice the distance each time the
/// sequence outgrows its buffers, and always includes the newest — which is
/// the one a conversation's next turn resumes from.
fn thinned(positions: impl Iterator<Item = usize>, incoming: usize) -> Option<usize> {
    let mut best: Option<(usize, usize)> = None;
    let mut before = 0;
    let mut positions = positions.enumerate().peekable();
    while let Some((index, at)) = positions.next() {
        let after = positions.peek().map_or(incoming, |&(_, next)| next);
        let gap = after - before;
        if best.is_none_or(|(least, _)| gap < least) {
            best = Some((gap, index));
        }
        before = at;
    }
    best.map(|(_, index)| index)
}

/// Where a request for `prompt` resumes a sequence that consumed `held`:
/// inside what the two share and before the prompt's last token — whose
/// logits are the first output's, so it is always run — at the furthest of
/// the last checkpoint there (at `positions` ascending) and, when the state
/// can go back that far in place, the shared length itself.
fn resume_point(
    held: (&[i32], &[ImagePlacement]),
    prompt: (&[i32], &[ImagePlacement]),
    positions: impl Iterator<Item = usize>,
    in_place: Option<usize>,
) -> Option<ResumePoint> {
    let shared = shared(held, prompt);
    let limit = shared.min(prompt.0.len().saturating_sub(1));
    let checkpoint = positions
        .enumerate()
        .take_while(|&(_, at)| at <= limit)
        .last()
        .map(|(index, position)| ResumePoint {
            checkpoint: Some(index),
            position,
        });
    let in_place = in_place
        .filter(|&slack| limit > 0 && held.0.len() - limit <= slack)
        .map(|_| ResumePoint {
            checkpoint: None,
            position: limit,
        });
    match (checkpoint, in_place) {
        (Some(c), Some(i)) => Some(if i.position > c.position { i } else { c }),
        (c, i) => c.or(i),
    }
}

impl<S: SequenceSave, D> Residents<S, D> {
    /// Keep sequences by `retention`, with `buffers` to save checkpoints in.
    /// Without a buffer no checkpoint is taken, whatever the interval.
    pub(crate) fn new(mut retention: Retention, buffers: Vec<S::Saved>) -> Self {
        retention.interval = if buffers.is_empty() && !retention.snapshots {
            0
        } else {
            retention.interval.max(1)
        };
        Self {
            kept: Vec::with_capacity(retention.width),
            per_sequence: (buffers.len() / retention.width).max(1),
            spare: buffers,
            clock: 0,
            index: Arc::new(ResidentIndex {
                in_place: retention.in_place,
                names: RwLock::new(Vec::with_capacity(retention.width)),
            }),
            retention,
        }
    }

    /// What is kept, for the router.
    pub(crate) fn index(&self) -> Arc<ResidentIndex> {
        Arc::clone(&self.index)
    }

    /// Bring the index up to what is kept.
    fn reindex(&self) {
        let mut names = self.index.names.write();
        names.clear();
        names.extend(self.kept.iter().map(|resident| Arc::clone(&resident.name)));
    }

    /// Of `left` positions to run from `at`, how many before the next
    /// retention boundary: a pass ends at one and never crosses it, the
    /// state there being what a checkpoint holds.
    pub(crate) fn before_boundary(&self, at: usize, left: usize) -> usize {
        match self.retention.interval {
            0 => left,
            interval => left.min(interval - at % interval),
        }
    }

    /// Positions to make a new sequence's caches for, that needs `full`.
    pub(crate) fn capacity(&self, full: usize) -> usize {
        if self.retention.interval > 0 {
            full.max(self.retention.ceiling)
        } else {
            full
        }
    }

    /// Checkpoints for a new sequence: none yet, with room for its share.
    pub(crate) fn no_checkpoints(&self) -> Vec<S::Saved> {
        Vec::with_capacity(self.per_sequence)
    }

    /// The resident `prompt` shares the most restorable positions with, of
    /// those whose state holds `full` positions.
    pub(crate) fn find(&self, prompt: Prompt<'_>, full: usize) -> Option<Found> {
        self.kept
            .iter()
            .enumerate()
            .filter_map(|(index, resident)| {
                let at = resident
                    .name
                    .resume(prompt, full, self.retention.in_place)?;
                Some(Found {
                    resident: index,
                    checkpoint: at.checkpoint,
                    position: at.position,
                })
            })
            .max_by_key(|found| found.position)
    }

    /// Take over the resident `found` names, its state put back at
    /// `found.position`. The checkpoints past that position go back to the
    /// spare buffers, and all of them if the state cannot be restored.
    pub(crate) fn take(
        &mut self,
        found: Found,
        with: S::With<'_>,
    ) -> Result<Resident<S, D>, S::Error> {
        self.take_back(found, |resident| match found.checkpoint {
            Some(index) => resident.state.restore(with, &resident.checkpoints[index]),
            None => resident.state.go_back(with, found.position),
        })
    }

    /// [`Self::take`], or from the last checkpoint before `found.position`
    /// where the state turns out not to go back that far in place: that much
    /// of the prompt is read again and not all of it. The state's own
    /// position says where it is.
    #[cfg(any(feature = "cuda", test))]
    pub(crate) fn take_near(
        &mut self,
        found: Found,
        with: S::With<'_>,
    ) -> Result<Resident<S, D>, S::Error> {
        if found.checkpoint.is_some() {
            return self.take(found, with);
        }
        self.take_back(found, |resident| {
            let refused = resident.state.go_back(with, found.position);
            match (refused, resident.checkpoints.last()) {
                (Err(_), Some(last)) => resident.state.restore(with, last),
                (went, _) => went,
            }
        })
    }

    /// Take over the resident `found` names, with the checkpoints it has up
    /// to there and its state where `back` puts it.
    fn take_back(
        &mut self,
        found: Found,
        back: impl FnOnce(&mut Resident<S, D>) -> Result<(), S::Error>,
    ) -> Result<Resident<S, D>, S::Error> {
        let mut resident = self.kept.swap_remove(found.resident);
        self.reindex();
        let keep = resident
            .checkpoints
            .iter()
            .take_while(|c| c.position() <= found.position)
            .count();
        self.spare.extend(resident.checkpoints.drain(keep..));
        match back(&mut resident) {
            Ok(()) => Ok(resident),
            Err(error) => {
                self.spare.append(&mut resident.checkpoints);
                Err(error)
            }
        }
    }

    /// Take over the resident whose caches hold the first `position` tokens
    /// of `prompt`, for a request of `full` positions in all: the one that
    /// shares the most. Its state is still at its own end, and the caller's
    /// to put back at `position`.
    pub(crate) fn take_sharing(
        &mut self,
        prompt: Prompt<'_>,
        position: usize,
        full: usize,
    ) -> Option<Resident<S, D>> {
        let (index, shared) = self
            .kept
            .iter()
            .map(|resident| resident.name.shared(prompt, full))
            .enumerate()
            .max_by_key(|&(_, shared)| shared)?;
        if shared < position {
            return None;
        }
        let mut resident = self.kept.swap_remove(index);
        self.reindex();
        let keep = resident
            .checkpoints
            .iter()
            .take_while(|c| c.position() <= position)
            .count();
        self.spare.extend(resident.checkpoints.drain(keep..));
        Some(resident)
    }

    /// Free the oldest residents until a sequence more than the `live` ones
    /// fits. Whether it does.
    pub(crate) fn make_room(&mut self, live: usize) -> bool {
        while live + self.kept.len() >= self.retention.width {
            if !self.free_oldest() {
                return false;
            }
        }
        true
    }

    /// Free the resident that ended first, if there is one.
    fn free_oldest(&mut self) -> bool {
        let oldest = (0..self.kept.len()).min_by_key(|&index| self.kept[index].retired);
        let Some(index) = oldest else {
            return false;
        };
        let mut resident = self.kept.swap_remove(index);
        self.reindex();
        self.spare.append(&mut resident.checkpoints);
        true
    }

    /// Keep a sequence that has ended, `live` others still running. Not one
    /// nothing could resume.
    pub(crate) fn keep(
        &mut self,
        live: usize,
        state: S,
        mut tokens: Vec<i32>,
        images: Vec<ImagePlacement>,
        mut checkpoints: Vec<S::Saved>,
        drafter: Option<D>,
    ) {
        let Retention {
            interval,
            ceiling,
            in_place,
            snapshots,
            ..
        } = self.retention;
        if (checkpoints.is_empty() && in_place.is_none() && !snapshots)
            || (interval == 0 && ceiling == 0)
        {
            return;
        }
        if !self.make_room(live) {
            self.spare.append(&mut checkpoints);
            return;
        }
        // A cancelled prefill consumed less than its prompt.
        tokens.truncate(state.position());
        self.clock += 1;
        self.kept.push(Resident {
            name: Arc::new(Name {
                tokens,
                images,
                checkpoints: checkpoints.iter().map(Saved::position).collect(),
                max_seq: state.max_seq(),
            }),
            state,
            checkpoints,
            drafter,
            retired: self.clock,
        });
        self.reindex();
    }

    /// Save `state` when it stands on a retention boundary: into a spare
    /// buffer or, the sequence having its share, into the one of its own
    /// `checkpoints` that [`thinned`] gives up.
    pub(crate) fn checkpoint(
        &mut self,
        state: &S,
        with: S::With<'_>,
        checkpoints: &mut Vec<S::Saved>,
    ) -> Result<(), S::Error> {
        let at = state.position();
        let interval = self.retention.interval;
        if interval == 0 || at == 0 || !at.is_multiple_of(interval) {
            return Ok(());
        }
        let mut buffer = if checkpoints.len() < self.per_sequence
            && let Some(buffer) = self.spare.pop()
        {
            buffer
        } else if let Some(index) = thinned(checkpoints.iter().map(Saved::position), at) {
            checkpoints.remove(index)
        } else {
            return Ok(());
        };
        match state.save(with, &mut buffer) {
            Ok(()) => {
                checkpoints.push(buffer);
                Ok(())
            }
            Err(error) => {
                self.spare.push(buffer);
                Err(error)
            }
        }
    }
}

/// Say that request `id` resumes at `position` of its `prompt` tokens.
pub(crate) fn log_resume(model: &str, id: RequestId, position: usize, prompt: usize) {
    tracing::info!(
        "{model}: request {} resumes at {position} of its {prompt} prompt tokens",
        id.0,
    );
}

impl<S: SequenceSave + Footprint, D: Footprint> Residents<S, D> {
    /// Whether the device was planned for a new sequence made for `positions`
    /// beside the `live` ones and those kept: each has a slot's share at most.
    pub(crate) fn planned(&self, positions: usize, live: impl Iterator<Item = usize>) -> bool {
        let share = self.retention.ceiling;
        let kept = self.kept.iter().map(|resident| resident.state.max_seq());
        live.chain(kept).chain([positions]).all(|own| own <= share)
    }

    /// Free as many of the oldest residents as a new sequence made for
    /// `positions` needs to fit beside the `live` ones, given by the
    /// positions each is made for: in number and in bytes. Where all of them
    /// would not be enough none is freed.
    ///
    /// The device was planned for a width of sequences of a slot's share
    /// each, so among those one that ended leaves the room one that begins
    /// needs. A request longer than a share breaks that, while it runs and
    /// for as long as it is kept: then `has` is asked whether a device has so
    /// many bytes free as it stands, those the new sequence takes of it, and
    /// the `beside` that its request takes of each otherwise, beyond what the
    /// residents to go give back there.
    pub(crate) fn make_room_for(
        &mut self,
        positions: usize,
        beside: usize,
        live: impl ExactSizeIterator<Item = usize>,
        mut has: impl FnMut(usize, usize) -> bool,
    ) -> Result<(), NoRoom> {
        let running = live.len();
        if self.planned(positions, live) || self.kept.is_empty() {
            self.make_room(running);
            return Ok(());
        }
        let like = &self.kept[0];
        // What each device still has to have free.
        let mut short = Vec::with_capacity(like.state.devices());
        for device in 0..like.state.devices() {
            let need = like
                .made_for(device, positions)
                .checked_add(beside)
                .ok_or(NoRoom)?;
            short.push(need);
        }
        let mut oldest: Vec<&Resident<S, D>> = self.kept.iter().collect();
        oldest.sort_by_key(|resident| resident.retired);
        let least = (running + 1 + oldest.len()).saturating_sub(self.retention.width);
        let mut enough = None;
        for go in 0..=oldest.len() {
            let mut each = short.iter().enumerate();
            if go >= least && each.all(|(device, &bytes)| bytes == 0 || has(device, bytes)) {
                enough = Some(go);
                break;
            }
            let Some(next) = oldest.get(go) else { break };
            for (device, short) in short.iter_mut().enumerate() {
                *short = short.saturating_sub(next.made_for(device, next.state.max_seq()));
            }
        }
        for _ in 0..enough.ok_or(NoRoom)? {
            self.free_oldest();
        }
        Ok(())
    }
}

impl<S: SequenceSave + Footprint, D: Footprint> Resident<S, D> {
    /// What one like it, made for `positions`, takes of `device`, and what the
    /// device gets back when that goes.
    fn made_for(&self, device: usize, positions: usize) -> usize {
        let drafter = self.drafter.as_ref();
        let drafter = drafter.map_or(0, |drafter| drafter.besides(device));
        self.state.made_for(device, positions) + drafter
    }
}

#[cfg(test)]
mod tests;
