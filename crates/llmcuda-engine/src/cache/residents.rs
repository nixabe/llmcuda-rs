//! Ended sequences whose caches stay on the device, and the checkpoints a
//! later request resumes one at.
//!
//! A model whose caches are written a position at a time and never revised
//! can go back to an earlier position with little more than what it carries
//! from one position to the next: that is a checkpoint, saved in host memory
//! at every retention boundary a sequence passes. A request whose prompt
//! begins as an ended sequence did takes that sequence's caches over, goes
//! back to the furthest position the two share that can be restored, and
//! prefills the rest. Nothing leaves the device but the checkpoints, and a
//! sequence is found only on the card that ran it.
//!
//! This is the bookkeeping alone, and touches no device: what a state or a
//! checkpoint holds, and how one is copied to the other, is the model's.

use llmcuda_sched::request::RequestId;

use crate::image::ImagePlacement;

/// Saved at one position of a sequence.
pub(crate) trait AtPosition {
    /// How many tokens the sequence had consumed.
    fn position(&self) -> usize;
}

/// A sequence's prompt, or as much of a sequence as it consumed: its tokens
/// and where its images are.
#[derive(Clone, Copy)]
pub(crate) struct Consumed<'a> {
    pub tokens: &'a [i32],
    pub images: &'a [ImagePlacement],
}

impl Consumed<'_> {
    /// How many positions `self` and `other` begin with alike.
    ///
    /// An image is the same token at every one of its positions whatever the
    /// picture, so the two share nothing from the first image that is not in
    /// both, at the same place, with the same content.
    fn shared(self, other: Consumed<'_>) -> usize {
        let shared = self
            .tokens
            .iter()
            .zip(other.tokens)
            .take_while(|(a, b)| a == b)
            .count();
        for at in 0..self.images.len().max(other.images.len()) {
            let (a, b) = (self.images.get(at), other.images.get(at));
            if a != b {
                let starts = a.into_iter().chain(b).map(|image| image.start);
                return shared.min(starts.min().unwrap_or(shared));
            }
        }
        shared
    }
}

/// An ended sequence, its state still on the device for a request that
/// begins as it did.
pub(crate) struct Resident<S, C, D> {
    pub state: S,
    /// The tokens the state consumed, one a position.
    tokens: Vec<i32>,
    images: Vec<ImagePlacement>,
    /// Where it can be resumed, ascending.
    pub checkpoints: Vec<C>,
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
}

/// A card's ended sequences and its checkpoint buffers.
///
/// With the live sequences, which the runtime holds, never more than
/// [`Retention::width`]: each has a whole sequence's caches.
pub(crate) struct Residents<S, C, D = ()> {
    retention: Retention,
    kept: Vec<Resident<S, C, D>>,
    /// Checkpoint buffers no sequence holds.
    spare: Vec<C>,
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
    held: Consumed<'_>,
    prompt: Consumed<'_>,
    positions: impl Iterator<Item = usize>,
    in_place: Option<usize>,
) -> Option<ResumePoint> {
    let limit = held
        .shared(prompt)
        .min(prompt.tokens.len().saturating_sub(1));
    let checkpoint = positions
        .enumerate()
        .take_while(|&(_, at)| at <= limit)
        .last()
        .map(|(index, position)| ResumePoint {
            checkpoint: Some(index),
            position,
        });
    let in_place = in_place
        .filter(|&slack| limit > 0 && held.tokens.len() - limit <= slack)
        .map(|_| ResumePoint {
            checkpoint: None,
            position: limit,
        });
    match (checkpoint, in_place) {
        (Some(c), Some(i)) => Some(if i.position > c.position { i } else { c }),
        (c, i) => c.or(i),
    }
}

impl<S, C: AtPosition, D> Residents<S, C, D> {
    /// Keep sequences by `retention`, with `buffers` to save checkpoints in.
    /// Without a buffer no checkpoint is taken, whatever the interval.
    pub(crate) fn new(mut retention: Retention, buffers: Vec<C>) -> Self {
        retention.interval = if buffers.is_empty() {
            0
        } else {
            retention.interval.max(1)
        };
        Self {
            kept: Vec::with_capacity(retention.width),
            per_sequence: (buffers.len() / retention.width).max(1),
            spare: buffers,
            clock: 0,
            retention,
        }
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
    pub(crate) fn no_checkpoints(&self) -> Vec<C> {
        Vec::with_capacity(self.per_sequence)
    }

    /// The resident `prompt` shares the most restorable positions with, of
    /// those whose state holds `full` positions (`max_seq` says how many
    /// one does).
    pub(crate) fn find(
        &self,
        prompt: Consumed<'_>,
        full: usize,
        max_seq: impl Fn(&S) -> usize,
    ) -> Option<Found> {
        self.kept
            .iter()
            .enumerate()
            .filter(|(_, resident)| max_seq(&resident.state) >= full)
            .filter_map(|(index, resident)| {
                let held = Consumed {
                    tokens: &resident.tokens,
                    images: &resident.images,
                };
                let positions = resident.checkpoints.iter().map(C::position);
                let at = resume_point(held, prompt, positions, self.retention.in_place)?;
                Some(Found {
                    resident: index,
                    checkpoint: at.checkpoint,
                    position: at.position,
                })
            })
            .max_by_key(|found| found.position)
    }

    /// Take over the resident `found` names, whose state `restore` then puts
    /// back at `found.position`: from the checkpoint it is given or, given
    /// none, in place. The checkpoints past that position go back to the spare buffers, and all
    /// of them if the state cannot be restored.
    pub(crate) fn take<E>(
        &mut self,
        found: Found,
        restore: impl FnOnce(&mut S, Option<&C>) -> Result<(), E>,
    ) -> Result<Resident<S, C, D>, E> {
        let mut resident = self.kept.swap_remove(found.resident);
        let keep = resident
            .checkpoints
            .iter()
            .take_while(|c| c.position() <= found.position)
            .count();
        self.spare.extend(resident.checkpoints.drain(keep..));
        let at = found.checkpoint.map(|index| &resident.checkpoints[index]);
        match restore(&mut resident.state, at) {
            Ok(()) => Ok(resident),
            Err(error) => {
                self.spare.append(&mut resident.checkpoints);
                Err(error)
            }
        }
    }

    /// Free the oldest residents until a sequence more than the `live` ones
    /// fits. Whether it does.
    pub(crate) fn make_room(&mut self, live: usize) -> bool {
        while live + self.kept.len() >= self.retention.width {
            let oldest = (0..self.kept.len()).min_by_key(|&index| self.kept[index].retired);
            let Some(index) = oldest else {
                return false;
            };
            let mut resident = self.kept.swap_remove(index);
            self.spare.append(&mut resident.checkpoints);
        }
        true
    }

    /// Keep a sequence that has ended, `live` others still running, its
    /// state at `position`. Not one nothing could resume.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn keep(
        &mut self,
        live: usize,
        state: S,
        position: usize,
        mut tokens: Vec<i32>,
        images: Vec<ImagePlacement>,
        mut checkpoints: Vec<C>,
        drafter: Option<D>,
    ) {
        let Retention {
            interval,
            ceiling,
            in_place,
            ..
        } = self.retention;
        if (checkpoints.is_empty() && in_place.is_none()) || (interval == 0 && ceiling == 0) {
            return;
        }
        if !self.make_room(live) {
            self.spare.append(&mut checkpoints);
            return;
        }
        // A cancelled prefill consumed less than its prompt.
        tokens.truncate(position);
        self.clock += 1;
        self.kept.push(Resident {
            state,
            tokens,
            images,
            checkpoints,
            drafter,
            retired: self.clock,
        });
    }

    /// Save a sequence standing at `at` with `save` when that is a retention
    /// boundary: into a spare buffer or, the sequence having its share, into
    /// the one of its own `checkpoints` that [`thinned`] gives up.
    pub(crate) fn checkpoint<E>(
        &mut self,
        at: usize,
        checkpoints: &mut Vec<C>,
        save: impl FnOnce(&mut C) -> Result<(), E>,
    ) -> Result<(), E> {
        let interval = self.retention.interval;
        if interval == 0 || at == 0 || !at.is_multiple_of(interval) {
            return Ok(());
        }
        let mut buffer = if checkpoints.len() < self.per_sequence
            && let Some(buffer) = self.spare.pop()
        {
            buffer
        } else if let Some(index) = thinned(checkpoints.iter().map(C::position), at) {
            checkpoints.remove(index)
        } else {
            return Ok(());
        };
        match save(&mut buffer) {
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

#[cfg(test)]
mod tests {
    use super::*;

    /// What a sequence holds after passing every boundary up to
    /// `boundaries`, with `buffers` checkpoints to its name.
    fn held(buffers: usize, boundaries: usize) -> Vec<usize> {
        let mut positions: Vec<usize> = Vec::new();
        for at in 1..=boundaries {
            if positions.len() == buffers {
                let index = thinned(positions.iter().copied(), at).expect("has some");
                positions.remove(index);
            }
            positions.push(at);
        }
        positions
    }

    #[test]
    fn a_sequence_with_buffers_to_spare_keeps_every_boundary() {
        assert_eq!(held(8, 5), vec![1, 2, 3, 4, 5]);
        assert_eq!(thinned(std::iter::empty(), 1), None);
    }

    #[test]
    fn thinning_keeps_the_newest_and_spreads_the_rest() {
        for (buffers, boundaries) in [(1, 9), (4, 40), (8, 100), (16, 98), (130, 98)] {
            let positions = held(buffers, boundaries);
            assert_eq!(positions.len(), buffers.min(boundaries));
            assert_eq!(positions.last(), Some(&boundaries), "the newest is kept");
            assert!(positions.is_sorted(), "{positions:?}");
            // No stretch of the sequence is further from a checkpoint than
            // four times what an even spread would leave.
            let even = boundaries.div_ceil(buffers);
            let widest = std::iter::once(0)
                .chain(positions.iter().copied())
                .zip(positions.iter().copied())
                .map(|(before, at)| at - before)
                .max()
                .unwrap();
            assert!(
                widest <= 4 * even,
                "{buffers} buffers over {boundaries}: {positions:?}"
            );
        }
    }

    fn text(tokens: &[i32]) -> Consumed<'_> {
        Consumed {
            tokens,
            images: &[],
        }
    }

    /// The checkpoint and position `prompt` resumes `held` at, with
    /// checkpoints at 20, 40, 60 and 80.
    fn at(
        held: Consumed<'_>,
        prompt: Consumed<'_>,
        in_place: Option<usize>,
    ) -> Option<(Option<usize>, usize)> {
        resume_point(held, prompt, [20, 40, 60, 80].into_iter(), in_place)
            .map(|p| (p.checkpoint, p.position))
    }

    #[test]
    fn a_request_resumes_at_the_last_checkpoint_inside_what_it_shares() {
        let held: Vec<i32> = (0..100).collect();
        let at = |prompt: &[i32]| at(text(&held), text(prompt), None);
        // A longer prompt that begins the same: the last checkpoint.
        let longer: Vec<i32> = (0..150).collect();
        assert_eq!(at(&longer), Some((Some(3), 80)));
        // One that parts ways at 50: the checkpoint at 40.
        let mut parted = longer.clone();
        parted[50] = -1;
        assert_eq!(at(&parted), Some((Some(1), 40)));
        // One that differs before the first checkpoint: nowhere.
        parted[19] = -1;
        assert_eq!(at(&parted), None);
        // A prompt that ends on a checkpoint still runs its last token.
        assert_eq!(at(&held[..60]), Some((Some(1), 40)));
        assert_eq!(at(&held[..61]), Some((Some(2), 60)));
        assert_eq!(at(&[]), None);
    }

    #[test]
    fn a_state_that_goes_back_in_place_resumes_where_the_prompts_part() {
        let held: Vec<i32> = (0..100).collect();
        let at = |prompt: &[i32], slack: usize| at(text(&held), text(prompt), Some(slack));
        // A longer prompt that repeats the held tokens whole: in place, at
        // the end, while the state covers it.
        let longer: Vec<i32> = (0..150).collect();
        assert_eq!(at(&longer, 30), Some((None, 100)));
        // Parted at 50: in place only if the state reaches back that far.
        let mut parted = longer.clone();
        parted[50] = -1;
        assert_eq!(at(&parted, 30), Some((Some(1), 40)));
        assert_eq!(at(&parted, 60), Some((None, 50)));
        // Differs before everything kept, out of the state's reach.
        parted[19] = -1;
        assert_eq!(at(&parted, 30), None);
        // The prompt's last token is always run.
        assert_eq!(at(&held[..60], 0), Some((Some(1), 40)));
        assert_eq!(at(&held[..61], 0), Some((Some(2), 60)));
        assert_eq!(at(&[], 1000), None);
    }

    fn image(start: usize, content_hash: u64) -> ImagePlacement {
        ImagePlacement {
            start,
            grid_h: 4,
            grid_w: 4,
            content_hash,
        }
    }

    #[test]
    fn two_prompts_share_nothing_past_an_image_they_do_not_both_hold() {
        // An image is one token repeated, whatever the picture.
        let tokens: Vec<i32> = (0..100)
            .map(|i| if (30..46).contains(&i) { 7 } else { i })
            .collect();
        let at = |held: &[ImagePlacement], new: &[ImagePlacement], in_place| {
            let of = |images| Consumed {
                tokens: &tokens,
                images,
            };
            at(of(held), of(new), in_place)
        };
        let last = Some((Some(3), 80));
        // The same picture in the same place: as far as the tokens go.
        assert_eq!(at(&[image(30, 1)], &[image(30, 1)], None), last);
        // Another picture there, or none: up to where it starts.
        let before = Some((Some(0), 20));
        assert_eq!(at(&[image(30, 1)], &[image(30, 2)], None), before);
        assert_eq!(at(&[image(30, 1)], &[], None), before);
        assert_eq!(at(&[], &[image(30, 1)], None), before);
        assert_eq!(
            at(&[image(30, 1)], &[image(30, 2)], Some(80)),
            Some((None, 30))
        );
        // A second picture that differs: past the first, short of it.
        let second = |hash| [image(30, 1), image(70, hash)];
        assert_eq!(at(&second(5), &second(6), None), Some((Some(2), 60)));
        // An image before the first checkpoint: nowhere.
        assert_eq!(at(&[image(10, 1)], &[image(10, 2)], None), None);
    }

    /// A checkpoint that records where it was saved.
    #[derive(Debug, Default, Clone, PartialEq)]
    struct Mark(usize);

    impl AtPosition for Mark {
        fn position(&self) -> usize {
            self.0
        }
    }

    fn store(width: usize, buffers: usize, in_place: Option<usize>) -> Residents<usize, Mark> {
        Residents::new(
            Retention {
                interval: 10,
                width,
                ceiling: 100,
                in_place,
            },
            vec![Mark(0); buffers],
        )
    }

    /// Run a sequence of `len` tokens of `token` through `store`, room made
    /// for it first and its boundaries saved, and keep it.
    fn run(store: &mut Residents<usize, Mark>, live: usize, token: i32, len: usize) {
        store.make_room(live);
        let mut own = store.no_checkpoints();
        for at in 1..=len {
            store
                .checkpoint(at, &mut own, |mark| {
                    mark.0 = at;
                    Ok::<(), ()>(())
                })
                .unwrap();
        }
        store.keep(live, len, len, vec![token; len], Vec::new(), own, None);
    }

    fn position(store: &Residents<usize, Mark>, token: i32) -> Option<usize> {
        store
            .find(text(&[token; 90]), 90, |_| 100)
            .map(|found| found.position)
    }

    #[test]
    fn the_oldest_sequence_gives_way_and_its_buffers_come_back() {
        let mut store = store(2, 8, None);
        run(&mut store, 0, 1, 35);
        run(&mut store, 0, 2, 45);
        assert_eq!(
            (position(&store, 1), position(&store, 2)),
            (Some(30), Some(40))
        );
        run(&mut store, 0, 3, 25);
        assert_eq!((position(&store, 1), position(&store, 2)), (None, Some(40)));
        assert_eq!(position(&store, 3), Some(20));
        // Every buffer is held once: 4 + 2 kept, the rest spare.
        assert_eq!(store.spare.len(), 2);
        // Live sequences count against the width: with two, nothing fits.
        run(&mut store, 2, 4, 25);
        assert_eq!(position(&store, 4), None);
        assert_eq!(store.spare.len(), 8);
    }

    #[test]
    fn taking_a_sequence_over_returns_what_lies_past_the_resume() {
        let mut store = store(2, 8, None);
        run(&mut store, 0, 1, 45);
        let mut prompt = vec![1; 90];
        prompt[25] = 9;
        let found = store.find(text(&prompt), 90, |_| 100).expect("shares 25");
        assert_eq!(found.position, 20);
        let Ok(resident) = store.take(found, |_, at| {
            assert_eq!(at, Some(&Mark(20)));
            Ok::<(), ()>(())
        }) else {
            panic!("restored without an error");
        };
        assert_eq!(resident.checkpoints, [Mark(10), Mark(20)]);
        assert_eq!(store.spare.len(), 6);
        // Too short for the request: not found at all.
        run(&mut store, 0, 1, 45);
        assert!(store.find(text(&prompt), 101, |_| 100).is_none());
        // A state that cannot be restored is dropped, its buffers kept.
        let found = store.find(text(&prompt), 90, |_| 100).expect("shares 25");
        assert!(store.take(found, |_, _| Err(())).is_err());
        assert!(store.find(text(&prompt), 90, |_| 100).is_none());
        assert_eq!(store.spare.len(), 6);
    }

    #[test]
    fn a_sequence_nothing_could_resume_is_not_kept() {
        let mut short = store(2, 8, None);
        run(&mut short, 0, 1, 5);
        assert!(short.kept.is_empty());
        // One that goes back in place needs no checkpoint.
        let mut rings = store(2, 0, Some(50));
        run(&mut rings, 0, 1, 5);
        assert_eq!(position(&rings, 1), Some(5));
        assert_eq!(
            rings.before_boundary(3, 64),
            64,
            "no buffers, no boundaries"
        );
        assert_eq!(short.before_boundary(13, 64), 7);
        assert_eq!((rings.capacity(7), short.capacity(7)), (7, 100));
    }
}
