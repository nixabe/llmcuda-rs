//! The snapshots one live sequence leaves behind it, for other requests to
//! resume from.
//!
//! A sequence that reaches a retention boundary is saved into the pinned
//! arena ([`SnapshotArena`]) as a [`SequenceSnapshot`] chained to its last
//! one, which the engine then files in the shared tree. This is the
//! sequence's end of that: when one is due, and what the one before gives
//! up.

use std::sync::Arc;

use super::SequenceSave;
use crate::cache::snapshots::{SequenceSnapshot, SnapshotArena, StateError};

/// One sequence's newest snapshot and whether it takes more.
pub(crate) struct Trail {
    /// Tokens between boundaries. Zero retains nothing.
    interval: usize,
    prompt_len: usize,
    /// The newest snapshot of this sequence's prefix, taken here or resumed
    /// from, and the parent of the next one.
    newest: Option<Arc<SequenceSnapshot>>,
    /// Whether this sequence took `newest`, rather than resuming from it: it
    /// then belongs to whoever published it.
    own: bool,
    /// Nothing more is retained: the arena ran out, or the request has no
    /// use for it.
    stopped: bool,
}

impl Trail {
    /// A sequence's of `prompt_len` tokens, with nothing taken yet.
    pub(crate) fn new(interval: usize, prompt_len: usize) -> Self {
        Self {
            interval,
            prompt_len,
            newest: None,
            own: false,
            stopped: false,
        }
    }

    /// The sequence resumes from `snapshot`, another's.
    pub(crate) fn resume(&mut self, snapshot: Arc<SequenceSnapshot>) {
        self.newest = Some(snapshot);
        self.own = false;
        self.stopped = false;
    }

    /// Retain nothing more: a decision request, which nothing resumes, or a
    /// sequence that resumes where there is no snapshot. The next one holds
    /// the rows of its own interval alone, and those before it would be in
    /// none.
    #[cfg(any(feature = "cuda", feature = "hip"))]
    pub(crate) fn stop(&mut self) {
        self.stopped = true;
    }

    /// The newest snapshot, the parent of the next.
    #[cfg(feature = "cuda")]
    pub(crate) fn newest(&self) -> Option<&Arc<SequenceSnapshot>> {
        self.newest.as_ref()
    }

    /// Where the newest snapshot stands. Zero before the first.
    pub(crate) fn position(&self) -> usize {
        self.newest.as_ref().map_or(0, |s| s.position())
    }

    /// Whether a snapshot is due with the state at `position`.
    pub(crate) fn due(&self, position: usize) -> bool {
        self.interval > 0
            && !self.stopped
            && position > self.position()
            && position.is_multiple_of(self.interval)
    }

    /// Of `left` positions to run from `position`, how many before the next
    /// boundary: a step may end on one and must not cross it.
    pub(crate) fn before_boundary(&self, position: usize, left: usize) -> usize {
        if self.interval == 0 || self.stopped {
            return left;
        }
        left.min(self.interval - position % self.interval)
    }

    /// Snapshot `state` where it stands, recording `next` as the token that
    /// follows. `None`, and no more after it, when the arena has run out:
    /// that ends this sequence's retention and is not an error.
    ///
    /// The snapshot before gives up its recurrent state when the arena needs
    /// one. Restoring reads the state of the snapshot resumed from and of no
    /// other, so the state behind the newest is only ever read by a request
    /// that diverges from this one before the next boundary. That is likely
    /// at one place — the last boundary inside the prompt, where the
    /// conversation's next turn forks, because the chat template re-renders
    /// the reply (`docs/CACHE.md`) — and that state is kept. A state passed
    /// during decode, or deeper inside the prompt, is yielded: still
    /// resumable while it lasts, first to go when the pool is empty. (The
    /// engine holds one more, where the prompt left a cached prefix.)
    pub(crate) fn take<S>(
        &mut self,
        state: &S,
        with: S::With<'_>,
        arena: &SnapshotArena,
        next: Option<i32>,
    ) -> Result<Option<Arc<SequenceSnapshot>>, StateError>
    where
        S: SequenceSave<Saved = SequenceSnapshot, Error = StateError>,
    {
        let mut snapshot = match arena.lease(state.position(), self.newest.clone()) {
            Ok(snapshot) => snapshot,
            Err(StateError::SnapshotArenaExhausted) => {
                self.stopped = true;
                return Ok(None);
            }
            Err(error) => return Err(error),
        };
        state.save(with, &mut snapshot)?;
        if let Some(next) = next {
            snapshot.set_next_token(next);
        }
        let snapshot = Arc::new(snapshot);
        if self.own
            && let Some(previous) = self.newest.as_ref()
        {
            let interval = self.interval.max(1);
            let prompt_tail = self.prompt_len / interval * interval;
            if previous.position() != prompt_tail {
                previous.yield_state();
            }
        }
        self.newest = Some(Arc::clone(&snapshot));
        self.own = true;
        Ok(Some(snapshot))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_snapshot_is_due_on_a_boundary_until_the_trail_stops() {
        let mut trail = Trail::new(100, 250);
        assert!(!trail.due(0) && !trail.due(99));
        assert!(trail.due(100) && trail.due(300));
        assert_eq!(trail.before_boundary(130, 500), 70);
        assert_eq!(trail.before_boundary(130, 20), 20);
        assert_eq!(trail.before_boundary(200, 500), 100);
        trail.stop();
        assert!(!trail.due(100));
        assert_eq!(trail.before_boundary(130, 500), 500);
        let none = Trail::new(0, 250);
        assert!(!none.due(100));
        assert_eq!(none.before_boundary(130, 500), 500);
    }
}
