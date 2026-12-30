//! Messages from a kernel on one card to a kernel on another, for a thread
//! that drives both.
//!
//! A [`Team`](super::Team) is a thread a card and [`Comm`](super::Comm) an
//! exchange that every rank joins in. Here one thread launches everything,
//! and a message goes one way: a kernel leaves its words in the other card's
//! memory as it makes them, and one on that card takes them as they come,
//! each word with the number of its message (`words.cuh`). No launch is spent
//! on the way, and nothing waits on the host.
//!
//! ## What the caller owes
//!
//! - A kernel that takes a message waits, on its card, for the one that
//!   leaves it. From its launch on, the thread launches nothing on *that*
//!   card until the other kernel is launched too: a queue that is full, or a
//!   kernel that is loaded as it is first launched, would hold the thread,
//!   and with it the launch that is waited for.
//! - A message is written over by the [`SLOTS`]th after it the same way, so
//!   it is taken before the kernel that leaves that one can run.

use std::cell::Cell;
use std::sync::Arc;
use std::time::Duration;

use cudarc::driver::{CudaStream, DeviceRepr};

use super::mailbox::{Shared, Signal, open_path};
use super::{CommError, CommPath, clocks};

/// Messages one way that may be under way at a time.
pub const SLOTS: usize = 4;
/// Bytes a word travels in.
const WORD: usize = size_of::<u64>();
/// How long a kernel waits before it gives up.
const PATIENCE: Duration = Duration::from_secs(120);

/// Where a kernel leaves a message: `WireOut` of `words.cuh`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WireOut {
    at: u64,
    turn: u32,
    pad: u32,
}

/// Where one on the other card takes it: `WireIn`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WireIn {
    at: u64,
    turn: u32,
    from: u32,
    halt: u64,
    late: u64,
    patience: u64,
}

// SAFETY: `repr(C)` with the fields of `words.cuh`'s, its pointers as 64-bit
// addresses.
unsafe impl DeviceRepr for WireOut {}
// SAFETY: as above.
unsafe impl DeviceRepr for WireIn {}

impl WireOut {
    /// Nowhere.
    pub const NONE: Self = Self {
        at: 0,
        turn: 0,
        pad: 0,
    };

    /// Words at `at` that a kernel of this card's takes, those of `turn`.
    pub(crate) fn here(at: u64, turn: u32) -> Self {
        Self { at, turn, pad: 0 }
    }

    /// The message from its word `words` on.
    pub fn past(self, words: usize) -> Self {
        Self {
            at: self.at + (words * WORD) as u64,
            ..self
        }
    }

    pub(crate) fn address(self) -> u64 {
        self.at
    }

    pub(crate) fn turn(self) -> u32 {
        self.turn
    }
}

impl WireIn {
    /// Nothing to take.
    pub const NONE: Self = Self {
        at: 0,
        turn: 0,
        from: 0,
        halt: 0,
        late: 0,
        patience: 0,
    };

    /// The message from its word `words` on.
    pub fn past(self, words: usize) -> Self {
        Self {
            at: self.at + (words * WORD) as u64,
            ..self
        }
    }

    pub(crate) fn address(self) -> u64 {
        self.at
    }
}

/// Both ends of one message.
#[derive(Debug, Clone, Copy)]
pub struct Message {
    pub leave: WireOut,
    pub take: WireIn,
}

/// The way to one of the two cards.
struct Way {
    inbox: Shared,
    /// Words a slot holds.
    words: usize,
    turn: Cell<u32>,
    patience: u64,
}

/// The ways between two cards.
pub struct Wires {
    ends: [Arc<CudaStream>; 2],
    /// To the first of them, and to the second.
    ways: [Way; 2],
    signal: Signal,
}

impl Wires {
    /// Between the cards of two streams, which may be the same, for messages
    /// of up to `words[0]` words to the first and `words[1]` to the second.
    /// In the receiver's memory where the sender can write to it, and in the
    /// host's otherwise.
    pub fn new(
        ends: [&Arc<CudaStream>; 2],
        words: [usize; 2],
        path: CommPath,
    ) -> Result<Self, CommError> {
        let way = |to: usize| -> Result<Way, CommError> {
            let (here, there) = (ends[to].context(), ends[1 - to].context());
            let direct = open_path(there, here, path)?;
            let words = words[to].max(1).next_multiple_of(16);
            let inbox = Shared::new(here, SLOTS * words * WORD, !direct)?;
            inbox.clear(ends[to])?;
            Ok(Way {
                inbox,
                words,
                turn: Cell::new(0),
                patience: clocks(here, PATIENCE)?,
            })
        };
        Ok(Self {
            ways: [way(0)?, way(1)?],
            signal: Signal::new(ends[0].context(), 2)?,
            ends: ends.map(Arc::clone),
        })
    }

    /// Whether words go from card to card and not by way of the host.
    pub fn is_direct(&self) -> bool {
        self.ways.iter().all(|way| !way.inbox.on_host())
    }

    /// Bytes on each card of ways for so many words.
    pub fn bytes_for(words: [usize; 2]) -> [usize; 2] {
        words.map(|words| SLOTS * words.max(1).next_multiple_of(16) * WORD)
    }

    /// The next message to end `to`, of up to `words` words.
    ///
    /// # Panics
    /// If the ways were made for shorter ones.
    pub fn next(&self, to: usize, words: usize) -> Message {
        let way = &self.ways[to];
        let turn = after(way.turn.get());
        way.turn.set(turn);
        self.message(to, turn, words)
    }

    /// Message `turn` to end `to`.
    fn message(&self, to: usize, turn: u32, words: usize) -> Message {
        let way = &self.ways[to];
        assert!(words <= way.words, "{words} words of {}", way.words);
        let slot = turn as usize % SLOTS;
        let at = way.inbox.address() + (slot * way.words * WORD) as u64;
        Message {
            leave: WireOut { at, turn, pad: 0 },
            take: WireIn {
                at,
                turn,
                from: 1 - to as u32,
                halt: self.signal.halt_address(),
                late: self.signal.late_address(to),
                patience: way.patience,
            },
        }
    }

    /// Whether every message has come so far, as is known without waiting.
    pub fn check(&self) -> Result<(), CommError> {
        for rank in 0..2 {
            if let Some(waited_for) = self.signal.late(rank) {
                return Err(CommError::Late { rank, waited_for });
            }
        }
        Ok(())
    }

    /// Have the kernels that wait give up, now and until [`Self::reset`].
    pub fn halt(&self) {
        self.signal.halt();
    }

    /// Release the kernels that wait, for messages that are not to come, and
    /// start over once both cards are idle. What was under way is lost.
    pub fn reset(&self) -> Result<(), CommError> {
        self.signal.halt();
        for end in &self.ends {
            end.synchronize()?;
        }
        self.signal.clear(2);
        Ok(())
    }
}

/// The turn after `turn`. Zero is no message.
fn after(turn: u32) -> u32 {
    turn.wrapping_add(1).max(1)
}

/// The ways between two cards that each leave the other as many words at a
/// time: what each has made of a sum, say, for both to add up.
///
/// A kernel leaves its card's words before it waits for the other's, so of
/// two of them neither is behind, whichever is launched first.
pub struct Swaps {
    wires: Wires,
    /// How many each end has joined in.
    turns: [Cell<u32>; 2],
}

impl Swaps {
    /// As [`Wires::new`], for up to `words` words each way.
    pub fn new(
        ends: [&Arc<CudaStream>; 2],
        words: usize,
        path: CommPath,
    ) -> Result<Self, CommError> {
        Ok(Self {
            wires: Wires::new(ends, [words; 2], path)?,
            turns: [Cell::new(0), Cell::new(0)],
        })
    }

    /// Bytes on each card of ways for so many words.
    pub fn bytes_for(words: usize) -> usize {
        Wires::bytes_for([words; 2])[0]
    }

    /// Where a kernel of end `end` takes the other's words of the next swap,
    /// and where it leaves its own. Both ends join in every one.
    ///
    /// # Panics
    /// If the ways were made for fewer words.
    pub fn next(&self, end: usize, words: usize) -> (WireIn, WireOut) {
        let turn = after(self.turns[end].get());
        self.turns[end].set(turn);
        let here = self.wires.message(end, turn, words);
        let there = self.wires.message(1 - end, turn, words);
        (here.take, there.leave)
    }

    /// [`Wires::check`].
    pub fn check(&self) -> Result<(), CommError> {
        self.wires.check()
    }

    /// [`Wires::halt`].
    pub fn halt(&self) {
        self.wires.halt();
    }

    /// [`Wires::reset`]. The ends go on from the same turn.
    pub fn reset(&self) -> Result<(), CommError> {
        self.wires.reset()?;
        let furthest = self.turns[0].get().max(self.turns[1].get());
        for turn in &self.turns {
            turn.set(furthest);
        }
        Ok(())
    }
}

impl Drop for Wires {
    fn drop(&mut self) {
        self.signal.halt();
        for end in &self.ends {
            end.context().record_err(end.synchronize());
        }
    }
}
