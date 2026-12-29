//! How the workers stand, for whoever asks from outside.

use super::fleet::Engine;
use crate::serving::board::Totals;
use crate::serving::worker::{Devices, WorkerId};

/// One worker as its board has it: how it stood after its last step, with
/// what was sent to it since.
#[derive(Debug, Clone)]
pub struct WorkerStatus {
    pub worker: WorkerId,
    pub devices: Devices,
    /// The card's product name, empty where nobody gave one.
    pub card: String,
    /// Sequences it holds at once.
    pub slots: u32,
    pub running: usize,
    pub waiting: usize,
    /// Tokens of context its sequences share, and those of them that no
    /// running request has reserved. Prefixes kept for later are in the free
    /// ones: they give way.
    pub context_tokens: u64,
    pub free_context_tokens: u64,
    /// Whether its last step failed.
    pub failing: bool,
    pub totals: Totals,
}

impl Engine {
    /// How every worker stands, in their order.
    ///
    /// From the boards alone, so it never waits for a step: a worker's own
    /// lock is held for the whole of one.
    pub fn status(&self) -> Vec<WorkerStatus> {
        let cards = self.cards.iter();
        (self.boards.iter().zip(cards))
            .map(|(board, card)| board.status(card.clone()))
            .collect()
    }
}
