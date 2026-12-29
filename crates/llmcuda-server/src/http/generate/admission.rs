//! A request's place in the engine: refused, held, and given up.

use std::sync::Arc;

use llmcuda_engine::{Engine, EngineExecutionError};
use llmcuda_sched::error::AdmissionError;
use llmcuda_sched::request::RequestId;

use super::super::ClientMap;
use super::super::error::{ApiError, Dialect};

/// Why a request was not taken, as its caller should hear it: one that would
/// not fit an empty server is theirs to shorten, and any other passes.
pub(crate) fn not_placed(dialect: Dialect, failure: &EngineExecutionError) -> ApiError {
    match failure.admission() {
        Some(reason @ AdmissionError::ExceedsTotalCapacity { .. }) => {
            ApiError::too_long(dialect, reason)
        }
        _ => ApiError::unavailable(dialect, failure.to_string()),
    }
}

/// Cancels its request unless generation reached a terminal state first.
///
/// This is what makes a dropped HTTP connection release engine capacity: the
/// stream body owns the [`Generation`](super::Generation), which owns this.
pub(super) struct RequestGuard {
    id: RequestId,
    engine: Arc<Engine>,
    clients: ClientMap,
    armed: bool,
}

impl RequestGuard {
    pub(super) fn new(id: RequestId, engine: Arc<Engine>, clients: ClientMap) -> Self {
        Self {
            id,
            engine,
            clients,
            armed: true,
        }
    }

    pub(super) fn disarm(&mut self) {
        self.armed = false;
    }

    /// Release the request now rather than at drop, for a stop sequence that
    /// ends the response while the engine would happily keep going.
    pub(super) fn cancel_now(&mut self) {
        if self.armed {
            // The engine says nothing more of a request that is cancelled, so
            // nobody else would take its client off the list, and a worker
            // looks for work as long as there is one on it.
            let mut clients = self.clients.lock().expect("client map poisoned");
            clients.remove(&self.id);
            drop(clients);
            self.engine.cancel(self.id);
            self.armed = false;
        }
    }
}

impl Drop for RequestGuard {
    fn drop(&mut self) {
        self.cancel_now();
    }
}
