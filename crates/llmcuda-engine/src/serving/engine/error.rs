//! Why a request was not placed, or a step not run.

use llmcuda_sched::error::AdmissionError;
use llmcuda_sched::request::RequestId;

use crate::serving::router::RoutingError;
use crate::serving::worker::{WorkerExecutionError, WorkerId};

#[derive(Debug)]
pub enum EngineExecutionError {
    Placement(PlacementError),
    Worker {
        worker: WorkerId,
        source: WorkerExecutionError,
    },
    WorkerPanicked(WorkerId),
    SnapshotNotRetained {
        position: usize,
        interval: u32,
    },
    MissingWorker(WorkerId),
}

impl core::fmt::Display for EngineExecutionError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Placement(e) => write!(f, "{e}"),
            Self::Worker { worker, source } => write!(f, "{worker}: {source}"),
            Self::WorkerPanicked(worker) => write!(f, "{worker} execution thread panicked"),
            Self::SnapshotNotRetained { position, interval } => write!(
                f,
                "snapshot position {position} is not a {interval}-token retention boundary"
            ),
            Self::MissingWorker(worker) => write!(f, "{worker} does not exist"),
        }
    }
}

impl core::error::Error for EngineExecutionError {}

impl EngineExecutionError {
    /// The scheduler's reason, where it is the one that refused.
    pub fn admission(&self) -> Option<&AdmissionError> {
        match self {
            Self::Placement(PlacementError::Admission(error))
            | Self::Worker {
                source: WorkerExecutionError::Admission(error),
                ..
            } => Some(error),
            _ => None,
        }
    }
}

/// A step that failed, and the requests that ended with it: all its worker
/// had, and no other worker's. The engine holds nothing of them any more.
#[derive(Debug)]
pub struct StepFailure {
    pub error: EngineExecutionError,
    pub requests: Vec<RequestId>,
}

impl core::fmt::Display for StepFailure {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{}", self.error)
    }
}

impl core::error::Error for StepFailure {}

impl From<PlacementError> for EngineExecutionError {
    fn from(error: PlacementError) -> Self {
        Self::Placement(error)
    }
}

/// Why a request could not be placed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PlacementError {
    /// No worker was available.
    Routing(RoutingError),
    /// The chosen worker refused the request.
    ///
    /// Should be rare: routing already excludes workers that cannot admit.
    /// Reaching this means worker state changed between scoring and
    /// admission, which is worth surfacing rather than retrying silently.
    Admission(AdmissionError),
}

impl core::fmt::Display for PlacementError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Routing(e) => write!(f, "routing failed: {e}"),
            Self::Admission(e) => write!(f, "admission failed after routing: {e}"),
        }
    }
}

impl core::error::Error for PlacementError {}
