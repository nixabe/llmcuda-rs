//! Why a request or a step failed.

use llmcuda_cache::error::PoolExhausted;
use llmcuda_sched::error::AdmissionError;

use crate::serving::runtime::RuntimeError;

#[derive(Debug)]
pub enum WorkerExecutionError {
    Runtime(RuntimeError),
    Admission(AdmissionError),
    Cache(PoolExhausted),
    NotBound,
}

impl core::fmt::Display for WorkerExecutionError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Runtime(e) => write!(f, "{e}"),
            Self::Admission(e) => write!(f, "{e}"),
            Self::Cache(e) => write!(f, "{e}"),
            Self::NotBound => write!(f, "worker has not been bound to its CUDA device"),
        }
    }
}

impl core::error::Error for WorkerExecutionError {}

impl From<RuntimeError> for WorkerExecutionError {
    fn from(value: RuntimeError) -> Self {
        Self::Runtime(value)
    }
}
