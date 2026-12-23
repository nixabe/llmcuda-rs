//! What the server works out before it serves: its arguments, the model, and
//! the memory it may take.

mod arguments;
mod memory;
mod model;
#[cfg(test)]
mod tests;

#[cfg(test)]
use arguments::unset_empty_env;
#[cfg(test)]
use clap::CommandFactory;
#[cfg(test)]
use llmcuda_engine::{DEFAULT_SNAPSHOT_SLOTS_PER_WORKER, SnapshotArenaSize, Speculation};
#[cfg(test)]
use llmcuda_server::cli::{Args, SpecType};
#[cfg(test)]
use llmcuda_server::size;
#[cfg(test)]
use std::ffi::{OsStr, OsString};

pub(crate) use arguments::{expand_two_letter_shorts, gate_mtp, parse_args, resolve_speculation};
pub(crate) use memory::{checkpoints_for, default_arena, host_available_bytes, report_checkpoints};
pub(crate) use model::{Model, read_model, serving_options};
