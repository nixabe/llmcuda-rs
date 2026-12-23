//! The launch page: every server flag as a control, the binary to run, and
//! the command line they make together.

mod cards;
mod labels;
mod launch;
mod page;
mod state;
#[cfg(test)]
mod tests;

#[cfg(test)]
use crate::models::{ModelFile, Role};
#[cfg(test)]
use crate::settings::{Backend, Settings};
#[cfg(test)]
use std::path::PathBuf;

pub use state::{FormChanged, LaunchForm, ProfileRequest, current_dir};
