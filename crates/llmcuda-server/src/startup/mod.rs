//! What the server works out before it serves: its arguments, the model, and
//! the memory it may take.

mod arguments;
pub(crate) mod launch;
mod memory;
mod model;
pub(crate) mod preflight;
#[cfg(test)]
mod tests;

pub(crate) use arguments::{expand_two_letter_shorts, parse_args};
pub(crate) use memory::prefix_arena;
