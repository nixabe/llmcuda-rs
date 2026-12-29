//! The one generation path all three dialects go through.
//!
//! Everything above this file is a wire format. This is where a tokenized
//! prompt becomes an admitted request, and where the scheduler's token stream
//! becomes text: incremental detokenization, stop sequences, and the split
//! between the model's reasoning span and its answer.

mod admission;
mod events;
mod generation;
mod sampling;
mod spans;
#[cfg(test)]
mod tests;
mod text;

#[cfg(test)]
use super::error::Dialect;
pub(crate) use admission::not_placed;
#[cfg(test)]
use events::parse_block_call;
pub(crate) use events::{Chunk, ClientEvent, Collected, EngineFinish, Finish};
pub(crate) use generation::{Generation, GenerationSpec};
#[cfg(test)]
use llmcuda_engine::SamplingParams;
pub use sampling::SamplingDefaults;
pub(crate) use sampling::resolve_sampling;
pub(crate) use spans::SpanMarkup;
#[cfg(test)]
use text::{earliest_stop, held_back_len};
