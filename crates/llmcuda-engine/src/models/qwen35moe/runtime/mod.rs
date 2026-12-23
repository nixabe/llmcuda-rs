//! The runtime of the Qwen3.6 family: `qwen35moe`, `qwen35`, `k2-horizon`
//! and `clef`, on one card.

mod admission;
mod decode;
mod drafting;
mod load;
mod prefill;
mod sequence;
mod shapes;
#[cfg(test)]
mod tests;

pub(crate) use load::Qwen35MoeRuntime;
pub use load::{DECISION_MAX_OPTIONS, DECISION_MAX_QUESTIONS};
#[cfg(test)]
use prefill::{choose_prefill_width, widest_prefill_pass};
