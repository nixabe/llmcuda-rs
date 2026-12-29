//! OpenAI's `/v1/responses`.
//!
//! The Responses API models a reply as a list of *output items* rather than a
//! single message, which is what lets the model's reasoning span and its
//! answer be two separate things instead of one string with a marker in it.
//! That maps onto this engine's output directly.
//!
//! Responses are not stored: `store` is reported as `false` and
//! `previous_response_id` is refused, as `conversation`, `prompt` and
//! `background` are: a server that accepted a reference it cannot resolve
//! would answer without the context the caller believed it had sent.

mod agent;
mod items;
mod request;
mod respond;
#[cfg(test)]
mod tests;

#[cfg(test)]
use super::chat::Turn;
#[cfg(test)]
use super::generate::{Chunk, Finish};
#[cfg(test)]
use super::tools::ParsedToolCall;
#[cfg(test)]
use agent::agent_object;
#[cfg(test)]
use items::Items;
#[cfg(test)]
use request::ResponsesRequest;
#[cfg(test)]
use respond::{Envelope, status_of};
#[cfg(test)]
use serde_json::{Map, Value, json};
#[cfg(test)]
use std::collections::HashSet;

pub(crate) use respond::create;
