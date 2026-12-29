//! OpenAI's `/v1/completions` and `/v1/chat/completions`.

mod chat;
mod completions;
mod history;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use super::AppState;
use super::error::{ApiError, Dialect};
use super::generate::{Finish, Generation, resolve_sampling};
use super::options::warn_ignored;

pub(crate) use chat::chat_completions;
pub(crate) use completions::completions;

const DIALECT: Dialect = Dialect::OpenAi;

/// Why a request for token probabilities is refused.
const NO_LOGPROBS: &str = "this server does not report the probabilities of tokens";

/// `stop` is a string or a list of strings in both OpenAI shapes.
#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum Stop {
    One(String),
    Many(Vec<String>),
}

impl Stop {
    fn into_vec(self) -> Vec<String> {
        match self {
            Self::One(one) => vec![one],
            Self::Many(many) => many,
        }
    }
}

fn stop_sequences(stop: Option<Stop>) -> Vec<String> {
    stop.map(Stop::into_vec)
        .unwrap_or_default()
        .into_iter()
        .filter(|sequence| !sequence.is_empty())
        .collect()
}

#[derive(Debug, Deserialize, Clone, Copy)]
struct StreamOptions {
    #[serde(default)]
    include_usage: Option<bool>,
}

/// Whether a stream ends with a chunk of the request's usage.
fn includes_usage(options: Option<StreamOptions>) -> bool {
    options.and_then(|options| options.include_usage) == Some(true)
}

/// The finish reason string OpenAI uses. A stop sequence and an end-of-turn
/// token are both `"stop"` here; the Anthropic surface distinguishes them.
pub(super) fn finish_reason(finish: &Finish) -> &'static str {
    match finish {
        Finish::EndOfTurn | Finish::StopSequence(_) => "stop",
        Finish::Length => "length",
    }
}

#[derive(Debug, Serialize)]
struct Usage {
    prompt_tokens: usize,
    completion_tokens: usize,
    total_tokens: usize,
    prompt_tokens_details: PromptDetails,
    completion_tokens_details: CompletionDetails,
}

#[derive(Debug, Serialize)]
struct PromptDetails {
    /// Those computed for an earlier request and not again.
    cached_tokens: usize,
}

#[derive(Debug, Serialize)]
struct CompletionDetails {
    reasoning_tokens: usize,
}

impl Usage {
    fn of(generation: &Generation) -> Self {
        Self {
            prompt_tokens: generation.prompt_tokens(),
            completion_tokens: generation.completion_tokens(),
            total_tokens: generation.prompt_tokens() + generation.completion_tokens(),
            prompt_tokens_details: PromptDetails {
                cached_tokens: generation.cached_tokens(),
            },
            completion_tokens_details: CompletionDetails {
                reasoning_tokens: generation.reasoning_tokens(),
            },
        }
    }
}

/// Refuse the parameters that would change the response's shape.
///
/// A caller that asked for four completions and got one has been answered
/// wrongly, not approximately.
fn reject_shape_changing(n: Option<u32>, best_of: Option<u32>) -> Result<(), ApiError> {
    for (name, value) in [("n", n), ("best_of", best_of)] {
        if value.is_some_and(|value| value > 1) {
            return Err(ApiError::bad_request(
                DIALECT,
                format!(
                    "`{name}` above 1 is not supported: this server generates one completion \
                     per request"
                ),
            ));
        }
    }
    Ok(())
}

/// Say which sampling fields had no effect: the ones this server's sampler
/// has no counterpart of, where their value is not what they do nothing at.
fn warn_unsampled(fields: &Map<String, Value>) {
    let repetition = fields.get("repetition_penalty");
    warn_ignored(&[
        ("`presence_penalty`", fields.get("presence_penalty")),
        ("`frequency_penalty`", fields.get("frequency_penalty")),
        (
            "`repetition_penalty`",
            repetition.filter(|value| value.as_f64() != Some(1.0)),
        ),
        ("`logit_bias`", fields.get("logit_bias")),
    ]);
}

/// The sampling fields both OpenAI request shapes carry. `top_k` and
/// `min_p` are not OpenAI's, but clients aimed at llama.cpp and vLLM send
/// them and both honour them, so refusing them would break those clients for
/// no gain.
#[derive(Debug, Default, Deserialize)]
struct SamplingFields {
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    /// Signed: both of those servers read `-1` as every token.
    #[serde(default)]
    top_k: Option<i64>,
    #[serde(default)]
    min_p: Option<f32>,
    #[serde(default)]
    seed: Option<i64>,
}

impl SamplingFields {
    fn resolve(&self, state: &AppState) -> Result<llmcuda_engine::SamplingParams, ApiError> {
        let top_k = |k: i64| u32::try_from(k.max(0)).unwrap_or(u32::MAX);
        resolve_sampling(
            DIALECT,
            state.sampling_defaults,
            self.temperature,
            self.top_p,
            self.top_k.map(top_k),
            self.min_p,
            self.seed,
        )
    }
}

#[cfg(test)]
mod hy_v4_tests;
#[cfg(test)]
mod tests;
