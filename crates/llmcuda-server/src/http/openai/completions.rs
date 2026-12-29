//! `/v1/completions`.

use axum::body::Bytes;
use axum::extract::State;
use axum::response::sse::{KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use super::super::error::{ApiError, parse_body};
use super::super::generate::{Chunk, Generation, GenerationSpec};
use super::super::options::refuse;
use super::super::{AppState, sse_json, unix_now};
use super::{
    DIALECT, NO_LOGPROBS, SamplingFields, Stop, StreamOptions, Usage, finish_reason,
    includes_usage, reject_shape_changing, stop_sequences, warn_unsampled,
};

/// The limit of a request without one, as OpenAI documents it for this
/// endpoint and for no other. A raw completion has no turn for the model to
/// end, so one without a limit would mostly run to the end of its slot.
const DEFAULT_MAX_TOKENS: u32 = 16;

/// The one prompt of a request: text, or the tokens of it.
#[derive(Debug, PartialEq)]
pub(super) enum Prompt {
    Text(String),
    Tokens(Vec<u32>),
}

/// Read `prompt`, which OpenAI's API has four shapes of: text, tokens, and a
/// list of either.
pub(super) fn prompt_of(prompt: Value) -> Result<Prompt, ApiError> {
    let refused = |why: &str| Err(ApiError::bad_request(DIALECT, why));
    let shape = "`prompt` must be text or a list of token ids";
    let mut items = match prompt {
        Value::String(text) => return Ok(Prompt::Text(text)),
        Value::Array(items) if items.is_empty() => return refused("`prompt` must not be empty"),
        Value::Array(items) => items,
        _ => return refused(shape),
    };
    if items.iter().all(Value::is_number) {
        let id = |item: &Value| item.as_u64().and_then(|id| u32::try_from(id).ok());
        let ids: Option<Vec<u32>> = items.iter().map(id).collect();
        return ids.map_or_else(|| refused(shape), |ids| Ok(Prompt::Tokens(ids)));
    }
    if items.len() > 1 {
        return refused("a batch of prompts is not supported; send one prompt per request");
    }
    match items.remove(0) {
        Value::String(text) => Ok(Prompt::Text(text)),
        Value::Array(ids) if ids.iter().all(Value::is_number) => prompt_of(Value::Array(ids)),
        _ => refused(shape),
    }
}

#[derive(Debug, Deserialize)]
struct CompletionRequest {
    prompt: Value,
    #[serde(default)]
    max_tokens: Option<u32>,
    #[serde(default)]
    stream: Option<bool>,
    #[serde(default)]
    stream_options: Option<StreamOptions>,
    #[serde(default)]
    stop: Option<Stop>,
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    n: Option<u32>,
    #[serde(default)]
    best_of: Option<u32>,
    /// Whether the answer begins with the prompt.
    #[serde(default)]
    echo: Option<bool>,
    #[serde(flatten)]
    sampling: SamplingFields,
    /// Every other field, to refuse or report the ones that ask for
    /// something.
    #[serde(flatten)]
    rest: Map<String, Value>,
}

impl CompletionRequest {
    fn check(&self) -> Result<(), ApiError> {
        reject_shape_changing(self.n, self.best_of)?;
        // A number of alternatives here, and 0 still asks for the chosen
        // token's own.
        let some = Value::Bool(true);
        let logprobs = self.rest.get("logprobs");
        let logprobs = logprobs.map(|value| if value.is_number() { &some } else { value });
        refuse(
            DIALECT,
            &[
                ("logprobs", logprobs, NO_LOGPROBS),
                (
                    "suffix",
                    self.rest.get("suffix"),
                    "nothing here writes towards the text that follows",
                ),
            ],
        )?;
        warn_unsampled(&self.rest);
        Ok(())
    }
}

#[derive(Serialize)]
struct CompletionChoice {
    text: String,
    index: u32,
    /// Always `null`, and always there: a request for them is refused.
    logprobs: Option<()>,
    finish_reason: Option<&'static str>,
}

#[derive(Serialize)]
struct CompletionResponse {
    id: String,
    object: &'static str,
    created: u64,
    model: String,
    choices: Vec<CompletionChoice>,
    /// As a chat completion's.
    #[serde(skip_serializing_if = "Option::is_none")]
    usage: Option<Option<Usage>>,
}

fn choice(text: String, finish_reason: Option<&'static str>) -> CompletionChoice {
    CompletionChoice {
        text,
        index: 0,
        logprobs: None,
        finish_reason,
    }
}

pub(crate) async fn completions(
    State(state): State<AppState>,
    body: Bytes,
) -> Result<Response, ApiError> {
    let request: CompletionRequest = parse_body(&body, DIALECT)?;
    request.check()?;
    let echo = request.echo == Some(true);
    let (prompt, echoed) = match prompt_of(request.prompt)? {
        Prompt::Text(text) => {
            let encoding = state
                .tokenizer
                .encode(text.as_str(), true)
                .map_err(|error| ApiError::bad_request(DIALECT, error.to_string()))?;
            (encoding.get_ids().to_vec(), echo.then_some(text))
        }
        Prompt::Tokens(ids) => {
            let unknown = ids
                .iter()
                .find(|id| state.tokenizer.id_to_token(**id).is_none());
            if let Some(id) = unknown {
                return Err(ApiError::bad_request(
                    DIALECT,
                    format!("`prompt` has the token {id}, which this model's vocabulary has not"),
                ));
            }
            let text = echo
                .then(|| state.tokenizer.decode(&ids, false))
                .transpose();
            let text = text.map_err(|error| ApiError::bad_request(DIALECT, error.to_string()))?;
            (ids, text)
        }
    };
    // A raw completion is not a chat turn, so there is no `<think>` block open
    // and everything the model emits is answer text.
    let spec = GenerationSpec {
        prompt,
        // A raw completion has no content parts to carry an image in.
        images: Vec::new(),
        max_tokens: request
            .max_tokens
            .or(state.default_max_tokens)
            .or(Some(DEFAULT_MAX_TOKENS)),
        stop: stop_sequences(request.stop),
        thinking: false,
        trim_spans: false,
        sampling: request.sampling.resolve(&state)?,
        tool_parser: None,
        constraint: None,
        single_call: false,
        raw: true,
    };
    let mut generation = Generation::start(&state, spec, DIALECT)?;
    let id = format!("cmpl-{}", generation.key());
    let model = state.model_name(request.model);
    let created = unix_now();

    if request.stream != Some(true) {
        let text = generation.collect().await?.text;
        let text = echoed.unwrap_or_default() + &text;
        return Ok(axum::Json(CompletionResponse {
            id,
            object: "text_completion",
            created,
            model,
            choices: vec![choice(text, Some(finish_reason(&generation.finish())))],
            usage: Some(Some(Usage::of(&generation))),
        })
        .into_response());
    }

    let include_usage = includes_usage(request.stream_options);
    let stream = async_stream::stream! {
        let event = |choices: Vec<CompletionChoice>, usage: Option<Usage>| {
            sse_json(&CompletionResponse {
                id: id.clone(),
                object: "text_completion",
                created,
                model: model.clone(),
                choices,
                usage: include_usage.then_some(usage),
            })
        };
        if let Some(prompt) = echoed {
            yield Ok::<_, std::convert::Infallible>(event(vec![choice(prompt, None)], None));
        }
        loop {
            match generation.next().await {
                Ok(Some(Chunk::ToolCall(_))) => unreachable!("completions attach no tool parser"),
                Ok(Some(Chunk::Reasoning(text) | Chunk::Text(text))) => {
                    yield Ok(event(vec![choice(text, None)], None));
                }
                Ok(None) => {
                    let reason = finish_reason(&generation.finish());
                    yield Ok(event(vec![choice(String::new(), Some(reason))], None));
                    // The usage is a chunk of its own, with no choice in it.
                    if include_usage {
                        yield Ok(event(Vec::new(), Some(Usage::of(&generation))));
                    }
                    break;
                }
                Err(failure) => {
                    yield Ok(sse_json(&failure.payload()));
                    break;
                }
            }
        }
        yield Ok(axum::response::sse::Event::default().data("[DONE]"));
    };
    Ok(Sse::new(stream)
        .keep_alive(KeepAlive::default())
        .into_response())
}
