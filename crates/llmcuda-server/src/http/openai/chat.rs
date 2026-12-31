//! `/v1/chat/completions`.

use axum::body::Bytes;
use axum::extract::State;
use axum::response::sse::{KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use super::super::error::{ApiError, parse_body};
use super::super::generate::{Chunk, Finish, Generation, GenerationSpec};
use super::super::options::{self, Offer, refuse, warn_format, warn_ignored};
use super::super::tools::{OfferedTools, ParsedToolCall};
use super::super::{AppState, sse_json, unix_now, vision};
use super::history::{ChatMessage, conversation};
use super::{
    DIALECT, NO_LOGPROBS, SamplingFields, Stop, StreamOptions, Usage, finish_reason,
    includes_usage, reject_shape_changing, stop_sequences, warn_unsampled,
};

/// As [`finish_reason`], for a chat response that may have called tools: a
/// turn the model ended after calling tools is `"tool_calls"`, while a
/// truncated one stays `"length"` — the caller must know the call list may
/// be incomplete.
pub(super) fn chat_finish_reason(finish: &Finish, tool_calls: usize) -> &'static str {
    match finish {
        Finish::EndOfTurn | Finish::StopSequence(_) if tool_calls > 0 => "tool_calls",
        _ => finish_reason(finish),
    }
}

/// The wire shape of one emitted call, shared by the message and the delta.
pub(super) fn tool_call_value(key: &str, index: usize, call: &ParsedToolCall) -> Value {
    json!({
        "id": format!("call_{key}_{index}"),
        "type": "function",
        "function": { "name": call.name, "arguments": call.arguments_json() },
    })
}

#[derive(Debug, Default, Deserialize)]
pub(super) struct ChatTemplateKwargs {
    /// vLLM's spelling of the model template's own `enable_thinking`.
    #[serde(default)]
    enable_thinking: Option<bool>,
    /// The template's own `reasoning_effort`, as vLLM passes it.
    #[serde(default)]
    reasoning_effort: Option<String>,
}

#[derive(Debug, Deserialize)]
pub(super) struct ChatRequest {
    pub(super) messages: Vec<ChatMessage>,
    #[serde(default)]
    max_tokens: Option<u32>,
    /// OpenAI's newer name for `max_tokens`.
    #[serde(default)]
    max_completion_tokens: Option<u32>,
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
    pub(super) tools: Option<Vec<Value>>,
    #[serde(default)]
    tool_choice: Option<Value>,
    #[serde(default)]
    parallel_tool_calls: Option<bool>,
    #[serde(default)]
    pub(super) chat_template_kwargs: Option<ChatTemplateKwargs>,
    /// OpenAI's field. The levels are the model's template's; `none`,
    /// `minimal` and `off` ask for no thinking.
    #[serde(default)]
    pub(super) reasoning_effort: Option<String>,
    #[serde(flatten)]
    sampling: SamplingFields,
    /// Every other field, to refuse or report the ones that ask for
    /// something.
    #[serde(flatten)]
    rest: Map<String, Value>,
}

impl ChatRequest {
    /// Refuse what would be answered with something else, and say what is
    /// ignored.
    fn check(&self) -> Result<(), ApiError> {
        reject_shape_changing(self.n, None)?;
        let field = |name: &str| self.rest.get(name);
        let modalities = field("modalities").and_then(Value::as_array);
        let audio = modalities.and_then(|kinds| kinds.iter().find(|kind| *kind == "audio"));
        refuse(
            DIALECT,
            &[
                ("logprobs", field("logprobs"), NO_LOGPROBS),
                ("top_logprobs", field("top_logprobs"), NO_LOGPROBS),
                (
                    "functions",
                    field("functions"),
                    "send them as `tools`, which took their place",
                ),
                ("modalities", audio, "this server writes text and no audio"),
                (
                    "moderation",
                    field("moderation"),
                    "nothing here moderates a request or its answer",
                ),
            ],
        )?;
        warn_format(field("response_format"));
        warn_unsampled(&self.rest);
        warn_ignored(&[
            ("`store`", field("store")),
            ("`web_search_options`", field("web_search_options")),
        ]);
        Ok(())
    }
}

/// Whether a chat request thinks, and at what effort: `options::reasoning`,
/// with `chat_template_kwargs.enable_thinking` for the switch. The effort is
/// OpenAI's top-level field, or the template argument of the same name.
pub(super) fn reasoning(
    kwargs: Option<&ChatTemplateKwargs>,
    effort: Option<String>,
    default: bool,
) -> (bool, Option<String>) {
    let effort = effort.or_else(|| kwargs.and_then(|kwargs| kwargs.reasoning_effort.clone()));
    let switch = kwargs.and_then(|kwargs| kwargs.enable_thinking);
    options::reasoning(switch, effort, default)
}

#[derive(Serialize, Default)]
pub(super) struct ChatDelta {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) role: Option<&'static str>,
    /// Two levels because the field has three states on the wire and they
    /// are not interchangeable: absent (a streaming delta that carries no
    /// text), `null` (a message whose whole turn was tool calls — what
    /// OpenAI sends, and what a client deserializing `content` as a required
    /// nullable field needs to see), and a string.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) content: Option<Option<String>>,
    /// `null` in a message, which has the field whatever it holds, and
    /// absent from a delta.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) refusal: Option<Option<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) tool_calls: Option<Vec<Value>>,
}

#[derive(Serialize)]
struct ChatChoice {
    index: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    message: Option<ChatDelta>,
    #[serde(skip_serializing_if = "Option::is_none")]
    delta: Option<ChatDelta>,
    /// Always `null`, and always there: a request for them is refused.
    logprobs: Option<()>,
    finish_reason: Option<&'static str>,
}

#[derive(Serialize)]
struct ChatResponse {
    id: String,
    object: &'static str,
    created: u64,
    model: String,
    choices: Vec<ChatChoice>,
    /// Absent from a stream that was not asked for it; in one that was,
    /// `null` in every chunk but the last.
    #[serde(skip_serializing_if = "Option::is_none")]
    usage: Option<Option<Usage>>,
}

pub(crate) async fn chat_completions(
    State(state): State<AppState>,
    body: Bytes,
) -> Result<Response, ApiError> {
    let request: ChatRequest = parse_body(body, DIALECT)?;
    request.check()?;
    let (thinking, effort) = reasoning(
        request.chat_template_kwargs.as_ref(),
        request.reasoning_effort,
        state.default_reasoning,
    );
    let mut conversation = conversation(request.messages)?;
    state.bring_media(&mut conversation.images, DIALECT).await?;
    let offer = Offer::of_openai(request.tool_choice.as_ref())?;
    if offer != Offer::Nothing {
        let offered = OfferedTools::from_openai(request.tools.as_deref().unwrap_or_default())
            .map_err(|failure| ApiError::bad_request(DIALECT, failure))?;
        conversation.tools = offer.of(offered);
    }
    let (tool_parser, constraint) = state.tool_calls(&conversation.tools, thinking);
    let prompt = state.render_at(&conversation, thinking, effort.as_deref(), DIALECT)?;
    let prompt = state
        .prompts
        .encode(&prompt)
        .map_err(|error| ApiError::bad_request(DIALECT, error.to_string()))?;
    let (vision, images) = (state.vision.clone(), conversation.images);
    let (prompt, images) = vision::expand(vision, DIALECT, prompt, images).await?;
    let spec = GenerationSpec {
        prompt,
        images,
        max_tokens: request
            .max_completion_tokens
            .or(request.max_tokens)
            .or(state.default_max_tokens),
        stop: stop_sequences(request.stop),
        thinking,
        trim_spans: true,
        sampling: request.sampling.resolve(&state)?,
        tool_parser,
        constraint,
        single_call: request.parallel_tool_calls == Some(false),
        raw: false,
    };
    let mut generation = Generation::start(&state, spec, DIALECT)?;
    let id = format!("chatcmpl-{}", generation.key());
    let model = state.model_name(request.model);
    let created = unix_now();

    if request.stream != Some(true) {
        let collected = generation.collect().await?;
        let tool_calls = (!collected.tool_calls.is_empty()).then(|| {
            collected
                .tool_calls
                .iter()
                .enumerate()
                .map(|(index, call)| tool_call_value(generation.key(), index, call))
                .collect()
        });
        return Ok(axum::Json(ChatResponse {
            id,
            object: "chat.completion",
            created,
            model,
            choices: vec![ChatChoice {
                index: 0,
                message: Some(ChatDelta {
                    role: Some("assistant"),
                    // `null` content alongside tool calls is OpenAI's shape
                    // for a turn that only called tools.
                    content: Some(
                        (tool_calls.is_none() || !collected.text.is_empty())
                            .then_some(collected.text),
                    ),
                    refusal: Some(None),
                    reasoning_content: (!collected.reasoning.is_empty())
                        .then_some(collected.reasoning),
                    tool_calls,
                }),
                delta: None,
                logprobs: None,
                finish_reason: Some(chat_finish_reason(
                    &generation.finish(),
                    generation.tool_call_count(),
                )),
            }],
            usage: Some(Some(Usage::of(&generation))),
        })
        .into_response());
    }

    let include_usage = includes_usage(request.stream_options);
    let stream = async_stream::stream! {
        let event = |choices: Vec<ChatChoice>, usage: Option<Usage>| {
            sse_json(&ChatResponse {
                id: id.clone(),
                object: "chat.completion.chunk",
                created,
                model: model.clone(),
                choices,
                usage: include_usage.then_some(usage),
            })
        };
        let chunk = |delta: ChatDelta, finish_reason: Option<&'static str>| {
            let choice = ChatChoice {
                index: 0,
                message: None,
                delta: Some(delta),
                logprobs: None,
                finish_reason,
            };
            event(vec![choice], None)
        };
        // OpenAI's first chunk announces the role and carries no content.
        yield Ok::<_, std::convert::Infallible>(chunk(
            ChatDelta {
                role: Some("assistant"),
                content: Some(Some(String::new())),
                ..ChatDelta::default()
            },
            None,
        ));
        let mut emitted_calls = 0usize;
        loop {
            match generation.next().await {
                Ok(Some(Chunk::Text(text))) => {
                    let delta = ChatDelta { content: Some(Some(text)), ..ChatDelta::default() };
                    yield Ok(chunk(delta, None));
                }
                Ok(Some(Chunk::Reasoning(text))) => {
                    let delta = ChatDelta { reasoning_content: Some(text), ..ChatDelta::default() };
                    yield Ok(chunk(delta, None));
                }
                Ok(Some(Chunk::ToolCall(call))) => {
                    // A call parses only once its block is complete, so it
                    // streams as one delta: the entry, name and arguments
                    // together, at the index clients accumulate by.
                    let mut entry = tool_call_value(generation.key(), emitted_calls, &call);
                    entry["index"] = json!(emitted_calls);
                    emitted_calls += 1;
                    let delta = ChatDelta { tool_calls: Some(vec![entry]), ..ChatDelta::default() };
                    yield Ok(chunk(delta, None));
                }
                Ok(None) => {
                    let calls = generation.tool_call_count();
                    let reason = chat_finish_reason(&generation.finish(), calls);
                    yield Ok(chunk(ChatDelta::default(), Some(reason)));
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
