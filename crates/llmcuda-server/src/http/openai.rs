//! OpenAI's `/v1/completions` and `/v1/chat/completions`.

use axum::body::Bytes;
use axum::extract::State;
use axum::response::sse::{KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use super::chat::{
    Content, Conversation, ToolResult, Turn, image_misplaced, unsupported_role,
    unsupported_tool_choice,
};
use super::error::{ApiError, Dialect, parse_body};
use super::generate::{Chunk, Finish, Generation, GenerationSpec, resolve_sampling};
use super::jinja::NO_THINK;
use super::tools::{OfferedTools, ParsedToolCall};
use super::warn_unsupported;
use super::{AppState, sse_json, unix_now};
use crate::tokenizer::encode_prompt;

const DIALECT: Dialect = Dialect::OpenAi;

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
    include_usage: bool,
}

/// The finish reason string OpenAI uses. A stop sequence and an end-of-turn
/// token are both `"stop"` here; the Anthropic surface distinguishes them.
fn finish_reason(finish: &Finish) -> &'static str {
    match finish {
        Finish::EndOfTurn | Finish::StopSequence(_) => "stop",
        Finish::Length => "length",
    }
}

/// As [`finish_reason`], for a chat response that may have called tools: a
/// turn the model ended after calling tools is `"tool_calls"`, while a
/// truncated one stays `"length"` — the caller must know the call list may
/// be incomplete.
fn chat_finish_reason(finish: &Finish, tool_calls: usize) -> &'static str {
    match finish {
        Finish::EndOfTurn if tool_calls > 0 => "tool_calls",
        _ => finish_reason(finish),
    }
}

/// The wire shape of one emitted call, shared by the message and the delta.
fn tool_call_value(request_id: u64, index: usize, call: &ParsedToolCall) -> Value {
    json!({
        "id": format!("call_{request_id}_{index}"),
        "type": "function",
        "function": { "name": call.name, "arguments": call.arguments_json() },
    })
}

/// Fold a replayed `tool_calls` array back into parsed calls for the
/// template. OpenAI carries `arguments` as a JSON-encoded string.
fn replayed_tool_calls(raw: Option<Vec<Value>>) -> Result<Vec<ParsedToolCall>, ApiError> {
    let mut calls = Vec::new();
    for value in raw.unwrap_or_default() {
        let function = value.get("function").unwrap_or(&value);
        let name = function
            .get("name")
            .and_then(Value::as_str)
            .filter(|name| !name.is_empty())
            .ok_or_else(|| {
                ApiError::bad_request(DIALECT, "every replayed tool call needs a function `name`")
            })?;
        let arguments = match function.get("arguments") {
            None | Some(Value::Null) => Map::new(),
            Some(Value::String(text)) if text.trim().is_empty() => Map::new(),
            Some(Value::String(text)) => serde_json::from_str::<Value>(text)
                .ok()
                .and_then(|parsed| parsed.as_object().cloned())
                .ok_or_else(|| {
                    ApiError::bad_request(
                        DIALECT,
                        format!("tool call `{name}` has `arguments` that are not a JSON object"),
                    )
                })?,
            Some(Value::Object(object)) => object.clone(),
            Some(_) => {
                return Err(ApiError::bad_request(
                    DIALECT,
                    format!("tool call `{name}` has `arguments` that are not a JSON object"),
                ));
            }
        };
        calls.push(ParsedToolCall {
            name: name.to_owned(),
            arguments,
        });
    }
    Ok(calls)
}

/// Whether to offer the tools to the model at all.
fn tools_offered(choice: Option<&Value>) -> Result<bool, ApiError> {
    match choice {
        None => Ok(true),
        Some(Value::String(choice)) if choice == "auto" => Ok(true),
        Some(Value::String(choice)) if choice == "none" => Ok(false),
        Some(Value::String(choice)) => Err(unsupported_tool_choice(DIALECT, choice)),
        Some(_) => Err(unsupported_tool_choice(DIALECT, "a named function")),
    }
}

#[derive(Serialize)]
struct Usage {
    prompt_tokens: usize,
    completion_tokens: usize,
    total_tokens: usize,
}

impl Usage {
    fn of(generation: &Generation) -> Self {
        Self {
            prompt_tokens: generation.prompt_tokens(),
            completion_tokens: generation.completion_tokens(),
            total_tokens: generation.prompt_tokens() + generation.completion_tokens(),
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
    #[serde(default)]
    top_k: Option<u32>,
    #[serde(default)]
    min_p: Option<f32>,
    #[serde(default)]
    seed: Option<i64>,
}

impl SamplingFields {
    fn resolve(&self, state: &AppState) -> Result<llmcuda_engine::SamplingParams, ApiError> {
        resolve_sampling(
            DIALECT,
            state.sampling_defaults,
            self.temperature,
            self.top_p,
            self.top_k,
            self.min_p,
            self.seed,
        )
    }
}

// ---------------------------------------------------------------- completions

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum Prompt {
    One(String),
    Many(Vec<String>),
}

#[derive(Debug, Deserialize)]
struct CompletionRequest {
    prompt: Prompt,
    #[serde(default)]
    max_tokens: Option<u32>,
    #[serde(default)]
    stream: bool,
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
    #[serde(flatten)]
    sampling: SamplingFields,
}

#[derive(Serialize)]
struct CompletionChoice {
    text: String,
    index: u32,
    finish_reason: Option<&'static str>,
}

#[derive(Serialize)]
struct CompletionResponse {
    id: String,
    object: &'static str,
    created: u64,
    model: String,
    choices: Vec<CompletionChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    usage: Option<Usage>,
}

pub(crate) async fn completions(
    State(state): State<AppState>,
    body: Bytes,
) -> Result<Response, ApiError> {
    let request: CompletionRequest = parse_body(&body, DIALECT)?;
    reject_shape_changing(request.n, request.best_of)?;
    let prompt = match request.prompt {
        Prompt::One(prompt) => prompt,
        Prompt::Many(mut prompts) if prompts.len() == 1 => prompts.remove(0),
        Prompt::Many(_) => {
            return Err(ApiError::bad_request(
                DIALECT,
                "a batch of prompts is not supported; send one prompt per request",
            ));
        }
    };
    let encoding = state
        .tokenizer
        .encode(prompt, true)
        .map_err(|error| ApiError::bad_request(DIALECT, error.to_string()))?;
    // A raw completion is not a chat turn, so there is no `<think>` block open
    // and everything the model emits is answer text.
    let spec = GenerationSpec {
        prompt: encoding.get_ids().to_vec(),
        // A raw completion has no content parts to carry an image in.
        images: Vec::new(),
        max_tokens: request.max_tokens.unwrap_or(state.default_max_tokens),
        stop: stop_sequences(request.stop),
        thinking: false,
        trim_spans: false,
        sampling: request.sampling.resolve(&state)?,
        tool_parser: None,
        constraint: None,
    };
    let mut generation = Generation::start(&state, spec, DIALECT)?;
    let id = format!("cmpl-{}", generation.request_id());
    let model = state.model_name(request.model);
    let created = unix_now();

    if !request.stream {
        let text = generation.collect().await?.text;
        return Ok(axum::Json(CompletionResponse {
            id,
            object: "text_completion",
            created,
            model,
            choices: vec![CompletionChoice {
                text,
                index: 0,
                finish_reason: Some(finish_reason(&generation.finish())),
            }],
            usage: Some(Usage::of(&generation)),
        })
        .into_response());
    }

    let include_usage = request.stream_options.is_some_and(|o| o.include_usage);
    let stream = async_stream::stream! {
        loop {
            match generation.next().await {
                Ok(Some(Chunk::ToolCall(_))) => unreachable!("completions attach no tool parser"),
                Ok(Some(Chunk::Reasoning(text) | Chunk::Text(text))) => {
                    yield Ok::<_, std::convert::Infallible>(sse_json(&CompletionResponse {
                        id: id.clone(),
                        object: "text_completion",
                        created,
                        model: model.clone(),
                        choices: vec![CompletionChoice { text, index: 0, finish_reason: None }],
                        usage: None,
                    }));
                }
                Ok(None) => {
                    yield Ok(sse_json(&CompletionResponse {
                        id: id.clone(),
                        object: "text_completion",
                        created,
                        model: model.clone(),
                        choices: vec![CompletionChoice {
                            text: String::new(),
                            index: 0,
                            finish_reason: Some(finish_reason(&generation.finish())),
                        }],
                        usage: include_usage.then(|| Usage::of(&generation)),
                    }));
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

// ----------------------------------------------------------- chat completions

#[derive(Debug, Deserialize)]
struct ChatMessage {
    role: String,
    #[serde(default)]
    content: Option<Content>,
    /// Reasoning replayed from a previous turn, as this server emits it.
    #[serde(default)]
    reasoning_content: Option<String>,
    /// Calls replayed from a previous assistant turn.
    #[serde(default)]
    tool_calls: Option<Vec<Value>>,
    /// The call a `tool` message answers.
    #[serde(default)]
    tool_call_id: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
struct ChatTemplateKwargs {
    /// vLLM's spelling of the model template's own `enable_thinking`.
    #[serde(default)]
    enable_thinking: Option<bool>,
    /// The template's own `reasoning_effort`, as vLLM passes it.
    #[serde(default)]
    reasoning_effort: Option<String>,
}

#[derive(Debug, Deserialize)]
struct ChatRequest {
    messages: Vec<ChatMessage>,
    #[serde(default)]
    max_tokens: Option<u32>,
    /// OpenAI's newer name for `max_tokens`.
    #[serde(default)]
    max_completion_tokens: Option<u32>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    stream_options: Option<StreamOptions>,
    #[serde(default)]
    stop: Option<Stop>,
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    n: Option<u32>,
    #[serde(default)]
    tools: Option<Vec<Value>>,
    #[serde(default)]
    tool_choice: Option<Value>,
    #[serde(default)]
    chat_template_kwargs: Option<ChatTemplateKwargs>,
    /// OpenAI's field. The levels are the model's template's; `none` and
    /// `off` ask for no thinking, as they do of llama.cpp's server.
    #[serde(default)]
    reasoning_effort: Option<String>,
    #[serde(flatten)]
    sampling: SamplingFields,
}

/// Whether a chat request thinks, and at what effort.
///
/// `chat_template_kwargs.enable_thinking` decides whether, when it is
/// there. Otherwise a named effort does: `none` or `off` is no thinking
/// (llama.cpp's reading, `tools/server/server-common.cpp`), and so is the
/// level a template calls [`NO_THINK`]; any other level is thinking,
/// whatever the server's default. The effort is OpenAI's top-level field, or
/// the template argument of the same name.
fn reasoning(
    kwargs: Option<&ChatTemplateKwargs>,
    effort: Option<String>,
    default: bool,
) -> (bool, Option<String>) {
    let effort = effort.or_else(|| kwargs.and_then(|kwargs| kwargs.reasoning_effort.clone()));
    let off = matches!(effort.as_deref(), Some("none" | "off" | NO_THINK));
    let thinking = kwargs
        .and_then(|kwargs| kwargs.enable_thinking)
        .unwrap_or(if effort.is_some() { !off } else { default });
    // `none` is not a level of any template here, and `no_think` with
    // thinking asked for beside it would close a block the caller wants
    // open; `off` is left for the template to refuse.
    let named = |level: &String| level != "none" && level != NO_THINK;
    (thinking, effort.filter(named))
}

/// Fold OpenAI chat messages into a conversation.
fn conversation(messages: Vec<ChatMessage>) -> Result<Conversation, ApiError> {
    let mut conversation = Conversation::default();
    let mut system = Vec::new();
    for message in messages {
        let folded = message
            .content
            .as_ref()
            .map(Content::fold)
            .transpose()
            .map_err(|failure| ApiError::bad_request(DIALECT, failure))?
            .unwrap_or_default();
        // Replayed tool calls and results may arrive either via dedicated
        // fields/roles or folded into content blocks.
        for result in folded.tool_results {
            conversation.push_tool_result(result);
        }
        // Images render as user-turn markup and nothing else — and a tool
        // result is user-turn markup, which is why a `tool` message may
        // carry one.
        if !folded.images.is_empty() && !matches!(message.role.as_str(), "user" | "tool") {
            return Err(ApiError::bad_request(DIALECT, image_misplaced()));
        }
        let (text, thinking) = (folded.text, folded.thinking);
        match message.role.as_str() {
            "system" | "developer" => {
                if conversation.turns.is_empty() {
                    system.push(text);
                } else {
                    conversation.turns.push(Turn::System(text));
                }
            }
            "user" => {
                conversation.images.extend(folded.images);
                if !text.is_empty() {
                    conversation.turns.push(Turn::User(text));
                }
            }
            "assistant" => {
                let ids = message.tool_calls.iter().flatten().map(|call| {
                    let id = call.get("id").and_then(Value::as_str);
                    id.map(str::to_owned)
                });
                let ids: Vec<_> = ids.chain(folded.call_ids).collect();
                let mut tool_calls = replayed_tool_calls(message.tool_calls)?;
                tool_calls.extend(folded.tool_calls);
                conversation.turns.push(Turn::Assistant {
                    reasoning: message.reasoning_content.unwrap_or(thinking),
                    content: text,
                    tool_calls,
                });
                conversation.identify(ids);
            }
            "tool" => conversation.push_tool_result(ToolResult {
                text,
                images: folded.images,
                call_id: message.tool_call_id,
            }),
            role => return Err(unsupported_role(DIALECT, role)),
        }
    }
    if !system.is_empty() {
        conversation.system = Some(system.join("\n"));
    }
    if conversation.turns.is_empty() {
        return Err(ApiError::bad_request(
            DIALECT,
            "`messages` must contain at least one user or assistant message",
        ));
    }
    Ok(conversation)
}

#[derive(Serialize, Default)]
struct ChatDelta {
    #[serde(skip_serializing_if = "Option::is_none")]
    role: Option<&'static str>,
    /// Two levels because the field has three states on the wire and they
    /// are not interchangeable: absent (a streaming delta that carries no
    /// text), `null` (a message whose whole turn was tool calls — what
    /// OpenAI sends, and what a client deserializing `content` as a required
    /// nullable field needs to see), and a string.
    #[serde(skip_serializing_if = "Option::is_none")]
    content: Option<Option<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_calls: Option<Vec<Value>>,
}

#[derive(Serialize)]
struct ChatChoice {
    index: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    message: Option<ChatDelta>,
    #[serde(skip_serializing_if = "Option::is_none")]
    delta: Option<ChatDelta>,
    finish_reason: Option<&'static str>,
}

#[derive(Serialize)]
struct ChatResponse {
    id: String,
    object: &'static str,
    created: u64,
    model: String,
    choices: Vec<ChatChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    usage: Option<Usage>,
}

pub(crate) async fn chat_completions(
    State(state): State<AppState>,
    body: Bytes,
) -> Result<Response, ApiError> {
    let request: ChatRequest = parse_body(&body, DIALECT)?;
    reject_shape_changing(request.n, None)?;
    let (thinking, effort) = reasoning(
        request.chat_template_kwargs.as_ref(),
        request.reasoning_effort,
        state.default_reasoning,
    );
    let mut conversation = conversation(request.messages)?;
    if tools_offered(request.tool_choice.as_ref())? {
        let offered = OfferedTools::from_openai(request.tools.as_deref().unwrap_or_default())
            .map_err(|failure| ApiError::bad_request(DIALECT, failure))?;
        warn_unsupported(&offered);
        conversation.tools = offered.definitions;
    }
    let (tool_parser, constraint) = state.tool_calls(&conversation.tools, thinking);
    let prompt = state.render_at(&conversation, thinking, effort.as_deref(), DIALECT)?;
    let prompt = encode_prompt(&state.tokenizer, &prompt)
        .map_err(|error| ApiError::bad_request(DIALECT, error.to_string()))?;
    let (prompt, images) = super::vision::expand_images(
        state.vision.as_deref(),
        DIALECT,
        prompt,
        &conversation.images,
    )?;
    let spec = GenerationSpec {
        prompt,
        images,
        max_tokens: request
            .max_completion_tokens
            .or(request.max_tokens)
            .unwrap_or(state.default_max_tokens),
        stop: stop_sequences(request.stop),
        thinking,
        trim_spans: true,
        sampling: request.sampling.resolve(&state)?,
        tool_parser,
        constraint,
    };
    let mut generation = Generation::start(&state, spec, DIALECT)?;
    let id = format!("chatcmpl-{}", generation.request_id());
    let model = state.model_name(request.model);
    let created = unix_now();

    if !request.stream {
        let collected = generation.collect().await?;
        let request_id = generation.request_id();
        let tool_calls = (!collected.tool_calls.is_empty()).then(|| {
            collected
                .tool_calls
                .iter()
                .enumerate()
                .map(|(index, call)| tool_call_value(request_id, index, call))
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
                    reasoning_content: (!collected.reasoning.is_empty())
                        .then_some(collected.reasoning),
                    tool_calls,
                }),
                delta: None,
                finish_reason: Some(chat_finish_reason(
                    &generation.finish(),
                    generation.tool_call_count(),
                )),
            }],
            usage: Some(Usage::of(&generation)),
        })
        .into_response());
    }

    let include_usage = request.stream_options.is_some_and(|o| o.include_usage);
    let stream = async_stream::stream! {
        let chunk = |delta: ChatDelta, finish: Option<&'static str>, usage: Option<Usage>| {
            sse_json(&ChatResponse {
                id: id.clone(),
                object: "chat.completion.chunk",
                created,
                model: model.clone(),
                choices: vec![ChatChoice { index: 0, message: None, delta: Some(delta), finish_reason: finish }],
                usage,
            })
        };
        // OpenAI's first chunk announces the role and carries no content.
        yield Ok::<_, std::convert::Infallible>(chunk(
            ChatDelta { role: Some("assistant"), content: Some(Some(String::new())), ..ChatDelta::default() },
            None,
            None,
        ));
        let request_id = generation.request_id();
        let mut emitted_calls = 0usize;
        loop {
            match generation.next().await {
                Ok(Some(Chunk::Text(text))) => {
                    yield Ok(chunk(ChatDelta { content: Some(Some(text)), ..ChatDelta::default() }, None, None));
                }
                Ok(Some(Chunk::Reasoning(text))) => {
                    yield Ok(chunk(
                        ChatDelta { reasoning_content: Some(text), ..ChatDelta::default() },
                        None,
                        None,
                    ));
                }
                Ok(Some(Chunk::ToolCall(call))) => {
                    // A call parses only once its block is complete, so it
                    // streams as one delta: the entry, name and arguments
                    // together, at the index clients accumulate by.
                    let mut entry = tool_call_value(request_id, emitted_calls, &call);
                    entry["index"] = json!(emitted_calls);
                    emitted_calls += 1;
                    yield Ok(chunk(
                        ChatDelta { tool_calls: Some(vec![entry]), ..ChatDelta::default() },
                        None,
                        None,
                    ));
                }
                Ok(None) => {
                    yield Ok(chunk(
                        ChatDelta::default(),
                        Some(chat_finish_reason(&generation.finish(), generation.tool_call_count())),
                        include_usage.then(|| Usage::of(&generation)),
                    ));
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

#[cfg(test)]
mod hy_v4_tests;
#[cfg(test)]
mod tests;
