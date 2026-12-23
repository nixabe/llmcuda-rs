//! Anthropic's `/v1/messages` and `/v1/messages/count_tokens`.

use axum::body::Bytes;
use axum::extract::State;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::chat::{
    Content, Conversation, ToolResult, Turn, image_misplaced, unsupported_role,
    unsupported_tool_choice,
};
use super::error::{ApiError, Dialect, parse_body};
use super::generate::{Chunk, Collected, Finish, Generation, GenerationSpec, resolve_sampling};
use super::tools::{OfferedTools, ToolCallParser};
use super::warn_unsupported;
use super::{AppState, sse_named};

const DIALECT: Dialect = Dialect::Anthropic;

/// Whether the caller asked for extended thinking.
#[derive(Debug, Deserialize)]
struct Thinking {
    #[serde(rename = "type")]
    kind: String,
}

#[derive(Debug, Deserialize)]
struct Message {
    role: String,
    content: Content,
}

#[derive(Debug, Deserialize)]
struct MessagesRequest {
    messages: Vec<Message>,
    max_tokens: u32,
    #[serde(default)]
    system: Option<Content>,
    #[serde(default)]
    stop_sequences: Vec<String>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    thinking: Option<Thinking>,
    #[serde(default)]
    tools: Option<Vec<serde_json::Value>>,
    #[serde(default)]
    tool_choice: Option<serde_json::Value>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<u32>,
    /// Not Anthropic's field, but llama.cpp-aimed clients send it here too.
    #[serde(default)]
    min_p: Option<f32>,
}

impl MessagesRequest {
    /// Extended thinking follows the server default unless the caller says
    /// otherwise. The shipped default is on, matching the model's own
    /// template.
    fn thinking_enabled(&self, default: bool) -> bool {
        self.thinking
            .as_ref()
            .map_or(default, |thinking| thinking.kind != "disabled")
    }

    /// Whether the caller's `tool_choice` lets the tools be offered at all.
    ///
    /// Anthropic spells the choice as an object, but a harness pointing an
    /// OpenAI-shaped client at this endpoint sends the bare string — the same
    /// reason `min_p` is accepted here. Reading only an object's `type` would
    /// take a string as `auto`: `"none"` would offer the tools it asked this
    /// server not to offer, and `"required"` would be accepted as a guarantee
    /// nothing here keeps.
    fn tools_offered(&self) -> Result<bool, ApiError> {
        let choice = match self.tool_choice.as_ref() {
            None => return Ok(true),
            Some(Value::String(choice)) => choice.as_str(),
            Some(choice) => choice.get("type").and_then(Value::as_str).unwrap_or(""),
        };
        match choice {
            "" | "auto" => Ok(true),
            "none" => Ok(false),
            choice => Err(unsupported_tool_choice(DIALECT, choice)),
        }
    }

    fn tool_definitions(&self) -> Result<OfferedTools, ApiError> {
        OfferedTools::from_anthropic(self.tools.as_deref().unwrap_or_default())
            .map_err(|failure| ApiError::bad_request(DIALECT, failure))
    }

    fn sampling(&self, state: &AppState) -> Result<llmcuda_engine::SamplingParams, ApiError> {
        resolve_sampling(
            DIALECT,
            state.sampling_defaults,
            self.temperature,
            self.top_p,
            self.top_k,
            self.min_p,
            None,
        )
    }

    fn conversation(&self) -> Result<Conversation, ApiError> {
        let mut conversation = Conversation {
            system: self
                .system
                .as_ref()
                .map(Content::text)
                .transpose()
                .map_err(|failure| ApiError::bad_request(DIALECT, failure))?,
            turns: Vec::with_capacity(self.messages.len()),
            tools: Vec::new(),
            images: Vec::new(),
        };
        for message in &self.messages {
            let folded = message
                .content
                .fold()
                .map_err(|failure| ApiError::bad_request(DIALECT, failure))?;
            match message.role.as_str() {
                "user" => {
                    // Tool results render first, as `tool` turns; any user
                    // text alongside them becomes its own turn after. A
                    // message that was only tool results adds no text turn.
                    let only_results = !folded.tool_results.is_empty() && folded.text.is_empty();
                    for result in folded.tool_results {
                        conversation.push_tool_result(result);
                    }
                    if !only_results {
                        conversation.images.extend(folded.images);
                        conversation.turns.push(Turn::User(folded.text));
                    }
                }
                "assistant" => {
                    if !folded.tool_results.is_empty() {
                        return Err(ApiError::bad_request(
                            DIALECT,
                            "`tool_result` blocks belong in user messages",
                        ));
                    }
                    if !folded.images.is_empty() {
                        return Err(ApiError::bad_request(DIALECT, image_misplaced()));
                    }
                    conversation.turns.push(Turn::Assistant {
                        reasoning: folded.thinking,
                        content: folded.text,
                        tool_calls: folded.tool_calls,
                    });
                }
                "tool" => {
                    for result in folded.tool_results {
                        conversation.push_tool_result(result);
                    }
                    // The message's own content is a result too, and it may
                    // carry an image: the template renders a `tool` turn's
                    // content through the same macro as a user turn's.
                    if !folded.text.is_empty() {
                        conversation.push_tool_result(ToolResult {
                            text: folded.text,
                            images: folded.images,
                        });
                    }
                }
                "system" | "developer" => {
                    if conversation.turns.is_empty() {
                        let sys = conversation.system.get_or_insert_with(String::new);
                        if !sys.is_empty() {
                            sys.push('\n');
                        }
                        sys.push_str(&folded.text);
                    } else {
                        conversation.turns.push(Turn::System(folded.text));
                    }
                }
                role => return Err(unsupported_role(DIALECT, role)),
            }
        }
        if conversation.turns.is_empty() {
            return Err(ApiError::bad_request(
                DIALECT,
                "`messages` must contain at least one message",
            ));
        }
        Ok(conversation)
    }
}

fn stop_reason(finish: &Finish, tool_calls: usize) -> &'static str {
    match finish {
        Finish::EndOfTurn if tool_calls > 0 => "tool_use",
        Finish::EndOfTurn => "end_turn",
        Finish::Length => "max_tokens",
        Finish::StopSequence(_) => "stop_sequence",
    }
}

/// The `content` array of a non-streaming message.
///
/// Split out from the handler so the block-shaping rules are testable without
/// a live generation; they are the rules clients actually break on.
fn content_blocks(collected: &Collected, request_id: u64) -> Vec<Value> {
    let mut content = Vec::with_capacity(2 + collected.tool_calls.len());
    if !collected.reasoning.is_empty() {
        content.push(json!({
            "type": "thinking",
            "thinking": collected.reasoning,
            "signature": thinking_signature(request_id),
        }));
    }
    // Only when it has something in it. An empty text block is not something
    // the real API emits, and a client that replays this message into its
    // next turn gets a 400 for it — text blocks must be non-empty on the way
    // in. Cutting off mid-thought is the case that would emit one: a
    // thinking block followed by an empty text block.
    if !collected.text.is_empty() {
        content.push(json!({ "type": "text", "text": collected.text }));
    }
    for (index, call) in collected.tool_calls.iter().enumerate() {
        content.push(json!({
            "type": "tool_use",
            "id": tool_use_id(request_id, index),
            "name": call.name,
            "input": call.arguments,
        }));
    }
    // Nothing at all is degenerate, but `content: []` is worse than one empty
    // block for clients that index the first one.
    if content.is_empty() {
        content.push(json!({ "type": "text", "text": "" }));
    }
    content
}

/// The signature a served `thinking` block carries.
///
/// The real API signs these so a replayed block can be verified as its own.
/// There is nothing to verify here, but the field may not be empty: the spec
/// requires a non-empty signature, clients replay the block unmodified, and a
/// validating one rejects `""`. So it is opaque, stable for a message, and
/// ignored on the way back in.
fn thinking_signature(request_id: u64) -> String {
    format!("llmcuda-unverified-{request_id}")
}

/// The id a served `tool_use` block carries.
fn tool_use_id(request_id: u64, index: usize) -> String {
    format!("toolu_{request_id}_{index}")
}

/// The events that close whatever content block is open, if any.
///
/// Anthropic signs a thinking block on the way out, as a `signature_delta`
/// just before the block closes. Clients accumulate it and replay the block
/// with it attached, so a block that closes without one arrives back
/// unsigned — and a harness that drops unsigned thinking drops the model's
/// chain exactly where an agentic loop needs it, across a tool call.
///
/// One function rather than a copy at each of the three places a block
/// closes, so the tool-call path — a thinking block closed by a tool call,
/// which is every reasoning turn that calls a tool — signs like the others.
fn close_block(open: Option<&str>, index: usize, request_id: u64) -> Vec<Value> {
    let Some(kind) = open else {
        return Vec::new();
    };
    let mut events = Vec::with_capacity(2);
    if kind == "thinking" {
        events.push(json!({
            "type": "content_block_delta",
            "index": index,
            "delta": {
                "type": "signature_delta",
                "signature": thinking_signature(request_id),
            },
        }));
    }
    events.push(json!({ "type": "content_block_stop", "index": index }));
    events
}

fn stop_sequence(finish: &Finish) -> serde_json::Value {
    match finish {
        Finish::StopSequence(sequence) => json!(sequence),
        _ => serde_json::Value::Null,
    }
}

/// Turn a request into an admitted generation, shared by the streaming and
/// non-streaming paths so they cannot drift.
fn start(state: &AppState, request: &MessagesRequest) -> Result<Generation, ApiError> {
    let thinking = request.thinking_enabled(state.default_reasoning);
    let mut conversation = request.conversation()?;
    if request.tools_offered()? {
        let offered = request.tool_definitions()?;
        warn_unsupported(&offered);
        conversation.tools = offered.definitions;
    }
    let tool_parser =
        (!conversation.tools.is_empty()).then(|| ToolCallParser::new(&conversation.tools));
    // Offering tools means constraining output to them, exactly as
    // llama.cpp's server does: without this the model is free to invent a
    // parameter name the schema does not declare, and does.
    let constraint = super::tools::grammar(&conversation.tools, &state.grammar_vocab)
        .map(|grammar| Box::new(llmcuda_grammar::ToolConstraint::new(grammar)));
    let prompt = state.render(&conversation, thinking, DIALECT)?;
    let encoding = state
        .tokenizer
        .encode(prompt, false)
        .map_err(|error| ApiError::bad_request(DIALECT, error.to_string()))?;
    let (prompt, images) = super::vision::expand_images(
        state.vision.as_deref(),
        DIALECT,
        encoding.get_ids().to_vec(),
        &conversation.images,
    )?;
    let spec = GenerationSpec {
        prompt,
        images,
        max_tokens: request.max_tokens,
        stop: request
            .stop_sequences
            .iter()
            .filter(|sequence| !sequence.is_empty())
            .cloned()
            .collect(),
        thinking,
        trim_spans: true,
        sampling: request.sampling(state)?,
        tool_parser,
        constraint,
    };
    Generation::start(state, spec, DIALECT)
}

pub(crate) async fn messages(
    State(state): State<AppState>,
    body: Bytes,
) -> Result<Response, ApiError> {
    let request: MessagesRequest = parse_body(&body, DIALECT)?;
    let mut generation = start(&state, &request)?;
    let id = format!("msg_{}", generation.request_id());
    let model = state.model_name(request.model.clone());

    if !request.stream {
        let collected = generation.collect().await?;
        let finish = generation.finish();
        let content = content_blocks(&collected, generation.request_id());
        return Ok(axum::Json(json!({
            "id": id,
            "type": "message",
            "role": "assistant",
            "model": model,
            "content": content,
            "stop_reason": stop_reason(&finish, generation.tool_call_count()),
            "stop_sequence": stop_sequence(&finish),
            "usage": {
                "input_tokens": generation.prompt_tokens(),
                "output_tokens": generation.completion_tokens(),
            },
        }))
        .into_response());
    }

    let stream = async_stream::stream! {
        yield Ok::<_, std::convert::Infallible>(sse_named("message_start", &json!({
            "type": "message_start",
            "message": {
                "id": id,
                "type": "message",
                "role": "assistant",
                "model": model,
                "content": [],
                "stop_reason": serde_json::Value::Null,
                "stop_sequence": serde_json::Value::Null,
                "usage": { "input_tokens": generation.prompt_tokens(), "output_tokens": 0 },
            },
        })));

        // Content blocks open on their first delta, so a response with no
        // reasoning never emits an empty thinking block.
        let request_id = generation.request_id();
        let mut index = 0usize;
        let mut open: Option<&'static str> = None;
        let mut emitted_calls = 0usize;
        loop {
            let chunk = match generation.next().await {
                Ok(Some(chunk)) => chunk,
                Ok(None) => break,
                Err(failure) => {
                    yield Ok(sse_named("error", &failure.payload()));
                    return;
                }
            };
            if let Chunk::ToolCall(call) = chunk {
                // A call parses only once its block is complete, so it
                // streams as one self-contained tool_use block: start, one
                // input_json_delta with the whole input, stop.
                if open.is_some() {
                    for event in close_block(open.take(), index, request_id) {
                        yield Ok(sse_named(
                            event["type"].as_str().expect("close_block sets `type`"),
                            &event,
                        ));
                    }
                    index += 1;
                }
                yield Ok(sse_named("content_block_start", &json!({
                    "type": "content_block_start",
                    "index": index,
                    "content_block": {
                        "type": "tool_use",
                        "id": tool_use_id(request_id, emitted_calls),
                        "name": call.name,
                        "input": {},
                    },
                })));
                yield Ok(sse_named("content_block_delta", &json!({
                    "type": "content_block_delta",
                    "index": index,
                    "delta": { "type": "input_json_delta", "partial_json": call.arguments_json() },
                })));
                yield Ok(sse_named("content_block_stop", &json!({
                    "type": "content_block_stop", "index": index,
                })));
                index += 1;
                emitted_calls += 1;
                continue;
            }
            let (kind, delta_kind, field, text) = match chunk {
                Chunk::Reasoning(text) => ("thinking", "thinking_delta", "thinking", text),
                Chunk::Text(text) => ("text", "text_delta", "text", text),
                Chunk::ToolCall(_) => unreachable!("handled above"),
            };
            if open != Some(kind) {
                if open.is_some() {
                    for event in close_block(open.take(), index, request_id) {
                        yield Ok(sse_named(
                            event["type"].as_str().expect("close_block sets `type`"),
                            &event,
                        ));
                    }
                    index += 1;
                }
                let block = if kind == "thinking" {
                    json!({ "type": "thinking", "thinking": "", "signature": "" })
                } else {
                    json!({ "type": "text", "text": "" })
                };
                yield Ok(sse_named("content_block_start", &json!({
                    "type": "content_block_start", "index": index, "content_block": block,
                })));
                open = Some(kind);
            }
            yield Ok(sse_named("content_block_delta", &json!({
                "type": "content_block_delta",
                "index": index,
                "delta": { "type": delta_kind, field: text },
            })));
        }

        // A message always carries at least one content block, even when the
        // model produced nothing at all.
        if open.is_none() && index == 0 {
            yield Ok(sse_named("content_block_start", &json!({
                "type": "content_block_start",
                "index": index,
                "content_block": { "type": "text", "text": "" },
            })));
            open = Some("text");
        }
        for event in close_block(open.take(), index, request_id) {
            yield Ok(sse_named(
                event["type"].as_str().expect("close_block sets `type`"),
                &event,
            ));
        }

        let finish = generation.finish();
        yield Ok(sse_named("message_delta", &json!({
            "type": "message_delta",
            "delta": {
                "stop_reason": stop_reason(&finish, generation.tool_call_count()),
                "stop_sequence": stop_sequence(&finish),
            },
            "usage": { "output_tokens": generation.completion_tokens() },
        })));
        yield Ok(sse_named("message_stop", &json!({ "type": "message_stop" })));
    };
    Ok(Sse::new(stream)
        .keep_alive(KeepAlive::default().event(Event::default().event("ping").data("{}")))
        .into_response())
}

#[derive(Serialize)]
pub(crate) struct TokenCount {
    input_tokens: usize,
}

/// Price a prompt without running it — the same templating and tokenization
/// the request itself would do, and nothing else.
pub(crate) async fn count_tokens(
    State(state): State<AppState>,
    body: Bytes,
) -> Result<axum::Json<TokenCount>, ApiError> {
    let request: MessagesRequest = parse_body(&body, DIALECT)?;
    let mut conversation = request.conversation()?;
    if request.tools_offered()? {
        let offered = request.tool_definitions()?;
        warn_unsupported(&offered);
        conversation.tools = offered.definitions;
    }
    let prompt = state.render(
        &conversation,
        request.thinking_enabled(state.default_reasoning),
        DIALECT,
    )?;
    let encoding = state
        .tokenizer
        .encode(prompt, false)
        .map_err(|error| ApiError::bad_request(DIALECT, error.to_string()))?;
    Ok(axum::Json(TokenCount {
        input_tokens: super::vision::expanded_token_count(
            state.vision.as_deref(),
            DIALECT,
            encoding.get_ids().len(),
            &conversation.images,
        )?,
    }))
}

#[cfg(test)]
mod tests;
