//! Anthropic's `/v1/messages` and `/v1/messages/count_tokens`.

mod request;

use axum::body::Bytes;
use axum::extract::State;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use serde::Serialize;
use serde_json::{Value, json};

use super::error::{ApiError, parse_body};
use super::generate::{Chunk, Collected, Finish, Generation, GenerationSpec};
use super::{AppState, sse_named};
use request::{DIALECT, MessagesRequest};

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
fn content_blocks(collected: &Collected, key: &str) -> Vec<Value> {
    let mut content = Vec::with_capacity(2 + collected.tool_calls.len());
    if !collected.reasoning.is_empty() {
        content.push(json!({
            "type": "thinking",
            "thinking": collected.reasoning,
            "signature": thinking_signature(key),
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
            "id": tool_use_id(key, index),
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
fn thinking_signature(key: &str) -> String {
    format!("llmcuda-unverified-{key}")
}

/// The id a served `tool_use` block carries.
fn tool_use_id(key: &str, index: usize) -> String {
    format!("toolu_{key}_{index}")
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
fn close_block(open: Option<&str>, index: usize, key: &str) -> Vec<Value> {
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
                "signature": thinking_signature(key),
            },
        }));
    }
    events.push(json!({ "type": "content_block_stop", "index": index }));
    events
}

/// [`stop_reason`], where the end of the slot's context is told from the
/// caller's own limit: a conversation has to be shortened for the one, and
/// only continued for the other.
fn stop_reason_of(generation: &Generation) -> &'static str {
    if generation.context_ended() {
        return "model_context_window_exceeded";
    }
    stop_reason(&generation.finish(), generation.tool_call_count())
}

/// The tokens read and written so far.
///
/// `input_tokens` is what had to be computed, as in Anthropic's API: the
/// whole prompt is the sum of the two. What was written to the cache is not
/// known here and not reported.
fn usage(generation: &Generation) -> Value {
    let cached = generation.cached_tokens();
    json!({
        "input_tokens": generation.prompt_tokens() - cached,
        "cache_read_input_tokens": cached,
        "output_tokens": generation.completion_tokens(),
        "output_tokens_details": { "thinking_tokens": generation.reasoning_tokens() },
    })
}

fn stop_sequence(finish: &Finish) -> Value {
    match finish {
        Finish::StopSequence(sequence) => json!(sequence),
        _ => Value::Null,
    }
}

/// Turn a request into an admitted generation, shared by the streaming and
/// non-streaming paths so they cannot drift.
async fn start(state: &AppState, request: &MessagesRequest) -> Result<Generation, ApiError> {
    let max_tokens = request
        .max_tokens
        .ok_or_else(|| ApiError::bad_request(DIALECT, "max_tokens: field required"))?;
    let thinking = request.thinking_enabled(state.default_reasoning);
    let mut conversation = request.with_tools()?;
    state.bring_media(&mut conversation.images, DIALECT).await?;
    let (tool_parser, constraint) = state.tool_calls(&conversation.tools, thinking);
    let prompt = state.render_at(&conversation, thinking, request.effort(), DIALECT)?;
    let prompt = state
        .prompts
        .encode(&prompt)
        .map_err(|error| ApiError::bad_request(DIALECT, error.to_string()))?;
    let (vision, images) = (state.vision.clone(), conversation.images);
    let (prompt, images) = super::vision::expand(vision, DIALECT, prompt, images).await?;
    let spec = GenerationSpec {
        prompt,
        images,
        max_tokens: Some(max_tokens),
        stop: request
            .stop_sequences
            .iter()
            .flatten()
            .filter(|sequence| !sequence.is_empty())
            .cloned()
            .collect(),
        thinking,
        trim_spans: true,
        sampling: request.sampling(state)?,
        tool_parser,
        constraint,
        single_call: request.single_call(),
        raw: false,
    };
    Generation::start(state, spec, DIALECT)
}

pub(crate) async fn messages(
    State(state): State<AppState>,
    body: Bytes,
) -> Result<Response, ApiError> {
    let request: MessagesRequest = parse_body(body, DIALECT)?;
    request.check()?;
    let mut generation = start(&state, &request).await?;
    let id = format!("msg_{}", generation.key());
    let model = state.model_name(request.model.clone());
    let stream = request.stream == Some(true);
    // Its media, as text, is large; the reply may take minutes.
    drop(request);

    if !stream {
        let collected = generation.collect().await?;
        let finish = generation.finish();
        let content = content_blocks(&collected, generation.key());
        return Ok(axum::Json(json!({
            "id": id,
            "type": "message",
            "role": "assistant",
            "model": model,
            "content": content,
            "stop_reason": stop_reason_of(&generation),
            "stop_sequence": stop_sequence(&finish),
            "stop_details": Value::Null,
            "usage": usage(&generation),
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
                "stop_reason": Value::Null,
                "stop_sequence": Value::Null,
                "stop_details": Value::Null,
                // What was reused is the router's estimate here; the
                // `message_delta` has what came of it.
                "usage": usage(&generation),
            },
        })));

        // Content blocks open on their first delta, so a response with no
        // reasoning never emits an empty thinking block.
        let key = generation.key().to_owned();
        let key = key.as_str();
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
                    for event in close_block(open.take(), index, key) {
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
                        "id": tool_use_id(key, emitted_calls),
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
                    for event in close_block(open.take(), index, key) {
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
        for event in close_block(open.take(), index, key) {
            yield Ok(sse_named(
                event["type"].as_str().expect("close_block sets `type`"),
                &event,
            ));
        }

        let finish = generation.finish();
        yield Ok(sse_named("message_delta", &json!({
            "type": "message_delta",
            "delta": {
                "stop_reason": stop_reason_of(&generation),
                "stop_sequence": stop_sequence(&finish),
                "stop_details": Value::Null,
            },
            // Cumulative, and whole: some clients read a stream's usage from
            // this event alone.
            "usage": usage(&generation),
        })));
        yield Ok(sse_named("message_stop", &json!({ "type": "message_stop" })));
    };
    Ok(Sse::new(stream)
        .keep_alive(
            KeepAlive::default().event(Event::default().event("ping").data(r#"{"type":"ping"}"#)),
        )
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
    let request: MessagesRequest = parse_body(body, DIALECT)?;
    request.check()?;
    let mut conversation = request.with_tools()?;
    state.bring_media(&mut conversation.images, DIALECT).await?;
    let prompt = state.render_at(
        &conversation,
        request.thinking_enabled(state.default_reasoning),
        request.effort(),
        DIALECT,
    )?;
    let prompt = state
        .prompts
        .encode(&prompt)
        .map_err(|error| ApiError::bad_request(DIALECT, error.to_string()))?;
    Ok(axum::Json(TokenCount {
        input_tokens: super::vision::expanded_token_count(
            state.vision.as_deref(),
            DIALECT,
            prompt.len(),
            &conversation.images,
        )?,
    }))
}

#[cfg(test)]
mod tests;
