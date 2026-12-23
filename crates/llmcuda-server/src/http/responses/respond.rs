//! One response, whole or streamed.

use std::collections::HashSet;

use axum::body::Bytes;
use axum::extract::State;
use axum::response::sse::{KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use serde_json::{Value, json};

use super::super::error::{ApiError, parse_body};
use super::super::generate::{Chunk, Finish, Generation, GenerationSpec, resolve_sampling};
use super::super::tools::{ParsedToolCall, ToolCallParser};
use super::super::{AppState, sse_named, unix_now, warn_unsupported};
use super::agent::create_agent;
use super::request::{DIALECT, ResponsesRequest};

/// The status a response carries, and the detail that explains a truncated
/// one.
pub(super) fn status_of(finish: &Finish) -> (&'static str, Value) {
    match finish {
        Finish::Length => ("incomplete", json!({ "reason": "max_output_tokens" })),
        _ => ("completed", Value::Null),
    }
}

pub(super) struct Envelope {
    pub(super) id: String,
    pub(super) created: u64,
    pub(super) model: String,
    /// Echoed back verbatim. `tools`, `tool_choice` and `parallel_tool_calls`
    /// are *required* members of the Responses object — the official SDK
    /// models them as non-optional, so a response without them fails
    /// validation before a caller ever sees the output.
    pub(super) tools: Value,
    pub(super) tool_choice: Value,
    pub(super) parallel_tool_calls: bool,
    pub(super) namespaces: HashSet<String>,
}

impl Envelope {
    fn reasoning_item_id(&self) -> String {
        format!("rs_{}", self.id.trim_start_matches("resp_"))
    }

    fn message_item_id(&self) -> String {
        format!("msg_{}", self.id.trim_start_matches("resp_"))
    }

    pub(super) fn reasoning_item(&self, text: &str) -> Value {
        json!({
            "id": self.reasoning_item_id(),
            "type": "reasoning",
            "summary": [],
            "content": [{ "type": "reasoning_text", "text": text }],
        })
    }

    pub(super) fn message_item(&self, text: &str) -> Value {
        json!({
            "id": self.message_item_id(),
            "type": "message",
            "status": "completed",
            "role": "assistant",
            "content": [{ "type": "output_text", "text": text, "annotations": [] }],
        })
    }

    fn function_call_item_id(&self, index: usize) -> String {
        format!("fc_{}_{index}", self.id.trim_start_matches("resp_"))
    }

    pub(super) fn function_call_id(&self, index: usize) -> String {
        format!("call_{}_{index}", self.id.trim_start_matches("resp_"))
    }

    /// Split a served call name into its tool name and namespace.
    ///
    /// Namespaced tools are offered to the model as `group.member` so their
    /// names cannot collide, but the wire format wants the two apart.
    fn split_namespace<'a>(&self, name: &'a str) -> (&'a str, Option<&'a str>) {
        match name.split_once('.') {
            Some((group, member)) if self.namespaces.contains(group) => (member, Some(group)),
            _ => (name, None),
        }
    }

    pub(super) fn function_call_item(
        &self,
        index: usize,
        call: &ParsedToolCall,
        status: &str,
    ) -> Value {
        let (name, namespace) = self.split_namespace(&call.name);
        let mut item = json!({
            "id": self.function_call_item_id(index),
            "type": "function_call",
            "status": status,
            "call_id": self.function_call_id(index),
            "name": name,
            "arguments": if status == "in_progress" {
                String::new()
            } else {
                call.arguments_json()
            },
        });
        if let Some(namespace) = namespace {
            item["namespace"] = Value::String(namespace.to_owned());
        }
        item
    }

    pub(super) fn object(
        &self,
        status: &str,
        incomplete: Value,
        output: Vec<Value>,
        usage: Value,
    ) -> Value {
        json!({
            "id": self.id,
            "object": "response",
            "created_at": self.created,
            "status": status,
            "model": self.model,
            "output": output,
            "parallel_tool_calls": self.parallel_tool_calls,
            "tool_choice": self.tool_choice,
            "tools": self.tools,
            "incomplete_details": incomplete,
            "instructions": Value::Null,
            "store": false,
            "usage": usage,
        })
    }
}

fn usage_of(generation: &Generation) -> Value {
    json!({
        "input_tokens": generation.prompt_tokens(),
        "output_tokens": generation.completion_tokens(),
        "total_tokens": generation.prompt_tokens() + generation.completion_tokens(),
    })
}

pub(crate) async fn create(
    State(state): State<AppState>,
    body: Bytes,
) -> Result<Response, ApiError> {
    let request: ResponsesRequest = parse_body(&body, DIALECT)?;
    if request.previous_response_id.is_some() {
        return Err(ApiError::bad_request(
            DIALECT,
            "`previous_response_id` is not supported: this server does not store responses, \
             so send the whole conversation in `input`",
        ));
    }
    if request.mcp.is_some() {
        return create_agent(state, request).await;
    }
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
    let constraint = super::super::tools::grammar(&conversation.tools, &state.grammar_vocab)
        .map(|grammar| Box::new(llmcuda_grammar::ToolConstraint::new(grammar)));
    let prompt = state.render(&conversation, thinking, DIALECT)?;
    let encoding = state
        .tokenizer
        .encode(prompt, false)
        .map_err(|error| ApiError::bad_request(DIALECT, error.to_string()))?;
    let (prompt, images) = super::super::vision::expand_images(
        state.vision.as_deref(),
        DIALECT,
        encoding.get_ids().to_vec(),
        &conversation.images,
    )?;
    let spec = GenerationSpec {
        prompt,
        images,
        max_tokens: request
            .max_output_tokens
            .unwrap_or(state.default_max_tokens),
        stop: Vec::new(),
        thinking,
        trim_spans: true,
        sampling: resolve_sampling(
            DIALECT,
            state.sampling_defaults,
            request.temperature,
            request.top_p,
            request.top_k,
            request.min_p,
            None,
        )?,
        tool_parser,
        constraint,
    };
    let mut generation = Generation::start(&state, spec, DIALECT)?;
    // Read off the request before `model` is moved out of it.
    let namespaces = request.namespaces();
    let offered_tools = Value::Array(request.tools.clone().unwrap_or_default());
    let envelope = Envelope {
        id: format!("resp_{}", generation.request_id()),
        created: unix_now(),
        model: state.model_name(request.model),
        // Echoed as sent. `tool_choice` defaults to "auto" and
        // `parallel_tool_calls` to true, matching what the API does when the
        // caller omits them — several tool calls in one turn is a shape this
        // server does serve.
        namespaces,
        tools: offered_tools,
        tool_choice: request
            .tool_choice
            .unwrap_or_else(|| Value::String("auto".to_owned())),
        parallel_tool_calls: request.parallel_tool_calls.unwrap_or(true),
    };

    if !request.stream {
        let collected = generation.collect().await?;
        let (status, incomplete) = status_of(&generation.finish());
        let mut output = Vec::with_capacity(2 + collected.tool_calls.len());
        if !collected.reasoning.is_empty() {
            output.push(envelope.reasoning_item(&collected.reasoning));
        }
        if !collected.text.is_empty() || collected.tool_calls.is_empty() {
            output.push(envelope.message_item(&collected.text));
        }
        for (index, call) in collected.tool_calls.iter().enumerate() {
            output.push(envelope.function_call_item(index, call, "completed"));
        }
        return Ok(
            axum::Json(envelope.object(status, incomplete, output, usage_of(&generation)))
                .into_response(),
        );
    }

    let stream = async_stream::stream! {
        // Every event carries a monotonic sequence number so a client can tell
        // a dropped event from a delayed one.
        let sequence = std::cell::Cell::new(0u64);
        macro_rules! emit {
            ($name:expr, $($body:tt)*) => {{
                let mut value = json!($($body)*);
                value["sequence_number"] = json!(sequence.replace(sequence.get() + 1));
                sse_named($name, &value)
            }};
        }

        yield Ok::<_, std::convert::Infallible>(emit!("response.created", {
            "type": "response.created",
            "response": envelope.object("in_progress", Value::Null, vec![], Value::Null),
        }));
        yield Ok(emit!("response.in_progress", {
            "type": "response.in_progress",
            "response": envelope.object("in_progress", Value::Null, vec![], Value::Null),
        }));

        let (mut reasoning, mut text) = (String::new(), String::new());
        let mut calls: Vec<super::super::tools::ParsedToolCall> = Vec::new();
        // Output items open on their first delta, so a response with no
        // reasoning carries no reasoning item.
        let mut output_index = 0usize;
        let mut open: Option<&'static str> = None;

        loop {
            let chunk = match generation.next().await {
                Ok(Some(chunk)) => Some(chunk),
                Ok(None) => None,
                Err(failure) => {
                    yield Ok(emit!("error", failure.payload()));
                    return;
                }
            };
            // A tool call closes whatever item is open and emits a complete
            // item of its own, so it maps to "nothing open" here.
            let kind = match &chunk {
                Some(Chunk::Reasoning(_)) => Some("reasoning"),
                Some(Chunk::Text(_)) => Some("message"),
                Some(Chunk::ToolCall(_)) | None => None,
            };
            if open != kind {
                // Close whatever is open before opening the next item.
                match open {
                    Some("reasoning") => {
                        yield Ok(emit!("response.reasoning_text.done", {
                            "type": "response.reasoning_text.done",
                            "item_id": envelope.reasoning_item_id(),
                            "output_index": output_index,
                            "content_index": 0,
                            "text": reasoning,
                        }));
                        yield Ok(emit!("response.output_item.done", {
                            "type": "response.output_item.done",
                            "output_index": output_index,
                            "item": envelope.reasoning_item(&reasoning),
                        }));
                        output_index += 1;
                    }
                    Some(_) => {
                        yield Ok(emit!("response.output_text.done", {
                            "type": "response.output_text.done",
                            "item_id": envelope.message_item_id(),
                            "output_index": output_index,
                            "content_index": 0,
                            "text": text,
                        }));
                        yield Ok(emit!("response.content_part.done", {
                            "type": "response.content_part.done",
                            "item_id": envelope.message_item_id(),
                            "output_index": output_index,
                            "content_index": 0,
                            "part": { "type": "output_text", "text": text, "annotations": [] },
                        }));
                        yield Ok(emit!("response.output_item.done", {
                            "type": "response.output_item.done",
                            "output_index": output_index,
                            "item": envelope.message_item(&text),
                        }));
                        output_index += 1;
                    }
                    None => {}
                }
                match kind {
                    Some("reasoning") => {
                        yield Ok(emit!("response.output_item.added", {
                            "type": "response.output_item.added",
                            "output_index": output_index,
                            "item": {
                                "id": envelope.reasoning_item_id(),
                                "type": "reasoning",
                                "summary": [],
                                "content": [],
                            },
                        }));
                    }
                    Some(_) => {
                        yield Ok(emit!("response.output_item.added", {
                            "type": "response.output_item.added",
                            "output_index": output_index,
                            "item": {
                                "id": envelope.message_item_id(),
                                "type": "message",
                                "status": "in_progress",
                                "role": "assistant",
                                "content": [],
                            },
                        }));
                        yield Ok(emit!("response.content_part.added", {
                            "type": "response.content_part.added",
                            "item_id": envelope.message_item_id(),
                            "output_index": output_index,
                            "content_index": 0,
                            "part": { "type": "output_text", "text": "", "annotations": [] },
                        }));
                    }
                    None => {}
                }
                open = kind;
            }
            match chunk {
                Some(Chunk::Reasoning(delta)) => {
                    reasoning.push_str(&delta);
                    yield Ok(emit!("response.reasoning_text.delta", {
                        "type": "response.reasoning_text.delta",
                        "item_id": envelope.reasoning_item_id(),
                        "output_index": output_index,
                        "content_index": 0,
                        "delta": delta,
                    }));
                }
                Some(Chunk::Text(delta)) => {
                    text.push_str(&delta);
                    yield Ok(emit!("response.output_text.delta", {
                        "type": "response.output_text.delta",
                        "item_id": envelope.message_item_id(),
                        "output_index": output_index,
                        "content_index": 0,
                        "delta": delta,
                    }));
                }
                Some(Chunk::ToolCall(call)) => {
                    // A call parses only once its block is complete, so its
                    // item streams as one added/delta/done/done group.
                    let index = calls.len();
                    let item_id = envelope.function_call_item_id(index);
                    yield Ok(emit!("response.output_item.added", {
                        "type": "response.output_item.added",
                        "output_index": output_index,
                        "item": envelope.function_call_item(index, &call, "in_progress"),
                    }));
                    yield Ok(emit!("response.function_call_arguments.delta", {
                        "type": "response.function_call_arguments.delta",
                        "item_id": item_id,
                        "output_index": output_index,
                        "delta": call.arguments_json(),
                    }));
                    yield Ok(emit!("response.function_call_arguments.done", {
                        "type": "response.function_call_arguments.done",
                        "item_id": item_id,
                        "output_index": output_index,
                        "arguments": call.arguments_json(),
                    }));
                    yield Ok(emit!("response.output_item.done", {
                        "type": "response.output_item.done",
                        "output_index": output_index,
                        "item": envelope.function_call_item(index, &call, "completed"),
                    }));
                    output_index += 1;
                    calls.push(call);
                }
                None => break,
            }
        }

        let (status, incomplete) = status_of(&generation.finish());
        let mut output = Vec::with_capacity(2 + calls.len());
        if !reasoning.is_empty() {
            output.push(envelope.reasoning_item(&reasoning));
        }
        if !text.is_empty() || calls.is_empty() {
            output.push(envelope.message_item(&text));
        }
        for (index, call) in calls.iter().enumerate() {
            output.push(envelope.function_call_item(index, call, "completed"));
        }
        yield Ok(emit!("response.completed", {
            "type": "response.completed",
            "response": envelope.object(status, incomplete, output, usage_of(&generation)),
        }));
    };
    Ok(Sse::new(stream)
        .keep_alive(KeepAlive::default())
        .into_response())
}
