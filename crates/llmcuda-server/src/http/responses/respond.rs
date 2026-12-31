//! One response, whole or streamed.

use std::collections::HashSet;

use axum::body::Bytes;
use axum::extract::State;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use serde_json::{Map, Value, json};

use super::super::error::{ApiError, parse_body};
use super::super::generate::{Finish, Generation, GenerationSpec, resolve_sampling};
use super::super::options::{Offer, decimal};
use super::super::tools::ParsedToolCall;
use super::super::{AppState, sse_named, unix_now, vision};
use super::agent::create_agent;
use super::items::{self, Items};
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
    /// What the ids of the response and its items are made of.
    pub(super) key: String,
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
    /// The other members that say what the response was made with.
    pub(super) settings: Map<String, Value>,
}

/// What `request` is answered with, for the response to say. Where a request
/// asked for what this server does not do, this is what it did.
pub(super) fn settings(state: &AppState, request: &ResponsesRequest) -> Map<String, Value> {
    let defaults = state.sampling_defaults;
    let effort = request.reasoning.as_ref().and_then(|r| r.effort.clone());
    let metadata = request.rest.get("metadata").filter(|m| m.is_object());
    let settings = json!({
        "instructions": request.instructions.as_ref().or(request.system.as_ref()),
        "max_output_tokens": request.max_output_tokens,
        "metadata": metadata.cloned().unwrap_or_else(|| json!({})),
        "previous_response_id": Value::Null,
        "background": false,
        "reasoning": { "effort": effort, "summary": Value::Null },
        "temperature": decimal(request.temperature.unwrap_or(defaults.temperature)),
        "top_p": decimal(request.top_p.unwrap_or(defaults.top_p)),
        "text": { "format": { "type": "text" } },
        "truncation": "disabled",
    });
    match settings {
        Value::Object(settings) => settings,
        _ => unreachable!("it is written as an object"),
    }
}

impl Envelope {
    /// The id of the reasoning item or message at `index` of the output.
    pub(super) fn item_id(&self, reasoning: bool, index: usize) -> String {
        let kind = if reasoning { "rs" } else { "msg" };
        format!("{kind}_{}_{index}", self.key)
    }

    pub(super) fn reasoning_item(&self, index: usize, text: &str, status: &str) -> Value {
        json!({
            "id": self.item_id(true, index),
            "type": "reasoning",
            "status": status,
            "summary": [],
            "content": [items::reasoning(text)],
        })
    }

    pub(super) fn message_item(&self, index: usize, text: &str, status: &str) -> Value {
        json!({
            "id": self.item_id(false, index),
            "type": "message",
            "status": status,
            "role": "assistant",
            "content": [items::message(text)],
        })
    }

    pub(super) fn function_call_item_id(&self, index: usize) -> String {
        format!("fc_{}_{index}", self.key)
    }

    pub(super) fn function_call_id(&self, index: usize) -> String {
        format!("call_{}_{index}", self.key)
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
        let mut object = json!({
            "id": format!("resp_{}", self.key),
            "object": "response",
            "created_at": self.created,
            "status": status,
            "error": Value::Null,
            "incomplete_details": incomplete,
            "model": self.model,
            "output": output,
            "parallel_tool_calls": self.parallel_tool_calls,
            "tool_choice": self.tool_choice,
            "tools": self.tools,
            "store": false,
            "usage": usage,
        });
        if status == "completed" {
            object["completed_at"] = json!(unix_now());
        }
        for (name, value) in &self.settings {
            object[name.as_str()] = value.clone();
        }
        object
    }

    /// The events a stream ends with when what it was streaming failed.
    ///
    /// The first has the failure twice, as the SDKs' type for it is flat and
    /// what the API sends is not. Clients that wait for a terminal event of
    /// the response, as Codex does, act on the second.
    /// `output` is the items that were finished before it did.
    pub(super) fn failure(&self, failure: &ApiError, output: Vec<Value>) -> [Value; 2] {
        let (code, message) = (failure.code(), failure.message());
        let mut response = self.object("failed", Value::Null, output, Value::Null);
        response["error"] = json!({ "code": code, "message": message });
        [
            json!({
                "type": "error",
                "code": code,
                "message": message,
                "param": Value::Null,
                "error": {
                    "type": failure.kind(),
                    "code": code,
                    "message": message,
                    "param": Value::Null,
                },
            }),
            json!({ "type": "response.failed", "response": response }),
        ]
    }
}

/// Numbers the events of a stream, so a client can tell a dropped one from a
/// delayed one, and names each by its `type`.
#[derive(Default)]
pub(super) struct Sequence(u64);

impl Sequence {
    pub(super) fn event(&mut self, mut value: Value) -> Event {
        value["sequence_number"] = json!(self.0);
        self.0 += 1;
        let name = value["type"].as_str().expect("an event has its type");
        sse_named(name, &value)
    }
}

/// A response's usage: tokens read and written, and the parts of each that
/// were computed for an earlier request and that were reasoning.
pub(super) fn usage(input: usize, cached: usize, output: usize, reasoning: usize) -> Value {
    json!({
        "input_tokens": input,
        "input_tokens_details": { "cached_tokens": cached },
        "output_tokens": output,
        "output_tokens_details": { "reasoning_tokens": reasoning },
        "total_tokens": input + output,
    })
}

fn usage_of(generation: &Generation) -> Value {
    usage(
        generation.prompt_tokens(),
        generation.cached_tokens(),
        generation.completion_tokens(),
        generation.reasoning_tokens(),
    )
}

pub(crate) async fn create(
    State(state): State<AppState>,
    body: Bytes,
) -> Result<Response, ApiError> {
    let request: ResponsesRequest = parse_body(body, DIALECT)?;
    request.check()?;
    if request.mcp.is_some() {
        return create_agent(state, request).await;
    }
    let (thinking, effort) = request.reasoning(state.default_reasoning);
    let mut conversation = request.conversation()?;
    state.bring_media(&mut conversation.images, DIALECT).await?;
    let offer = request.offer()?;
    if offer != Offer::Nothing {
        conversation.tools = offer.of(request.tool_definitions()?);
    }
    let (tool_parser, constraint) = state.tool_calls(&conversation.tools, thinking);
    let prompt = state.render_at(&conversation, thinking, effort.as_deref(), DIALECT)?;
    let prompt = state
        .prompts
        .encode(&prompt)
        .map_err(|error| ApiError::bad_request(DIALECT, error.to_string()))?;
    let (vision, images) = (state.vision.clone(), conversation.images);
    let (prompt, images) = vision::expand(vision, DIALECT, prompt, images).await?;
    // `parallel_tool_calls` is true where the caller omits it, as it is in
    // the API: several calls in one turn is a shape this server does serve.
    let parallel = request.parallel_tool_calls.unwrap_or(true);
    let spec = GenerationSpec {
        prompt,
        images,
        max_tokens: request.max_output_tokens.or(state.default_max_tokens),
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
        single_call: !parallel,
        raw: false,
    };
    let mut generation = Generation::start(&state, spec, DIALECT)?;
    let envelope = Envelope {
        key: generation.key().to_owned(),
        created: unix_now(),
        namespaces: request.namespaces(),
        settings: settings(&state, &request),
        tools: Value::Array(request.tools.unwrap_or_default()),
        tool_choice: request
            .tool_choice
            .unwrap_or_else(|| Value::String("auto".to_owned())),
        parallel_tool_calls: parallel,
        model: state.model_name(request.model),
    };
    let mut items = Items::default();

    if request.stream != Some(true) {
        while let Some(chunk) = generation.next().await? {
            items.push(&envelope, chunk);
        }
        let finish = generation.finish();
        items.finish(&envelope, finish == Finish::Length);
        let (status, incomplete) = status_of(&finish);
        let (output, usage) = (items.into_output(), usage_of(&generation));
        return Ok(axum::Json(envelope.object(status, incomplete, output, usage)).into_response());
    }

    let stream = async_stream::stream! {
        let mut sequence = Sequence::default();
        for name in ["response.created", "response.in_progress"] {
            let response = envelope.object("in_progress", Value::Null, vec![], Value::Null);
            let event = sequence.event(json!({ "type": name, "response": response }));
            yield Ok::<_, std::convert::Infallible>(event);
        }
        loop {
            match generation.next().await {
                Ok(Some(chunk)) => {
                    for event in items.push(&envelope, chunk) {
                        yield Ok(sequence.event(event));
                    }
                }
                Ok(None) => break,
                Err(failure) => {
                    for event in envelope.failure(&failure, items.into_output()) {
                        yield Ok(sequence.event(event));
                    }
                    return;
                }
            }
        }
        let finish = generation.finish();
        for event in items.finish(&envelope, finish == Finish::Length) {
            yield Ok(sequence.event(event));
        }
        // The event is named by how the response ended: a client takes a
        // completed one for the whole answer.
        let (status, incomplete) = status_of(&finish);
        let (output, usage) = (items.into_output(), usage_of(&generation));
        yield Ok(sequence.event(json!({
            "type": format!("response.{status}"),
            "response": envelope.object(status, incomplete, output, usage),
        })));
    };
    Ok(Sse::new(stream)
        .keep_alive(KeepAlive::default())
        .into_response())
}
