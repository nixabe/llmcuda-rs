//! The conversation in a chat completion's messages.

use serde::Deserialize;
use serde_json::{Map, Value};

use super::super::chat::{
    Content, Conversation, ToolResult, Turn, image_misplaced, unsupported_role,
};
use super::super::error::ApiError;
use super::super::tools::ParsedToolCall;
use super::DIALECT;

#[derive(Debug, Default, Deserialize)]
pub(super) struct ChatMessage {
    pub(super) role: String,
    #[serde(default)]
    pub(super) content: Option<Content>,
    /// Reasoning replayed from a previous turn, as this server emits it.
    #[serde(default)]
    pub(super) reasoning_content: Option<String>,
    /// The same under vLLM's and OpenRouter's name for it. Not an alias of
    /// the other: some clients send both.
    #[serde(default)]
    pub(super) reasoning: Option<Value>,
    /// What the assistant said in place of content.
    #[serde(default)]
    pub(super) refusal: Option<String>,
    /// Calls replayed from a previous assistant turn.
    #[serde(default)]
    pub(super) tool_calls: Option<Vec<Value>>,
    /// The call of a turn from before `tools`. A `function` message answers
    /// it.
    #[serde(default)]
    pub(super) function_call: Option<Value>,
    /// The call a `tool` message answers.
    #[serde(default)]
    pub(super) tool_call_id: Option<String>,
}

/// Fold a replayed `tool_calls` array back into parsed calls for the
/// template. OpenAI carries `arguments` as a JSON-encoded string.
pub(super) fn replayed_tool_calls(
    raw: Option<Vec<Value>>,
) -> Result<Vec<ParsedToolCall>, ApiError> {
    let mut calls = Vec::new();
    for value in raw.unwrap_or_default() {
        // A call of a `custom` tool: free text, under the one name such a
        // tool's input has.
        if let Some(custom) = value.get("custom") {
            let name = custom.get("name").and_then(Value::as_str);
            let name = name.filter(|name| !name.is_empty()).ok_or_else(|| {
                ApiError::bad_request(DIALECT, "every replayed custom tool call needs a `name`")
            })?;
            let input = custom.get("input").cloned().unwrap_or_default();
            calls.push(ParsedToolCall {
                name: name.to_owned(),
                arguments: Map::from_iter([("input".to_owned(), input)]),
            });
            continue;
        }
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

/// Fold OpenAI chat messages into a conversation.
pub(super) fn conversation(messages: Vec<ChatMessage>) -> Result<Conversation, ApiError> {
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
        if !folded.images.is_empty()
            && !matches!(message.role.as_str(), "user" | "tool" | "function")
        {
            return Err(ApiError::bad_request(DIALECT, image_misplaced()));
        }
        let (mut text, thinking) = (folded.text, folded.thinking);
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
                let mut ids: Vec<_> = ids.chain(folded.call_ids).collect();
                let mut tool_calls = replayed_tool_calls(message.tool_calls)?;
                tool_calls.extend(folded.tool_calls);
                // The one call of a turn before `tools`, which had no id.
                if let Some(call) = message.function_call.filter(|call| !call.is_null()) {
                    tool_calls.extend(replayed_tool_calls(Some(vec![call]))?);
                    ids.push(None);
                }
                if text.is_empty() {
                    text = message.refusal.unwrap_or_default();
                }
                let replayed = message.reasoning.as_ref().and_then(Value::as_str);
                let reasoning = message
                    .reasoning_content
                    .or_else(|| replayed.map(str::to_owned));
                conversation.turns.push(Turn::Assistant {
                    reasoning: reasoning.unwrap_or(thinking),
                    content: text,
                    tool_calls,
                });
                conversation.identify(ids);
            }
            "tool" | "function" => conversation.push_tool_result(ToolResult {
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
