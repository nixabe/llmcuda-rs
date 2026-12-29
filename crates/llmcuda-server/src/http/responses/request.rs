//! What a request may hold, and the conversation in it.

use std::collections::HashSet;

use serde::Deserialize;
use serde_json::{Map, Value};
use tracing::warn;

use super::super::chat::{
    Content, Conversation, ToolResult, Turn, image_misplaced, is_content_blocks, unsupported_role,
};
use super::super::error::{ApiError, Dialect};
use super::super::options::{self, Offer, refuse, warn_format, warn_ignored};
use super::super::tools::{OfferedTools, ParsedToolCall};

pub(super) const DIALECT: Dialect = Dialect::OpenAi;

/// One entry of a structured `input` list: a `message`, or a replayed
/// `function_call` / `function_call_output` pair.
#[derive(Debug, Deserialize)]
pub(super) struct InputItem {
    #[serde(default, rename = "type")]
    kind: Option<String>,
    #[serde(default)]
    role: Option<String>,
    #[serde(default)]
    pub(super) content: Option<Content>,
    #[serde(default)]
    pub(super) name: Option<String>,
    #[serde(default)]
    namespace: Option<String>,
    #[serde(default)]
    pub(super) arguments: Option<String>,
    /// The text a `custom_tool_call` gave its tool.
    #[serde(default)]
    input: Option<Value>,
    /// The call a `function_call` is, or a `function_call_output` answers.
    #[serde(default)]
    call_id: Option<String>,
    #[serde(default)]
    pub(super) output: Option<Value>,
    /// A `reasoning` item's summary parts, which is where some producers put
    /// the text instead of in `content`.
    #[serde(default)]
    summary: Option<Content>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub(super) enum Input {
    Text(String),
    Items(Vec<InputItem>),
}

#[derive(Debug, Deserialize)]
pub(super) struct ReasoningOptions {
    /// `"none"` and `"minimal"` are the Responses API's way of asking the
    /// model not to think. A level is a word, or a number for a client that
    /// counts them.
    #[serde(default)]
    pub(super) effort: Option<Value>,
}

#[derive(Debug, Deserialize)]
pub(super) struct ResponsesRequest {
    #[serde(default)]
    pub(super) mcp: Option<llmcuda_server::agent::Options>,
    input: Input,
    #[serde(default)]
    pub(super) instructions: Option<String>,
    #[serde(default)]
    pub(super) system: Option<String>,
    #[serde(default)]
    pub(super) max_output_tokens: Option<u32>,
    #[serde(default)]
    pub(super) stream: Option<bool>,
    #[serde(default)]
    pub(super) model: Option<String>,
    #[serde(default)]
    pub(super) reasoning: Option<ReasoningOptions>,
    #[serde(default)]
    pub(super) tools: Option<Vec<Value>>,
    #[serde(default)]
    pub(super) tool_choice: Option<Value>,
    #[serde(default)]
    pub(super) parallel_tool_calls: Option<bool>,
    #[serde(default)]
    pub(super) previous_response_id: Option<String>,
    #[serde(default)]
    pub(super) temperature: Option<f32>,
    #[serde(default)]
    pub(super) top_p: Option<f32>,
    /// Not OpenAI's field, but llama.cpp-aimed clients send it here too.
    #[serde(default)]
    pub(super) min_p: Option<f32>,
    #[serde(default)]
    pub(super) top_k: Option<u32>,
    /// Every other field, to refuse, report or give back the ones that ask
    /// for something.
    #[serde(flatten)]
    pub(super) rest: Map<String, Value>,
}

impl ResponsesRequest {
    /// Refuse what would be answered with something else, and say what is
    /// ignored.
    pub(super) fn check(&self) -> Result<(), ApiError> {
        let field = |name: &str| self.rest.get(name);
        let previous = self.previous_response_id.clone().map(Value::String);
        let includes = field("include").and_then(Value::as_array);
        let logprobs = includes.and_then(|parts| {
            let named = |part: &&Value| *part == "message.output_text.logprobs";
            parts.iter().find(named)
        });
        let no_logprobs = "this server does not report the probabilities of tokens";
        refuse(
            DIALECT,
            &[
                (
                    "previous_response_id",
                    previous.as_ref(),
                    "this server does not store responses, so send the whole conversation in \
                     `input`",
                ),
                (
                    "conversation",
                    field("conversation"),
                    "this server does not store conversations, so send the whole of it in `input`",
                ),
                (
                    "prompt",
                    field("prompt"),
                    "this server stores no prompts, so send the text in `instructions` or `input`",
                ),
                (
                    "background",
                    field("background"),
                    "a response is not stored, so it could not be fetched later",
                ),
                ("top_logprobs", field("top_logprobs"), no_logprobs),
                ("include", logprobs, no_logprobs),
            ],
        )?;
        warn_format(field("text").and_then(|text| text.get("format")));
        let truncation = field("truncation").filter(|how| *how == "auto");
        warn_ignored(&[
            ("`truncation: auto`", truncation),
            ("`store`", field("store")),
        ]);
        Ok(())
    }

    /// Which of the tools the caller's `tool_choice` lets be offered.
    pub(super) fn offer(&self) -> Result<Offer, ApiError> {
        Offer::of_openai(self.tool_choice.as_ref())
    }

    pub(super) fn tool_definitions(&self) -> Result<OfferedTools, ApiError> {
        OfferedTools::from_responses(self.tools.as_deref().unwrap_or_default())
            .map_err(|failure| ApiError::bad_request(DIALECT, failure))
    }

    /// The names of the `namespace` groups the caller offered.
    ///
    /// Kept so a served call can be split back into name and namespace; the
    /// wire format carries them as separate fields.
    pub(super) fn namespaces(&self) -> HashSet<String> {
        self.tools
            .as_deref()
            .unwrap_or_default()
            .iter()
            .filter(|tool| tool.get("type").and_then(Value::as_str) == Some("namespace"))
            .filter_map(|tool| tool.get("name").and_then(Value::as_str))
            .map(str::to_owned)
            .collect()
    }

    /// Whether to think, and at what effort.
    pub(super) fn reasoning(&self, default: bool) -> (bool, Option<String>) {
        let effort = self.reasoning.as_ref().and_then(|r| r.effort.as_ref());
        let effort = effort.and_then(|effort| match effort {
            Value::String(level) => Some(level.clone()),
            Value::Number(level) => Some(level.to_string()),
            _ => None,
        });
        options::reasoning(None, effort, default)
    }

    pub(super) fn conversation(&self) -> Result<Conversation, ApiError> {
        let mut conversation = Conversation {
            system: self.instructions.clone().or_else(|| self.system.clone()),
            ..Conversation::default()
        };
        match &self.input {
            Input::Text(text) => conversation.turns.push(Turn::User(text.clone())),
            Input::Items(items) => {
                for item in items {
                    match item.kind.as_deref() {
                        None | Some("message") => {}
                        // A call this server made on a previous turn, being
                        // replayed. It belongs to the assistant turn before
                        // it, which is also where the template renders it.
                        Some(kind @ ("function_call" | "custom_tool_call")) => {
                            let name = item
                                .name
                                .clone()
                                .filter(|name| !name.is_empty())
                                .ok_or_else(|| {
                                    ApiError::bad_request(
                                        DIALECT,
                                        format!("a `{kind}` item needs a `name`"),
                                    )
                                })?;
                            let name = match item.namespace.as_deref() {
                                Some("") => {
                                    return Err(ApiError::bad_request(
                                        DIALECT,
                                        "a tool namespace must not be empty",
                                    ));
                                }
                                Some(namespace) => format!("{namespace}.{name}"),
                                None => name,
                            };
                            let arguments = match item.arguments.as_deref() {
                                // Free text, under the one name such a tool's
                                // input has.
                                _ if kind == "custom_tool_call" => Map::from_iter([(
                                    "input".to_owned(),
                                    item.input.clone().unwrap_or_default(),
                                )]),
                                None | Some("") => serde_json::Map::new(),
                                Some(text) => serde_json::from_str::<Value>(text)
                                    .ok()
                                    .and_then(|parsed| parsed.as_object().cloned())
                                    .ok_or_else(|| {
                                        ApiError::bad_request(
                                            DIALECT,
                                            format!(
                                                "function_call `{name}` has `arguments` that \
                                                 are not a JSON object"
                                            ),
                                        )
                                    })?,
                            };
                            let call = ParsedToolCall { name, arguments };
                            if let Some(Turn::Assistant { tool_calls, .. }) =
                                conversation.turns.last_mut()
                            {
                                tool_calls.push(call);
                            } else {
                                conversation.turns.push(Turn::Assistant {
                                    reasoning: String::new(),
                                    content: String::new(),
                                    tool_calls: vec![call],
                                });
                            }
                            conversation.identify([item.call_id.clone()]);
                            continue;
                        }
                        // The caller ran a `custom` tool as it does a function.
                        Some("function_call_output" | "custom_tool_call_output") => {
                            // `output` is free-form JSON, and anything that
                            // is not content reaches the model as its JSON
                            // spelling — but the API also lets it be a list
                            // of content parts, which is how a tool returns
                            // an image.
                            let result = match &item.output {
                                None => ToolResult::default(),
                                Some(Value::String(text)) => ToolResult::text(text.clone()),
                                Some(Value::Array(blocks)) if is_content_blocks(blocks) => {
                                    Content::fold_blocks(blocks).map_err(|failure| {
                                        ApiError::bad_request(DIALECT, failure)
                                    })?
                                }
                                Some(other) => ToolResult::text(
                                    serde_json::to_string(other).expect("JSON values serialize"),
                                ),
                            };
                            conversation.push_tool_result(result.answering(item.call_id.clone()));
                            continue;
                        }
                        // The model's own prior thinking, handed back. This is
                        // how a reasoning conversation is continued, and
                        // refusing it would break every agentic loop that
                        // replays what this server just emitted. It is folded
                        // into the assistant turn rather than dropped, because
                        // `Conversation::render` replays the reasoning that
                        // came after the caller's last question — which is
                        // exactly a tool-calling loop's, and is the chain the
                        // model needs to keep across the call.
                        Some("reasoning") => {
                            let mut thinking = String::new();
                            for part in [item.content.as_ref(), item.summary.as_ref()]
                                .into_iter()
                                .flatten()
                            {
                                let folded = part
                                    .fold()
                                    .map_err(|failure| ApiError::bad_request(DIALECT, failure))?;
                                for piece in [folded.thinking, folded.text] {
                                    if !piece.is_empty() {
                                        if !thinking.is_empty() {
                                            thinking.push('\n');
                                        }
                                        thinking.push_str(&piece);
                                    }
                                }
                            }
                            if thinking.is_empty() {
                                warn!(
                                    "a `reasoning` item has no text: the model does not get back \
                                     what is only in `encrypted_content`"
                                );
                            } else {
                                match conversation.turns.last_mut() {
                                    Some(Turn::Assistant { reasoning, .. })
                                        if reasoning.is_empty() =>
                                    {
                                        *reasoning = thinking;
                                    }
                                    _ => conversation.turns.push(Turn::Assistant {
                                        reasoning: thinking,
                                        content: String::new(),
                                        tool_calls: Vec::new(),
                                    }),
                                }
                            }
                            continue;
                        }
                        // Traces of work a provider did on the model's behalf.
                        // This server runs none of it, and cannot replay a
                        // result it never produced — but the turns around them
                        // are still a conversation, so they are skipped rather
                        // than made fatal.
                        Some(kind)
                            if kind.ends_with("_call")
                                || kind.ends_with("_call_output")
                                || kind.starts_with("mcp_") =>
                        {
                            warn!("skipping input item of type `{kind}`: nothing here executed it");
                            continue;
                        }
                        // What clients of a server that stores responses send
                        // for what it has.
                        Some("item_reference") => {
                            return Err(ApiError::bad_request(
                                DIALECT,
                                "`item_reference` items are not supported: this server does not \
                                 store responses, so send the items themselves (clients do with \
                                 `store: false`)",
                            ));
                        }
                        Some(kind) => {
                            return Err(ApiError::bad_request(
                                DIALECT,
                                format!(
                                    "input items of type `{kind}` are not supported; send \
                                     `message`, `reasoning`, `function_call`, or \
                                     `function_call_output` items"
                                ),
                            ));
                        }
                    }
                    let folded = item
                        .content
                        .as_ref()
                        .map(Content::fold)
                        .transpose()
                        .map_err(|failure| ApiError::bad_request(DIALECT, failure))?
                        .unwrap_or_default();
                    for result in folded.tool_results {
                        conversation.push_tool_result(result);
                    }
                    if !folded.images.is_empty() && item.role.as_deref() != Some("user") {
                        return Err(ApiError::bad_request(DIALECT, image_misplaced()));
                    }
                    let (text, thinking) = (folded.text, folded.thinking);
                    match item.role.as_deref() {
                        Some("system" | "developer") => {
                            if conversation.turns.is_empty() {
                                let system = conversation.system.get_or_insert_with(String::new);
                                if !system.is_empty() {
                                    system.push('\n');
                                }
                                system.push_str(&text);
                            } else {
                                conversation.turns.push(Turn::System(text));
                            }
                        }
                        Some("user") => {
                            conversation.images.extend(folded.images);
                            if !text.is_empty() {
                                conversation.turns.push(Turn::User(text));
                            }
                        }
                        Some("assistant") => {
                            if let Some(Turn::Assistant {
                                reasoning,
                                content,
                                tool_calls,
                            }) = conversation.turns.last_mut()
                            {
                                if reasoning.is_empty() {
                                    *reasoning = thinking;
                                }
                                if !text.is_empty() {
                                    if !content.is_empty() {
                                        content.push('\n');
                                    }
                                    content.push_str(&text);
                                }
                                tool_calls.extend(folded.tool_calls);
                            } else {
                                conversation.turns.push(Turn::Assistant {
                                    reasoning: thinking,
                                    content: text,
                                    tool_calls: folded.tool_calls,
                                });
                            }
                            conversation.identify(folded.call_ids);
                        }
                        Some(role) => return Err(unsupported_role(DIALECT, role)),
                        None => {
                            return Err(ApiError::bad_request(
                                DIALECT,
                                "every input item needs a `role`",
                            ));
                        }
                    }
                }
            }
        }
        if conversation.turns.is_empty() {
            return Err(ApiError::bad_request(
                DIALECT,
                "`input` must contain at least one user or assistant item",
            ));
        }
        Ok(conversation)
    }
}
