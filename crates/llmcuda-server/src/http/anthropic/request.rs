//! What a request may hold, and the conversation in it.

use serde::Deserialize;
use serde_json::{Map, Value};

use super::super::AppState;
use super::super::chat::{
    Content, Conversation, ToolResult, Turn, image_misplaced, unsupported_role,
    unsupported_tool_choice,
};
use super::super::error::{ApiError, Dialect};
use super::super::generate::resolve_sampling;
use super::super::options::{self, Offer, warn_format, warn_ignored};
use super::super::tools::OfferedTools;

pub(super) const DIALECT: Dialect = Dialect::Anthropic;

/// Whether the caller asked for extended thinking.
#[derive(Debug, Deserialize)]
struct Thinking {
    #[serde(rename = "type")]
    kind: String,
}

/// What the caller asked of the answer. The two are read apart from the
/// rest, as what this server does of each differs.
#[derive(Debug, Deserialize)]
struct OutputConfig {
    #[serde(default)]
    effort: Option<String>,
    #[serde(default)]
    format: Option<Value>,
}

#[derive(Debug, Deserialize)]
struct Message {
    role: String,
    content: Content,
}

#[derive(Debug, Deserialize)]
pub(super) struct MessagesRequest {
    messages: Vec<Message>,
    /// Every request to `/v1/messages` has it, and one to count its tokens
    /// need not.
    #[serde(default)]
    pub(super) max_tokens: Option<u32>,
    #[serde(default)]
    system: Option<Content>,
    #[serde(default)]
    pub(super) stop_sequences: Option<Vec<String>>,
    #[serde(default)]
    pub(super) stream: Option<bool>,
    #[serde(default)]
    pub(super) model: Option<String>,
    #[serde(default)]
    thinking: Option<Thinking>,
    #[serde(default)]
    output_config: Option<OutputConfig>,
    #[serde(default)]
    tools: Option<Vec<Value>>,
    #[serde(default)]
    tool_choice: Option<Value>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<u32>,
    /// Not Anthropic's field, but llama.cpp-aimed clients send it here too.
    #[serde(default)]
    min_p: Option<f32>,
    /// Every other field, to report the ones that ask for something.
    #[serde(flatten)]
    rest: Map<String, Value>,
}

impl MessagesRequest {
    /// Refuse what this server cannot do as asked, and say what is ignored.
    pub(super) fn check(&self) -> Result<(), ApiError> {
        if let Some(Thinking { kind }) = &self.thinking
            && !matches!(kind.as_str(), "enabled" | "disabled" | "adaptive")
        {
            return Err(ApiError::bad_request(
                DIALECT,
                format!(
                    "`thinking` of type `{kind}` is not supported; send `enabled`, `adaptive` or \
                     `disabled`"
                ),
            ));
        }
        let config = self.output_config.as_ref();
        warn_format(config.and_then(|config| config.format.as_ref()));
        let field = |name: &str| self.rest.get(name);
        warn_ignored(&[
            ("`mcp_servers`", field("mcp_servers")),
            ("`container`", field("container")),
            ("`context_management`", field("context_management")),
        ]);
        Ok(())
    }

    /// Extended thinking follows the server default unless the caller says
    /// otherwise. The shipped default is on, matching the model's own
    /// template.
    pub(super) fn thinking_enabled(&self, default: bool) -> bool {
        self.thinking
            .as_ref()
            .map_or(default, |thinking| thinking.kind != "disabled")
    }

    /// How hard to think, which is for the model's template to know. It does
    /// not say whether to: that is `thinking`'s alone in this API, so a level
    /// that some template closes the reasoning at is not passed on.
    pub(super) fn effort(&self) -> Option<&str> {
        let level = self.output_config.as_ref()?.effort.as_deref();
        level.filter(|level| !options::is_off(level))
    }

    /// Whether the caller's `tool_choice` lets the tools be offered at all.
    ///
    /// Anthropic spells the choice as an object, but a harness pointing an
    /// OpenAI-shaped client at this endpoint sends the bare string — the same
    /// reason `min_p` is accepted here. Reading only an object's `type` would
    /// take a string as `auto`: `"none"` would offer the tools it asked this
    /// server not to offer, and `"required"` would be accepted as a guarantee
    /// nothing here keeps.
    pub(super) fn offer(&self) -> Result<Offer, ApiError> {
        let choice = match self.tool_choice.as_ref() {
            None => return Ok(Offer::All),
            Some(Value::String(choice)) => choice.as_str(),
            Some(choice) => choice.get("type").and_then(Value::as_str).unwrap_or(""),
        };
        match choice {
            "" | "auto" => Ok(Offer::All),
            "none" => Ok(Offer::Nothing),
            choice => Err(unsupported_tool_choice(DIALECT, choice)),
        }
    }

    /// Whether the caller takes one tool call a turn at most.
    pub(super) fn single_call(&self) -> bool {
        let choice = self.tool_choice.as_ref();
        let disabled = choice.and_then(|choice| choice.get("disable_parallel_tool_use"));
        disabled.and_then(Value::as_bool) == Some(true)
    }

    fn tool_definitions(&self) -> Result<OfferedTools, ApiError> {
        OfferedTools::from_anthropic(self.tools.as_deref().unwrap_or_default())
            .map_err(|failure| ApiError::bad_request(DIALECT, failure))
    }

    pub(super) fn sampling(
        &self,
        state: &AppState,
    ) -> Result<llmcuda_engine::SamplingParams, ApiError> {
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

    /// The conversation with the tools that are offered in it.
    pub(super) fn with_tools(&self) -> Result<Conversation, ApiError> {
        let mut conversation = self.conversation()?;
        let offer = self.offer()?;
        if offer != Offer::Nothing {
            conversation.tools = offer.of(self.tool_definitions()?);
        }
        Ok(conversation)
    }

    pub(super) fn conversation(&self) -> Result<Conversation, ApiError> {
        let mut conversation = Conversation {
            system: self
                .system
                .as_ref()
                .map(Content::text)
                .transpose()
                .map_err(|failure| ApiError::bad_request(DIALECT, failure))?,
            turns: Vec::with_capacity(self.messages.len()),
            ..Conversation::default()
        };
        for message in &self.messages {
            let folded = message
                .content
                .fold()
                .map_err(|failure| ApiError::bad_request(DIALECT, failure))?;
            match message.role.as_str() {
                "user" => {
                    if !folded.tool_calls.is_empty() {
                        return Err(ApiError::bad_request(
                            DIALECT,
                            "`tool_use` blocks belong in assistant messages",
                        ));
                    }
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
                    conversation.identify(folded.call_ids);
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
                            call_id: None,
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
