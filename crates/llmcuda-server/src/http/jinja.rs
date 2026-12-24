//! Rendering the prompt with the model's own `tokenizer.chat_template`, the
//! default unless `--no-jinja` is given.
//!
//! # Why there is a choice at all
//!
//! [`Conversation::render`](super::chat::Conversation::render) writes this
//! model's ChatML by hand. That is fast, has no dependencies, and every test
//! in this crate pins its output — but it is a *copy* of the template, and a
//! copy can drift from the original without anything saying so. A GGUF
//! re-quantized against a newer template, or the dense sibling shipping a
//! different one, would be rendered by the wrong rules and look like a dumber
//! model rather than a bug.
//!
//! Rendering the template removes the copy from the loop: the template in the
//! file is evaluated, as llama.cpp does with its own `common/jinja`. It costs
//! a template evaluation per request and depends on the template being one
//! this engine can run.
//!
//! # The Python that Jinja does not have
//!
//! Hugging Face chat templates are written against Python's Jinja, and call
//! Python's own string methods — `startswith`, `endswith`, `split`, `strip`.
//! Jinja proper has none of those, so they are supplied here through
//! minijinja's unknown-method hook ([`python`]). llama.cpp's `common/jinja`
//! implements them too, for the same reason.
//!
//! # What the template is given
//!
//! The same conversation the hand-renderer walks, converted back to the
//! OpenAI message shape the template expects — including two normalizations
//! llama.cpp applies before rendering (`common/chat.cpp`, `workaround::`):
//! tool-call `arguments` are objects rather than JSON strings
//! (`func_args_not_string`), and an assistant turn that only called tools
//! still carries a `content` (`requires_non_null_content`).

mod python;

use std::sync::Arc;

use minijinja::value::Value as JinjaValue;
use minijinja::{Environment, Error, ErrorKind, context};
use serde_json::{Map, Value, json};
use tracing::warn;

use super::chat::{Conversation, Turn};
pub(crate) use python::prompt_json;
use python::{prompt_string, prompt_tojson, python_method};

/// A compiled `tokenizer.chat_template`, ready to render prompts.
pub(crate) struct ChatTemplate {
    env: Environment<'static>,
    /// The template has a `reasoning_effort` level and no `enable_thinking`
    /// switch, so "thinking off" has to be said as an effort.
    effort_is_the_switch: bool,
    /// The template has both: `enable_thinking` and a named
    /// `reasoning_effort` level beside it (`qwen4exp`'s `xhigh`, `high`,
    /// `low`, `off`), which a request may choose.
    takes_effort_levels: bool,
    /// The template names its levels in a table and has no level that turns
    /// thinking off (Muse-Glimmer's `low` through `xhigh`): "thinking off"
    /// is said as its least level, and a request may choose any.
    least_effort: Option<&'static str>,
    /// The template writes a tool result under a header that names the
    /// function (Inkling's `<|message_tool|>NAME`, Muse-Glimmer's
    /// `<|start|>tool NAME`).
    names_tool_results: bool,
    /// The template renders an image from a content part of its own
    /// (Inkling's `<|content_image|>` block), not from markup inside the
    /// message's text.
    image_parts: bool,
}

impl std::fmt::Debug for ChatTemplate {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("ChatTemplate")
    }
}

impl ChatTemplate {
    /// Compile a template source. A source this engine cannot parse fails
    /// here, at startup, rather than on the first request that needs it.
    pub(crate) fn compile(source: String) -> Result<Arc<Self>, String> {
        // Hugging Face's generation tags annotate assistant-token masks.
        // They emit no text; preserve their whitespace controls for prompting.
        // Every whitespace control either side: Muse-Glimmer's template
        // writes `{%- generation %}`.
        let mut source = source;
        for tag in ["generation", "endgeneration"] {
            for open in ["", "-"] {
                for close in ["", "-"] {
                    source = source.replace(
                        &format!("{{%{open} {tag} {close}%}}"),
                        &format!("{{{{{open} '' {close}}}}}"),
                    );
                }
            }
        }
        let least_effort = source
            .contains("reasoning_effort_map = {'low'")
            .then_some("low");
        let effort_is_the_switch = source.contains("reasoning_effort")
            && !source.contains("enable_thinking")
            && least_effort.is_none();
        let takes_effort_levels = source.contains("reasoning_effort")
            && (source.contains("enable_thinking") || least_effort.is_some());
        // Inkling's `<|message_tool|>NAME` and Muse-Glimmer's
        // `<|start|>tool NAME`, which refuses a result it cannot name.
        let names_tool_results =
            source.contains("<|message_tool|>") || source.contains("<|start|>tool ");
        // A template that renders an image part itself: Inkling's block,
        // Muse-Glimmer's `<|patch|>`.
        let image_parts = ["<|content_image|>", "<|patch|>"]
            .iter()
            .any(|token| source.contains(token));
        let mut env = Environment::new();
        env.set_unknown_method_callback(python_method);
        // This is a model prompt, not HTML. Minijinja's built-in emits
        // compact JSON and HTML escapes; llama.cpp's `common/jinja` uses spaces
        // after separators and preserves characters such as '<' in tool schemas.
        env.add_filter("tojson", prompt_tojson);
        env.add_filter("string", prompt_string);
        // The current local time, formatted (llama.cpp `common/jinja/value.cpp`,
        // `strftime_now`). A template that checks `strftime_now is defined`
        // writes the date into its system prompt only when it is.
        env.add_function("strftime_now", |format: String| -> Result<String, Error> {
            use std::fmt::Write;
            let mut text = String::new();
            write!(text, "{}", chrono::Local::now().format(&format)).map_err(|_| {
                Error::new(
                    ErrorKind::InvalidOperation,
                    format!("strftime_now: cannot format `{format}`"),
                )
            })?;
            Ok(text)
        });
        // Templates call this to reject inputs they cannot render — a system
        // message holding an image, say. It has to fail the render, not
        // return a string.
        env.add_function(
            "raise_exception",
            |message: String| -> Result<String, Error> {
                Err(Error::new(ErrorKind::InvalidOperation, message))
            },
        );
        env.add_template_owned("chat", source)
            .map_err(|error| format!("chat template does not parse: {error:#}"))?;
        Ok(Arc::new(Self {
            env,
            effort_is_the_switch,
            takes_effort_levels,
            least_effort,
            names_tool_results,
            image_parts,
        }))
    }

    /// [`Self::render_at`] with no reasoning effort named.
    #[cfg(test)]
    pub(crate) fn render(
        &self,
        conversation: &Conversation,
        thinking: bool,
    ) -> Result<String, String> {
        self.render_at(conversation, thinking, None)
    }

    /// [`Self::render_at`], at the template's own default when it refuses
    /// the level and renders without one: the prompt, and whether the level
    /// was refused. OpenAI's clients send levels of OpenAI's (`medium`,
    /// `minimal`) to whatever model is behind the endpoint, and a request
    /// that rendered before this server read the field still does.
    pub(crate) fn render_at_or_default(
        &self,
        conversation: &Conversation,
        thinking: bool,
        effort: Option<&str>,
    ) -> Result<(String, bool), String> {
        match self.render_at(conversation, thinking, effort) {
            Ok(prompt) => Ok((prompt, false)),
            Err(failure) if effort.is_some() => self
                .render_at(conversation, thinking, None)
                .map(|prompt| (prompt, true))
                .map_err(|_| failure),
            Err(failure) => Err(failure),
        }
    }

    /// Render a conversation, ending with the assistant's generation prompt,
    /// at a reasoning effort the request chose.
    ///
    /// `thinking` is the template's own `enable_thinking`, which is what
    /// decides whether the `<think>` block is left open for the model or
    /// handed back already closed.
    ///
    /// `effort` reaches the template only while it is thinking and only
    /// where the template has named levels beside `enable_thinking`; which
    /// names it knows is the template's to say, and one it does not know
    /// fails the render with the template's own message. A template whose
    /// effort is a number that is also its switch (Inkling's) keeps its
    /// default, and one with no levels ignores the request's.
    pub(crate) fn render_at(
        &self,
        conversation: &Conversation,
        thinking: bool,
        effort: Option<&str>,
    ) -> Result<String, String> {
        // A system turn that is not one of the leading ones is dropped by
        // this family of templates — their message loop skips every
        // `system`/`developer` past the first two. llama.cpp inherits that
        // silently, because it renders what the template says; the loss is
        // said out loud here instead, because the caller wrote something that
        // is not going to reach the model.
        if conversation
            .turns
            .iter()
            .any(|turn| matches!(turn, Turn::System(_)))
        {
            warn!(
                "a system message after the start of the conversation is dropped by this \
                 model's own chat template; --no-jinja renders it"
            );
        }
        let messages = messages(conversation, self.names_tool_results, self.image_parts);
        let tools: Vec<&Value> = conversation
            .tools
            .iter()
            .map(|tool| &tool.wrapper)
            .collect();
        let template = self
            .env
            .get_template("chat")
            .expect("the template was added at construction");
        template
            .render(context! {
                messages => JinjaValue::from_serialize(&messages),
                // An empty list would still take the template's `# Tools`
                // branch on some templates; absent is what "no tools" means.
                tools => (!tools.is_empty()).then(|| JinjaValue::from_serialize(&tools)),
                add_generation_prompt => true,
                enable_thinking => thinking,
                // Inkling's template has no switch, only an effort level
                // (0.9 when undefined); zero is its "no thinking". It is
                // left undefined otherwise: a template with string levels
                // (K2's) takes a present `none` for a level and fails.
                ..if self.effort_is_the_switch && !thinking {
                    context! { reasoning_effort => 0.0 }
                } else if let Some(least) = self.least_effort.filter(|_| !thinking) {
                    context! { reasoning_effort => least }
                } else if let Some(level) = effort.filter(|_| thinking && self.takes_effort_levels)
                {
                    context! { reasoning_effort => level }
                } else {
                    context! {}
                }
            })
            .map_err(|error| format!("chat template failed to render: {error:#}"))
    }
}

/// A user or tool message's content for the template: its text, or - for a
/// template that renders images from content parts - the text cut at each
/// image or video into a list of text, image and video parts, in order.
/// The request's images and videos were folded into the text as
/// [`super::vision::IMAGE_MARKER`]s and [`super::video::VIDEO_MARKER`]s,
/// one each.
fn content_of(text: &str, image_parts: bool) -> Value {
    use super::video::VIDEO_MARKER;
    use super::vision::IMAGE_MARKER;
    if !image_parts || !(text.contains(IMAGE_MARKER) || text.contains(VIDEO_MARKER)) {
        return json!(text.trim());
    }
    let mut parts = Vec::new();
    let mut rest = text;
    loop {
        let next = [(IMAGE_MARKER, "image"), (VIDEO_MARKER, "video")]
            .into_iter()
            .filter_map(|(marker, kind)| rest.find(marker).map(|at| (at, marker, kind)))
            .min_by_key(|&(at, ..)| at);
        let piece = next.map_or(rest, |(at, ..)| &rest[..at]);
        if !piece.trim().is_empty() {
            parts.push(json!({ "type": "text", "text": piece.trim() }));
        }
        let Some((at, marker, kind)) = next else {
            break;
        };
        parts.push(json!({ "type": kind }));
        rest = &rest[at + marker.len()..];
    }
    Value::Array(parts)
}

/// The conversation as the OpenAI message list a chat template expects.
///
/// `name_results` puts on each tool result the name of the call it
/// answers, by position in the assistant turn before it: a template whose
/// tool message header carries the function's name reads it from there.
fn messages(conversation: &Conversation, name_results: bool, image_parts: bool) -> Vec<Value> {
    let mut called: Vec<&str> = Vec::new();
    let mut messages = Vec::new();
    if let Some(system) = conversation
        .system
        .as_deref()
        .map(str::trim)
        .filter(|system| !system.is_empty())
    {
        messages.push(json!({ "role": "system", "content": system }));
    }
    for turn in &conversation.turns {
        match turn {
            Turn::User(content) => {
                messages
                    .push(json!({ "role": "user", "content": content_of(content, image_parts) }));
            }
            Turn::System(content) => {
                messages.push(json!({ "role": "system", "content": content.trim() }));
            }
            Turn::Assistant {
                reasoning,
                content,
                tool_calls,
            } => {
                let mut message = Map::new();
                message.insert("role".to_owned(), json!("assistant"));
                // Never null: a template that concatenates `content` would
                // fail on one. llama.cpp's `requires_non_null_content`.
                message.insert("content".to_owned(), json!(content.trim()));
                if !reasoning.trim().is_empty() {
                    message.insert("reasoning_content".to_owned(), json!(reasoning.trim()));
                }
                called = tool_calls.iter().map(|call| call.name.as_str()).collect();
                if !tool_calls.is_empty() {
                    // Arguments as an object, not as the JSON string the wire
                    // carries: the template tests `is mapping` and would
                    // silently render no parameters at all for a string.
                    // llama.cpp's `func_args_not_string`.
                    message.insert(
                        "tool_calls".to_owned(),
                        Value::Array(
                            tool_calls
                                .iter()
                                .map(|call| {
                                    json!({
                                        "type": "function",
                                        "function": {
                                            "name": call.name,
                                            "arguments": Value::Object(call.arguments.clone()),
                                        },
                                    })
                                })
                                .collect(),
                        ),
                    );
                }
                messages.push(Value::Object(message));
            }
            Turn::ToolResults(results) => {
                for (index, result) in results.iter().enumerate() {
                    let mut message = Map::new();
                    message.insert("role".to_owned(), json!("tool"));
                    if let (true, Some(name)) = (name_results, called.get(index)) {
                        message.insert("name".to_owned(), json!(name));
                    }
                    message.insert("content".to_owned(), content_of(result, image_parts));
                    messages.push(Value::Object(message));
                }
            }
        }
    }
    messages
}

#[cfg(test)]
mod tests;
