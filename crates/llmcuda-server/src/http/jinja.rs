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

use llmcuda_grammar::{ArgTags, CallSyntax};

use super::chat::{Conversation, Turn};
use super::tools::ParsedToolCall;
pub(crate) use python::prompt_json;
use python::{prompt_string, prompt_tojson, python_method};

/// A compiled `tokenizer.chat_template`, ready to render prompts.
pub(crate) struct ChatTemplate {
    env: Environment<'static>,
    /// The template has a `reasoning_effort` level and no `enable_thinking`
    /// switch, so "thinking off" has to be said as an effort: this one.
    /// Inkling's is the number zero, `hy_v4`'s the name [`NO_THINK`].
    effort_off: Option<JinjaValue>,
    /// The template has named `reasoning_effort` levels a request may choose
    /// between, beside an `enable_thinking` (`qwen4exp`'s `xhigh`, `high`,
    /// `low`, `off`) or a level that is none.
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
    /// The markup the template writes a tool call in, which the output is
    /// constrained to and parsed by.
    call_syntax: Arc<CallSyntax>,
    /// It writes none: what a request says of tools never reaches the model.
    drops_calls: bool,
}

/// The effort level that is no thinking, in a template that names one.
pub(crate) const NO_THINK: &str = "no_think";

/// How a template wants the conversation it is given.
#[derive(Clone, Copy, Default)]
struct Shape {
    /// [`ChatTemplate::names_tool_results`].
    named_results: bool,
    /// [`ChatTemplate::image_parts`].
    image_parts: bool,
    /// The text as the caller wrote it, and each call and its result under
    /// the caller's id. `hy_v4`'s template trims nothing, so what is trimmed
    /// here the model would not see, and puts results in the order of the
    /// calls they answer. (K2's trims nothing either and is still given
    /// trimmed text, which is how its prompts have been served.)
    verbatim: bool,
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
        // Muse-Glimmer's table of levels, and Mistral's list of them, by
        // which its template refuses a level or falls back from it.
        let least_effort = [
            "reasoning_effort_map = {'low'",
            "effort not in ['low'",
            "effort in ['low'",
        ]
        .iter()
        .any(|levels| source.contains(levels))
        .then_some("low");
        let names_no_think = source.contains(&format!("'{NO_THINK}'"));
        let effort_off = (source.contains("reasoning_effort")
            && !source.contains("enable_thinking")
            && least_effort.is_none())
        .then(|| {
            if names_no_think {
                JinjaValue::from(NO_THINK)
            } else {
                JinjaValue::from(0.0)
            }
        });
        let takes_effort_levels = source.contains("reasoning_effort")
            && (source.contains("enable_thinking") || least_effort.is_some() || names_no_think);
        // Inkling's `<|message_tool|>NAME` and Muse-Glimmer's
        // `<|start|>tool NAME`, which refuses a result it cannot name.
        let names_tool_results =
            source.contains("<|message_tool|>") || source.contains("<|start|>tool ");
        // A template that renders an image part itself: Inkling's block,
        // Muse-Glimmer's `<|patch|>`, `hy_v4`'s pad between two tokens,
        // NemoChonk's `[IMG]`.
        let image_parts = [
            "<|content_image|>",
            "<|patch|>",
            "<｜hy_image▁pad",
            "'[IMG]'",
        ]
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
        let mut template = Self {
            env,
            effort_off,
            takes_effort_levels,
            least_effort,
            names_tool_results,
            image_parts,
            call_syntax: Arc::default(),
            drops_calls: false,
        };
        let (syntax, written) = template.written_call_syntax();
        (template.call_syntax, template.drops_calls) = (Arc::new(syntax), !written);
        Ok(Arc::new(template))
    }

    /// The markup the template writes a tool call in.
    pub(crate) fn call_syntax(&self) -> &Arc<CallSyntax> {
        &self.call_syntax
    }

    /// Whether the template leaves tool calls out of a prompt.
    pub(crate) fn drops_calls(&self) -> bool {
        self.drops_calls
    }

    /// [`Self::call_syntax`], read off a call the template renders: as in
    /// llama.cpp, which derives it the same way
    /// (`common/chat-diff-analyzer.cpp`), neither the model's name nor how
    /// the template's source spells the tags matters. And whether it rendered
    /// one: a template for text alone, as some requantized files carry, is
    /// told by the rest of what it writes, for the model's replies are the
    /// same whichever of its templates asked for them.
    fn written_call_syntax(&self) -> (CallSyntax, bool) {
        let call = ParsedToolCall {
            name: "probe".to_owned(),
            arguments: Map::from_iter([("key".to_owned(), json!("value"))]),
        };
        let conversation = Conversation {
            turns: vec![
                Turn::User("x".to_owned()),
                Turn::Assistant {
                    reasoning: String::new(),
                    content: String::new(),
                    tool_calls: vec![call],
                },
            ],
            ..Conversation::default()
        };
        let Ok(rendered) = self.render_at(&conversation, true, None) else {
            return (CallSyntax::Xml, true);
        };
        if rendered.contains("[TOOL_CALLS]probe[ARGS]{") {
            return (CallSyntax::Json, true);
        }
        if !rendered.contains("probe") {
            let syntax = match rendered.contains("[MODEL_SETTINGS]") {
                true => CallSyntax::Json,
                false => CallSyntax::Xml,
            };
            return (syntax, false);
        }
        let suffix = rendered
            .split_once("probe<arg_key")
            .and_then(|(_, rest)| rest.split_once(">key<"))
            .map_or("", |(suffix, _)| suffix);
        let tags = ArgTags::new(suffix);
        let ArgTags {
            calls,
            call,
            key,
            value,
            think,
        } = &tags;
        let written = [
            &*calls.open,
            &call.open,
            "probe",
            &key.open,
            "key",
            &key.close,
            &value.open,
            "value",
            &value.close,
            &call.close,
            &calls.close,
        ]
        .concat();
        let syntax = if rendered.contains(&written) && rendered.contains(&think.open) {
            CallSyntax::ArgTags(Arc::new(tags))
        } else {
            CallSyntax::Xml
        };
        (syntax, true)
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
        let shape = Shape {
            named_results: self.names_tool_results,
            image_parts: self.image_parts,
            verbatim: self.call_syntax.is_verbatim(),
        };
        let messages = messages(conversation, shape);
        let tools: Vec<&Value> = conversation
            .tools
            .iter()
            .map(|tool| &tool.wrapper)
            .collect();
        let effort = if let (Some(off), false) = (&self.effort_off, thinking) {
            // Left undefined otherwise: a template with string levels (K2's)
            // takes a present `none` for a level and fails.
            Some(off.clone())
        } else if let (Some(least), false) = (self.least_effort, thinking) {
            Some(least.into())
        } else {
            effort
                .filter(|_| thinking && self.takes_effort_levels)
                .map(JinjaValue::from)
        };
        let template = self
            .env
            .get_template("chat")
            .expect("the template was added at construction");
        let render = |messages: &[Value], add_generation_prompt: bool| {
            template
                .render(context! {
                    messages => JinjaValue::from_serialize(messages),
                    // An empty list would still take the template's `# Tools`
                    // branch on some templates; absent is what "no tools" means.
                    tools => (!tools.is_empty()).then(|| JinjaValue::from_serialize(&tools)),
                    add_generation_prompt,
                    enable_thinking => thinking,
                    ..match &effort {
                        Some(effort) => context! { reasoning_effort => effort },
                        None => context! {},
                    }
                })
                .map_err(|error| format!("chat template failed to render: {error:#}"))
        };
        let mut prompt = render(&messages, true)?;
        // `hy_v4`'s template opens no turn after one of the assistant's, for
        // a caller that means to continue it. A reply here is always a turn
        // of its own, so what the template would write to open one after the
        // user's is written.
        if matches!(conversation.turns.last(), Some(Turn::Assistant { .. }))
            && render(&messages, false)? == prompt
        {
            let asked = [json!({ "role": "user", "content": "x" })];
            let closed = render(&asked, false)?;
            if let Some(opening) = render(&asked, true)?.strip_prefix(&closed) {
                prompt.push_str(opening);
            }
        }
        // A system turn that is not one of the leading ones is dropped by
        // Qwen's family of templates — their message loop skips every
        // `system`/`developer` past the first two. llama.cpp inherits that
        // silently, because it renders what the template says; the loss is
        // said out loud here instead, because the caller wrote something that
        // is not going to reach the model.
        let dropped = |turn: &Turn| match turn {
            Turn::System(content) => !prompt.contains(content.trim()),
            _ => false,
        };
        if conversation.turns.iter().any(dropped) {
            warn!(
                "a system message after the start of the conversation is dropped by this \
                 model's own chat template; --no-jinja renders it"
            );
        }
        Ok(prompt)
    }
}

/// A user or tool message's content for the template: its text, or - for a
/// template that renders images from content parts - the text cut at each
/// image or video into a list of text, image and video parts, in order.
/// The request's images and videos were folded into the text as
/// [`super::vision::IMAGE_MARKER`]s and [`super::video::VIDEO_MARKER`]s,
/// one each, on lines of their own.
fn content_of(text: &str, shape: Shape) -> Value {
    use super::video::VIDEO_MARKER;
    use super::vision::IMAGE_MARKER;
    if !shape.image_parts || !(text.contains(IMAGE_MARKER) || text.contains(VIDEO_MARKER)) {
        return json!(shape.text(text));
    }
    let mut parts = Vec::new();
    let mut rest = text;
    let mut after_marker = false;
    loop {
        let next = [(IMAGE_MARKER, "image"), (VIDEO_MARKER, "video")]
            .into_iter()
            .filter_map(|(marker, kind)| rest.find(marker).map(|at| (at, marker, kind)))
            .min_by_key(|&(at, ..)| at);
        let mut piece = next.map_or(rest, |(at, ..)| &rest[..at]);
        // The folding put one newline between a marker and what is beside it.
        if after_marker {
            piece = piece.strip_prefix('\n').unwrap_or(piece);
        }
        if next.is_some() {
            piece = piece.strip_suffix('\n').unwrap_or(piece);
        }
        let piece = shape.text(piece);
        if !piece.is_empty() {
            parts.push(json!({ "type": "text", "text": piece }));
        }
        let Some((at, marker, kind)) = next else {
            break;
        };
        parts.push(json!({ "type": kind }));
        rest = &rest[at + marker.len()..];
        after_marker = true;
    }
    Value::Array(parts)
}

impl Shape {
    /// `text` as this template is given it.
    fn text(self, text: &str) -> &str {
        if self.verbatim { text } else { text.trim() }
    }
}

/// The conversation as the OpenAI message list a chat template expects.
///
/// [`Shape::named_results`] puts on each tool result the name of the call it
/// answers, by position in the assistant turn before it: a template whose
/// tool message header carries the function's name reads it from there.
fn messages(conversation: &Conversation, shape: Shape) -> Vec<Value> {
    let mut called: Vec<&str> = Vec::new();
    let mut messages = Vec::new();
    if let Some(system) = conversation
        .system
        .as_deref()
        .map(|system| shape.text(system))
        .filter(|system| !system.is_empty())
    {
        messages.push(json!({ "role": "system", "content": system }));
    }
    let ids_of = |turn: usize, count: usize| {
        let ids = conversation.ids_of(turn, count);
        ids.filter(|_| shape.verbatim)
    };
    for (index, turn) in conversation.turns.iter().enumerate() {
        match turn {
            Turn::User(content) => {
                messages.push(json!({ "role": "user", "content": content_of(content, shape) }));
            }
            Turn::System(content) => {
                messages.push(json!({ "role": "system", "content": shape.text(content) }));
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
                message.insert("content".to_owned(), json!(shape.text(content)));
                let reasoning = shape.text(reasoning);
                if !reasoning.is_empty() {
                    message.insert("reasoning_content".to_owned(), json!(reasoning));
                }
                called = tool_calls.iter().map(|call| call.name.as_str()).collect();
                if !tool_calls.is_empty() {
                    let ids = ids_of(index, tool_calls.len());
                    let calls = tool_calls.iter().enumerate().map(|(at, call)| {
                        // Arguments as an object, not as the JSON string the
                        // wire carries: the template tests `is mapping` and
                        // would silently render no parameters at all for a
                        // string. llama.cpp's `func_args_not_string`.
                        let mut wrapper = json!({
                            "type": "function",
                            "function": {
                                "name": call.name,
                                "arguments": Value::Object(call.arguments.clone()),
                            },
                        });
                        if let Some(ids) = &ids {
                            wrapper["id"] = json!(ids[at]);
                        }
                        wrapper
                    });
                    message.insert("tool_calls".to_owned(), calls.collect());
                }
                messages.push(Value::Object(message));
            }
            Turn::ToolResults(results) => {
                // The request's images follow the order its results came in,
                // so results that carry any keep it.
                let marked = |result: &String| {
                    result.contains(super::vision::IMAGE_MARKER)
                        || result.contains(super::video::VIDEO_MARKER)
                };
                let ids = ids_of(index, results.len()).filter(|_| !results.iter().any(marked));
                for (at, result) in results.iter().enumerate() {
                    let mut message = Map::new();
                    message.insert("role".to_owned(), json!("tool"));
                    if let (true, Some(name)) = (shape.named_results, called.get(at)) {
                        message.insert("name".to_owned(), json!(name));
                    }
                    if let Some(ids) = &ids {
                        message.insert("tool_call_id".to_owned(), json!(ids[at]));
                    }
                    message.insert("content".to_owned(), content_of(result, shape));
                    messages.push(Value::Object(message));
                }
            }
        }
    }
    messages
}

#[cfg(test)]
pub(crate) mod arg_tags_tests;
#[cfg(test)]
mod tests;
