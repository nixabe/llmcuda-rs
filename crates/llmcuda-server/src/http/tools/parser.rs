//! A model's text into prose and calls, as it arrives.

use std::collections::HashMap;
use std::sync::Arc;

use llmcuda_grammar::{ArgTags, CallSyntax};
use llmcuda_server::sandbox::ToolCall as ParsedToolCall;

use super::call::{NotCall, parse_arg_tags_call, parse_call, parse_ifm_call};
use super::definition::ToolDefinition;

/// What the parser hands back for a piece of decoded output.
#[derive(Debug, PartialEq)]
pub(crate) enum ToolEvent {
    Text(String),
    Call(ParsedToolCall),
}

/// A call block the model left unclosed grows without bound if the model
/// rambles; past this the block is handed back as text.
const MAX_CALL_BYTES: usize = 256 * 1024;

const CALL_OPEN: &str = "<tool_call>";

const CALL_CLOSE: &str = "</tool_call>";

/// One way a call is written.
#[derive(Debug, Clone)]
struct Form {
    /// The opener, where it is markup; empty where it is part of the call's
    /// own text.
    prefix: String,
    close: String,
    body: Body,
}

/// What is between a call's opener and its closer.
#[derive(Debug, Clone)]
enum Body {
    /// [`parse_call`].
    Xml,
    /// [`parse_ifm_call`].
    Ifm,
    /// [`parse_arg_tags_call`].
    ArgTags(Arc<ArgTags>),
}

impl Form {
    fn tagged(open: &str, close: &str, body: Body) -> Self {
        Self {
            prefix: open.to_owned(),
            close: close.to_owned(),
            body,
        }
    }

    fn parse(
        &self,
        raw: &str,
        schemas: &HashMap<String, HashMap<String, bool>>,
    ) -> Result<ParsedToolCall, NotCall> {
        match &self.body {
            Body::Xml => parse_call(raw, schemas),
            Body::Ifm => parse_ifm_call(raw, schemas).ok_or(NotCall::Malformed),
            Body::ArgTags(tags) => parse_arg_tags_call(raw, tags, schemas),
        }
    }
}

/// Text that is not the answer's: it opens a call, or it is markup around
/// several, which is dropped.
struct Opener {
    text: String,
    call: Option<Form>,
}

impl Opener {
    fn call(form: Form) -> Self {
        Self {
            text: form.prefix.clone(),
            call: Some(form),
        }
    }

    fn around(text: &str) -> Self {
        Self {
            text: text.to_owned(),
            call: None,
        }
    }
}

enum ParserState {
    /// Emitting text, watching for a call opener.
    Text,
    /// Between an opener and the call's closer; `raw` holds everything
    /// consumed since the opener so an unparseable block can be returned
    /// verbatim.
    InCall { raw: String, form: Form },
}

/// Incremental scanner over the answer span's text.
///
/// Text that could still turn out to be the beginning of a call opener is
/// held back, exactly as the generation path holds back potential stop
/// sequences, so an opener split across two chunks is never missed.
pub(crate) struct ToolCallParser {
    /// In the XML format `<tool_call>`, plus one `<function=name>` opener per
    /// known tool.
    openers: Vec<Opener>,
    /// Tool name → its parameters' string-ness, for value typing.
    pub(super) schemas: HashMap<String, HashMap<String, bool>>,
    pending: String,
    state: ParserState,
    /// Whitespace between consecutive calls is markup, not content.
    swallow_whitespace: bool,
}

impl ToolCallParser {
    /// A parser of [`CallSyntax::Xml`].
    #[cfg(test)]
    pub(crate) fn new(tools: &[ToolDefinition]) -> Self {
        Self::of(&CallSyntax::Xml, tools)
    }

    pub(crate) fn of(syntax: &CallSyntax, tools: &[ToolDefinition]) -> Self {
        let openers = match syntax {
            CallSyntax::Xml => {
                let mut openers = vec![
                    Opener::call(Form::tagged(CALL_OPEN, CALL_CLOSE, Body::Xml)),
                    Opener::call(Form::tagged(
                        "<ifm|tool_call>",
                        "</ifm|tool_call>",
                        Body::Ifm,
                    )),
                    Opener::around("<ifm|tool_calls>"),
                    Opener::around("</ifm|tool_calls>"),
                ];
                // A bare `<function=...>` opener is part of the call body;
                // the `<tool_call>` line is markup.
                openers.extend(tools.iter().map(|tool| Opener {
                    text: format!("<function={}>", tool.name),
                    call: Some(Form::tagged("", CALL_CLOSE, Body::Xml)),
                }));
                openers
            }
            // Read off its tokens (`generate::spans`), which take the
            // schemas from here and scan no text.
            CallSyntax::Json => Vec::new(),
            CallSyntax::ArgTags(tags) => vec![
                Opener::call(Form::tagged(
                    &tags.call.open,
                    &tags.call.close,
                    Body::ArgTags(Arc::clone(tags)),
                )),
                Opener::around(&tags.calls.open),
                Opener::around(&tags.calls.close),
            ],
        };
        Self {
            openers,
            schemas: tools
                .iter()
                .map(|tool| (tool.name.clone(), tool.string_params.clone()))
                .collect(),
            pending: String::new(),
            state: ParserState::Text,
            swallow_whitespace: false,
        }
    }

    /// Each offered tool's parameters and whether each is a string: what a
    /// parser of another tool-call markup types values by.
    pub(crate) fn schemas(&self) -> &HashMap<String, HashMap<String, bool>> {
        &self.schemas
    }

    /// Feed decoded text; parsed events append to `events`.
    pub(crate) fn push(&mut self, text: &str, events: &mut Vec<ToolEvent>) {
        self.pending.push_str(text);
        loop {
            match &mut self.state {
                ParserState::Text => {
                    let opener = self
                        .openers
                        .iter()
                        .filter_map(|opener| {
                            self.pending
                                .find(opener.text.as_str())
                                .map(|at| (at, opener))
                        })
                        .min_by_key(|&(at, _)| at);
                    let Some((at, opener)) = opener else {
                        let openers = self.openers.iter().map(|opener| opener.text.as_str());
                        let emit = self.pending.len() - held_back_len(&self.pending, openers);
                        if emit > 0 {
                            let text: String = self.pending.drain(..emit).collect();
                            self.emit_text(text, events);
                        }
                        return;
                    };
                    let (open, call) = (opener.text.clone(), opener.call.clone());
                    let text: String = self.pending.drain(..at).collect();
                    self.emit_text(text, events);
                    self.pending.drain(..open.len());
                    let Some(form) = call else {
                        self.swallow_whitespace = true;
                        continue;
                    };
                    let raw = if form.prefix.is_empty() {
                        open
                    } else {
                        String::new()
                    };
                    self.state = ParserState::InCall { raw, form };
                }
                ParserState::InCall { raw, form } => {
                    match self.pending.find(form.close.as_str()) {
                        Some(at) => {
                            raw.push_str(&self.pending[..at]);
                            self.pending.drain(..at + form.close.len());
                            let parsed = form.parse(raw, &self.schemas);
                            if parsed == Err(NotCall::InValue) && raw.len() <= MAX_CALL_BYTES {
                                raw.push_str(&form.close);
                                continue;
                            }
                            let (raw, form) = (std::mem::take(raw), form.clone());
                            self.state = ParserState::Text;
                            match parsed {
                                Ok(call) => {
                                    events.push(ToolEvent::Call(call));
                                    self.swallow_whitespace = true;
                                }
                                Err(_) => {
                                    // Reassemble what was consumed so the
                                    // caller sees the model's actual output.
                                    let Form { prefix, close, .. } = form;
                                    self.emit_text(format!("{prefix}{raw}{close}"), events);
                                }
                            }
                        }
                        None => {
                            // No closer yet: move everything but a possible
                            // closer prefix into the call buffer and wait.
                            let held = held_back_len(&self.pending, [form.close.as_str()]);
                            let take = self.pending.len() - held;
                            raw.push_str(&self.pending[..take]);
                            self.pending.drain(..take);
                            if raw.len() > MAX_CALL_BYTES {
                                let text = format!("{}{raw}", form.prefix);
                                self.state = ParserState::Text;
                                self.emit_text(text, events);
                            }
                            return;
                        }
                    }
                }
            }
        }
    }

    /// End of output: whatever is held back was never going to become a call.
    pub(crate) fn finish(&mut self, events: &mut Vec<ToolEvent>) {
        let tail = match std::mem::replace(&mut self.state, ParserState::Text) {
            ParserState::Text => std::mem::take(&mut self.pending),
            ParserState::InCall { raw, form } => {
                format!("{}{raw}{}", form.prefix, std::mem::take(&mut self.pending))
            }
        };
        self.emit_text(tail, events);
    }

    fn emit_text(&mut self, text: String, events: &mut Vec<ToolEvent>) {
        let text = if self.swallow_whitespace {
            let trimmed = text.trim_start();
            if trimmed.is_empty() {
                return;
            }
            self.swallow_whitespace = false;
            trimmed.to_owned()
        } else {
            text
        };
        if text.is_empty() {
            return;
        }
        events.push(ToolEvent::Text(text));
    }
}

/// The longest suffix of `text` that is a proper prefix of some needle.
///
/// The same scheme `generate` uses for stop sequences, over byte-safe char
/// boundaries.
fn held_back_len<'a>(text: &str, needles: impl IntoIterator<Item = &'a str>) -> usize {
    let mut held = 0;
    for needle in needles {
        for (end, _) in needle.char_indices().skip(1) {
            if text.len() >= end && text.is_char_boundary(text.len() - end) {
                let candidate = &text[text.len() - end..];
                if candidate == &needle[..end] {
                    held = held.max(end);
                }
            }
        }
    }
    held
}
