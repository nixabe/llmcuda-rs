//! A model's text into prose and calls, as it arrives.

use std::collections::HashMap;

use llmcuda_server::sandbox::ToolCall as ParsedToolCall;

use super::call::{parse_call, parse_ifm_call};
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

pub(super) enum ParserState {
    /// Emitting text, watching for a call opener.
    Text,
    /// Between an opener and `</tool_call>`; `raw` holds everything consumed
    /// since the opener so an unparseable block can be returned verbatim.
    InCall {
        raw: String,
        prefix: &'static str,
        close: &'static str,
        ifm: bool,
    },
}

/// Incremental scanner over the answer span's text.
///
/// Text that could still turn out to be the beginning of a call opener is
/// held back, exactly as the generation path holds back potential stop
/// sequences, so an opener split across two chunks is never missed.
pub(crate) struct ToolCallParser {
    /// `<tool_call>`, plus one `<function=name>` opener per known tool.
    openers: Vec<String>,
    /// Tool name → its parameters' string-ness, for value typing.
    pub(super) schemas: HashMap<String, HashMap<String, bool>>,
    pending: String,
    state: ParserState,
    /// Whitespace between consecutive calls is markup, not content.
    swallow_whitespace: bool,
}

impl ToolCallParser {
    pub(crate) fn new(tools: &[ToolDefinition]) -> Self {
        let mut openers = vec![
            CALL_OPEN.to_owned(),
            "<ifm|tool_call>".to_owned(),
            "<ifm|tool_calls>".to_owned(),
            "</ifm|tool_calls>".to_owned(),
        ];
        openers.extend(tools.iter().map(|tool| format!("<function={}>", tool.name)));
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

    /// Feed decoded text; parsed events append to `events`.
    /// Each offered tool's parameters and whether each is a string: what a
    /// parser of another tool-call markup types values by.
    pub(crate) fn schemas(&self) -> &HashMap<String, HashMap<String, bool>> {
        &self.schemas
    }

    pub(crate) fn push(&mut self, text: &str, events: &mut Vec<ToolEvent>) {
        self.pending.push_str(text);
        loop {
            match &mut self.state {
                ParserState::Text => {
                    let opener = self
                        .openers
                        .iter()
                        .filter_map(|opener| {
                            self.pending.find(opener.as_str()).map(|at| (at, opener))
                        })
                        .min_by_key(|&(at, _)| at);
                    match opener {
                        Some((at, opener)) => {
                            let opener = opener.clone();
                            let text: String = self.pending.drain(..at).collect();
                            self.emit_text(text, events);
                            self.pending.drain(..opener.len());
                            // A bare `<function=...>` opener is part of the
                            // call body; the `<tool_call>` line is markup.
                            if opener == "<ifm|tool_calls>" || opener == "</ifm|tool_calls>" {
                                self.swallow_whitespace = true;
                                continue;
                            }
                            let ifm = opener == "<ifm|tool_call>";
                            let prefix = if ifm {
                                "<ifm|tool_call>"
                            } else if opener == CALL_OPEN {
                                CALL_OPEN
                            } else {
                                ""
                            };
                            let close = if ifm { "</ifm|tool_call>" } else { CALL_CLOSE };
                            let raw = if prefix.is_empty() {
                                opener
                            } else {
                                String::new()
                            };
                            self.state = ParserState::InCall {
                                raw,
                                prefix,
                                close,
                                ifm,
                            };
                        }
                        None => {
                            let held = held_back_len(&self.pending, &self.openers);
                            let emit = self.pending.len() - held;
                            if emit > 0 {
                                let text: String = self.pending.drain(..emit).collect();
                                self.emit_text(text, events);
                            }
                            return;
                        }
                    }
                }
                ParserState::InCall {
                    raw,
                    prefix,
                    close,
                    ifm,
                } => {
                    let (prefix, close, ifm) = (*prefix, *close, *ifm);
                    match self.pending.find(close) {
                        Some(at) => {
                            raw.push_str(&self.pending[..at]);
                            self.pending.drain(..at + close.len());
                            let raw = std::mem::take(raw);
                            self.state = ParserState::Text;
                            match if ifm {
                                parse_ifm_call(&raw, &self.schemas)
                            } else {
                                parse_call(&raw, &self.schemas)
                            } {
                                Some(call) => {
                                    events.push(ToolEvent::Call(call));
                                    self.swallow_whitespace = true;
                                }
                                None => {
                                    // Reassemble what was consumed so the
                                    // caller sees the model's actual output.
                                    self.emit_text(format!("{prefix}{raw}{close}"), events);
                                }
                            }
                        }
                        None => {
                            // No closer yet: move everything but a possible
                            // closer prefix into the call buffer and wait.
                            let held = held_back_len(&self.pending, &[close.to_owned()]);
                            let take = self.pending.len() - held;
                            raw.push_str(&self.pending[..take]);
                            self.pending.drain(..take);
                            if raw.len() > MAX_CALL_BYTES {
                                let raw = std::mem::take(raw);
                                self.state = ParserState::Text;
                                self.emit_text(format!("{prefix}{raw}"), events);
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
            ParserState::InCall { raw, prefix, .. } => {
                format!("{prefix}{raw}{}", std::mem::take(&mut self.pending))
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
/// The same scheme `generate.rs` uses for stop sequences, over byte-safe char
/// boundaries.
fn held_back_len(text: &str, needles: &[String]) -> usize {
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
