//! A reply whose spans are set off by single tokens (Mistral's templates).
//!
//! ```text
//! [THINK]...[/THINK]...[TOOL_CALLS]NAME[ARGS]{...}[TOOL_CALLS]...
//! ```
//!
//! The model opens its own reasoning, so a reply begins as answer text. A
//! call runs to the next one or to the end of the turn. (llama.cpp
//! `common/parsers/ministral3.cpp`.)

use std::collections::HashMap;

use serde_json::{Map, Value};
use tokenizers::Tokenizer;

use super::super::tools::ParsedToolCall;
use super::text::Detokenizer;

/// The tokens that set the spans off.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SpanMarkup {
    think: i32,
    think_end: i32,
    call: i32,
    args: i32,
}

const THINK: &str = "[THINK]";
const THINK_END: &str = "[/THINK]";
const CALL: &str = "[TOOL_CALLS]";
const ARGS: &str = "[ARGS]";

impl SpanMarkup {
    /// The tokens, for a template that writes calls and reasoning this way:
    /// chosen by what the template renders, not by the model's name.
    pub(crate) fn from_template(tokenizer: &Tokenizer, template: Option<&str>) -> Option<Self> {
        let template = template?;
        let writes = |token: &&str| template.contains(*token);
        // Older ones put an id between a call's name and its arguments.
        if ![THINK, THINK_END, CALL, ARGS].iter().all(writes) || template.contains("[CALL_ID]") {
            return None;
        }
        let id = |token: &str| {
            tokenizer
                .token_to_id(token)
                .and_then(|id| i32::try_from(id).ok())
        };
        Some(Self {
            think: id(THINK)?,
            think_end: id(THINK_END)?,
            call: id(CALL)?,
            args: id(ARGS)?,
        })
    }
}

/// A call being written: its name, then, past `[ARGS]`, its arguments.
#[derive(Debug, Default)]
struct Open {
    name: String,
    arguments: Option<String>,
}

/// Where one token of a reply goes.
#[derive(Debug, PartialEq)]
pub(super) enum Routed {
    /// It is text of the span in progress.
    Text,
    /// It is part of a call, or ends its name.
    Held,
    /// It ends the span in progress. What a call before it came to, and
    /// whether the text after it is reasoning.
    Turn {
        ended: Option<Ended>,
        reasoning: bool,
    },
}

/// What a call came to: the call, or its text where it is not one.
#[derive(Debug, PartialEq)]
pub(super) enum Ended {
    Call(ParsedToolCall),
    Text(String),
}

/// Follows one reply.
#[derive(Debug)]
pub(super) struct Spans {
    markup: SpanMarkup,
    /// The offered tools' names, with tools offered: calls are text without.
    tools: Option<HashMap<String, HashMap<String, bool>>>,
    open: Option<Open>,
}

impl Spans {
    pub(super) fn new(
        markup: SpanMarkup,
        tools: Option<HashMap<String, HashMap<String, bool>>>,
    ) -> Self {
        Self {
            markup,
            tools,
            open: None,
        }
    }

    pub(super) fn route(&mut self, token: i32, text: &mut Detokenizer) -> Routed {
        let m = self.markup;
        let opens_call = token == m.call && self.tools.is_some();
        if token == m.think || token == m.think_end || opens_call {
            let ended = self.finish();
            if opens_call {
                self.open = Some(Open::default());
            }
            return Routed::Turn {
                ended,
                reasoning: token == m.think,
            };
        }
        let Some(open) = &mut self.open else {
            return Routed::Text;
        };
        match &mut open.arguments {
            None if token == m.args => open.arguments = Some(String::new()),
            None => open.name.push_str(&text.push(token as u32)),
            Some(arguments) => arguments.push_str(&text.push(token as u32)),
        }
        Routed::Held
    }

    /// The call in progress, ended.
    pub(super) fn finish(&mut self) -> Option<Ended> {
        let Open { name, arguments } = self.open.take()?;
        let offered = self.tools.as_ref().is_some_and(|t| t.contains_key(&name));
        let parsed = arguments.as_deref().and_then(object).filter(|_| offered);
        Some(match parsed {
            Some(arguments) => Ended::Call(ParsedToolCall { name, arguments }),
            None => {
                let arguments = arguments.map_or(String::new(), |a| format!("{ARGS}{a}"));
                Ended::Text(format!("{CALL}{name}{arguments}"))
            }
        })
    }
}

/// A JSON object, or nothing at all for one without members.
fn object(text: &str) -> Option<Map<String, Value>> {
    if text.trim().is_empty() {
        return Some(Map::new());
    }
    match serde_json::from_str(text) {
        Ok(Value::Object(members)) => Some(members),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use tokenizers::models::wordlevel::WordLevel;

    use super::*;

    /// A vocabulary of the markup and a few words, and a decoder that joins
    /// them as they are.
    fn tokenizer() -> Tokenizer {
        let words = [
            THINK, THINK_END, CALL, ARGS, "hm", "Hi", "now", "later", "{\"a\":", "1}", "{",
        ];
        let vocab = words.iter().zip(0..).map(|(w, i)| ((*w).to_owned(), i));
        let model = WordLevel::builder()
            .vocab(vocab.collect())
            .unk_token("Hi".to_owned())
            .build()
            .unwrap();
        let mut tokenizer = Tokenizer::new(model);
        tokenizer.with_decoder(Some(tokenizers::decoders::fuse::Fuse::default()));
        tokenizer
    }

    fn markup(tokenizer: &Tokenizer) -> SpanMarkup {
        let template = "[THINK][/THINK][TOOL_CALLS][ARGS]";
        SpanMarkup::from_template(tokenizer, Some(template)).unwrap()
    }

    /// Route a reply; what each token did, and what was left open.
    fn route(tools: Option<&[&str]>, reply: &[&str]) -> (Vec<Routed>, Option<Ended>) {
        let tokenizer = tokenizer();
        let tools = tools.map(|names| {
            let named = names.iter().map(|n| ((*n).to_owned(), HashMap::new()));
            named.collect()
        });
        let mut spans = Spans::new(markup(&tokenizer), tools);
        let ids: Vec<i32> = reply
            .iter()
            .map(|word| tokenizer.token_to_id(word).unwrap() as i32)
            .collect();
        let mut text = Detokenizer::new(Arc::new(tokenizer), 16);
        let routed = ids.iter().map(|&id| spans.route(id, &mut text)).collect();
        (routed, spans.finish())
    }

    fn turn(reasoning: bool) -> Routed {
        let ended = None;
        Routed::Turn { ended, reasoning }
    }

    #[test]
    fn reasoning_is_between_its_tokens() {
        let (routed, left) = route(None, &[THINK, "hm", THINK_END, "Hi"]);
        assert_eq!(
            routed,
            [turn(true), Routed::Text, turn(false), Routed::Text]
        );
        assert_eq!(left, None);
    }

    #[test]
    fn a_call_runs_to_the_next_one_or_the_end() {
        let one = |n: &str| ParsedToolCall {
            name: n.to_owned(),
            arguments: object(r#"{"a":1}"#).unwrap(),
        };
        // From inside the reasoning, which the call ends.
        let reply = [
            THINK, "hm", CALL, "now", ARGS, "{\"a\":", "1}", CALL, "later", ARGS, "{\"a\":", "1}",
        ];
        let (routed, left) = route(Some(&["now", "later"]), &reply);
        assert_eq!(routed[2], turn(false));
        assert!(routed[3..7].iter().all(|r| *r == Routed::Held));
        let ended = Some(Ended::Call(one("now")));
        assert_eq!(
            routed[7],
            Routed::Turn {
                ended,
                reasoning: false
            }
        );
        assert_eq!(left, Some(Ended::Call(one("later"))));
        // No arguments at all are no members.
        let (_, left) = route(Some(&["now"]), &[CALL, "now", ARGS]);
        assert!(matches!(left, Some(Ended::Call(call)) if call.arguments.is_empty()));
    }

    #[test]
    fn what_is_not_a_call_comes_back_as_its_text() {
        let text = |t: &str| Some(Ended::Text(t.to_owned()));
        let tools: Option<&[&str]> = Some(&["now"]);
        let (_, cut) = route(tools, &[CALL, "now", ARGS, "{\"a\":"]);
        assert_eq!(cut, text("[TOOL_CALLS]now[ARGS]{\"a\":"));
        let (_, unknown) = route(tools, &[CALL, "later", ARGS, "{\"a\":", "1}"]);
        assert_eq!(unknown, text("[TOOL_CALLS]later[ARGS]{\"a\":1}"));
        let (_, unnamed) = route(tools, &[CALL, "now"]);
        assert_eq!(unnamed, text("[TOOL_CALLS]now"));
        // Without tools offered nothing is a call.
        let (routed, left) = route(None, &[CALL, "now"]);
        assert_eq!(routed, [Routed::Text, Routed::Text]);
        assert_eq!(left, None);
    }

    #[test]
    fn a_template_of_another_shape_has_no_such_spans() {
        let tokenizer = tokenizer();
        for template in [
            None,
            Some("<think></think>"),
            Some("[THINK][/THINK][TOOL_CALLS][CALL_ID][ARGS]"),
        ] {
            assert!(SpanMarkup::from_template(&tokenizer, template).is_none());
        }
    }
}
