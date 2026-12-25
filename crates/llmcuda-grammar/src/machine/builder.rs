//! The offered tools' schemas, laid out as the machine's states.

use smallvec::SmallVec;

use super::{State, param_bit};
use crate::spec::{ToolSpec, ValueSpec};
use crate::syntax::ArgTags;

pub(super) struct Builder {
    pub(super) states: Vec<State>,
    pub(super) required: Vec<u64>,
    /// What closes a parameter's value.
    delimiter: Vec<u8>,
}

impl Builder {
    pub(super) fn new(delimiter: Vec<u8>) -> Self {
        Self {
            states: Vec::new(),
            required: Vec::new(),
            delimiter,
        }
    }

    pub(super) fn add(&mut self, state: State) -> u32 {
        self.states.push(state);
        (self.states.len() - 1) as u32
    }

    /// A chain consuming `bytes`, ending at `next`. Built back to front.
    pub(super) fn literal(&mut self, bytes: &[u8], next: u32) -> u32 {
        bytes
            .iter()
            .rev()
            .fold(next, |next, &byte| self.add(State::Byte { byte, next }))
    }

    pub(super) fn split(&mut self, alts: impl IntoIterator<Item = u32>) -> u32 {
        self.add(State::Split {
            alts: alts.into_iter().collect(),
        })
    }

    /// The `Until` chain for a raw-text value, ending at `next`.
    ///
    /// One state per matched prefix of the delimiter, laid out consecutively from
    /// `k == 0` so `step` can address them by offset.
    fn until(&mut self, next: u32) -> u32 {
        let first = self.states.len() as u32;
        for k in 0..self.delimiter.len() {
            self.add(State::Until { k: k as u8, next });
        }
        first
    }

    /// One JSON digit.
    fn digit(&mut self, next: u32) -> u32 {
        self.one_of(b"0123456789", next)
    }

    /// One of these ASCII bytes.
    pub(super) fn one_of(&mut self, bytes: &[u8], next: u32) -> u32 {
        let set = bytes.iter().fold(0u128, |set, &byte| set | 1 << byte);
        self.add(State::OneOf { set, next })
    }

    /// One or more digits.
    fn digits(&mut self, next: u32) -> u32 {
        // `more` loops back through itself, so it is allocated first as a
        // placeholder and patched once its successors exist.
        let more = self.add(State::Split {
            alts: SmallVec::new(),
        });
        let again = self.digit(more);
        self.states[more as usize] = State::Split {
            alts: SmallVec::from_slice(&[again, next]),
        };
        self.digit(more)
    }

    /// A JSON number: `-`? ( `0` | [1-9] digit* ) ( `.` digit+ )? exponent?
    ///
    /// `fractional` off leaves the integer grammar, which is what a schema
    /// saying `integer` admits.
    pub(super) fn number(&mut self, next: u32, fractional: bool) -> u32 {
        // Built back to front: exponent, then fraction, then magnitude.
        let exponent_digits = self.digits(next);
        let plus = self.add(State::Byte {
            byte: b'+',
            next: exponent_digits,
        });
        let minus_exponent = self.add(State::Byte {
            byte: b'-',
            next: exponent_digits,
        });
        let signed = self.split([plus, minus_exponent, exponent_digits]);
        let lower = self.add(State::Byte {
            byte: b'e',
            next: signed,
        });
        let upper = self.add(State::Byte {
            byte: b'E',
            next: signed,
        });
        let exponent = self.split([lower, upper]);
        let mut tail = self.split([next, exponent]);
        if fractional {
            let after_point = self.digits(tail);
            let point = self.add(State::Byte {
                byte: b'.',
                next: after_point,
            });
            tail = self.split([tail, point]);
        }
        let zero = self.add(State::Byte {
            byte: b'0',
            next: tail,
        });
        let more = self.digits(tail);
        let rest = self.split([tail, more]);
        let leading = self.one_of(b"123456789", rest);
        let magnitude = self.split([zero, leading]);
        let minus = self.add(State::Byte {
            byte: b'-',
            next: magnitude,
        });
        self.split([magnitude, minus])
    }

    /// The value of one parameter, ending back at its tool's argument loop.
    fn value(&mut self, spec: &ValueSpec, args: u32) -> u32 {
        match spec {
            ValueSpec::Text => self.until(args),
            other => {
                let close = self.literal(&self.delimiter.clone(), args);
                match other {
                    ValueSpec::Literals(literals) => {
                        let alts: Vec<u32> = literals
                            .iter()
                            .map(|literal| self.literal(literal.as_bytes(), close))
                            .collect();
                        self.split(alts)
                    }
                    ValueSpec::Boolean => {
                        let yes = self.literal(b"true", close);
                        let no = self.literal(b"false", close);
                        self.split([yes, no])
                    }
                    ValueSpec::Null => self.literal(b"null", close),
                    ValueSpec::Integer => self.number(close, false),
                    ValueSpec::Number => self.number(close, true),
                    ValueSpec::Text => unreachable!("handled above"),
                }
            }
        }
    }

    /// A state to branch from whose successors are not built yet.
    pub(super) fn later(&mut self) -> u32 {
        self.split([])
    }

    /// Give a state of [`Self::later`] its successors.
    pub(super) fn branch(&mut self, state: u32, alts: impl IntoIterator<Item = u32>) {
        self.states[state as usize] = State::Split {
            alts: alts.into_iter().collect(),
        };
    }

    /// Tool `index` from its name to the end of its arguments: `named` and
    /// `keyed` spell a tool's and a parameter's opening, `closing` is where
    /// the call goes once every required parameter is written.
    fn tool(
        &mut self,
        index: usize,
        tool: &ToolSpec,
        named: &str,
        keyed: impl Fn(&str) -> String,
        closing: u32,
    ) -> u32 {
        let required = tool.params.iter().enumerate();
        self.required.push(
            required
                .filter(|(_, spec)| spec.required)
                .fold(0, |bits, (param, _)| bits | param_bit(param as u8)),
        );
        let args = self.later();
        let mut alts = Vec::with_capacity(tool.params.len() + 1);
        for (param, spec) in tool.params.iter().enumerate() {
            let value = self.value(&spec.value, args);
            let open = self.literal(keyed(&spec.name).as_bytes(), value);
            alts.push(self.add(State::Mark {
                param: param as u8,
                next: open,
            }));
        }
        alts.push(self.add(State::RequireAll { next: closing }));
        self.branch(args, alts);
        let next = self.literal(named.as_bytes(), args);
        self.add(State::EnterTool {
            tool: index as u16,
            next,
        })
    }

    /// The grammar of [`crate::CallSyntax::Xml`]; its first state.
    pub(super) fn xml(&mut self, tools: &[ToolSpec], parallel: bool) -> u32 {
        let accept = self.add(State::Accept);
        // `after` and `entry` are mutually recursive when parallel calls are
        // allowed, so both start as placeholders.
        let after = self.later();
        let entry = self.later();
        let call_close = self.literal(b"</tool_call>", after);

        let mut openers = Vec::with_capacity(tools.len());
        for (index, tool) in tools.iter().enumerate() {
            let closing = self.literal(b"</function>\n", call_close);
            openers.push(self.tool(
                index,
                tool,
                &format!("<function={}>\n", tool.name),
                |name| format!("<parameter={name}>\n"),
                closing,
            ));
        }
        self.branch(entry, openers);

        // `p.space()` after `</tool_call>`: whitespace is markup between
        // calls, and trailing whitespace does not un-satisfy the grammar.
        let mut tail = vec![accept];
        for &byte in b" \t\n\r" {
            tail.push(self.add(State::Byte { byte, next: after }));
        }
        if parallel {
            tail.push(self.literal(b"<tool_call>\n", entry));
        }
        self.branch(after, tail);

        // The first call may omit its `<tool_call>` line; llama.cpp's
        // `tool-call-first`.
        let opened = self.literal(b"<tool_call>\n", entry);
        self.split([opened, entry])
    }

    /// The grammar of [`crate::CallSyntax::ArgTags`]; its first state.
    pub(super) fn arg_tags(&mut self, tags: &ArgTags, tools: &[ToolSpec], parallel: bool) -> u32 {
        let accept = self.add(State::Accept);
        let after = self.later();
        let entry = self.later();
        let call_close = self.literal(tags.call.close.as_bytes(), after);

        let mut openers = Vec::with_capacity(tools.len());
        for (index, tool) in tools.iter().enumerate() {
            openers.push(self.tool(
                index,
                tool,
                &tool.name,
                |name| {
                    let (key, value) = (&tags.key, &tags.value);
                    format!("{}{name}{}{}", key.open, key.close, value.open)
                },
                call_close,
            ));
        }
        self.branch(entry, openers);

        let call = self.literal(tags.call.open.as_bytes(), entry);
        let mut tail = vec![self.literal(tags.calls.close.as_bytes(), accept)];
        if parallel {
            tail.push(call);
        }
        self.branch(after, tail);

        // A first call without the tag around all of them is still held to
        // the rest, the closing one included.
        let opened = self.literal(tags.calls.open.as_bytes(), call);
        self.split([opened, call])
    }
}
