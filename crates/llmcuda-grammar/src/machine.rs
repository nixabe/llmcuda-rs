//! The tool-call grammar, compiled to a byte-level nondeterministic machine.
//!
//! # What it accepts
//!
//! The shape is llama.cpp's, where it is built as a PEG and lowered to GBNF.
//! It is the grammar for the *format*, not for a model: llama.cpp picks the
//! format by what the template contains, not by what the model is called
//! (`common/chat.cpp`, the dispatcher — a template holding `<tool_call>`,
//! `<function=` and `<parameter=` takes this path). Qwen3.6-35B-A3B's own
//! template holds all three, so this is its grammar; the builder is still
//! named `common_chat_params_init_qwen3_coder` after the first model to ship
//! the format, and it carries Qwen3.6 too.
//!
//! ```text
//! root        := "<tool_call>\n"? body ( "<tool_call>\n" body )*
//! body        := tool "</tool_call>" space
//! tool        := "<function=" NAME ">\n" args "</function>\n"
//! args        := <required parameters, in any order> <optional parameters>*
//! parameter   := "<parameter=" PNAME ">\n" value
//! value       := <raw text up to the first "\n</parameter>\n">
//!              | <literal> "\n</parameter>\n"
//! ```
//!
//! `NAME` and `PNAME` are literals drawn from the tools the caller offered,
//! which is the whole point: the model cannot name a tool that was not
//! offered, cannot name a parameter the schema does not declare, cannot
//! repeat one, and cannot close a call before every required parameter has
//! been written. llama.cpp accepts the required ones in any order — "as Qwen
//! does not always adhere to the order provided" — and so does this.
//!
//! The leading `<tool_call>` is optional on the *first* call only, matching
//! llama.cpp's `tool-call-first` rule, which exists because the model
//! occasionally omits it.
//!
//! [`CallSyntax::ArgTags`] is the same grammar in other markup, which
//! llama.cpp derives from the template (`common/chat-auto-parser-generator.cpp`,
//! `build_tool_parser_tag_tagged`):
//!
//! ```text
//! root        := "<tool_calls>"? call+ "</tool_calls>"
//! call        := "<tool_call>" NAME args "</tool_call>"
//! parameter   := "<arg_key>" PNAME "</arg_key><arg_value>" value
//! value       := <raw text up to the first "</arg_value>">
//!              | <literal> "</arg_value>"
//! ```
//!
//! llama.cpp takes the required parameters in the schema's order and lets an
//! optional one repeat; here they come in any order and once, as above. It
//! also allows whitespace between the tags, which the template never writes
//! and neither does this, and lets a turn end after a call that no
//! `<tool_calls>` opened, where this has the closing tag written first.
//!
//! # How it runs
//!
//! States are bytes, not tokens: a cursor is a position in this machine plus
//! the tool it committed to and the bitset of parameters it has written. A
//! set of cursors advances one byte at a time, and a token is admissible
//! exactly when feeding its bytes leaves at least one cursor alive. Turning
//! that into a vocabulary mask is [`crate::vocab`]'s job.

mod builder;
mod json;

use smallvec::SmallVec;

use crate::spec::ToolSpec;
use crate::syntax::CallSyntax;
use builder::Builder;

/// Parameters past this index lose their no-repeat and required-present
/// guards, because the cursor tracks written parameters in one word.
///
/// No tool this server has been offered comes close; the cap is here so a
/// pathological schema degrades to "structure enforced, bookkeeping
/// dropped" rather than being refused or mis-tracked.
const TRACKED_PARAMS: usize = 64;

#[derive(Debug, Clone)]
enum State {
    /// Consume exactly this byte.
    Byte { byte: u8, next: u32 },
    /// Epsilon: any of these.
    Split { alts: SmallVec<[u32; 4]> },
    /// Epsilon: commit the cursor to a tool.
    EnterTool { tool: u16, next: u32 },
    /// Epsilon: write parameter `param`, if it has not been written yet.
    Mark { param: u8, next: u32 },
    /// Epsilon: pass only once every required parameter has been written.
    RequireAll { next: u32 },
    /// Free bytes, `k` of the value's delimiter matched so far, leaving on
    /// the last one.
    Until { k: u8, next: u32 },
    /// Consume one byte of `set`, a bit a byte below 128.
    OneOf { set: u128, next: u32 },
    /// Inside a JSON string: leaves on the quote, or to `escape` on a
    /// backslash, and refuses a control byte.
    Str { escape: u32, next: u32 },
    /// Epsilon: enter an object or an array.
    Push { object: bool, next: u32 },
    /// Epsilon: leave the innermost one.
    Pop { next: u32 },
    /// Epsilon: go on by what the cursor is inside of, or, outside of
    /// everything, to where its value ends.
    Inside { object: u32, array: u32 },
    /// Epsilon: read a JSON value at `value`, then go on at `then`.
    Value { value: u32, then: u32 },
    /// The grammar is satisfied; only end-of-generation may follow.
    Accept,
}

/// One live position in the machine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Cursor {
    state: u32,
    /// The tool this cursor committed to, once past `EnterTool`.
    tool: u16,
    /// Parameters already written, by index into that tool's list.
    written: u64,
    /// The objects (a one) and arrays this cursor is inside of, innermost
    /// lowest, and how many.
    nesting: u64,
    depth: u8,
    /// Where the JSON value it is in ends.
    then: u32,
}

/// A compiled tool-call grammar. Immutable, and shared by every request that
/// offered the same tools.
#[derive(Debug)]
pub struct Machine {
    states: Vec<State>,
    root: u32,
    /// Per tool, the parameters that must be written before the call closes.
    required: Vec<u64>,
    /// The delimiter that closes every parameter value
    /// ([`CallSyntax::value_close`]). For a raw-text value it is also the
    /// terminator of llama.cpp's Aho-Corasick "including" grammar
    /// (`gbnf_including_grammar`), which stops at its *first* occurrence —
    /// so a text value cannot contain one.
    delimiter: Vec<u8>,
    /// KMP failure function over `delimiter`.
    fallback: Vec<u8>,
    /// The strings whose appearance in the output arms the constraint:
    /// what opens a call, and in the XML format, where the opening line is
    /// at times left out, `<function=NAME>` for each tool. llama.cpp's
    /// `grammar_triggers`, and for the same reason — matching a bare
    /// `<function` would eat prose like `#include <functional>`.
    triggers: Vec<Vec<u8>>,
}

/// Scratch the stepping functions reuse, so advancing a cursor set allocates
/// nothing on the decode path.
#[derive(Debug, Default)]
pub(crate) struct StepScratch {
    work: Vec<Cursor>,
    out: Vec<Cursor>,
}

impl Machine {
    /// Compile the grammar for the tools a request offered, in the markup
    /// the model writes calls in.
    ///
    /// `parallel` allows more than one call in a turn, which is llama.cpp's
    /// `parallel_tool_calls` — with it off, the grammar accepts exactly one.
    pub fn compile(syntax: &CallSyntax, tools: &[ToolSpec], parallel: bool) -> Self {
        let delimiter = syntax.value_close().as_bytes().to_vec();
        let mut builder = Builder::new(delimiter.clone());
        let (root, triggers) = match syntax {
            CallSyntax::Xml => {
                let mut triggers = vec![b"<tool_call>".to_vec()];
                triggers.extend(
                    tools
                        .iter()
                        .map(|tool| format!("<function={}>", tool.name).into_bytes()),
                );
                (builder.xml(tools, parallel), triggers)
            }
            CallSyntax::ArgTags(tags) => (
                builder.arg_tags(tags, tools, parallel),
                [&tags.calls, &tags.call]
                    .map(|tag| tag.open.clone().into_bytes())
                    .to_vec(),
            ),
            CallSyntax::Json => (builder.json(tools, parallel), vec![json::CALL.to_vec()]),
        };
        Self {
            states: builder.states,
            root,
            required: builder.required,
            fallback: kmp_fallback(&delimiter),
            delimiter,
            triggers,
        }
    }

    /// The strings whose appearance in the output arms the constraint.
    pub fn triggers(&self) -> &[Vec<u8>] {
        &self.triggers
    }

    /// The cursor set at the start of a call, epsilon-closed.
    pub(crate) fn start(&self, scratch: &mut StepScratch) -> Vec<Cursor> {
        let mut cursors = vec![Cursor {
            state: self.root,
            tool: u16::MAX,
            written: 0,
            nesting: 0,
            depth: 0,
            then: 0,
        }];
        self.close(&mut cursors, scratch);
        cursors
    }

    /// Advance every cursor over one byte. Returns whether any survived.
    pub(crate) fn step(
        &self,
        cursors: &mut Vec<Cursor>,
        byte: u8,
        scratch: &mut StepScratch,
    ) -> bool {
        scratch.out.clear();
        for cursor in cursors.iter() {
            match &self.states[cursor.state as usize] {
                State::Byte { byte: want, next } if *want == byte => {
                    push_unique(
                        &mut scratch.out,
                        Cursor {
                            state: *next,
                            ..*cursor
                        },
                    );
                }
                State::Until { k, next } => {
                    let k = self.advance_close(*k, byte);
                    let state = if k as usize == self.delimiter.len() {
                        *next
                    } else {
                        // `Until` states are laid out consecutively from
                        // `k == 0`, so the one for `k` is a fixed offset back.
                        cursor.state - u32::from(self.until_k(cursor.state)) + u32::from(k)
                    };
                    push_unique(&mut scratch.out, Cursor { state, ..*cursor });
                }
                State::OneOf { set, next } if byte < 128 && set >> byte & 1 == 1 => {
                    let state = *next;
                    push_unique(&mut scratch.out, Cursor { state, ..*cursor });
                }
                State::Str { escape, next } if byte >= 0x20 => {
                    let state = match byte {
                        b'"' => *next,
                        b'\\' => *escape,
                        _ => cursor.state,
                    };
                    push_unique(&mut scratch.out, Cursor { state, ..*cursor });
                }
                _ => {}
            }
        }
        cursors.clear();
        cursors.append(&mut scratch.out);
        self.close(cursors, scratch);
        !cursors.is_empty()
    }

    /// Whether the machine is satisfied here, so the model may stop.
    pub(crate) fn accepts_end(&self, cursors: &[Cursor]) -> bool {
        cursors
            .iter()
            .any(|cursor| matches!(self.states[cursor.state as usize], State::Accept))
    }

    /// Whether every cursor sits in free text with nothing of the delimiter
    /// matched, which is the state a long parameter value spends most of its
    /// bytes in and the one worth a shortcut in the mask.
    pub(crate) fn is_free_text(&self, cursors: &[Cursor]) -> bool {
        cursors.iter().all(|cursor| {
            matches!(
                self.states[cursor.state as usize],
                State::Until { k: 0, .. }
            )
        })
    }

    /// Whether every cursor is inside a JSON string, the same shortcut's
    /// case in the other syntax.
    pub(crate) fn is_json_text(&self, cursors: &[Cursor]) -> bool {
        cursors
            .iter()
            .all(|cursor| matches!(self.states[cursor.state as usize], State::Str { .. }))
    }

    /// The `k` of an `Until` state.
    fn until_k(&self, state: u32) -> u8 {
        match self.states[state as usize] {
            State::Until { k, .. } => k,
            _ => unreachable!("only called on an Until state"),
        }
    }

    /// The first byte of the delimiter that ends a free-text value.
    pub(crate) fn delimiter_start(&self) -> u8 {
        self.delimiter[0]
    }

    /// One byte of the Aho-Corasick scan for the delimiter.
    fn advance_close(&self, mut k: u8, byte: u8) -> u8 {
        loop {
            if byte == self.delimiter[k as usize] {
                return k + 1;
            }
            if k == 0 {
                return 0;
            }
            k = self.fallback[k as usize];
        }
    }

    /// Expand epsilon states in place, leaving only byte-consuming ones.
    fn close(&self, cursors: &mut Vec<Cursor>, scratch: &mut StepScratch) {
        scratch.work.clear();
        scratch.work.append(cursors);
        while let Some(cursor) = scratch.work.pop() {
            match &self.states[cursor.state as usize] {
                State::Byte { .. }
                | State::OneOf { .. }
                | State::Str { .. }
                | State::Until { .. }
                | State::Accept => {
                    push_unique(cursors, cursor);
                }
                State::Split { alts } => {
                    for &alt in alts {
                        scratch.work.push(Cursor {
                            state: alt,
                            ..cursor
                        });
                    }
                }
                State::EnterTool { tool, next } => scratch.work.push(Cursor {
                    state: *next,
                    tool: *tool,
                    written: 0,
                    ..cursor
                }),
                State::Push { object, next } => {
                    // Deeper than the word holds is refused, not guessed at.
                    if u32::from(cursor.depth) < u64::BITS {
                        scratch.work.push(Cursor {
                            state: *next,
                            nesting: cursor.nesting << 1 | u64::from(*object),
                            depth: cursor.depth + 1,
                            ..cursor
                        });
                    }
                }
                State::Pop { next } => scratch.work.push(Cursor {
                    state: *next,
                    nesting: cursor.nesting >> 1,
                    depth: cursor.depth - 1,
                    ..cursor
                }),
                State::Inside { object, array } => scratch.work.push(Cursor {
                    state: match (cursor.depth, cursor.nesting & 1) {
                        (0, _) => cursor.then,
                        (_, 1) => *object,
                        _ => *array,
                    },
                    ..cursor
                }),
                State::Value { value, then } => scratch.work.push(Cursor {
                    state: *value,
                    then: *then,
                    ..cursor
                }),
                State::Mark { param, next } => {
                    let bit = param_bit(*param);
                    if cursor.written & bit == 0 {
                        scratch.work.push(Cursor {
                            state: *next,
                            written: cursor.written | bit,
                            ..cursor
                        });
                    }
                }
                State::RequireAll { next } => {
                    let required = self.required[cursor.tool as usize];
                    if cursor.written & required == required {
                        scratch.work.push(Cursor {
                            state: *next,
                            ..cursor
                        });
                    }
                }
            }
        }
    }
}

/// The bit a parameter index occupies, or none once past [`TRACKED_PARAMS`].
fn param_bit(param: u8) -> u64 {
    if (param as usize) < TRACKED_PARAMS {
        1 << param
    } else {
        0
    }
}

fn push_unique(cursors: &mut Vec<Cursor>, cursor: Cursor) {
    if !cursors.contains(&cursor) {
        cursors.push(cursor);
    }
}

/// The KMP failure function: for each prefix length, the longest proper
/// border, so a mismatch can fall back without rescanning.
fn kmp_fallback(needle: &[u8]) -> Vec<u8> {
    let mut fallback = vec![0u8; needle.len() + 1];
    let mut border = 0usize;
    for at in 1..needle.len() {
        while border > 0 && needle[at] != needle[border] {
            border = fallback[border] as usize;
        }
        if needle[at] == needle[border] {
            border += 1;
        }
        fallback[at + 1] = border as u8;
    }
    fallback
}

#[cfg(test)]
mod arg_tags_tests;
#[cfg(test)]
mod tests;
