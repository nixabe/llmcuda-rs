//! The grammar of a call whose arguments are one JSON object.
//!
//! ```text
//! root    := call call*
//! call    := "[TOOL_CALLS]" NAME "[ARGS]" "{" ws members ws "}"
//! members := <required parameters, in any order> <optional ones>, commas between
//! member  := PNAME-as-JSON ws ":" ws value
//! ```
//!
//! The shape is llama.cpp's for Mistral's templates
//! (`common/parsers/ministral3.cpp`), whose arguments are held to the
//! tool's JSON schema. Here a parameter's own type is held to: a string, a
//! number, a boolean, one of an enum's literals, or an object or array of
//! any valid JSON, whose inside the schema no longer decides. Parameters
//! come in any order, where llama.cpp's fixes the schema's.

use smallvec::SmallVec;

use super::builder::Builder;
use super::{State, param_bit};
use crate::spec::{JsonSpec, ToolSpec};

/// What opens a call, and what ends its name.
pub(super) const CALL: &[u8] = b"[TOOL_CALLS]";
const ARGS: &[u8] = b"[ARGS]";

/// Most spaces after a newline: whitespace a model could otherwise write
/// for ever.
const INDENT: usize = 20;

/// Where each kind of value begins, all ending where the cursor's value
/// does ([`State::Value`]).
struct Values {
    any: u32,
    object: u32,
    array: u32,
}

impl Builder {
    /// No whitespace, a space, or a newline and an indent.
    fn space(&mut self, next: u32) -> u32 {
        let indent = (0..INDENT).fold(next, |rest, _| {
            let more = self.one_of(b" \t", rest);
            self.split([next, more])
        });
        let line = self.add(State::Byte {
            byte: b'\n',
            next: indent,
        });
        let one = self.add(State::Byte { byte: b' ', next });
        self.split([next, one, line])
    }

    /// A JSON string from its opening quote.
    fn string(&mut self, next: u32) -> u32 {
        let escape = self.later();
        let body = self.add(State::Str { escape, next });
        let hex = (0..4).fold(body, |rest, _| self.one_of(b"0123456789abcdefABCDEF", rest));
        let unicode = self.add(State::Byte {
            byte: b'u',
            next: hex,
        });
        let simple = self.one_of(b"\"\\/bfnrt", body);
        self.branch(escape, [unicode, simple]);
        self.add(State::Byte {
            byte: b'"',
            next: body,
        })
    }

    /// Any JSON value.
    fn values(&mut self) -> Values {
        let any = self.later();
        // After a value: a comma and the next, or the end of what it is in.
        let (more_members, more_items) = (self.later(), self.later());
        let after = self.add(State::Inside {
            object: more_members,
            array: more_items,
        });
        let pop = self.add(State::Pop { next: after });
        let end_object = self.add(State::Byte {
            byte: b'}',
            next: pop,
        });
        let end_array = self.add(State::Byte {
            byte: b']',
            next: pop,
        });

        let spaced_any = self.space(any);
        let colon = self.add(State::Byte {
            byte: b':',
            next: spaced_any,
        });
        let colon = self.space(colon);
        let member = self.string(colon);
        for (more, next, end) in [
            (more_members, member, end_object),
            (more_items, any, end_array),
        ] {
            let next = self.space(next);
            let comma = self.add(State::Byte { byte: b',', next });
            let either = self.split([comma, end]);
            let either = self.space(either);
            self.branch(more, [either]);
        }

        let first_member = self.split([member, end_object]);
        let first_member = self.space(first_member);
        let inside = self.add(State::Push {
            object: true,
            next: first_member,
        });
        let object = self.add(State::Byte {
            byte: b'{',
            next: inside,
        });
        let first_item = self.split([any, end_array]);
        let first_item = self.space(first_item);
        let inside = self.add(State::Push {
            object: false,
            next: first_item,
        });
        let array = self.add(State::Byte {
            byte: b'[',
            next: inside,
        });
        let string = self.string(after);
        let number = self.number(after, true);
        let words: Vec<u32> = [&b"true"[..], b"false", b"null"]
            .iter()
            .map(|word| self.literal(word, after))
            .collect();
        self.branch(
            any,
            [object, array, string, number].into_iter().chain(words),
        );
        Values { any, object, array }
    }

    /// One parameter's value, ending at `then`.
    fn json_value(&mut self, spec: &JsonSpec, values: &Values, then: u32) -> u32 {
        let value = match spec {
            JsonSpec::Any => values.any,
            JsonSpec::Object => values.object,
            JsonSpec::Array => values.array,
            JsonSpec::String => return self.string(then),
            JsonSpec::Integer => return self.number(then, false),
            JsonSpec::Number => return self.number(then, true),
            JsonSpec::Literals(literals) => {
                let alts: Vec<u32> = literals
                    .iter()
                    .map(|literal| self.literal(literal.as_bytes(), then))
                    .collect();
                return self.split(alts);
            }
        };
        self.add(State::Value { value, then })
    }

    /// The arguments of one tool, ending at `after`.
    fn arguments(&mut self, tool: &ToolSpec, values: &Values, after: u32) -> u32 {
        // A schema that names no property takes any object.
        if tool.params.is_empty() {
            return self.add(State::Value {
                value: values.object,
                then: after,
            });
        }
        let close = self.add(State::Byte {
            byte: b'}',
            next: after,
        });
        let close = self.add(State::RequireAll { next: close });
        let member = self.later();
        let next = self.space(member);
        let comma = self.add(State::Byte { byte: b',', next });
        let more = self.split([comma, close]);
        let more = self.space(more);
        let mut members = SmallVec::<[u32; 4]>::new();
        for (index, param) in tool.params.iter().enumerate() {
            let value = self.json_value(&param.json, values, more);
            let value = self.space(value);
            let colon = self.add(State::Byte {
                byte: b':',
                next: value,
            });
            let colon = self.space(colon);
            let name = serde_json::to_string(&param.name).expect("a string serializes");
            let name = self.literal(name.as_bytes(), colon);
            members.push(self.add(State::Mark {
                param: index as u8,
                next: name,
            }));
        }
        self.branch(member, members);
        let first = self.split([member, close]);
        let first = self.space(first);
        self.add(State::Byte {
            byte: b'{',
            next: first,
        })
    }

    /// The grammar of [`crate::CallSyntax::Json`]; its first state.
    pub(super) fn json(&mut self, tools: &[ToolSpec], parallel: bool) -> u32 {
        let values = self.values();
        let accept = self.add(State::Accept);
        let after = self.later();
        let mut names = Vec::with_capacity(tools.len());
        for (index, tool) in tools.iter().enumerate() {
            let required = tool.params.iter().enumerate().filter(|(_, p)| p.required);
            self.required
                .push(required.fold(0, |all, (i, _)| all | param_bit(i as u8)));
            let arguments = self.arguments(tool, &values, after);
            let opened = self.literal(ARGS, arguments);
            let named = self.literal(tool.name.as_bytes(), opened);
            names.push(self.add(State::EnterTool {
                tool: index as u16,
                next: named,
            }));
        }
        let name = self.split(names);
        let call = self.literal(CALL, name);
        if parallel {
            self.branch(after, [accept, call]);
        } else {
            self.branch(after, [accept]);
        }
        call
    }
}
