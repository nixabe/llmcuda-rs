//! One call's body, in each model's spelling.

use std::collections::HashMap;

use llmcuda_grammar::ArgTags;
use llmcuda_server::sandbox::ToolCall as ParsedToolCall;
use serde_json::{Map, Value};

/// Why the text before a call's closing tag is not a call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum NotCall {
    /// It ends inside a value: the tag is part of what the model is writing,
    /// a file with calls in it, say, and the call goes on.
    InValue,
    /// It does not follow the format.
    Malformed,
}

use NotCall::{InValue, Malformed};

/// Where the first `close` is that has one of `next` after it, whitespace
/// aside: a value may hold the tag that ends it, and what follows the real
/// one is the call's.
fn closer(text: &str, close: &str, next: [&str; 2]) -> Option<usize> {
    let mut ends = text.match_indices(close).map(|(at, _)| at);
    ends.find(|at| {
        let after = text[at + close.len()..].trim_start();
        next.iter().any(|next| after.starts_with(next))
    })
}

/// The text of an attribute the Muse template escaped (`esc_attr`).
fn unescape_attr(text: &str) -> String {
    text.replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&amp;", "&")
}

/// One `muse-glimmer` tool call message's body:
///
/// ```text
/// <atem:function_calls>
/// <atem:invoke name="NAME">
/// <atem:parameter name="KEY">VALUE</atem:parameter>
/// </atem:invoke>
/// </atem:function_calls>
/// ```
///
/// Values are typed as llama.cpp's parser types them
/// (`common/parsers/muse-glimmer.cpp`): verbatim where the tool's schema
/// says string, JSON otherwise, the raw text kept when it does not parse.
/// `None` means the body does not follow the format, or names a tool that
/// was not offered, and should be shown as text.
pub(crate) fn parse_atem_call(
    raw: &str,
    schemas: &HashMap<String, HashMap<String, bool>>,
) -> Option<ParsedToolCall> {
    let mut rest = raw
        .trim()
        .strip_prefix("<atem:function_calls>")?
        .trim_start();
    rest = rest.strip_prefix("<atem:invoke name=\"")?;
    let name_end = rest.find("\">")?;
    let name = unescape_attr(&rest[..name_end]);
    rest = &rest[name_end + 2..];
    let string_params = schemas.get(&name)?;
    let mut arguments = Map::new();
    loop {
        rest = rest.trim_start();
        if let Some(after) = rest.strip_prefix("</atem:invoke>") {
            let after = after.trim_start().strip_prefix("</atem:function_calls>")?;
            if !after.trim().is_empty() {
                return None;
            }
            return Some(ParsedToolCall { name, arguments });
        }
        rest = rest.strip_prefix("<atem:parameter name=\"")?;
        let key_end = rest.find("\">")?;
        let key = unescape_attr(&rest[..key_end]);
        rest = &rest[key_end + 2..];
        let next = ["<atem:parameter name=\"", "</atem:invoke>"];
        let value_end = closer(rest, "</atem:parameter>", next)?;
        let value = &rest[..value_end];
        rest = &rest[value_end + "</atem:parameter>".len()..];
        let is_string = string_params.get(&key).copied().unwrap_or(false);
        let parsed = if is_string {
            Value::String(value.to_owned())
        } else {
            serde_json::from_str(value.trim()).unwrap_or_else(|_| Value::String(value.to_owned()))
        };
        if arguments.insert(key, parsed).is_some() {
            return None;
        }
    }
}

/// Parse the inside of one `<tool_call>` block, `<function=...>` included.
///
/// A block that is [`Malformed`] should be shown to the caller as text.
pub(super) fn parse_call(
    raw: &str,
    schemas: &HashMap<String, HashMap<String, bool>>,
) -> Result<ParsedToolCall, NotCall> {
    let mut rest = raw.trim_start();
    rest = rest.strip_prefix("<function=").ok_or(Malformed)?;
    let name_end = rest.find('>').ok_or(Malformed)?;
    let name = &rest[..name_end];
    if name.is_empty() || name.contains(['<', '\n']) {
        return Err(Malformed);
    }
    rest = &rest[name_end + 1..];
    let string_params = schemas.get(name).ok_or(Malformed)?;

    let mut arguments = Map::new();
    loop {
        rest = rest.trim_start();
        if let Some(after) = rest.strip_prefix("</function>") {
            if !after.trim().is_empty() {
                return Err(Malformed);
            }
            return Ok(ParsedToolCall {
                name: name.to_owned(),
                arguments,
            });
        }
        rest = rest.strip_prefix("<parameter=").ok_or(Malformed)?;
        let key_end = rest.find('>').ok_or(Malformed)?;
        let key = rest[..key_end].to_owned();
        if key.is_empty() || key.contains(['<', '\n']) {
            return Err(Malformed);
        }
        rest = &rest[key_end + 1..];
        // The template writes `<parameter=k>\n` value `\n</parameter>\n`; the
        // newlines belong to the markup, not the value. The grammar holds the
        // model to that (`llmcuda_grammar`), so what ends a value written so
        // is all of it, and a tag without the newlines is the value's own.
        let value;
        (value, rest) = if let Some(written) = rest.strip_prefix('\n') {
            written.split_once("\n</parameter>\n").ok_or(InValue)?
        } else {
            let next = ["<parameter=", "</function>"];
            let end = closer(rest, "</parameter>", next).ok_or(Malformed)?;
            let value = &rest[..end];
            let after = &rest[end + "</parameter>".len()..];
            (value.strip_suffix('\n').unwrap_or(value), after)
        };

        // Typing follows llama.cpp (`common/parsers/qwen3-coder.cpp`,
        // `common_chat_params_init_qwen3_coder`): a schema that says
        // `string` takes the text verbatim; anything else is JSON, with the
        // raw text kept when it does not parse.
        let is_string = string_params.get(&key).copied().unwrap_or(false);
        let parsed = if is_string {
            Value::String(value.to_owned())
        } else {
            serde_json::from_str(value.trim()).unwrap_or_else(|_| Value::String(value.to_owned()))
        };
        if arguments.insert(key, parsed).is_some() {
            return Err(Malformed);
        }
    }
}

/// IFM's default XML tool-call format (and its JSON alternative).
pub(super) fn parse_ifm_call(
    raw: &str,
    schemas: &HashMap<String, HashMap<String, bool>>,
) -> Option<ParsedToolCall> {
    let raw = raw.trim();
    if raw.starts_with('{') {
        let value: Value = serde_json::from_str(raw).ok()?;
        let name = value.get("name")?.as_str()?;
        schemas.get(name)?;
        return Some(ParsedToolCall {
            name: name.to_owned(),
            arguments: value.get("arguments")?.as_object()?.clone(),
        });
    }
    let tags = KeyedTags {
        key: ("<ifm|arg_key>", "</ifm|arg_key>"),
        kind: Some(("<ifm|arg_type>", "</ifm|arg_type>")),
        value: ("<ifm|arg_value>", "</ifm|arg_value>"),
    };
    // No grammar holds these calls to their markup, so a value without an end
    // is more likely one the model forgot than one with the tag in it.
    parse_keyed_call(raw, tags, schemas).ok()
}

/// The inside of one [`CallSyntax::ArgTags`](llmcuda_grammar::CallSyntax)
/// call: `NAME<arg_key>KEY</arg_key><arg_value>VALUE</arg_value>..`.
pub(super) fn parse_arg_tags_call(
    raw: &str,
    tags: &ArgTags,
    schemas: &HashMap<String, HashMap<String, bool>>,
) -> Result<ParsedToolCall, NotCall> {
    let tags = KeyedTags {
        key: (&tags.key.open, &tags.key.close),
        kind: None,
        value: (&tags.value.open, &tags.value.close),
    };
    parse_keyed_call(raw, tags, schemas)
}

/// What is around a call's keys and values, `(open, close)` each.
struct KeyedTags<'a> {
    key: (&'a str, &'a str),
    /// The type some models write between the two, which may be left out.
    kind: Option<(&'a str, &'a str)>,
    value: (&'a str, &'a str),
}

/// A name and its tagged keys and values, whitespace between the tags
/// allowed. Values are typed as in [`parse_call`].
fn parse_keyed_call(
    raw: &str,
    tags: KeyedTags<'_>,
    schemas: &HashMap<String, HashMap<String, bool>>,
) -> Result<ParsedToolCall, NotCall> {
    /// What is between a pair of tags `text` begins with, and what follows.
    fn between<'a>(text: &'a str, (open, close): (&str, &str)) -> Option<(&'a str, &'a str)> {
        text.trim_start().strip_prefix(open)?.split_once(close)
    }
    let end = raw.find(tags.key.0).unwrap_or(raw.len());
    let name = raw[..end].trim();
    let types = schemas.get(name).ok_or(Malformed)?;
    let mut rest = &raw[end..];
    let mut arguments = Map::new();
    while !rest.trim().is_empty() {
        let (key, after) = between(rest, tags.key).ok_or(Malformed)?;
        let key = key.trim().to_owned();
        if key.is_empty() {
            return Err(Malformed);
        }
        let after = tags
            .kind
            .and_then(|kind| between(after, kind))
            .map_or(after, |(_, after)| after);
        let opened = after.trim_start().starts_with(tags.value.0);
        let unended = if opened { InValue } else { Malformed };
        let (value, after) = between(after, tags.value).ok_or(unended)?;
        let value = if types.get(&key) == Some(&true) {
            Value::String(value.to_owned())
        } else {
            serde_json::from_str(value.trim()).unwrap_or_else(|_| Value::String(value.to_owned()))
        };
        if arguments.insert(key, value).is_some() {
            return Err(Malformed);
        }
        rest = after;
    }
    Ok(ParsedToolCall {
        name: name.to_owned(),
        arguments,
    })
}
