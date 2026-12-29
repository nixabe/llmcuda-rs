//! What the dialects ask in different words and this server does one way:
//! which tools to offer, how hard to think, and what it does not do.

use serde_json::Value;
use tracing::warn;

use super::chat::unsupported_tool_choice;
use super::error::{ApiError, Dialect};
use super::jinja::NO_THINK;
use super::tools::{OfferedTools, ToolDefinition};

/// Which of a request's tools its `tool_choice` lets the model see.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Offer {
    All,
    Nothing,
    /// These, by the names the prompt has them under.
    Only(Vec<String>),
}

impl Offer {
    /// OpenAI's `tool_choice`: a word, or an object.
    ///
    /// `allowed_tools` holds its list in an object of the same name in a chat
    /// completion and beside its `type` in a response, and asks for no more
    /// than a shorter list where its mode is `auto`.
    pub(crate) fn of_openai(choice: Option<&Value>) -> Result<Self, ApiError> {
        let refused = |choice: &str| Err(unsupported_tool_choice(Dialect::OpenAi, choice));
        let object = match choice {
            None | Some(Value::Null) => return Ok(Self::All),
            Some(Value::String(word)) => {
                return match word.as_str() {
                    "auto" => Ok(Self::All),
                    "none" => Ok(Self::Nothing),
                    word => refused(word),
                };
            }
            Some(object) => object,
        };
        if object.get("type").and_then(Value::as_str) != Some("allowed_tools") {
            return refused("a named function");
        }
        let allowed = object.get("allowed_tools").unwrap_or(object);
        match allowed.get("mode").and_then(Value::as_str) {
            None | Some("auto") => {}
            Some(mode) => return refused(&format!("allowed_tools: {mode}")),
        }
        let tools = allowed.get("tools").and_then(Value::as_array);
        let tools = tools.ok_or_else(|| {
            ApiError::bad_request(
                Dialect::OpenAi,
                "`tool_choice` `allowed_tools` needs a `tools` array",
            )
        })?;
        let name = |tool: &Value| {
            let function = tool.get("function").unwrap_or(tool);
            let name = function.get("name")?.as_str()?;
            Some(match tool.get("namespace").and_then(Value::as_str) {
                Some(namespace) => format!("{namespace}.{name}"),
                None => name.to_owned(),
            })
        };
        Ok(Self::Only(tools.iter().filter_map(name).collect()))
    }

    /// The definitions to put in the prompt, of those the request sent.
    pub(crate) fn of(&self, offered: OfferedTools) -> Vec<ToolDefinition> {
        warn_unsupported(&offered);
        let mut tools = offered.definitions;
        match self {
            Self::All => {}
            Self::Nothing => tools.clear(),
            Self::Only(names) => tools.retain(|tool| names.contains(&tool.name)),
        }
        tools
    }
}

/// Report tools this server dropped because it cannot serve them.
///
/// At `warn` so it appears by default. The request still serves — refusing it
/// outright would take the caller's own function tools down with the hosted
/// one — but a harness that actually needed the dropped tool would otherwise
/// only discover it as a worse answer, with nothing to point at.
fn warn_unsupported(offered: &OfferedTools) {
    if !offered.unsupported.is_empty() {
        warn!(
            "dropped {} kind(s) of tool this server does not serve: {}; serving the {} function \
             tool(s) offered alongside them",
            offered.unsupported.len(),
            offered.unsupported.join(", "),
            offered.definitions.len(),
        );
    }
}

/// Whether an effort is a way of asking for none.
pub(crate) fn is_off(level: &str) -> bool {
    matches!(level, "none" | "minimal" | "off" | NO_THINK)
}

/// Whether a request thinks, and at what effort.
///
/// `switch` decides whether, when the request has one. Otherwise a named
/// effort does: `none`, `off` and OpenAI's `minimal` are no thinking
/// (llama.cpp reads the first two so, `tools/server/server-common.cpp`), and
/// so is the level a template calls [`NO_THINK`]; any other level is
/// thinking, whatever the server's default.
pub(crate) fn reasoning(
    switch: Option<bool>,
    effort: Option<String>,
    default: bool,
) -> (bool, Option<String>) {
    let off = effort.as_deref().is_some_and(is_off);
    let thinking = switch.unwrap_or(if effort.is_some() { !off } else { default });
    // `none` and `minimal` are not levels of any template here, and
    // `no_think` with thinking asked for beside it would close a block the
    // caller wants open; `off` is left for the template to refuse.
    let named = |level: &String| !matches!(level.as_str(), "none" | "minimal" | NO_THINK);
    (thinking, effort.filter(named))
}

/// Whether a field asks for something: it is there, and is not one of the
/// spellings of nothing.
pub(crate) fn asks(field: Option<&Value>) -> bool {
    match field {
        None | Some(Value::Null | Value::Bool(false)) => false,
        Some(Value::Number(number)) => number.as_f64() != Some(0.0),
        Some(Value::Object(members)) => !members.is_empty(),
        Some(Value::Array(items)) => !items.is_empty(),
        Some(Value::String(text)) => !text.is_empty(),
        Some(Value::Bool(true)) => true,
    }
}

/// Refuse the first of `fields` that asks for something, with why.
///
/// For what would change the shape of the answer, or what it is an answer to.
pub(crate) fn refuse(
    dialect: Dialect,
    fields: &[(&str, Option<&Value>, &str)],
) -> Result<(), ApiError> {
    match fields.iter().find(|(_, field, _)| asks(*field)) {
        Some((name, _, why)) => Err(ApiError::bad_request(
            dialect,
            format!("`{name}` is not supported: {why}"),
        )),
        None => Ok(()),
    }
}

/// Say which of `fields` asked for something this server does not do.
pub(crate) fn warn_ignored(fields: &[(&str, Option<&Value>)]) {
    let ignored = fields.iter().filter(|(_, field)| asks(*field));
    let names: Vec<&str> = ignored.map(|(name, _)| *name).collect();
    if !names.is_empty() {
        warn!("a request's {} had no effect", names.join(", "));
    }
}

/// Say that a reply's format was asked for and is not held to.
///
/// `format` is OpenAI's `response_format` or what the other dialects nest
/// under `format`; plain `text` is what a reply is anyway.
pub(crate) fn warn_format(format: Option<&Value>) {
    let kind = format.and_then(|format| format.get("type"));
    if let Some(kind) = kind.and_then(Value::as_str).filter(|kind| *kind != "text") {
        warn!(
            "a request asked for a `{kind}` reply: nothing holds the model to it but what the \
             prompt says"
        );
    }
}

/// A sampling parameter as JSON writes it: `0.7`, where widening the `f32`
/// would write `0.699999988079071`.
pub(crate) fn decimal(value: f32) -> Value {
    let shortest: Option<f64> = value.to_string().parse().ok();
    shortest.map_or(Value::Null, Value::from)
}

#[cfg(test)]
mod tests;
