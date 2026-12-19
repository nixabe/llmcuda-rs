//! Tool calling: definitions in three dialects, one prompt shape, and the
//! parser that turns the model's `<tool_call>` markup back into structured
//! calls.
//!
//! Qwen3.6's template (the GGUF's `tokenizer.chat_template`) speaks the
//! XML-parameter format Qwen3-Coder introduced, and which Qwen3.6 kept:
//!
//! ```text
//! <tool_call>
//! <function=get_weather>
//! <parameter=city>
//! Paris
//! </parameter>
//! </function>
//! </tool_call>
//! ```
//!
//! The parsing rules follow llama.cpp's parser for this format — which it
//! selects by what the template contains rather than by the model's name, so
//! Qwen3.6 takes it (`common/chat.cpp` selects
//! `common_chat_params_init_qwen3_coder`, in
//! `common/parsers/qwen3-coder.cpp`): a parameter
//! whose schema type is `string` takes the raw text between its tags, any
//! other parameter is parsed as JSON, and a call may open with a bare
//! `<function=name>` — for a *known* name only — because the model
//! occasionally omits the `<tool_call>` line. Matching only known names is
//! what keeps prose like `#include <functional>` from being eaten.
//!
//! A block that does not parse is returned to the client as plain text
//! rather than dropped: the caller can at least see what the model said.

use std::collections::HashMap;
use std::sync::Arc;

use llmcuda_grammar::{ToolGrammar, ToolSpec, Vocab};
use serde_json::{Map, Value, json};

/// One tool the caller offered, in the shape the prompt and the parser need.
#[derive(Debug, Clone)]
pub(crate) struct ToolDefinition {
    pub(crate) name: String,
    /// The `{"type":"function","function":{...}}` object rendered into the
    /// prompt's `<tools>` block, exactly as the template's `tool | tojson`
    /// renders whatever the caller passed.
    pub(crate) wrapper: Value,
    /// Parameter name → whether its declared schema type is `string`, which
    /// decides raw-text versus JSON parsing of the value.
    string_params: HashMap<String, bool>,
}

/// Whether a JSON schema fragment declares a plain string.
fn schema_is_string(schema: &Value) -> bool {
    match schema.get("type") {
        Some(Value::String(kind)) => kind == "string",
        Some(Value::Array(kinds)) => kinds
            .iter()
            .all(|kind| matches!(kind, Value::String(k) if k == "string" || k == "null")),
        _ => false,
    }
}

/// The tools a request offered, after dropping the ones this server cannot
/// serve.
///
/// A hosted tool — `web_search`, `file_search`, `code_interpreter`, an `mcp`
/// server, Anthropic's `web_search_*` — is executed by the provider, and
/// there is no provider here. Refusing the whole request over one is the
/// wrong failure: a harness that offers `web_search` alongside six function
/// tools would lose all seven.
///
/// So they are dropped and the rest are served. The drop is reported rather
/// than silent: the caller's own tools still work, and a `warn!` names what
/// went missing so a harness that genuinely needed it can be found out from
/// the log rather than from a wrong answer. Anything unrecognized is dropped
/// the same way, which keeps a tool type invented next year from taking a
/// working request down with it.
pub(crate) struct OfferedTools {
    pub(crate) definitions: Vec<ToolDefinition>,
    /// Distinct tool types dropped, in the order first seen.
    pub(crate) unsupported: Vec<String>,
}

impl OfferedTools {
    fn drop_kind(&mut self, kind: &str) {
        let kind = if kind.is_empty() { "(untyped)" } else { kind };
        if !self.unsupported.iter().any(|seen| seen == kind) {
            self.unsupported.push(kind.to_owned());
        }
    }

    fn kind_of(value: &Value) -> &str {
        value.get("type").and_then(Value::as_str).unwrap_or("")
    }

    /// Responses API: flat functions, and `namespace` groups of them.
    pub(crate) fn from_responses(values: &[Value]) -> Result<Self, String> {
        let mut offered = Self {
            definitions: Vec::new(),
            unsupported: Vec::new(),
        };
        for value in values {
            match Self::kind_of(value) {
                "function" | "namespace" => {
                    offered
                        .definitions
                        .extend(ToolDefinition::from_responses_entry(value)?);
                }
                kind => offered.drop_kind(kind),
            }
        }
        Ok(offered)
    }

    /// OpenAI chat completions: `{"type":"function","function":{…}}` or flat functions.
    pub(crate) fn from_openai(values: &[Value]) -> Result<Self, String> {
        let mut offered = Self {
            definitions: Vec::new(),
            unsupported: Vec::new(),
        };
        for value in values {
            match Self::kind_of(value) {
                "function" => {
                    offered
                        .definitions
                        .push(ToolDefinition::from_openai(value)?);
                }
                kind => offered.drop_kind(kind),
            }
        }
        Ok(offered)
    }

    /// Anthropic: client tools include `custom` / untyped tools carrying
    /// `input_schema` or `parameters`, as well as client-side tools like
    /// `bash_*`, `text_editor_*`, and `computer_*` used by Claude Code.
    /// Hosted server tools like `web_search_*` are dropped.
    pub(crate) fn from_anthropic(values: &[Value]) -> Result<Self, String> {
        let mut offered = Self {
            definitions: Vec::new(),
            unsupported: Vec::new(),
        };
        for value in values {
            let kind = Self::kind_of(value);
            if Self::is_anthropic_client_tool(kind, value) {
                offered
                    .definitions
                    .push(ToolDefinition::from_anthropic(value)?);
            } else {
                offered.drop_kind(kind);
            }
        }
        Ok(offered)
    }

    fn is_anthropic_client_tool(kind: &str, value: &Value) -> bool {
        kind.is_empty()
            || kind == "custom"
            || kind.starts_with("custom")
            || kind == "function"
            || kind.starts_with("bash")
            || kind.starts_with("text_editor")
            || kind.starts_with("computer")
            || value.get("input_schema").is_some()
            || value.get("parameters").is_some()
            || value.get("function").is_some()
    }
}

impl ToolDefinition {
    fn build(
        name: &str,
        description: Option<&Value>,
        parameters: Option<&Value>,
    ) -> Result<Self, String> {
        if name.is_empty() {
            return Err("a tool needs a non-empty `name`".to_owned());
        }
        if name.contains(['>', '<', '\n']) {
            return Err(format!(
                "tool name `{name}` cannot be rendered into the prompt's `<function=...>` markup"
            ));
        }
        let mut function = Map::new();
        function.insert("name".to_owned(), json!(name));
        // common/chat.cpp, common_chat_tools_parse_oaicompat and
        // common_chat_tools_to_json_oaicompat: even omitted fields reach the
        // template, as an empty description and an empty schema.
        function.insert(
            "description".to_owned(),
            description.cloned().unwrap_or(json!("")),
        );
        function.insert(
            "parameters".to_owned(),
            parameters.cloned().unwrap_or(json!({})),
        );
        let string_params = parameters
            .and_then(|parameters| parameters.get("properties"))
            .and_then(Value::as_object)
            .map(|properties| {
                properties
                    .iter()
                    .map(|(key, schema)| (key.clone(), schema_is_string(schema)))
                    .collect()
            })
            .unwrap_or_default();
        Ok(Self {
            name: name.to_owned(),
            wrapper: json!({ "type": "function", "function": Value::Object(function) }),
            string_params,
        })
    }

    /// An OpenAI chat tool: `{"type":"function","function":{...}}`.
    pub(crate) fn from_openai(value: &Value) -> Result<Self, String> {
        let function = value.get("function").unwrap_or(value);
        let name = function.get("name").and_then(Value::as_str).unwrap_or("");
        let description = function.get("description");
        let parameters = function
            .get("parameters")
            .or_else(|| function.get("input_schema"));
        Self::build(name, description, parameters)
    }

    /// An Anthropic tool: `{"name": ..., "input_schema": ...}` or built-in client tools like `bash_*`.
    pub(crate) fn from_anthropic(value: &Value) -> Result<Self, String> {
        let kind = value.get("type").and_then(Value::as_str).unwrap_or("");
        if !OfferedTools::is_anthropic_client_tool(kind, value) {
            return Err(format!(
                "server tools of type `{kind}` are not supported; send client tools (`name` + `input_schema`)"
            ));
        }
        let function = value.get("function").unwrap_or(value);
        let name = function.get("name").and_then(Value::as_str).unwrap_or("");
        let description = function.get("description");
        let parameters = function
            .get("input_schema")
            .or_else(|| function.get("parameters"));

        let (default_desc, default_params) = if kind.starts_with("bash") || name == "bash" {
            (
                Some(json!(
                    "Execute a bash command in a persistent shell environment."
                )),
                Some(json!({
                    "type": "object",
                    "properties": {
                        "command": {
                            "type": "string",
                            "description": "The command to run in the bash shell."
                        },
                        "restart": {
                            "type": "boolean",
                            "description": "Set to true to restart the bash session."
                        }
                    },
                    "required": ["command"]
                })),
            )
        } else if kind.starts_with("text_editor") || name == "str_replace_editor" {
            (
                Some(json!(
                    "Custom text editor tool for viewing, creating and editing files."
                )),
                Some(json!({
                    "type": "object",
                    "properties": {
                        "command": {
                            "type": "string",
                            "enum": ["view", "create", "str_replace", "insert", "undo_edit"],
                            "description": "The command to run."
                        },
                        "path": {
                            "type": "string",
                            "description": "The absolute path to the file or directory to view or edit."
                        },
                        "file_text": {
                            "type": "string",
                            "description": "The content of the file to create."
                        },
                        "old_str": {
                            "type": "string",
                            "description": "The string to replace."
                        },
                        "new_str": {
                            "type": "string",
                            "description": "The replacement string."
                        },
                        "insert_line": {
                            "type": "integer",
                            "description": "The line number to insert text at."
                        },
                        "view_range": {
                            "type": "array",
                            "items": { "type": "integer" },
                            "description": "The range of lines to view."
                        }
                    },
                    "required": ["command", "path"]
                })),
            )
        } else {
            (None, None)
        };

        let desc = description.or(default_desc.as_ref());
        let params = parameters.or(default_params.as_ref());

        Self::build(name, desc, params)
    }

    /// One entry of a Responses API `tools` array.
    ///
    /// Either a flat function, or a `namespace` group holding several — the
    /// shape harnesses use to keep a large tool surface from spending its
    /// whole budget on schemas. A group is flattened into its members, whose
    /// prompt names become `group.member` so two namespaces may each hold a
    /// `search` without colliding. The dotted name is split back apart when
    /// the call is served, because the wire format carries the namespace as
    /// its own field rather than as a prefix.
    ///
    /// `defer_loading` on a member is accepted and ignored: it exists so a
    /// schema can be fetched later by tool search, which this server does not
    /// implement. Every schema is offered up front instead, which costs
    /// prompt tokens and leaves the tool callable.
    pub(crate) fn from_responses_entry(value: &Value) -> Result<Vec<Self>, String> {
        match value.get("type").and_then(Value::as_str) {
            Some("namespace") => {
                let group = value
                    .get("name")
                    .and_then(Value::as_str)
                    .filter(|name| !name.is_empty())
                    .ok_or("a `namespace` tool needs a non-empty `name`")?;
                if group.contains('.') {
                    return Err(format!(
                        "namespace `{group}` cannot contain `.`; it separates the \
                         namespace from the tool name"
                    ));
                }
                value
                    .get("tools")
                    .and_then(Value::as_array)
                    .ok_or_else(|| format!("namespace `{group}` needs a `tools` array"))?
                    .iter()
                    .map(|tool| {
                        let kind = tool.get("type").and_then(Value::as_str).unwrap_or("");
                        if !kind.is_empty() && kind != "function" && kind != "custom" {
                            return Err(format!(
                                "namespace `{group}` may only hold `function` tools"
                            ));
                        }
                        let function = tool.get("function").unwrap_or(tool);
                        let name = function.get("name").and_then(Value::as_str).unwrap_or("");
                        Self::build(
                            &format!("{group}.{name}"),
                            function.get("description"),
                            function
                                .get("parameters")
                                .or_else(|| function.get("input_schema")),
                        )
                    })
                    .collect()
            }
            _ => Ok(vec![Self::from_responses(value)?]),
        }
    }

    /// A Responses API tool: flat `{"type":"function","name":...}` or nested `{"type":"function","function":...}`.
    pub(crate) fn from_responses(value: &Value) -> Result<Self, String> {
        let kind = value.get("type").and_then(Value::as_str).unwrap_or("");
        if !kind.is_empty() && kind != "function" && kind != "custom" {
            return Err(format!(
                "tools of type `{kind}` are not supported; this server executes nothing itself, \
                 so only `function` tools, and `namespace` groups of them, make sense"
            ));
        }
        let function = value.get("function").unwrap_or(value);
        let name = function.get("name").and_then(Value::as_str).unwrap_or("");
        Self::build(
            name,
            function.get("description"),
            function
                .get("parameters")
                .or_else(|| function.get("input_schema")),
        )
    }
}

/// The grammar that keeps the model inside the tools it was offered.
///
/// llama.cpp attaches one to every request that carries `tools`
/// (`common/chat.cpp`, `common_chat_session::apply_sampling`,
/// `COMMON_GRAMMAR_TYPE_TOOL_CALLS`), and
/// this is the same decision: tools offered means output constrained. A tool
/// whose wrapper does not name a function is skipped rather than failing the
/// request — it could not be called anyway.
pub(crate) fn grammar(tools: &[ToolDefinition], vocab: &Arc<Vocab>) -> Option<Arc<ToolGrammar>> {
    let specs: Vec<ToolSpec> = tools
        .iter()
        .filter_map(|tool| ToolSpec::from_wrapper(&tool.wrapper))
        .collect();
    // Parallel calls: this model's template writes them and the parser reads
    // them, so the grammar admits them too.
    ToolGrammar::new(&specs, true, Arc::clone(vocab)).map(Arc::new)
}

pub(crate) use llmcuda_server::sandbox::ToolCall as ParsedToolCall;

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

enum ParserState {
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
    schemas: HashMap<String, HashMap<String, bool>>,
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
        let value_end = rest.find("</atem:parameter>")?;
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
/// `None` means the block does not follow the format and should be shown to
/// the caller as text.
fn parse_call(
    raw: &str,
    schemas: &HashMap<String, HashMap<String, bool>>,
) -> Option<ParsedToolCall> {
    let mut rest = raw.trim();
    rest = rest.strip_prefix("<function=")?;
    let name_end = rest.find('>')?;
    let name = &rest[..name_end];
    if name.is_empty() || name.contains(['<', '\n']) {
        return None;
    }
    rest = &rest[name_end + 1..];
    let string_params = schemas.get(name)?;

    let mut arguments = Map::new();
    loop {
        rest = rest.trim_start();
        if let Some(after) = rest.strip_prefix("</function>") {
            if !after.trim().is_empty() {
                return None;
            }
            return Some(ParsedToolCall {
                name: name.to_owned(),
                arguments,
            });
        }
        rest = rest.strip_prefix("<parameter=")?;
        let key_end = rest.find('>')?;
        let key = rest[..key_end].to_owned();
        if key.is_empty() || key.contains(['<', '\n']) {
            return None;
        }
        rest = &rest[key_end + 1..];
        // The template writes `<parameter=k>\n` value `\n</parameter>`; the
        // newlines belong to the markup, not the value.
        rest = rest.strip_prefix('\n').unwrap_or(rest);
        let value_end = rest.find("</parameter>")?;
        let value = rest[..value_end]
            .strip_suffix('\n')
            .unwrap_or(&rest[..value_end]);
        rest = &rest[value_end + "</parameter>".len()..];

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
            return None;
        }
    }
}

/// IFM's default XML tool-call format (and its JSON alternative).
fn parse_ifm_call(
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
    let end = raw.find('<').unwrap_or(raw.len());
    let name = raw[..end].trim();
    let types = schemas.get(name)?;
    let mut rest = &raw[end..];
    let mut arguments = Map::new();
    while !rest.trim().is_empty() {
        rest = rest.trim_start().strip_prefix("<ifm|arg_key>")?;
        let end = rest.find("</ifm|arg_key>")?;
        let key = rest[..end].trim().to_owned();
        if key.is_empty() {
            return None;
        }
        rest = rest[end + "</ifm|arg_key>".len()..].trim_start();
        if let Some(after) = rest.strip_prefix("<ifm|arg_type>") {
            rest = &after[after.find("</ifm|arg_type>")? + "</ifm|arg_type>".len()..];
        }
        rest = rest.trim_start().strip_prefix("<ifm|arg_value>")?;
        let end = rest.find("</ifm|arg_value>")?;
        let value = &rest[..end];
        let value = if types.get(&key) == Some(&true) {
            Value::String(value.to_owned())
        } else {
            serde_json::from_str(value.trim()).unwrap_or_else(|_| Value::String(value.to_owned()))
        };
        if arguments.insert(key, value).is_some() {
            return None;
        }
        rest = &rest[end + "</ifm|arg_value>".len()..];
    }
    Some(ParsedToolCall {
        name: name.to_owned(),
        arguments,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ifm_calls_survive_every_stream_split() {
        let raw = "<ifm|tool_calls>\n<ifm|tool_call>get_weather\n<ifm|arg_key>city</ifm|arg_key>\n<ifm|arg_value>台北</ifm|arg_value>\n<ifm|arg_key>days</ifm|arg_key><ifm|arg_value>3</ifm|arg_value>\n</ifm|tool_call>\n</ifm|tool_calls>";
        for split in (0..=raw.len()).filter(|&at| raw.is_char_boundary(at)) {
            let mut parser = ToolCallParser::new(&[weather_tool()]);
            assert_eq!(
                events(&mut parser, &[&raw[..split], &raw[split..]]),
                vec![call("get_weather", json!({"city":"台北","days":3}))],
                "split {split}"
            );
        }
    }

    #[test]
    fn sandbox_arguments_survive_every_stream_split() {
        let tool = ToolDefinition::from_anthropic(&json!({
            "name": "sandbox.run", "input_schema": {"type":"object", "properties": {
                "command": {"type":"string"}, "options": {"type":"object"}
            }}
        }))
        .unwrap();
        let raw = "<tool_call>\n<function=sandbox.run>\n<parameter=command>\nprintf '你好'\ncat <<'EOF'\n  keep spaces\nEOF\n</parameter>\n<parameter=options>\n{\"timeout\":30,\"env\":{\"X\":\"y\"}}\n</parameter>\n</function>\n</tool_call>";
        let expected = vec![call(
            "sandbox.run",
            json!({
                "command":"printf '你好'\ncat <<'EOF'\n  keep spaces\nEOF",
                "options":{"timeout":30,"env":{"X":"y"}}
            }),
        )];
        for split in (0..=raw.len()).filter(|&at| raw.is_char_boundary(at)) {
            let mut parser = ToolCallParser::new(std::slice::from_ref(&tool));
            assert_eq!(
                events(&mut parser, &[&raw[..split], &raw[split..]]),
                expected,
                "split {split}"
            );
        }
    }

    #[test]
    fn unknown_calls_and_duplicate_arguments_remain_text() {
        for raw in [
            "<tool_call><function=unknown></function></tool_call>",
            "<tool_call><function=get_weather><parameter=city>A</parameter><parameter=city>B</parameter></function></tool_call>",
        ] {
            assert_eq!(
                events(&mut ToolCallParser::new(&[weather_tool()]), &[raw]),
                vec![ToolEvent::Text(raw.to_owned())]
            );
        }
    }

    #[test]
    fn malformed_bare_function_is_preserved_without_an_invented_opener() {
        for raw in [
            "<function=get_weather>unfinished",
            "<function=get_weather>invalid</tool_call>",
        ] {
            assert_eq!(
                events(&mut ToolCallParser::new(&[weather_tool()]), &[raw]),
                vec![ToolEvent::Text(raw.to_owned())]
            );
        }
    }

    #[test]
    fn anthropic_server_tools_are_dropped_and_client_tools_beside_them_serve() {
        // Anthropic's own hosted tools (e.g. web_search) are dropped because this
        // server does not run them, but client-side tools like Claude Code's bash,
        // text_editor, and custom tools are served.
        let offered = OfferedTools::from_anthropic(&[
            json!({"type": "web_search_20250305", "name": "web_search"}),
            json!({"type": "bash_20250124", "name": "bash"}),
            json!({"name": "get_weather", "input_schema": {"type": "object"}}),
            json!({"type": "custom", "name": "lookup", "input_schema": {"type": "object"}}),
        ])
        .expect("hosted tools do not fail the request");
        assert_eq!(
            offered.definitions.len(),
            3,
            "bash and custom client tools serve"
        );
        assert_eq!(offered.unsupported, vec!["web_search_20250305"]);
    }

    #[test]
    fn openai_chat_drops_what_it_cannot_run_too() {
        let offered = OfferedTools::from_openai(&[
            json!({"type": "web_search"}),
            json!({"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}),
        ])
        .expect("hosted tools do not fail the request");
        assert_eq!(offered.definitions.len(), 1);
        assert_eq!(offered.unsupported, vec!["web_search"]);
    }

    #[test]
    fn the_same_dropped_type_is_reported_once_however_often_it_appears() {
        let offered = OfferedTools::from_openai(&[
            json!({"type": "web_search"}),
            json!({"type": "web_search"}),
            json!({}),
        ])
        .expect("parses");
        assert_eq!(offered.unsupported, vec!["web_search", "(untyped)"]);
        assert!(offered.definitions.is_empty());
    }

    fn weather_tool() -> ToolDefinition {
        ToolDefinition::from_openai(&json!({
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Look up the weather",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": { "type": "string" },
                        "days": { "type": "integer" },
                    },
                    "required": ["city"],
                },
            },
        }))
        .expect("a well-formed tool parses")
    }

    #[test]
    fn omitted_tool_fields_match_llama_cpps_prompt_defaults() {
        let tool = ToolDefinition::from_openai(&json!({
            "type": "function", "function": {"name": "ping"},
        }))
        .expect("parameterless tool parses");
        assert_eq!(
            tool.wrapper,
            json!({
                "type": "function", "function": {
                    "name": "ping", "description": "", "parameters": {},
                },
            })
        );
    }

    fn events(parser: &mut ToolCallParser, pieces: &[&str]) -> Vec<ToolEvent> {
        let mut out = Vec::new();
        for piece in pieces {
            parser.push(piece, &mut out);
        }
        parser.finish(&mut out);
        out
    }

    fn call(name: &str, arguments: Value) -> ToolEvent {
        ToolEvent::Call(ParsedToolCall {
            name: name.to_owned(),
            arguments: arguments.as_object().expect("object").clone(),
        })
    }

    #[test]
    fn a_simple_call_parses_with_schema_typed_arguments() {
        let mut parser = ToolCallParser::new(&[weather_tool()]);
        let got = events(
            &mut parser,
            &[
                "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>",
            ],
        );
        // `city` is schema-typed string, so it stays text; `days` is an
        // integer and is parsed as JSON.
        assert_eq!(
            got,
            vec![call("get_weather", json!({ "city": "Paris", "days": 3 }))]
        );
    }

    #[test]
    fn an_atem_call_is_typed_by_its_schema() {
        let schemas: HashMap<String, HashMap<String, bool>> = [(
            "get_weather".to_owned(),
            [("city".to_owned(), true), ("days".to_owned(), false)]
                .into_iter()
                .collect(),
        )]
        .into_iter()
        .collect();
        let raw = "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n\
                   <atem:parameter name=\"city\">42</atem:parameter>\n\
                   <atem:parameter name=\"days\">3</atem:parameter>\n\
                   </atem:invoke>\n</atem:function_calls>";
        let call = super::parse_atem_call(raw, &schemas).expect("parses");
        assert_eq!(call.name, "get_weather");
        assert_eq!(call.arguments["city"], serde_json::json!("42"));
        assert_eq!(call.arguments["days"], serde_json::json!(3));
        // An unoffered tool, or a body cut short, is text.
        assert!(super::parse_atem_call(&raw.replace("get_weather", "other"), &schemas).is_none());
        assert!(super::parse_atem_call(&raw[..raw.len() - 5], &schemas).is_none());
    }

    #[test]
    fn text_before_the_call_is_text_and_whitespace_between_calls_is_markup() {
        let mut parser = ToolCallParser::new(&[weather_tool()]);
        let got = events(
            &mut parser,
            &[
                "Let me check.\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=get_weather>\n<parameter=city>\nLyon\n</parameter>\n</function>\n</tool_call>",
            ],
        );
        assert_eq!(
            got,
            vec![
                ToolEvent::Text("Let me check.\n\n".to_owned()),
                call("get_weather", json!({ "city": "Paris" })),
                call("get_weather", json!({ "city": "Lyon" })),
            ]
        );
    }

    #[test]
    fn an_opener_split_across_chunks_is_still_one_call() {
        let mut parser = ToolCallParser::new(&[weather_tool()]);
        let got = events(
            &mut parser,
            &[
                "Sure. <tool",
                "_call>\n<function=get_w",
                "eather>\n<parameter=city>\nOslo",
                "\n</parameter>\n</function>\n</tool_call>",
            ],
        );
        assert_eq!(
            got,
            vec![
                ToolEvent::Text("Sure. ".to_owned()),
                call("get_weather", json!({ "city": "Oslo" })),
            ]
        );
    }

    #[test]
    fn a_bare_function_opener_for_a_known_tool_is_accepted() {
        // llama.cpp's parser accepts this because the model occasionally
        // omits the `<tool_call>` line; only known names qualify, which is
        // what protects prose like `#include <functional>`.
        let mut parser = ToolCallParser::new(&[weather_tool()]);
        let got = events(
            &mut parser,
            &[
                "<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>",
            ],
        );
        assert_eq!(got, vec![call("get_weather", json!({ "city": "Paris" }))]);
    }

    #[test]
    fn an_unknown_function_opener_stays_text() {
        let mut parser = ToolCallParser::new(&[weather_tool()]);
        let got = events(&mut parser, &["use <function=std::mem::take> here"]);
        assert_eq!(
            got,
            vec![ToolEvent::Text(
                "use <function=std::mem::take> here".to_owned()
            )]
        );
    }

    #[test]
    fn a_malformed_block_is_returned_verbatim() {
        let mut parser = ToolCallParser::new(&[weather_tool()]);
        let raw = "<tool_call>\nnot a function block\n</tool_call>";
        let got = events(&mut parser, &[raw]);
        assert_eq!(got, vec![ToolEvent::Text(raw.to_owned())]);
    }

    #[test]
    fn an_unclosed_block_is_flushed_as_text_at_the_end() {
        let mut parser = ToolCallParser::new(&[weather_tool()]);
        let raw = "<tool_call>\n<function=get_weather>\n<parameter=city>\nPar";
        let got = events(&mut parser, &[raw]);
        assert_eq!(got, vec![ToolEvent::Text(raw.to_owned())]);
    }

    #[test]
    fn a_multiline_value_keeps_its_interior_newlines() {
        let mut parser = ToolCallParser::new(&[weather_tool()]);
        let got = events(
            &mut parser,
            &[
                "<tool_call>\n<function=get_weather>\n<parameter=city>\nline one\nline two\n</parameter>\n</function>\n</tool_call>",
            ],
        );
        assert_eq!(
            got,
            vec![call("get_weather", json!({ "city": "line one\nline two" }))]
        );
    }

    #[test]
    fn an_untyped_parameter_parses_as_json_when_it_can() {
        let tool = ToolDefinition::from_openai(&json!({
            "type": "function",
            "function": { "name": "f" },
        }))
        .expect("a tool without parameters is fine");
        let mut parser = ToolCallParser::new(&[tool]);
        let got = events(
            &mut parser,
            &[
                "<tool_call>\n<function=f>\n<parameter=flag>\ntrue\n</parameter>\n<parameter=note>\nplain words\n</parameter>\n</function>\n</tool_call>",
            ],
        );
        assert_eq!(
            got,
            vec![call("f", json!({ "flag": true, "note": "plain words" }))]
        );
    }

    #[test]
    fn the_three_dialect_shapes_normalize_to_one_wrapper() {
        let openai = weather_tool();
        let anthropic = ToolDefinition::from_anthropic(&json!({
            "name": "get_weather",
            "description": "Look up the weather",
            "input_schema": {
                "type": "object",
                "properties": {
                    "city": { "type": "string" },
                    "days": { "type": "integer" },
                },
                "required": ["city"],
            },
        }))
        .expect("an anthropic tool parses");
        let responses = ToolDefinition::from_responses(&json!({
            "type": "function",
            "name": "get_weather",
            "description": "Look up the weather",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": { "type": "string" },
                    "days": { "type": "integer" },
                },
                "required": ["city"],
            },
        }))
        .expect("a responses tool parses");
        assert_eq!(openai.wrapper, anthropic.wrapper);
        assert_eq!(openai.wrapper, responses.wrapper);
    }

    #[test]
    fn hostile_tool_shapes_are_refused_with_a_reason() {
        assert!(ToolDefinition::from_openai(&json!({ "type": "web_search" })).is_err());
        assert!(
            ToolDefinition::from_openai(&json!({ "type": "function", "function": {} })).is_err()
        );
        assert!(
            ToolDefinition::from_anthropic(
                &json!({ "type": "web_search_20250305", "name": "web_search" })
            )
            .is_err()
        );
        assert!(ToolDefinition::from_anthropic(&json!({ "name": "" })).is_err());
        assert!(
            ToolDefinition::from_openai(&json!({
                "type": "function",
                "function": { "name": "bad>name" },
            }))
            .is_err()
        );
    }

    #[test]
    fn arguments_json_round_trips() {
        let call = ParsedToolCall {
            name: "f".to_owned(),
            arguments: json!({ "a": 1, "b": "x" })
                .as_object()
                .expect("object")
                .clone(),
        };
        assert_eq!(call.arguments_json(), r#"{"a":1,"b":"x"}"#);
    }

    #[test]
    fn claude_code_client_tools_parse_with_default_schemas() {
        let offered = OfferedTools::from_anthropic(&[
            json!({"type": "bash_20250124", "name": "bash"}),
            json!({"type": "text_editor_20250124", "name": "str_replace_editor"}),
        ])
        .expect("Claude Code tools parse");
        assert_eq!(offered.definitions.len(), 2);
        assert!(offered.unsupported.is_empty());
        assert_eq!(offered.definitions[0].name, "bash");
        assert!(
            offered.definitions[0]
                .wrapper
                .to_string()
                .contains("\"command\"")
        );
        assert_eq!(offered.definitions[1].name, "str_replace_editor");
        assert!(
            offered.definitions[1]
                .wrapper
                .to_string()
                .contains("\"str_replace\"")
        );
    }

    #[test]
    fn openai_nested_and_flat_function_tools_both_parse() {
        let nested = ToolDefinition::from_openai(&json!({
            "type": "function",
            "function": {
                "name": "calc",
                "parameters": { "type": "object" }
            }
        }))
        .expect("nested function tool parses");
        assert_eq!(nested.name, "calc");

        let flat = ToolDefinition::from_openai(&json!({
            "type": "function",
            "name": "calc",
            "parameters": { "type": "object" }
        }))
        .expect("flat function tool parses");
        assert_eq!(flat.name, "calc");
    }

    #[test]
    fn responses_nested_and_flat_tools_both_parse() {
        let nested = ToolDefinition::from_responses(&json!({
            "type": "function",
            "function": {
                "name": "fetch",
                "parameters": { "type": "object" }
            }
        }))
        .expect("nested responses tool parses");
        assert_eq!(nested.name, "fetch");

        let flat = ToolDefinition::from_responses(&json!({
            "type": "function",
            "name": "fetch",
            "parameters": { "type": "object" }
        }))
        .expect("flat responses tool parses");
        assert_eq!(flat.name, "fetch");
    }
}
