//! The tools a request offers, from each dialect's schema.

use std::collections::HashMap;
use std::sync::Arc;

use llmcuda_grammar::{CallSyntax, ToolConstraint, ToolGrammar, ToolSpec, Vocab, only_strings};
use serde_json::{Map, Value, json};

/// One tool the caller offered, in the shape the prompt and the parser need.
#[derive(Debug, Clone)]
pub(crate) struct ToolDefinition {
    pub(crate) name: String,
    /// The `{"type":"function","function":{...}}` object rendered into the
    /// prompt's `<tools>` block, exactly as the template's `tool | tojson`
    /// renders whatever the caller passed.
    pub(crate) wrapper: Value,
    /// Parameter name → whether its schema admits only strings, which
    /// decides raw-text versus JSON parsing of the value.
    pub(super) string_params: HashMap<String, bool>,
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
    /// Distinct kinds of tool dropped, in the order first seen.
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
                "namespace" => {
                    let mut group = value.clone();
                    // A `custom` tool takes free text and is answered as a
                    // `custom_tool_call`: served as a function it would come
                    // back as something its caller did not offer.
                    if let Some(Value::Array(members)) = group.get_mut("tools") {
                        members.retain(|member| {
                            let custom = Self::kind_of(member) == "custom";
                            if custom {
                                offered.drop_kind("custom");
                            }
                            !custom
                        });
                    }
                    offered
                        .definitions
                        .extend(ToolDefinition::from_responses_entry(&group)?);
                }
                "function" => {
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
                "" if value.get("function").or(value.get("name")).is_some() => {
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
    /// `input_schema` or `parameters`, as well as the client-side tools
    /// `bash_*` and `text_editor_*`, whose schemas are known here. Hosted
    /// server tools like `web_search_*` are dropped, and so is `computer_*`:
    /// the caller runs it, but its schema is one the provider's model was
    /// trained on and no request says.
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
        // `null` is how some clients say there is none.
        let description = description.filter(|value| !value.is_null());
        let parameters = parameters.filter(|value| !value.is_null());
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
            .and_then(|root| Some((root, root.get("properties")?.as_object()?)))
            .map(|(root, properties)| {
                properties
                    .iter()
                    .map(|(key, schema)| (key.clone(), only_strings(root, schema)))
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
            let mut commands = vec!["view", "create", "str_replace", "insert"];
            // The versions named `str_replace_based_edit_tool` have none.
            if name != "str_replace_based_edit_tool" {
                commands.push("undo_edit");
            }
            (
                Some(json!(
                    "Custom text editor tool for viewing, creating and editing files."
                )),
                Some(json!({
                    "type": "object",
                    "properties": {
                        "command": {
                            "type": "string",
                            "enum": commands,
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

/// The grammar that keeps the model inside the tools it was offered, in the
/// markup it writes calls in.
///
/// llama.cpp attaches one to every request that carries `tools`
/// (`common/chat.cpp`, `common_chat_session::apply_sampling`,
/// `COMMON_GRAMMAR_TYPE_TOOL_CALLS`), and this is the same decision: tools
/// offered means output constrained. Without it the model is free to invent a
/// parameter name the schema does not declare, and does. A tool whose wrapper
/// does not name a function is skipped rather than failing the request — it
/// could not be called anyway.
///
/// `thinking` is whether the reply begins inside a reasoning span.
pub(crate) fn constraint(
    syntax: &CallSyntax,
    tools: &[ToolDefinition],
    thinking: bool,
    vocab: &Arc<Vocab>,
) -> Option<Box<ToolConstraint>> {
    let specs: Vec<ToolSpec> = tools
        .iter()
        .filter_map(|tool| ToolSpec::from_wrapper(&tool.wrapper))
        .collect();
    // Parallel calls: this model's template writes them and the parser reads
    // them, so the grammar admits them too.
    let grammar = ToolGrammar::new(syntax, &specs, true, Arc::clone(vocab))?;
    let constraint = ToolConstraint::new(Arc::new(grammar));
    Some(Box::new(match syntax {
        // A call of these models' does not end their reasoning, so nothing
        // in it opens one.
        CallSyntax::ArgTags(tags) if thinking => constraint.after(&tags.think.close),
        _ => constraint,
    }))
}
