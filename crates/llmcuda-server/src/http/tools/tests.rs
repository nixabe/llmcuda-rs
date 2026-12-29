use llmcuda_grammar::CallSyntax;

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

fn arg_tags() -> CallSyntax {
    CallSyntax::arg_tags(":t")
}

/// All the text of a tagged reply that arrives in these pieces, and its
/// calls.
fn tagged(pieces: &[&str]) -> (String, Vec<ToolEvent>) {
    let mut parser = ToolCallParser::of(&arg_tags(), &[weather_tool()]);
    let mut text = String::new();
    let mut calls = events(&mut parser, pieces);
    calls.retain(|event| match event {
        ToolEvent::Text(piece) => {
            text.push_str(piece);
            false
        }
        ToolEvent::Call(_) => true,
    });
    (text, calls)
}

#[test]
fn tagged_calls_survive_every_stream_split() {
    let raw = "Look.\n<tool_calls:t><tool_call:t>get_weather<arg_key:t>city</arg_key:t><arg_value:t> 台北\n</arg_value></arg_value:t><arg_key:t>days</arg_key:t><arg_value:t>3</arg_value:t></tool_call:t><tool_call:t>get_weather<arg_key:t>city</arg_key:t><arg_value:t>007</arg_value:t></tool_call:t></tool_calls:t>";
    let expected = [
        call(
            "get_weather",
            json!({ "city": " 台北\n</arg_value>", "days": 3 }),
        ),
        call("get_weather", json!({ "city": "007" })),
    ];
    for split in (0..=raw.len()).filter(|&at| raw.is_char_boundary(at)) {
        let (text, calls) = tagged(&[&raw[..split], &raw[split..]]);
        assert_eq!(text, "Look.\n", "split {split}");
        assert_eq!(calls, expected, "split {split}");
    }
}

/// What is not a call of an offered tool is the reply's text, its tags with
/// it. Only the tag around several calls is dropped, as IFM's is.
#[test]
fn malformed_tagged_calls_remain_text() {
    for raw in [
        "<tool_call:t>unknown</tool_call:t>",
        "<tool_call:t>get_weather<arg_key:t>city</arg_key:t></tool_call:t>",
        "<tool_call:t>get_weather<arg_key:t>city</arg_key:t><arg_value:t>x",
        "<tool_call>get_weather</tool_call>",
        "<tool_call><function=get_weather></function></tool_call>",
        "a <tool_calls:",
    ] {
        for around in ["", "<tool_calls:t>"] {
            assert_eq!(tagged(&[around, raw]), (raw.to_owned(), Vec::new()));
        }
    }
}

/// A schema that admits only strings keeps a value's text, however it says
/// so; the call's text decides where it admits more.
#[test]
fn values_are_typed_by_what_their_schema_admits() {
    let tool = ToolDefinition::from_openai(&json!({ "function": {
        "name": "f",
        "parameters": {
            "properties": {
                "level": { "enum": ["1", "2"] },
                "id": { "$ref": "#/$defs/id" },
                "maybe": { "anyOf": [{ "type": "string" }, { "type": "null" }] },
                "either": { "anyOf": [{ "type": "string" }, { "type": "integer" }] },
            },
            "$defs": { "id": { "type": "string" } },
        },
    }}))
    .expect("a tool");
    let raw = "<tool_call><function=f><parameter=level>1</parameter><parameter=id>7</parameter>\
               <parameter=maybe>true</parameter><parameter=either>3</parameter></function></tool_call>";
    let expected = json!({ "level": "1", "id": "7", "maybe": "true", "either": 3 });
    assert_eq!(
        events(&mut ToolCallParser::new(&[tool]), &[raw]),
        [call("f", expected)]
    );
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
    assert!(ToolDefinition::from_openai(&json!({ "type": "function", "function": {} })).is_err());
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

/// A model that writes about tool calls, a parser's test, say, writes the
/// tags in its arguments.
#[test]
fn a_value_may_hold_the_tags_that_end_calls_and_values() {
    let value = "a</parameter>b</tool_call>c\n</parameter></function>\n</tool_call>\n\
                 <tool_call>\n<function=get_weather>\nd";
    let raw = format!(
        "<tool_call>\n<function=get_weather>\n<parameter=city>\n{value}\n</parameter>\n\
         <parameter=days>\n3\n</parameter>\n</function>\n</tool_call>\n\
         <tool_call>\n<function=get_weather>\n<parameter=city>\nOslo\n</parameter>\n\
         </function>\n</tool_call>"
    );
    let expected = [
        call("get_weather", json!({ "city": value, "days": 3 })),
        call("get_weather", json!({ "city": "Oslo" })),
    ];
    for split in 0..=raw.len() {
        let mut parser = ToolCallParser::new(&[weather_tool()]);
        let got = events(&mut parser, &[&raw[..split], &raw[split..]]);
        assert_eq!(got, expected, "split {split}");
    }
    // Cut off inside such a value, it is no call but what was written.
    let cut = &raw[..raw.find("\nd").expect("the value's end")];
    let mut parser = ToolCallParser::new(&[weather_tool()]);
    assert_eq!(
        events(&mut parser, &[cut]),
        [ToolEvent::Text(cut.to_owned())]
    );
}

#[test]
fn an_empty_value_is_one() {
    let raw = "<tool_call>\n<function=get_weather>\n<parameter=city>\n\n</parameter>\n\
               </function>\n</tool_call>";
    let mut parser = ToolCallParser::new(&[weather_tool()]);
    let got = events(&mut parser, &[raw]);
    assert_eq!(got, [call("get_weather", json!({ "city": "" }))]);
}

#[test]
fn a_tagged_value_may_hold_the_tag_that_ends_a_call() {
    let raw = "<tool_call:t>get_weather<arg_key:t>city</arg_key:t><arg_value:t>a</tool_call:t>b\
               </arg_value:t></tool_call:t>";
    let expected = [call("get_weather", json!({ "city": "a</tool_call:t>b" }))];
    for split in 0..=raw.len() {
        let (text, calls) = tagged(&[&raw[..split], &raw[split..]]);
        assert_eq!((text.as_str(), calls.as_slice()), ("", &expected[..]));
    }
}

#[test]
fn an_atem_value_may_hold_the_tag_that_ends_it() {
    let city = HashMap::from([("city".to_owned(), true)]);
    let schemas = HashMap::from([("f".to_owned(), city)]);
    let raw = "<atem:function_calls>\n<atem:invoke name=\"f\">\n\
               <atem:parameter name=\"city\">a</atem:parameter> b</atem:parameter>\n\
               </atem:invoke>\n</atem:function_calls>";
    let call = super::parse_atem_call(raw, &schemas).expect("parses");
    assert_eq!(call.arguments["city"], "a</atem:parameter> b");
}
