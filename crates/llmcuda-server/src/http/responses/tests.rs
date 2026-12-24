use super::*;

fn turns_of(value: serde_json::Value) -> Vec<Turn> {
    let request: ResponsesRequest = serde_json::from_value(value).expect("request parses");
    request
        .conversation()
        .expect("input items are accepted")
        .turns
}

#[test]
fn a_reasoning_item_replayed_from_our_own_output_is_accepted() {
    // In the exact shape this server emits: a harness continuing a
    // reasoning conversation hands the previous `output` back as
    // `input`. Refusing `reasoning` would break every such loop.
    let turns = turns_of(json!({
        "input": [
            {"type": "message", "role": "user",
             "content": [{"type": "input_text", "text": "Weather in Paris?"}]},
            {"id": "rs_1", "type": "reasoning", "summary": [],
             "content": [{"type": "reasoning_text", "text": "Call the tool."}]},
            {"type": "function_call", "call_id": "call_1", "name": "get_weather",
             "arguments": "{\"city\":\"Paris\"}"},
            {"type": "function_call_output", "call_id": "call_1", "output": "18C"},
        ],
    }));
    let assistant = turns
        .iter()
        .find_map(|turn| match turn {
            Turn::Assistant {
                reasoning,
                tool_calls,
                ..
            } => Some((reasoning, tool_calls)),
            _ => None,
        })
        .expect("the reasoning and the call share one assistant turn");
    assert_eq!(
        assistant.0, "Call the tool.",
        "the chain must survive the round trip"
    );
    assert_eq!(assistant.1.len(), 1, "the call joins the same turn");
}

#[test]
fn a_reasoning_item_carrying_its_text_in_summary_is_read_too() {
    let turns = turns_of(json!({
        "input": [
            {"type": "message", "role": "user", "content": "hi"},
            {"id": "rs_1", "type": "reasoning",
             "summary": [{"type": "summary_text", "text": "Thought about it."}],
             "content": []},
        ],
    }));
    assert!(turns.iter().any(|turn| matches!(
        turn,
        Turn::Assistant { reasoning, .. } if reasoning == "Thought about it."
    )));
}

#[test]
fn a_hosted_call_trace_is_skipped_without_failing_the_turn_around_it() {
    // Nothing here executed a web search, so its trace cannot be
    // replayed — but the conversation it sits inside is still valid.
    let turns = turns_of(json!({
        "input": [
            {"type": "message", "role": "user", "content": "hi"},
            {"type": "web_search_call", "id": "ws_1", "status": "completed"},
            {"type": "message", "role": "assistant",
             "content": [{"type": "output_text", "text": "Hello"}]},
        ],
    }));
    assert_eq!(
        turns.len(),
        2,
        "user and assistant survive; the trace does not"
    );
}

#[test]
fn an_input_item_this_server_cannot_place_is_still_refused() {
    // `item_reference` names content held server-side, and this server
    // stores nothing. Skipping it would silently drop conversation.
    let request: ResponsesRequest = serde_json::from_value(json!({
        "input": [{"type": "item_reference", "id": "msg_1"}],
    }))
    .expect("request parses");
    assert!(request.conversation().is_err());
}

#[test]
fn a_hosted_tool_is_dropped_and_the_function_tools_beside_it_still_serve() {
    // `web_search` is run by the provider, and there is no provider here
    // — but refusing the request over it would take the caller's own
    // tools down too.
    let request: ResponsesRequest = serde_json::from_value(json!({
        "input": "hi",
        "tools": [
            {"type": "web_search"},
            {"type": "function", "name": "get_customer", "parameters": {"type": "object"}},
            {"type": "mcp", "server_label": "x"},
        ],
    }))
    .expect("request parses");
    let offered = request
        .tool_definitions()
        .expect("hosted tools do not fail the request");
    assert_eq!(
        offered.definitions.len(),
        1,
        "the function tool still serves"
    );
    assert_eq!(offered.unsupported, vec!["web_search", "mcp"]);
}

#[test]
fn a_malformed_function_tool_is_still_an_error() {
    // Dropping what cannot be executed must not start swallowing the
    // caller's own mistakes: a nameless function is a bug to report.
    let request: ResponsesRequest = serde_json::from_value(json!({
        "input": "hi",
        "tools": [{"type": "function", "parameters": {"type": "object"}}],
    }))
    .expect("request parses");
    assert!(
        request.tool_definitions().is_err(),
        "a nameless tool is the caller's bug"
    );
}

fn namespaced_envelope() -> Envelope {
    Envelope {
        id: "resp_1".to_owned(),
        created: 0,
        model: "m".to_owned(),
        tools: Value::Array(vec![]),
        tool_choice: Value::String("auto".to_owned()),
        parallel_tool_calls: true,
        namespaces: HashSet::from(["crm".to_owned()]),
    }
}

fn parsed(name: &str) -> ParsedToolCall {
    ParsedToolCall {
        name: name.to_owned(),
        arguments: serde_json::Map::new(),
    }
}

#[test]
fn agent_history_replays_calls_results_and_final_answer() {
    use llmcuda_server::{
        agent::{ModelTurn, RunResult, Step},
        sandbox::ToolOutput,
    };
    let result = RunResult {
        steps: vec![
            Step {
                turn: ModelTurn {
                    complete: true,
                    calls: vec![parsed("mcp_0"), parsed("mcp_1")],
                    reasoning: "check".into(),
                    ..Default::default()
                },
                results: vec![
                    ToolOutput::text("tool result".into()),
                    ToolOutput::text("second result".into()),
                ],
            },
            Step {
                turn: ModelTurn {
                    complete: true,
                    text: "answer".into(),
                    ..Default::default()
                },
                results: vec![],
            },
        ],
        stop_reason: "end_turn",
        input_tokens: 10,
        output_tokens: 5,
    };
    let object = agent_object(&namespaced_envelope(), &result);
    assert_eq!(object["usage"]["total_tokens"], 15);
    assert_eq!(object["output"][0]["content"][0]["text"], "answer");
    let request: ResponsesRequest =
        serde_json::from_value(json!({"input":object["mcp_history"]})).unwrap();
    let conversation = request.conversation().unwrap();
    assert!(
        matches!(&conversation.turns[0],Turn::Assistant {tool_calls,..} if tool_calls.len()==2 && tool_calls[0].name=="mcp_0" && tool_calls[1].name=="mcp_1")
    );
    assert!(
        matches!(&conversation.turns[1],Turn::ToolResults(results) if results==&["tool result", "second result"])
    );
    assert!(matches!(&conversation.turns[2],Turn::Assistant {content,..} if content=="answer"));
}

#[test]
fn namespaced_calls_round_trip_through_sandbox_and_replay() {
    use llmcuda_server::sandbox::{ToolDialect, ToolInvocation};
    let wire = namespaced_envelope().function_call_item(0, &parsed("crm.search"), "completed");
    let invocation = ToolInvocation::parse(&wire, ToolDialect::Responses).unwrap();
    assert_eq!(invocation.call.name, "crm.search");
    let result = invocation.result(json!({"found":true}));
    assert_eq!(result["call_id"], wire["call_id"]);
    let request: ResponsesRequest =
        serde_json::from_value(json!({"input":[wire, result]})).unwrap();
    let conversation = request.conversation().unwrap();
    assert!(
        matches!(&conversation.turns[0], Turn::Assistant { tool_calls, .. } if tool_calls[0].name == "crm.search")
    );
    assert!(
        matches!(&conversation.turns[1], Turn::ToolResults(results) if results == &[r#"{"found":true}"#])
    );
}

#[test]
fn a_namespace_group_is_flattened_into_its_member_tools() {
    // Harnesses group tools to keep a big surface from spending its whole
    // budget on schemas. Rejecting the group outright would take every
    // tool in it with it.
    let request: ResponsesRequest = serde_json::from_value(json!({
        "input": "hi",
        "tools": [{
            "type": "namespace",
            "name": "crm",
            "description": "CRM tools.",
            "tools": [
                {"type": "function", "name": "get_customer", "parameters": {"type": "object"}},
                {"type": "function", "name": "list_orders", "defer_loading": true,
                 "parameters": {"type": "object"}},
            ],
        }],
    }))
    .expect("request parses");
    let tools = request.tool_definitions().expect("namespace flattens");
    assert_eq!(tools.definitions.len(), 2, "both members must be offered");
    assert_eq!(request.namespaces(), HashSet::from(["crm".to_owned()]));
}

#[test]
fn a_namespaced_call_is_served_with_the_namespace_in_its_own_field() {
    // The wire format carries the namespace beside the name, not as a
    // prefix on it. A client matching on `name` never sees `crm.`.
    let item = namespaced_envelope().function_call_item(0, &parsed("crm.list_orders"), "completed");
    assert_eq!(item["name"], "list_orders");
    assert_eq!(item["namespace"], "crm");
}

#[test]
fn a_plain_call_carries_no_namespace_field_at_all() {
    let item = namespaced_envelope().function_call_item(0, &parsed("list_orders"), "completed");
    assert_eq!(item["name"], "list_orders");
    assert!(
        item.get("namespace").is_none(),
        "unnamespaced calls stay unnamespaced"
    );
}

#[test]
fn a_dot_that_is_not_a_known_namespace_stays_part_of_the_name() {
    // Tool names may legitimately contain a dot. Only a prefix matching a
    // group the caller actually offered is treated as a namespace.
    let item = namespaced_envelope().function_call_item(0, &parsed("v1.search"), "completed");
    assert_eq!(item["name"], "v1.search");
    assert!(item.get("namespace").is_none());
}

#[test]
fn two_namespaces_may_each_hold_the_same_tool_name() {
    let request: ResponsesRequest = serde_json::from_value(json!({
        "input": "hi",
        "tools": [
            {"type": "namespace", "name": "crm", "tools": [
                {"type": "function", "name": "search", "parameters": {"type": "object"}}]},
            {"type": "namespace", "name": "docs", "tools": [
                {"type": "function", "name": "search", "parameters": {"type": "object"}}]},
        ],
    }))
    .expect("request parses");
    let tools = request.tool_definitions().expect("both namespaces flatten");
    assert_eq!(
        tools.definitions.len(),
        2,
        "prompt names are `group.member`, so they do not collide"
    );
}

#[test]
fn a_namespace_holding_a_non_function_tool_is_refused_by_name() {
    let request: ResponsesRequest = serde_json::from_value(json!({
        "input": "hi",
        "tools": [{"type": "namespace", "name": "crm", "tools": [{"type": "mcp"}]}],
    }))
    .expect("request parses");
    assert!(request.tool_definitions().is_err());
}

/// The three fields the official SDK models as non-optional.
#[test]
fn the_response_object_carries_every_field_the_sdk_requires() {
    // Their absence is not a soft failure: the SDK validates the object
    // before a caller sees any output, so every call through
    // `openai-python` would fail regardless of what was served.
    let envelope = Envelope {
        id: "resp_1".to_owned(),
        created: 0,
        model: "m".to_owned(),
        tools: Value::Array(vec![]),
        tool_choice: Value::String("auto".to_owned()),
        parallel_tool_calls: true,
        namespaces: HashSet::new(),
    };
    let object = envelope.object("completed", Value::Null, vec![], Value::Null);
    for field in [
        "id",
        "created_at",
        "model",
        "object",
        "output",
        "parallel_tool_calls",
        "tool_choice",
        "tools",
    ] {
        assert!(
            object.get(field).is_some(),
            "missing required field `{field}`"
        );
    }
    assert_eq!(object["object"], "response");
}

#[test]
fn an_incomplete_response_says_why_it_is_incomplete() {
    let (status, incomplete) = status_of(&Finish::Length);
    assert_eq!(status, "incomplete");
    assert_eq!(incomplete["reason"], "max_output_tokens");
}

fn request(body: &str) -> ResponsesRequest {
    serde_json::from_str(body).expect("test request should parse")
}

#[test]
fn a_function_call_output_of_content_parts_carries_its_image() {
    /// A 2x1 PNG, so the test can say which image landed by its width.
    const PNG_2X1: &str = "iVBORw0KGgoAAAANSUhEUgAAAAIAAAABCAIAAAB7QOjdAAAADUlEQVR4nGNgYPgPRAAFAgH/wSuWnwAAAABJRU5ErkJggg==";
    let request = request(&format!(
        r#"{{"input":[
                {{"type":"message","role":"user","content":"screenshot it"}},
                {{"type":"function_call","name":"screenshot","arguments":"{{}}","call_id":"c1"}},
                {{"type":"function_call_output","call_id":"c1","output":[
                    {{"type":"output_text","text":"the page"}},
                    {{"type":"input_image","image_url":"data:image/png;base64,{PNG_2X1}"}}]}}
            ]}}"#
    ));
    let conversation = request
        .conversation()
        .expect("a function_call_output of content parts folds");
    assert_eq!(conversation.images.len(), 1);
    assert_eq!(conversation.images[0].width, 2);
    assert!(conversation.render(true).contains("the page"));
}

#[test]
fn a_function_call_output_that_is_not_content_still_reaches_the_model_as_json() {
    // `output` is free-form JSON. Only an array of typed content blocks
    // is read as content; a tool that returned a list of numbers must
    // still arrive spelled as one.
    let request = request(
        r#"{"input":[
                {"type":"message","role":"user","content":"count"},
                {"type":"function_call","name":"count","arguments":"{}","call_id":"c1"},
                {"type":"function_call_output","call_id":"c1","output":[1,2,3]}
            ]}"#,
    );
    let conversation = request.conversation().expect("a JSON output folds");
    assert!(conversation.images.is_empty());
    assert!(
        conversation.render(true).contains("[1,2,3]"),
        "{}",
        conversation.render(true)
    );
}

#[test]
fn a_bare_string_input_is_one_user_turn() {
    let rendered = request(r#"{"input":"Hi"}"#)
        .conversation()
        .expect("a string input should fold")
        .render(true);
    assert_eq!(
        rendered,
        "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n"
    );
}

#[test]
fn instructions_become_the_system_turn() {
    let rendered = request(
            r#"{"instructions":"Be terse.","input":[{"role":"user","content":[{"type":"input_text","text":"Hi"}]}]}"#,
        )
        .conversation()
        .expect("an item input should fold")
        .render(true);
    assert!(rendered.starts_with("<|im_start|>system\nBe terse.<|im_end|>\n"));
}

#[test]
fn system_field_becomes_the_system_turn() {
    let rendered = request(
            r#"{"system":"Be terse.","input":[{"role":"user","content":[{"type":"input_text","text":"Hi"}]}]}"#,
        )
        .conversation()
        .expect("an item input should fold")
        .render(true);
    assert!(rendered.starts_with("<|im_start|>system\nBe terse.<|im_end|>\n"));
}

#[test]
fn minimal_reasoning_effort_turns_thinking_off() {
    assert!(!request(r#"{"input":"Hi","reasoning":{"effort":"none"}}"#).thinking_enabled(true));
    assert!(!request(r#"{"input":"Hi","reasoning":{"effort":"minimal"}}"#).thinking_enabled(true));
}

#[test]
fn a_named_effort_overrides_the_server_default_either_way() {
    assert!(request(r#"{"input":"Hi","reasoning":{"effort":"high"}}"#).thinking_enabled(false));
    assert!(!request(r#"{"input":"Hi","reasoning":{"effort":"none"}}"#).thinking_enabled(true));
}

#[test]
fn a_silent_request_follows_the_server_default() {
    assert!(request(r#"{"input":"Hi"}"#).thinking_enabled(true));
    assert!(!request(r#"{"input":"Hi"}"#).thinking_enabled(false));
}

#[test]
fn top_k_parses_on_responses_request() {
    let req = request(r#"{"input":"Hi","top_k":40}"#);
    assert_eq!(req.top_k, Some(40));
}

#[test]
fn a_non_message_input_item_is_refused() {
    assert!(
        request(r#"{"input":[{"type":"function_call","role":"user","content":"x"}]}"#)
            .conversation()
            .is_err()
    );
}

#[test]
fn a_truncated_response_says_so() {
    assert_eq!(status_of(&Finish::Length).0, "incomplete");
    assert_eq!(status_of(&Finish::EndOfTurn).0, "completed");
}

/// A template that finds a result's call by its id is given the ids.
#[test]
fn calls_and_results_keep_their_ids() {
    let request: ResponsesRequest = serde_json::from_value(json!({ "input": [
        { "type": "message", "role": "user", "content": "x" },
        { "type": "function_call", "call_id": "a", "name": "f", "arguments": "{}" },
        { "type": "function_call", "call_id": "b", "name": "f", "arguments": "{}" },
        { "type": "function_call_output", "call_id": "b", "output": "rb" },
        { "type": "function_call_output", "call_id": "a", "output": "ra" },
    ] }))
    .expect("a request");
    let conversation = request.conversation().expect("a conversation");
    assert_eq!(conversation.ids_of(1, 2), Some(vec!["a", "b"]));
    assert_eq!(conversation.ids_of(2, 2), Some(vec!["b", "a"]));
}
