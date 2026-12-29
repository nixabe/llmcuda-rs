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
        key: "1".to_owned(),
        created: 0,
        model: "m".to_owned(),
        tools: Value::Array(vec![]),
        tool_choice: Value::String("auto".to_owned()),
        parallel_tool_calls: true,
        namespaces: HashSet::from(["crm".to_owned()]),
        settings: Map::new(),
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
        cached_tokens: 4,
        output_tokens: 5,
        reasoning_tokens: 2,
    };
    let object = agent_object(&namespaced_envelope(), &result);
    assert_eq!(object["usage"]["total_tokens"], 15);
    let details = &object["usage"]["input_tokens_details"];
    assert_eq!(details["cached_tokens"], 4);
    let details = &object["usage"]["output_tokens_details"];
    assert_eq!(details["reasoning_tokens"], 2);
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
        key: "1".to_owned(),
        created: 0,
        model: "m".to_owned(),
        tools: Value::Array(vec![]),
        tool_choice: Value::String("auto".to_owned()),
        parallel_tool_calls: true,
        namespaces: HashSet::new(),
        settings: Map::new(),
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
    assert!(
        !request(r#"{"input":"Hi","reasoning":{"effort":"none"}}"#)
            .reasoning(true)
            .0
    );
    assert!(
        !request(r#"{"input":"Hi","reasoning":{"effort":"minimal"}}"#)
            .reasoning(true)
            .0
    );
}

#[test]
fn a_named_effort_overrides_the_server_default_either_way() {
    assert!(
        request(r#"{"input":"Hi","reasoning":{"effort":"high"}}"#)
            .reasoning(false)
            .0
    );
    assert!(
        !request(r#"{"input":"Hi","reasoning":{"effort":"none"}}"#)
            .reasoning(true)
            .0
    );
}

#[test]
fn a_silent_request_follows_the_server_default() {
    assert!(request(r#"{"input":"Hi"}"#).reasoning(true).0);
    assert!(!request(r#"{"input":"Hi"}"#).reasoning(false).0);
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

/// A reply that goes back to its text after a call, as models that frame
/// their replies in blocks write them.
#[test]
fn every_item_of_a_reply_is_its_own() {
    let envelope = namespaced_envelope();
    let mut items = Items::default();
    let mut events = Vec::new();
    for chunk in [
        Chunk::Reasoning("Look".to_owned()),
        Chunk::Reasoning(" up.".to_owned()),
        Chunk::Text("One moment.".to_owned()),
        Chunk::ToolCall(parsed("crm.search")),
        Chunk::Reasoning("Again.".to_owned()),
        Chunk::Text("So".to_owned()),
    ] {
        events.extend(items.push(&envelope, chunk));
    }
    events.extend(items.finish(&envelope, true));
    let output = items.into_output();

    let of = |item: &Value| (item["type"].clone(), item["status"].clone());
    let expected = [
        ("reasoning", "completed"),
        ("message", "completed"),
        ("function_call", "completed"),
        ("reasoning", "completed"),
        ("message", "incomplete"),
    ];
    assert_eq!(
        output.iter().map(of).collect::<Vec<_>>(),
        expected.map(|(kind, status)| (json!(kind), json!(status)))
    );
    assert_eq!(output[0]["content"][0]["text"], "Look up.");
    assert_eq!(output[1]["content"][0]["text"], "One moment.");
    assert_eq!(output[4]["content"][0]["text"], "So");
    let ids: HashSet<&str> = output.iter().filter_map(|i| i["id"].as_str()).collect();
    assert_eq!(ids.len(), output.len(), "{ids:?}");

    // What streamed is what the response holds, at the index it said.
    let of_kind = |kind: &'static str| events.iter().filter(move |event| event["type"] == kind);
    for (at, done) in of_kind("response.output_item.done").enumerate() {
        assert_eq!(done["output_index"], at);
        assert_eq!(done["item"], output[at]);
    }
    assert_eq!(of_kind("response.output_item.done").count(), output.len());
    // The SDKs put a delta into a part that an event has opened.
    let mut opened = HashSet::new();
    for event in &events {
        let id = event["item_id"].as_str().unwrap_or_default();
        match event["type"].as_str().expect("a type") {
            "response.content_part.added" => assert!(opened.insert(id)),
            "response.reasoning_text.delta" | "response.output_text.delta" => {
                assert!(opened.contains(id), "{event}");
            }
            _ => {}
        }
    }
}

#[test]
fn a_reply_cut_off_in_its_reasoning_has_no_message() {
    let envelope = namespaced_envelope();
    let mut items = Items::default();
    items.push(&envelope, Chunk::Reasoning("Hm".to_owned()));
    items.finish(&envelope, true);
    let output = items.into_output();
    assert_eq!(output.len(), 1);
    assert_eq!(output[0]["type"], "reasoning");
    assert_eq!(output[0]["status"], "incomplete");
}

/// A `custom` tool is run by the caller, whose result must reach the model.
#[test]
fn a_custom_call_and_its_output_are_replayed() {
    let turns = turns_of(json!({ "input": [
        { "role": "user", "content": "patch it" },
        { "type": "custom_tool_call", "call_id": "a", "name": "patch", "input": "+x" },
        { "type": "custom_tool_call_output", "call_id": "a", "output": "done" },
    ] }));
    assert!(matches!(
        &turns[1],
        Turn::Assistant { tool_calls, .. } if tool_calls[0].arguments["input"] == "+x"
    ));
    assert!(matches!(&turns[2], Turn::ToolResults(results) if results == &["done"]));
}

#[test]
fn what_would_be_answered_with_something_else_is_refused() {
    let check = |extra: &str| request(&format!(r#"{{"input":"Hi",{extra}}}"#)).check();
    for refused in [
        r#""previous_response_id":"resp_1""#,
        r#""conversation":"conv_1""#,
        r#""conversation":{"id":"conv_1"}"#,
        r#""prompt":{"id":"pmpt_1"}"#,
        r#""background":true"#,
        r#""top_logprobs":3"#,
        r#""include":["message.output_text.logprobs"]"#,
    ] {
        assert!(check(refused).is_err(), "{refused}");
    }
    for served in [
        r#""previous_response_id":null,"conversation":null,"prompt":null"#,
        r#""background":false,"top_logprobs":0,"stream":null"#,
        r#""include":["reasoning.encrypted_content"],"store":true"#,
        r#""truncation":"auto","text":{"format":{"type":"json_object"}}"#,
    ] {
        assert!(check(served).is_ok(), "{served}");
    }
}

#[test]
fn an_effort_may_be_a_word_or_a_number() {
    let of = |effort: &str| {
        request(&format!(
            r#"{{"input":"Hi","reasoning":{{"effort":{effort}}}}}"#
        ))
        .reasoning(false)
    };
    assert_eq!(of(r#""high""#), (true, Some("high".to_owned())));
    assert_eq!(of("3"), (true, Some("3".to_owned())));
    assert_eq!(of("null"), (false, None));
}

#[test]
fn a_custom_tool_in_a_namespace_is_dropped_beside_its_functions() {
    let request = request(
        r#"{"input":"Hi","tools":[{"type":"namespace","name":"crm","tools":[
            {"type":"custom","name":"patch"},{"type":"function","name":"search"}]}]}"#,
    );
    let offered = request.tool_definitions().expect("a namespace");
    assert_eq!(offered.definitions.len(), 1);
    assert_eq!(offered.definitions[0].name, "crm.search");
    assert_eq!(offered.unsupported, ["custom"]);
}
