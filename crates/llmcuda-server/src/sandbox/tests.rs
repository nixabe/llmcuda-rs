use super::*;

struct FakeSandbox {
    calls: Vec<ToolCall>,
}
impl Sandbox for FakeSandbox {
    type Error = &'static str;
    async fn execute(&mut self, call: &ToolCall) -> Result<ToolOutput, Self::Error> {
        if call.name != "sandbox.run" {
            return Err("unknown tool");
        }
        self.calls.push(call.clone());
        Ok(ToolOutput::text(
            json!({"stdout":"ok\n", "exit_code":0}).to_string(),
        ))
    }
}

#[tokio::test]
async fn all_dialects_dispatch_and_correlate_results() {
    let args = json!({"command":"printf '你好\\n'", "timeout":30, "env":{"MODE":"test"}});
    let cases = [
        (
            ToolDialect::Anthropic,
            json!({"type":"tool_use", "id":"tu_1", "name":"sandbox.run", "input":args}),
            "tool_use_id",
            "tu_1",
        ),
        (
            ToolDialect::ChatCompletions,
            json!({"type":"function", "id":"call_2", "function":{"name":"sandbox.run", "arguments":args.to_string()}}),
            "tool_call_id",
            "call_2",
        ),
        (
            ToolDialect::Responses,
            json!({"type":"function_call", "id":"fc_3", "call_id":"call_3", "namespace":"sandbox", "name":"run", "arguments":args.to_string()}),
            "call_id",
            "call_3",
        ),
    ];
    let mut sandbox = FakeSandbox { calls: Vec::new() };
    for (dialect, wire, id_key, id) in cases {
        let call = ToolInvocation::parse(&wire, dialect).unwrap();
        assert_eq!(call.call.arguments, *args.as_object().unwrap());
        let result = call.dispatch(&mut sandbox).await.unwrap();
        assert_eq!(result[id_key], id);
        let text = result
            .get("output")
            .or_else(|| result.get("content"))
            .unwrap()
            .as_array()
            .unwrap()[0]["text"]
            .as_str()
            .unwrap();
        assert_eq!(
            serde_json::from_str::<Value>(text).unwrap(),
            json!({"stdout":"ok\n", "exit_code":0})
        );
    }
    assert_eq!(sandbox.calls.len(), 3);
}

#[tokio::test]
async fn backend_errors_are_propagated_without_retry() {
    let call = ToolInvocation::parse(
        &json!({"type":"tool_use", "id":"tu", "name":"unknown", "input":{}}),
        ToolDialect::Anthropic,
    )
    .unwrap();
    let mut sandbox = FakeSandbox { calls: Vec::new() };
    assert_eq!(call.dispatch(&mut sandbox).await, Err("unknown tool"));
    assert!(sandbox.calls.is_empty());
}

#[test]
fn rich_results_preserve_images_structured_data_and_error_status() {
    let output = ToolOutput {
        content: vec![
            json!({"type":"text","text":"failed"}),
            json!({"type":"image","mimeType":"image/png","data":"YWJj"}),
        ],
        structured_content: Some(json!({"code":42})),
        is_error: true,
    };
    let invocation = ToolInvocation::parse(
        &json!({"type":"tool_use","id":"tu","name":"run","input":{}}),
        ToolDialect::Anthropic,
    )
    .unwrap();
    let result = invocation.result_output(&output);
    assert_eq!(result["is_error"], true);
    assert_eq!(result["content"][2]["source"]["data"], "YWJj");
    assert_eq!(
        output.responses_blocks()[2]["image_url"],
        "data:image/png;base64,YWJj"
    );
    assert_eq!(output.responses_blocks()[2]["type"], "input_image");
    assert_eq!(
        serde_json::from_str::<Value>(result["content"][3]["text"].as_str().unwrap()).unwrap(),
        json!({"code":42})
    );
}

#[test]
fn incomplete_and_malformed_calls_are_rejected() {
    for value in [
        json!(null),
        json!([]),
        json!("{broken"),
        json!("[]"),
        json!(3),
    ] {
        assert!(parse_arguments(&value).is_err());
    }
    for value in [
        json!({"type":"tool_use", "name":"run", "input":{}}),
        json!({"type":"tool_use", "id":"tu", "name":"run"}),
        json!({"type":"tool_use", "id":"tu", "name":"", "input":{}}),
        json!({"type":"input_json_delta", "partial_json":"{"}),
    ] {
        assert!(ToolInvocation::parse(&value, ToolDialect::Anthropic).is_err());
    }
    assert!(
        ToolInvocation::parse(
            &json!({"type":"function_call", "id":"fc", "name":"run", "arguments":"{}"}),
            ToolDialect::Responses
        )
        .is_err()
    );
    assert_eq!(parse_arguments(&json!("{}")).unwrap(), Map::new());
}
