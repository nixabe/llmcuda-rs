//! A reply's tokens through each dialect's handler to its wire format, for
//! a model with [`CallSyntax::ArgTags`]: a request is admitted to an engine
//! with no device behind it, and the test sends the tokens a worker would.

use axum::body::{Bytes, to_bytes};
use axum::extract::State;
use axum::response::Response;
use llmcuda_cache::config::CacheConfig;
use llmcuda_engine::{DeviceId, WorkerPlan};
use llmcuda_grammar::ArgTags;
use llmcuda_model::ModelConfig;
use llmcuda_sched::config::SchedulerConfig;
use serde_json::{Value, json};

use super::jinja::arg_tags_tests::STAND_IN;
use super::*;
use crate::tokenizer::prompt_tests::of_bytes;

/// A state over the 256 bytes and the tags of [`STAND_IN`] as tokens; the
/// last one ends a turn.
fn state() -> AppState {
    let ArgTags {
        calls,
        call,
        key,
        value,
        think,
    } = ArgTags::new(":t");
    let mut special = Vec::new();
    for tag in [think, calls, call, key, value] {
        special.extend([tag.open, tag.close]);
    }
    special.push("<end:t>".to_owned());
    let (tokenizer, pieces) = of_bytes("hy_v4", &special);
    let end = pieces.len() as u32 - 1;
    let cache = CacheConfig::with_defaults(ModelConfig::qwen3_6_35b_a3b()).expect("a cache");
    let sched = SchedulerConfig::with_defaults(4096, cache.attention_block_size(), 3);
    let engine = Engine::with_workers(vec![WorkerPlan {
        devices: DeviceId::cuda(0).into(),
        card: String::new(),
        cache,
        sched: sched.expect("a scheduler"),
        attention_blocks: 1024,
        gdn_slots: 3,
    }]);
    let config = ServerConfig {
        api_key: None,
        mcp_config: None,
        model: "stand-in".to_owned(),
        default_max_tokens: 1000,
        default_reasoning: true,
        sampling_defaults: SamplingDefaults {
            temperature: 1.0,
            top_p: 1.0,
            min_p: 0.0,
            top_k: 0,
        },
        vision: None,
        grammar_vocab: Arc::new(llmcuda_grammar::Vocab::new(&pieces, &[end])),
        chat_template: Some(STAND_IN.to_owned()),
        jinja_required: true,
        decisions: false,
        decision_max_length: 0,
    };
    AppState::new(engine, tokenizer, config).expect("a state")
}

/// The way to the next request that waits for the engine.
async fn client_of(state: &AppState) -> mpsc::UnboundedSender<ClientEvent> {
    loop {
        let client = state.clients.lock().expect("clients").drain().next();
        if let Some((_, client)) = client {
            return client;
        }
        tokio::task::yield_now().await;
    }
}

/// What `handler` answers `body` when the model writes `reply`: a JSON
/// object, or the data of a stream's events.
async fn answer<F>(
    state: &AppState,
    handler: impl FnOnce(State<AppState>, Bytes) -> F,
    body: Value,
    reply: &str,
) -> Vec<Value>
where
    F: Future<Output = Result<Response, error::ApiError>>,
{
    let answered = async {
        let response = handler(State(state.clone()), Bytes::from(body.to_string())).await;
        let response = response.unwrap_or_else(|e| panic!("{}", e.payload()));
        let bytes = to_bytes(response.into_body(), usize::MAX).await;
        String::from_utf8(bytes.expect("a body").to_vec()).expect("text")
    };
    let written = async {
        let client = client_of(state).await;
        let tokens = state.tokenizer.encode(reply, false).expect("encodes");
        for &token in tokens.get_ids() {
            client.send(ClientEvent::Token(token as i32)).expect("open");
            tokio::task::yield_now().await;
        }
        let done = client.send(ClientEvent::Done(EngineFinish::Eos));
        done.expect("open");
    };
    let (text, ()) = tokio::join!(answered, written);
    if let Ok(whole) = serde_json::from_str(&text) {
        return vec![whole];
    }
    text.lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .filter(|data| *data != "[DONE]")
        .map(|data| serde_json::from_str(data).expect("an event is JSON"))
        .collect()
}

const REPLY: &str = "\nIs it <tool_calls:t>? No: <b>.</think:t>Let me look.<tool_calls:t>\
     <tool_call:t>read<arg_key:t>path</arg_key:t><arg_value:t>a\n<b> é.rs</arg_value:t>\
     <arg_key:t>limit</arg_key:t><arg_value:t>20</arg_value:t></tool_call:t>\
     <tool_call:t>now</tool_call:t></tool_calls:t>";
const REASONING: &str = "\nIs it <tool_calls:t>? No: <b>.";
const TEXT: &str = "Let me look.";
const ARGUMENTS: &str = r#"{"path":"a\n<b> é.rs","limit":20}"#;

fn parameters() -> Value {
    json!({
        "type": "object",
        "properties": { "path": { "type": "string" }, "limit": { "type": "integer" } },
        "required": ["path"],
    })
}

/// The strings at `pointer` in `events`, end to end.
fn joined(events: &[Value], pointer: &str) -> String {
    let parts = events.iter().filter_map(|event| event.pointer(pointer));
    parts.filter_map(Value::as_str).collect()
}

/// The `field` of every event of this `type`, end to end.
fn joined_of(events: &[Value], kind: &str, field: &str) -> String {
    let of_kind = events.iter().filter(|event| event["type"] == kind);
    of_kind.filter_map(|event| event[field].as_str()).collect()
}

#[tokio::test]
async fn a_chat_completion_splits_reasoning_text_and_calls() {
    let state = state();
    let body = |stream: bool| {
        json!({
            "messages": [{ "role": "user", "content": "look" }],
            "stream": stream,
            "tools": [
                { "type": "function", "function": { "name": "read", "parameters": parameters() } },
                { "type": "function", "function": { "name": "now" } },
            ],
        })
    };
    let whole = answer(&state, openai::chat_completions, body(false), REPLY).await;
    let choice = &whole[0]["choices"][0];
    assert_eq!(choice["finish_reason"], "tool_calls");
    let message = &choice["message"];
    assert_eq!(message["reasoning_content"], REASONING);
    assert_eq!(message["content"], TEXT);
    let calls = message["tool_calls"].as_array().expect("calls");
    let function = |call: &Value| call["function"].clone();
    let expected = [
        json!({ "name": "read", "arguments": ARGUMENTS }),
        json!({ "name": "now", "arguments": "{}" }),
    ];
    assert_eq!(calls.iter().map(function).collect::<Vec<_>>(), expected);

    let events = answer(&state, openai::chat_completions, body(true), REPLY).await;
    let delta = |field: &str| joined(&events, &format!("/choices/0/delta/{field}"));
    assert_eq!(delta("reasoning_content"), REASONING);
    assert_eq!(delta("content"), TEXT);
    let streamed: Vec<Value> = events
        .iter()
        .filter_map(|event| event.pointer("/choices/0/delta/tool_calls/0"))
        .map(function)
        .collect();
    assert_eq!(streamed, expected);
    let last = events.last().expect("events");
    assert_eq!(last["choices"][0]["finish_reason"], "tool_calls");
}

/// A client tries again after a server's error, and what is too long stays so.
#[tokio::test]
async fn a_refused_request_is_the_callers_error_and_a_failed_one_the_servers() {
    let state = state();
    let body = json!({ "max_tokens": 16, "messages": [{ "role": "user", "content": "look" }] });
    let bytes = || Bytes::from(body.to_string());
    let long = || ClientEvent::Refused("too long".to_owned());
    let failed = || ClientEvent::Error("a card is gone".to_owned());
    for (event, kind) in [
        (long(), "invalid_request_error"),
        (failed(), "server_error"),
    ] {
        let told = async { client_of(&state).await.send(event).expect("open") };
        let asked = openai::chat_completions(State(state.clone()), bytes());
        let (answered, ()) = tokio::join!(asked, told);
        let error = answered.expect_err("no answer").payload();
        assert_eq!(error["error"]["type"], kind);
    }
    let told = async { client_of(&state).await.send(long()).expect("open") };
    let (answered, ()) = tokio::join!(anthropic::messages(State(state.clone()), bytes()), told);
    let error = answered.expect_err("no answer").payload();
    assert_eq!(error["error"]["type"], "invalid_request_error");
    assert_eq!(error["error"]["message"], "too long");
}

/// Counting a request's tokens needs no `max_tokens`, as Anthropic's does not;
/// answering it does.
#[tokio::test]
async fn tokens_are_counted_without_a_limit_on_the_answer() {
    let state = state();
    let mut body = json!({ "messages": [{ "role": "user", "content": "look" }] });
    let bytes = |body: &Value| Bytes::from(body.to_string());
    let count = async |body: &Value| {
        let counted = anthropic::count_tokens(State(state.clone()), bytes(body)).await;
        let counted = counted.unwrap_or_else(|e| panic!("{}", e.payload()));
        serde_json::to_value(counted.0).expect("JSON")["input_tokens"].clone()
    };
    let without = count(&body).await;
    let refused = anthropic::messages(State(state.clone()), bytes(&body)).await;
    let refused = refused.expect_err("an answer needs a limit");
    assert!(refused.payload().to_string().contains("max_tokens"));
    body["max_tokens"] = json!(16);
    assert_eq!(without, count(&body).await);
    assert!(without.as_u64().is_some_and(|tokens| tokens > 0));
}

#[tokio::test]
async fn a_message_splits_reasoning_text_and_calls() {
    let state = state();
    let body = |stream: bool| {
        json!({
            "max_tokens": 1000,
            "messages": [{ "role": "user", "content": "look" }],
            "stream": stream,
            "tools": [
                { "name": "read", "input_schema": parameters() },
                { "name": "now", "input_schema": { "type": "object" } },
            ],
        })
    };
    let whole = answer(&state, anthropic::messages, body(false), REPLY).await;
    assert_eq!(whole[0]["stop_reason"], "tool_use");
    let content = whole[0]["content"].as_array().expect("blocks");
    let kinds: Vec<&Value> = content.iter().map(|block| &block["type"]).collect();
    assert_eq!(kinds, ["thinking", "text", "tool_use", "tool_use"]);
    assert_eq!(content[0]["thinking"], REASONING);
    assert_eq!(content[1]["text"], TEXT);
    let arguments: Value = serde_json::from_str(ARGUMENTS).expect("JSON");
    assert_eq!(content[2]["input"], arguments);
    assert_eq!(content[3]["name"], "now");

    let events = answer(&state, anthropic::messages, body(true), REPLY).await;
    assert_eq!(joined(&events, "/delta/thinking"), REASONING);
    assert_eq!(joined(&events, "/delta/text"), TEXT);
    let input = joined(&events, "/delta/partial_json");
    assert_eq!(input.replace("{}", ""), ARGUMENTS);
    assert_eq!(joined(&events, "/content_block/name"), "readnow");
    assert_eq!(joined(&events, "/delta/stop_reason"), "tool_use");
}

#[tokio::test]
async fn a_response_splits_reasoning_text_and_calls() {
    let state = state();
    let body = |stream: bool| {
        json!({
            "input": "look",
            "stream": stream,
            "tools": [
                { "type": "function", "name": "read", "parameters": parameters() },
                { "type": "function", "name": "now" },
            ],
        })
    };
    let whole = answer(&state, responses::create, body(false), REPLY).await;
    let output = whole[0]["output"].as_array().expect("items");
    let kinds: Vec<&Value> = output.iter().map(|item| &item["type"]).collect();
    assert_eq!(
        kinds,
        ["reasoning", "message", "function_call", "function_call"]
    );
    assert_eq!(output[0]["content"][0]["text"], REASONING);
    assert_eq!(output[1]["content"][0]["text"], TEXT);
    assert_eq!(output[2]["arguments"], ARGUMENTS);
    assert_eq!(output[3]["name"], "now");

    let events = answer(&state, responses::create, body(true), REPLY).await;
    let deltas = |kind: &str| joined_of(&events, &format!("response.{kind}.delta"), "delta");
    assert_eq!(deltas("reasoning_text"), REASONING);
    assert_eq!(deltas("output_text"), TEXT);
    let arguments = deltas("function_call_arguments");
    assert_eq!(arguments.replace("{}", ""), ARGUMENTS);
}

/// Replies and what llama.cpp 79513e8 parses them to (`common_chat_session`,
/// deepseek reasoning format) with `hy_v4`'s own template, whose tags end in
/// `:opensource` for the `:t` written here.
#[tokio::test]
async fn replies_split_as_in_llama_cpp() {
    #[derive(serde::Deserialize)]
    struct Reply {
        name: String,
        reply: String,
        reasoning: String,
        content: String,
        calls: Vec<(String, Value)>,
    }
    let mut fixture: Value =
        serde_json::from_str(include_str!("arg_tags_replies.json")).expect("the fixture parses");
    let replies: Vec<Reply> =
        serde_json::from_value(fixture["replies"].take()).expect("the replies parse");
    assert_eq!(replies.len(), 15);
    for mut case in replies {
        // No worker runs, so a request stays in its engine's queue.
        let state = state();
        for (_, arguments) in &mut case.calls {
            // A schema of a string or an integer: always text there, and
            // here what the value reads as.
            if arguments.get("any") == Some(&json!("3")) {
                arguments["any"] = json!(3);
            }
        }
        for stream in [false, true] {
            let body = json!({
                "messages": [{ "role": "user", "content": "x" }],
                "tools": fixture["tools"],
                "stream": stream,
            });
            let events = answer(&state, openai::chat_completions, body, &case.reply).await;
            let at = if stream { "delta" } else { "message" };
            let said = |field: &str| joined(&events, &format!("/choices/0/{at}/{field}"));
            let name = &case.name;
            assert_eq!(said("reasoning_content"), case.reasoning, "{name}");
            assert_eq!(said("content"), case.content, "{name}");
            let calls: Vec<(String, Value)> = events
                .iter()
                .filter_map(|event| event.pointer(&format!("/choices/0/{at}/tool_calls")))
                .flat_map(|calls| calls.as_array().expect("calls"))
                .map(|call| {
                    let function = &call["function"];
                    let arguments = function["arguments"].as_str().expect("text");
                    let arguments = serde_json::from_str(arguments).expect("JSON");
                    (function["name"].as_str().expect("a name").into(), arguments)
                })
                .collect();
            assert_eq!(calls, case.calls, "{name}");
        }
    }
}

/// With no reasoning asked for the reply is the answer from its first
/// token, in every way the dialects have of asking.
#[tokio::test]
async fn a_reply_without_reasoning_is_all_answer() {
    let state = state();
    let ask = |extra: Value| {
        let mut body = json!({
            "max_tokens": 9, "messages": [{ "role": "user", "content": "x" }], "input": "x",
        });
        let extra = extra.as_object().expect("an object").clone();
        body.as_object_mut().expect("an object").extend(extra);
        body
    };
    for extra in [
        json!({ "reasoning_effort": "none" }),
        json!({ "chat_template_kwargs": { "reasoning_effort": "no_think" } }),
        json!({ "chat_template_kwargs": { "enable_thinking": false } }),
    ] {
        let whole = answer(&state, openai::chat_completions, ask(extra), " yes").await;
        let message = &whole[0]["choices"][0]["message"];
        assert_eq!(message["content"], " yes");
        assert_eq!(message.get("reasoning_content"), None);
    }
    let off = ask(json!({ "thinking": { "type": "disabled" } }));
    let whole = answer(&state, anthropic::messages, off, " yes").await;
    assert_eq!(whole[0]["content"][0]["text"], " yes");
    let off = ask(json!({ "reasoning": { "effort": "none" } }));
    let whole = answer(&state, responses::create, off, " yes").await;
    assert_eq!(whole[0]["output"][0]["content"][0]["text"], " yes");
}

/// The constraint a request carries admits the reply a request's tools
/// allow, token by token, and the end of the turn only after it.
#[test]
fn the_constraint_admits_the_reply_and_then_its_end() {
    let state = state();
    let tools = [
        json!({ "type": "function", "function": { "name": "read", "parameters": parameters() } }),
        json!({ "type": "function", "function": { "name": "now" } }),
    ];
    let tools = tools::OfferedTools::from_openai(&tools).expect("tools");
    let (_, constraint) = state.tool_calls(&tools.definitions, true);
    let mut constraint = constraint.expect("tools constrain");
    let tokens = state.tokenizer.encode(REPLY, false).expect("encodes");
    let mut logits = vec![0f32; constraint.vocab_len()];
    // The opening tag in the reasoning opens nothing; the one after does.
    let opening = state.tokenizer.token_to_id("<tool_calls:t>");
    let opened = tokens.get_ids().iter().rposition(|id| Some(*id) == opening);
    for (at, &token) in tokens.get_ids().iter().enumerate() {
        assert_eq!(constraint.is_masking(), Some(at) > opened);
        if constraint.is_masking() {
            logits.fill(0.0);
            constraint.mask(&mut logits);
            assert!(logits[token as usize].is_finite(), "token {token}");
            assert!(!logits.last().expect("the end").is_finite());
        }
        constraint.observe(token as i32);
    }
    logits.fill(0.0);
    constraint.mask(&mut logits);
    let admitted = logits.iter().filter(|logit| logit.is_finite()).count();
    assert!(admitted == 1 && logits.last().expect("the end").is_finite());
}

#[tokio::test]
async fn a_connection_sends_each_piece_when_it_is_written() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let mut listener = undelayed(listener);
    let (client, (stream, _)) =
        tokio::join!(tokio::net::TcpStream::connect(address), listener.accept());
    client.unwrap();
    assert!(stream.nodelay().unwrap());
}
