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
pub(super) fn state() -> AppState {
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
        default_max_tokens: None,
        default_reasoning: true,
        sampling_defaults: SamplingDefaults {
            temperature: 1.0,
            top_p: 1.0,
            min_p: 0.0,
            top_k: 0,
        },
        vision: None,
        media: MediaConfig {
            urls: false,
            disk: 0,
        },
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
    let done = ClientEvent::Done(EngineFinish::Eos);
    answer_ending(state, handler, body, reply, done).await
}

/// How many of the prompt's tokens a worker says it had computed before.
const REUSED: usize = 3;

/// As [`answer`], with the worker's last word on the request.
async fn answer_ending<F>(
    state: &AppState,
    handler: impl FnOnce(State<AppState>, Bytes) -> F,
    body: Value,
    reply: &str,
    last: ClientEvent,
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
        let begun = client.send(ClientEvent::Begun(REUSED as u32));
        begun.expect("open");
        let tokens = state.tokenizer.encode(reply, false).expect("encodes");
        for &token in tokens.get_ids() {
            // A reply that ends before its tokens do has closed its end.
            let _ = client.send(ClientEvent::Token(token as i32));
            tokio::task::yield_now().await;
        }
        let _ = client.send(last);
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
    assert_eq!(last.get("usage"), None, "none was asked for");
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
    assert_eq!(error["error"]["message"], "prompt is too long: too long");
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

/// The tokens of [`REPLY`]'s reasoning, a token a byte or tag.
fn reasoning_tokens(state: &AppState) -> usize {
    let tokens = state.tokenizer.encode(REASONING, false);
    tokens.expect("encodes").get_ids().len()
}

#[tokio::test]
async fn the_usage_says_what_was_reused_and_what_was_reasoning() {
    let state = state();
    let thought = reasoning_tokens(&state);
    let ask = |stream: bool| {
        json!({
            "max_tokens": 1000, "messages": [{ "role": "user", "content": "look" }],
            "input": "look", "stream": stream, "stream_options": { "include_usage": true },
        })
    };
    // OpenAI's: the prompt whole, and the usage a stream was asked for in a
    // chunk without a choice, the others saying they have none.
    let whole = answer(&state, openai::chat_completions, ask(false), REPLY).await;
    let mut events = answer(&state, openai::chat_completions, ask(true), REPLY).await;
    let last = events.pop().expect("a last chunk");
    assert_eq!(last["choices"], json!([]));
    assert!(events.iter().all(|event| event["usage"].is_null()));
    assert!(events.iter().all(|event| event.get("usage").is_some()));
    assert!(
        events
            .iter()
            .all(|event| event["choices"][0].get("logprobs") == Some(&Value::Null))
    );
    for usage in [&whole[0]["usage"], &last["usage"]] {
        assert_eq!(usage["prompt_tokens_details"]["cached_tokens"], REUSED);
        assert_eq!(
            usage["completion_tokens_details"]["reasoning_tokens"],
            thought
        );
    }
    let prompt = whole[0]["usage"]["prompt_tokens"]
        .as_u64()
        .expect("a count") as usize;
    let message = &whole[0]["choices"][0]["message"];
    assert_eq!(message.get("refusal"), Some(&Value::Null));

    let whole = answer(&state, responses::create, ask(false), REPLY).await;
    let events = answer(&state, responses::create, ask(true), REPLY).await;
    let last = events.last().expect("events");
    assert_eq!(last["type"], "response.completed");
    for response in [&whole[0], &last["response"]] {
        let usage = &response["usage"];
        assert_eq!(usage["input_tokens"], prompt);
        assert_eq!(usage["input_tokens_details"]["cached_tokens"], REUSED);
        assert_eq!(usage["output_tokens_details"]["reasoning_tokens"], thought);
        assert_eq!(response["temperature"], 1.0);
        assert_eq!(response["error"], Value::Null);
        assert!(response["completed_at"].is_u64());
    }

    // Anthropic's: what was reused is not in `input_tokens`.
    let whole = answer(&state, anthropic::messages, ask(false), REPLY).await;
    let events = answer(&state, anthropic::messages, ask(true), REPLY).await;
    let delta = events.iter().find(|event| event["type"] == "message_delta");
    for usage in [&whole[0]["usage"], &delta.expect("a delta")["usage"]] {
        assert_eq!(usage["input_tokens"], prompt - REUSED);
        assert_eq!(usage["cache_read_input_tokens"], REUSED);
        assert_eq!(usage["output_tokens_details"]["thinking_tokens"], thought);
    }
    // Before the request ran nothing was known to be reused.
    assert_eq!(events[0]["message"]["usage"]["input_tokens"], prompt);
}

/// A caller that takes one call a turn gets the first, in every dialect.
#[tokio::test]
async fn a_reply_ends_with_its_first_call_when_one_is_all_that_is_taken() {
    let state = state();
    let body = |tools: Value, extra: Value| {
        let mut body = json!({
            "max_tokens": 1000, "messages": [{ "role": "user", "content": "look" }],
            "input": "look", "tools": tools,
        });
        let extra = extra.as_object().expect("an object").clone();
        body.as_object_mut().expect("an object").extend(extra);
        body
    };
    let one = json!({ "parallel_tool_calls": false });
    let tools = json!([
        { "type": "function", "name": "read", "parameters": parameters() },
        { "type": "function", "name": "now" },
    ]);
    let asked = body(tools.clone(), one.clone());
    let whole = answer(&state, openai::chat_completions, asked, REPLY).await;
    let choice = &whole[0]["choices"][0];
    assert_eq!(
        choice["message"]["tool_calls"].as_array().map(Vec::len),
        Some(1)
    );
    assert_eq!(choice["finish_reason"], "tool_calls");

    let whole = answer(&state, responses::create, body(tools, one), REPLY).await;
    let output = whole[0]["output"].as_array().expect("items");
    let calls = output.iter().filter(|item| item["type"] == "function_call");
    assert_eq!(calls.count(), 1);
    assert_eq!(whole[0]["parallel_tool_calls"], false);

    let tools = json!([{ "name": "read", "input_schema": parameters() }, { "name": "now" }]);
    let one = json!({ "tool_choice": { "type": "auto", "disable_parallel_tool_use": true } });
    let whole = answer(&state, anthropic::messages, body(tools, one), REPLY).await;
    let content = whole[0]["content"].as_array().expect("blocks");
    let calls = content.iter().filter(|block| block["type"] == "tool_use");
    assert_eq!(calls.count(), 1);
    assert_eq!(whole[0]["stop_reason"], "tool_use");
}

/// A reply cut off by the end of the context is told from one cut off by its
/// caller's limit, where the dialect has a word for it.
#[tokio::test]
async fn a_reply_that_is_cut_off_says_by_what() {
    let state = state();
    let cut = || ClientEvent::Done(EngineFinish::Length);
    let ask = |limit: u32, stream: bool| {
        json!({
            "max_tokens": limit, "max_output_tokens": limit, "stream": stream,
            "messages": [{ "role": "user", "content": "x" }], "input": "x",
        })
    };
    let room = state.context_length.expect("a context");
    for (limit, reason) in [
        (9, "max_tokens"),
        (2 * room, "model_context_window_exceeded"),
    ] {
        let asked = ask(limit, false);
        let whole = answer_ending(&state, anthropic::messages, asked, "Hm", cut()).await;
        assert_eq!(whole[0]["stop_reason"], reason);
    }
    let events = answer_ending(&state, responses::create, ask(9, true), "Hm", cut()).await;
    let last = events.last().expect("events");
    assert_eq!(last["type"], "response.incomplete");
    assert_eq!(last["response"]["status"], "incomplete");
    assert_eq!(last["response"]["output"][0]["status"], "incomplete");
}

/// A worker looks for work while there is a client on the list.
#[tokio::test]
async fn a_client_that_leaves_is_taken_off_the_list() {
    let state = state();
    let body = json!({ "stream": true, "messages": [{ "role": "user", "content": "x" }] });
    let bytes = Bytes::from(body.to_string());
    let response = openai::chat_completions(State(state.clone()), bytes).await;
    let waiting = || state.clients.lock().expect("clients").len();
    assert_eq!(waiting(), 1);
    drop(response);
    assert_eq!(waiting(), 0);
}

/// A stream that fails ends with an event each client knows for one.
#[tokio::test]
async fn a_stream_that_fails_says_so() {
    let state = state();
    let ask = json!({ "input": "x", "stream": true });
    for (last, code) in [
        (
            ClientEvent::Error("a card is gone".to_owned()),
            "server_error",
        ),
        (
            ClientEvent::Refused("too long".to_owned()),
            "context_length_exceeded",
        ),
    ] {
        let events = answer_ending(&state, responses::create, ask.clone(), "Hm", last).await;
        let [.., error, failed] = events.as_slice() else {
            panic!("{events:?}");
        };
        assert_eq!(error["type"], "error");
        assert_eq!(error["code"], code);
        assert_eq!(error["error"]["code"], code);
        assert_eq!(failed["type"], "response.failed");
        assert_eq!(failed["response"]["status"], "failed");
        // It was still writing the only item.
        assert_eq!(failed["response"]["output"], json!([]));
        assert_eq!(failed["response"]["error"]["code"], code);
        let numbers = events.iter().map(|event| event["sequence_number"].as_u64());
        assert!(numbers.eq((0..events.len() as u64).map(Some)));
    }
}

/// What no worker could ever hold is the caller's to shorten; a client sends
/// a server's error again as it is.
#[tokio::test]
async fn a_prompt_no_worker_could_hold_is_too_long() {
    let state = state();
    let text = "x".repeat(1024 * 256 + 1);
    let body = json!({ "max_tokens": 9, "messages": [{ "role": "user", "content": text }] });
    let bytes = || Bytes::from(body.to_string());
    let refused = openai::chat_completions(State(state.clone()), bytes()).await;
    let error = refused.expect_err("too long").payload();
    assert_eq!(error["error"]["type"], "invalid_request_error");
    assert_eq!(error["error"]["code"], "context_length_exceeded");
    let refused = anthropic::messages(State(state.clone()), bytes()).await;
    let error = refused.expect_err("too long").payload();
    assert_eq!(error["error"]["type"], "invalid_request_error");
    let message = error["error"]["message"].as_str().expect("a message");
    assert!(message.starts_with("prompt is too long: "), "{message}");
}

/// A raw completion is what the model wrote, tags and all, and after its
/// prompt where the caller asked for that.
#[tokio::test]
async fn a_completion_is_verbatim_and_can_begin_with_its_prompt() {
    let state = state();
    let tokens = state.tokenizer.encode("ab", false).expect("encodes");
    for (prompt, echo, expected) in [
        (json!("ab"), json!(null), "\n c<think:t>"),
        (json!("ab"), json!(true), "ab\n c<think:t>"),
        (json!(tokens.get_ids()), json!(true), "ab\n c<think:t>"),
    ] {
        for stream in [json!(null), json!(true)] {
            let body = json!({ "prompt": prompt, "echo": echo, "stream": stream, "top_k": -1 });
            let events = answer(&state, openai::completions, body, "\n c<think:t>").await;
            assert_eq!(joined(&events, "/choices/0/text"), expected);
        }
    }
    let unknown = Bytes::from(json!({ "prompt": [999_999] }).to_string());
    let refused = openai::completions(State(state.clone()), unknown).await;
    let message = refused.expect_err("no such token").payload();
    assert!(message.to_string().contains("999999"), "{message}");
}

#[tokio::test]
async fn a_chat_request_for_what_is_not_served_is_refused() {
    let state = state();
    for extra in [
        json!({ "logprobs": true }),
        json!({ "top_logprobs": 2 }),
        json!({ "functions": [{ "name": "f" }] }),
        json!({ "modalities": ["text", "audio"] }),
    ] {
        let mut body = extra.clone();
        body["messages"] = json!([{ "role": "user", "content": "x" }]);
        let bytes = Bytes::from(body.to_string());
        let refused = openai::chat_completions(State(state.clone()), bytes).await;
        assert!(refused.is_err(), "{extra}");
    }
    // Their spellings of nothing are not.
    let body = json!({
        "messages": [{ "role": "user", "content": "x" }], "logprobs": false, "top_logprobs": null,
        "functions": [], "modalities": ["text"], "stream": null, "suffix": null,
        "response_format": { "type": "json_object" }, "presence_penalty": 0.5,
    });
    let whole = answer(&state, openai::chat_completions, body, "</think:t>yes").await;
    assert_eq!(whole[0]["choices"][0]["message"]["content"], "yes");
}

/// Three cards share one list of clients, and a step that fails on one is
/// nothing to those of the others.
#[test]
fn a_failed_step_ends_its_own_workers_requests_alone() {
    let clients = ClientMap::default();
    let mut waiting = Vec::new();
    for id in 0..3 {
        let (sender, receiver) = mpsc::unbounded_channel();
        clients
            .lock()
            .expect("clients")
            .insert(RequestId(id), sender);
        waiting.push(receiver);
    }
    let failure = StepFailure {
        error: llmcuda_engine::EngineExecutionError::WorkerPanicked(WorkerId(1)),
        requests: vec![RequestId(1), RequestId(7)],
    };
    tell_lost(&clients, &failure);
    assert!(matches!(waiting[1].try_recv(), Ok(ClientEvent::Error(_))));
    for other in [0, 2] {
        assert!(waiting[other].try_recv().is_err(), "nothing was sent");
        assert!(!waiting[other].is_closed(), "it still waits");
    }
    assert_eq!(clients.lock().expect("clients").len(), 2);
}

/// Without a limit a reply has what its prompt leaves of a slot, which is
/// what the scheduler would hold a larger one to.
#[tokio::test]
async fn a_request_without_a_limit_has_its_slots_room() {
    let state = state();
    let slot = state.context_length.expect("a context");
    assert_eq!(state.reply_room(100), slot - 100);
    assert_eq!(state.reply_room(slot as usize), state.least_reply);
    assert_eq!(state.reply_room(usize::MAX), state.least_reply);

    // What each endpoint's request reserves, by the ceiling it is held at.
    let reserved = |state: &AppState| {
        let worker = state.engine.worker(WorkerId(0)).expect("a worker");
        let mut outlook = llmcuda_sched::Outlook::idle(worker.scheduler().capacity());
        worker.scheduler().outlook_into(&mut outlook);
        assert_eq!(outlook.waiting.len(), 1);
        outlook.waiting[0].output_left
    };
    let ask = |field: &str, value: Value| {
        let mut body = json!({ "stream": true });
        body[field] = value;
        (State(state.clone()), Bytes::from(body.to_string()))
    };
    let (at, body) = ask("messages", json!([{ "role": "user", "content": "x" }]));
    let chat = openai::chat_completions(at, body).await.expect("a reply");
    assert!(reserved(&state) > slot / 2);
    drop(chat);
    let (at, body) = ask("input", json!("x"));
    let response = responses::create(at, body).await.expect("a reply");
    assert!(reserved(&state) > slot / 2);
    drop(response);
    let (at, body) = ask("prompt", json!("x"));
    let completion = openai::completions(at, body).await.expect("a reply");
    assert_eq!(reserved(&state), 16);
    drop(completion);
}
