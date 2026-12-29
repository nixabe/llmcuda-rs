use super::*;
use crate::http::chat::Turn;
use crate::http::options::Offer;
use crate::http::tools::ParsedToolCall;
use crate::http::vision::IMAGE_MARKER;

fn collected(reasoning: &str, text: &str, calls: Vec<ParsedToolCall>) -> Collected {
    Collected {
        reasoning: reasoning.to_owned(),
        text: text.to_owned(),
        tool_calls: calls,
    }
}

fn call(name: &str) -> ParsedToolCall {
    let mut arguments = serde_json::Map::new();
    arguments.insert("city".to_owned(), Value::String("Paris".to_owned()));
    ParsedToolCall {
        name: name.to_owned(),
        arguments,
    }
}

#[test]
fn a_reply_cut_off_mid_thought_carries_no_empty_text_block() {
    // Hitting max_tokens while still thinking must not emit a thinking
    // block plus `{"type":"text","text":""}`. A client that replays that
    // assistant turn is sending an empty text block back, which the API
    // rejects — so the harness breaks on its *next* request, not this one.
    let blocks = content_blocks(&collected("still thinking", "", vec![]), "7");
    assert_eq!(
        blocks.len(),
        1,
        "expected only the thinking block: {blocks:?}"
    );
    assert_eq!(blocks[0]["type"], "thinking");
}

#[test]
fn a_thinking_block_is_signed_and_the_signature_is_never_empty() {
    // The spec requires a non-empty signature and clients replay the
    // block unmodified; a validating one rejects "".
    let blocks = content_blocks(&collected("thought", "answer", vec![]), "7");
    let signature = blocks[0]["signature"]
        .as_str()
        .expect("signature is a string");
    assert!(
        !signature.is_empty(),
        "thinking blocks must carry a signature"
    );
}

#[test]
fn tool_calls_follow_the_text_and_do_not_drag_an_empty_block_with_them() {
    let blocks = content_blocks(&collected("", "", vec![call("get_weather")]), "7");
    assert_eq!(blocks.len(), 1);
    assert_eq!(blocks[0]["type"], "tool_use");
    assert_eq!(blocks[0]["name"], "get_weather");
    assert_eq!(blocks[0]["input"]["city"], "Paris");
}

#[test]
fn a_reply_with_nothing_in_it_still_has_one_block() {
    // `content: []` breaks clients that index the first block, so the
    // degenerate case keeps one.
    let blocks = content_blocks(&collected("", "", vec![]), "7");
    assert_eq!(blocks.len(), 1);
    assert_eq!(blocks[0]["type"], "text");
}

#[test]
fn stop_reason_is_tool_use_only_when_a_call_was_made() {
    assert_eq!(stop_reason(&Finish::EndOfTurn, 1), "tool_use");
    assert_eq!(stop_reason(&Finish::EndOfTurn, 0), "end_turn");
    assert_eq!(stop_reason(&Finish::Length, 1), "max_tokens");
}

fn request(body: &str) -> MessagesRequest {
    serde_json::from_str(body).expect("test request should parse")
}

#[test]
fn a_system_string_and_a_system_block_list_are_the_same_thing() {
    // `render` takes the resolved flag, so pass it explicitly here.
    let plain = request(
        r#"{"max_tokens":16,"system":"Be terse.","messages":[{"role":"user","content":"Hi"}]}"#,
    );
    let blocks = request(
        r#"{"max_tokens":16,"system":[{"type":"text","text":"Be terse."}],
                "messages":[{"role":"user","content":[{"type":"text","text":"Hi"}]}]}"#,
    );
    assert_eq!(
        plain.conversation().unwrap().render(true),
        blocks.conversation().unwrap().render(true)
    );
}

#[test]
fn a_single_system_object_in_json_and_role_system_in_messages_are_both_accepted() {
    let single_obj = request(
        r#"{"max_tokens":16,"system":{"type":"text","text":"Be terse."},"messages":[{"role":"user","content":"Hi"}]}"#,
    );
    let in_messages = request(
        r#"{"max_tokens":16,"messages":[{"role":"system","content":"Be terse."},{"role":"user","content":"Hi"}]}"#,
    );
    let rendered_single = single_obj.conversation().unwrap().render(true);
    let rendered_in_msg = in_messages.conversation().unwrap().render(true);
    assert!(rendered_single.contains("<|im_start|>system\nBe terse.<|im_end|>\n"));
    assert!(rendered_in_msg.contains("<|im_start|>system\nBe terse.<|im_end|>\n"));
}

#[test]
fn a_silent_request_follows_the_server_default() {
    let silent = request(r#"{"max_tokens":1,"messages":[]}"#);
    assert!(silent.thinking_enabled(true));
    assert!(!silent.thinking_enabled(false));
}

#[test]
fn a_request_that_names_a_mode_overrides_the_server_default() {
    // Either way round: `--no-reasoning` must not silently ignore a
    // caller that asked for thinking, and neither must the reverse.
    let on = request(r#"{"max_tokens":1,"messages":[],"thinking":{"type":"enabled"}}"#);
    let off = request(r#"{"max_tokens":1,"messages":[],"thinking":{"type":"disabled"}}"#);
    assert!(on.thinking_enabled(false));
    assert!(!off.thinking_enabled(true));
}

#[test]
fn an_empty_conversation_is_refused() {
    assert!(
        request(r#"{"max_tokens":1,"messages":[]}"#)
            .conversation()
            .is_err()
    );
}

#[test]
fn a_stop_sequence_is_reported_as_its_own_reason() {
    let finish = Finish::StopSequence("END".to_owned());
    assert_eq!(stop_reason(&finish, 0), "stop_sequence");
    assert_eq!(stop_sequence(&finish), json!("END"));
    assert_eq!(stop_reason(&Finish::EndOfTurn, 0), "end_turn");
    assert_eq!(stop_sequence(&Finish::EndOfTurn), serde_json::Value::Null);
    assert_eq!(stop_reason(&Finish::Length, 0), "max_tokens");
}

#[test]
fn a_turn_that_called_tools_stops_with_tool_use() {
    assert_eq!(stop_reason(&Finish::EndOfTurn, 1), "tool_use");
    // A truncated call list is a truncation, not a tool_use turn.
    assert_eq!(stop_reason(&Finish::Length, 1), "max_tokens");
}

#[test]
fn generated_tool_use_round_trips_through_sandbox_and_replay() {
    use llmcuda_server::sandbox::{ToolDialect, ToolInvocation};
    let call = ParsedToolCall {
        name: "run".to_owned(),
        arguments: json!({"command":"echo ok"}).as_object().unwrap().clone(),
    };
    let blocks = content_blocks(&collected("", "", vec![call.clone()]), "7");
    let invocation = ToolInvocation::parse(&blocks[0], ToolDialect::Anthropic).unwrap();
    assert_eq!(invocation.call, call);
    let result = invocation.result(json!("ok\n"));
    assert_eq!(result["tool_use_id"], blocks[0]["id"]);
    let request: MessagesRequest = serde_json::from_value(json!({"max_tokens":16,"messages":[
        {"role":"assistant","content":blocks}, {"role":"user","content":[result]}
    ]}))
    .unwrap();
    let conversation = request.conversation().unwrap();
    assert!(
        matches!(&conversation.turns[0], Turn::Assistant { tool_calls, .. } if tool_calls == &[call])
    );
    assert!(matches!(&conversation.turns[1], Turn::ToolResults(results) if results == &["ok\n"]));
}

#[test]
fn tool_use_and_tool_result_blocks_fold_into_the_conversation() {
    let request = request(
        r#"{"max_tokens":16,"messages":[
                {"role":"user","content":"Weather?"},
                {"role":"assistant","content":[
                    {"type":"tool_use","id":"toolu_1","name":"get_weather","input":{"city":"Paris"}}]},
                {"role":"user","content":[
                    {"type":"tool_result","tool_use_id":"toolu_1","content":"Sunny"}]}
            ]}"#,
    );
    let conversation = request.conversation().expect("tool turns fold");
    assert_eq!(conversation.turns.len(), 3);
    assert!(matches!(
        &conversation.turns[1],
        Turn::Assistant { tool_calls, .. } if tool_calls.len() == 1
    ));
    assert!(matches!(
        &conversation.turns[2],
        Turn::ToolResults(results) if results == &["Sunny".to_owned()]
    ));
}

#[test]
fn forcing_a_tool_is_refused_but_auto_and_none_are_honoured() {
    let auto = request(r#"{"max_tokens":1,"messages":[],"tool_choice":{"type":"auto"}}"#);
    let none = request(r#"{"max_tokens":1,"messages":[],"tool_choice":{"type":"none"}}"#);
    let any = request(r#"{"max_tokens":1,"messages":[],"tool_choice":{"type":"any"}}"#);
    assert_eq!(auto.offer().expect("auto offers"), Offer::All);
    assert_eq!(none.offer().expect("none withholds"), Offer::Nothing);
    assert!(any.offer().is_err());
}

/// A 1x1 PNG and a 2x1 PNG, so a test can say which image landed where
/// by its width rather than by trusting the order it asserts.
const PNG_1X1: &str =
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC";
const PNG_2X1: &str = "iVBORw0KGgoAAAANSUhEUgAAAAIAAAABCAIAAAB7QOjdAAAADUlEQVR4nGNgYPgPRAAFAgH/wSuWnwAAAABJRU5ErkJggg==";

#[test]
fn a_tool_results_image_is_served_and_ordered_ahead_of_the_user_text_beside_it() {
    // The hazard this endpoint owns: a results turn is pushed before the
    // user turn from the same message whatever order the parts arrived
    // in, so the result's image has to reach `images` first — pads and
    // images zip positionally, and one transposition misplaces every
    // span after it. Here the user's own image part sits *before* the
    // tool result in the array, and must still come second.
    let request = request(&format!(
        r#"{{"max_tokens":16,"messages":[
                {{"role":"user","content":"look at this"}},
                {{"role":"assistant","content":[
                    {{"type":"tool_use","id":"tu_1","name":"screenshot","input":{{}}}}]}},
                {{"role":"user","content":[
                    {{"type":"image","source":{{"type":"base64","data":"{PNG_1X1}"}}}},
                    {{"type":"tool_result","tool_use_id":"tu_1","content":[
                        {{"type":"text","text":"the page"}},
                        {{"type":"image","source":{{"type":"base64","data":"{PNG_2X1}"}}}}]}}]}}
            ]}}"#
    ));
    let conversation = request
        .conversation()
        .expect("a tool result with an image folds");
    assert_eq!(conversation.images.len(), 2);
    assert_eq!(conversation.images[0].width, 2, "the tool result's, first");
    assert_eq!(conversation.images[1].width, 1, "the user's own, second");

    let rendered = conversation.render(true);
    assert_eq!(
        rendered.matches(IMAGE_MARKER).count(),
        conversation.images.len(),
        "one marker per image: {rendered}"
    );
    let results_at = rendered.find("the page").expect("a results turn");
    let user_at = rendered.rfind("<|im_start|>user").expect("a user turn");
    assert!(
        results_at < user_at,
        "the results turn renders first: {rendered}"
    );
}

#[test]
fn a_tool_role_message_may_carry_an_image_too() {
    let request = request(&format!(
        r#"{{"max_tokens":16,"messages":[
                {{"role":"user","content":"screenshot it"}},
                {{"role":"tool","content":[
                    {{"type":"image","source":{{"type":"base64","data":"{PNG_2X1}"}}}}]}}
            ]}}"#
    ));
    let conversation = request.conversation().expect("a tool turn's image folds");
    assert_eq!(conversation.images.len(), 1);
    assert_eq!(conversation.images[0].width, 2);
    assert!(conversation.render(true).contains(&format!(
        "<tool_response>\n{IMAGE_MARKER}\n</tool_response>"
    )));
}

#[test]
fn an_image_in_an_assistant_turn_is_still_refused() {
    // Images are accepted in tool results but not in the model's own
    // turns: the template has no vision markup there.
    let request = request(&format!(
        r#"{{"max_tokens":16,"messages":[
                {{"role":"user","content":"hi"}},
                {{"role":"assistant","content":[
                    {{"type":"image","source":{{"type":"base64","data":"{PNG_1X1}"}}}}]}}
            ]}}"#
    ));
    assert!(request.conversation().is_err());
}

#[test]
fn a_bare_string_tool_choice_is_read_rather_than_ignored() {
    // The string form an OpenAI-shaped client sends must not be taken as
    // `auto`: `"none"` would offer the tools it asked this server to
    // withhold, and `"required"` would be answered 200 as a guarantee
    // nothing here keeps.
    let auto = request(r#"{"max_tokens":1,"messages":[],"tool_choice":"auto"}"#);
    let none = request(r#"{"max_tokens":1,"messages":[],"tool_choice":"none"}"#);
    let required = request(r#"{"max_tokens":1,"messages":[],"tool_choice":"required"}"#);
    assert_eq!(auto.offer().expect("auto offers"), Offer::All);
    assert_eq!(none.offer().expect("none withholds"), Offer::Nothing);
    assert!(required.offer().is_err(), "forcing is still refused");
}

#[test]
fn a_thinking_block_closed_by_a_tool_call_is_still_signed() {
    // Every reasoning turn that ends in a tool call closes its thinking
    // block on the tool-call path. A client that keeps only signed
    // thinking would replay that turn without it, and the model would
    // lose its chain across the tool boundary.
    let events = close_block(Some("thinking"), 0, "7");
    assert_eq!(events.len(), 2, "sign, then stop: {events:?}");
    assert_eq!(events[0]["delta"]["type"], "signature_delta");
    assert_eq!(events[0]["delta"]["signature"], thinking_signature("7"));
    assert_eq!(events[0]["index"], 0);
    assert_eq!(events[1]["type"], "content_block_stop");
    assert_eq!(events[1]["index"], 0);
}

#[test]
fn only_a_thinking_block_is_signed_and_a_closed_one_emits_nothing() {
    let text = close_block(Some("text"), 3, "7");
    assert_eq!(text.len(), 1, "a text block only stops: {text:?}");
    assert_eq!(text[0]["type"], "content_block_stop");
    assert_eq!(text[0]["index"], 3);
    assert!(
        close_block(None, 0, "7").is_empty(),
        "nothing open, nothing to close"
    );
}

#[test]
fn every_close_block_event_names_itself_in_type() {
    // The stream names each SSE event after this field, so a payload
    // without one would be yielded under a panicking `expect`.
    for open in [Some("thinking"), Some("text")] {
        for event in close_block(open, 0, "1") {
            assert!(
                event.get("type").and_then(Value::as_str).is_some(),
                "no `type` in {event:?}"
            );
        }
    }
}

/// A template that finds a result's call by its id is given the ids.
#[test]
fn calls_and_results_keep_their_ids() {
    let request: MessagesRequest = serde_json::from_value(json!({
        "max_tokens": 1,
        "messages": [
            { "role": "user", "content": "x" },
            { "role": "assistant", "content": [
                { "type": "text", "text": "Look." },
                { "type": "tool_use", "id": "a", "name": "f", "input": {} },
                { "type": "tool_use", "id": "b", "name": "f", "input": {} },
            ] },
            { "role": "user", "content": [
                { "type": "tool_result", "tool_use_id": "b", "content": "rb" },
                { "type": "tool_result", "tool_use_id": "a", "content": "ra" },
            ] },
        ],
    }))
    .expect("a request");
    let conversation = request.conversation().expect("a conversation");
    assert_eq!(conversation.ids_of(1, 2), Some(vec!["a", "b"]));
    assert_eq!(conversation.ids_of(2, 2), Some(vec!["b", "a"]));
}

#[test]
fn a_failed_result_says_so_once() {
    let request = request(
        r#"{"max_tokens":1,"messages":[{"role":"user","content":[
            {"type":"tool_result","tool_use_id":"a","content":"no such file","is_error":true},
            {"type":"tool_result","tool_use_id":"b","is_error":true,
             "content":"Tool execution reported an error.\nnope"},
            {"type":"tool_result","tool_use_id":"c","content":"fine","is_error":false}]}]}"#,
    );
    let conversation = request.conversation().expect("results fold");
    let Turn::ToolResults(results) = &conversation.turns[0] else {
        panic!("{:?}", conversation.turns[0]);
    };
    let expected = [
        "Tool execution reported an error.\nno such file",
        "Tool execution reported an error.\nnope",
        "fine",
    ];
    assert_eq!(results, &expected);
}

/// What is the caller's own material is read or refused, and never skipped.
#[test]
fn a_document_is_read_as_text_or_refused() {
    let with = |block: Value| {
        let body = json!({ "messages": [{ "role": "user", "content": [block] }] });
        let request: MessagesRequest = serde_json::from_value(body).expect("a request");
        request.conversation().map(|c| c.render(true))
    };
    let text = json!({ "type": "document", "source": { "type": "text", "data": "It rained." } });
    assert!(with(text).expect("text").contains("It rained."));
    let found = json!({
        "type": "search_result", "source": "s", "title": "t",
        "content": [{ "type": "text", "text": "It snowed." }],
    });
    assert!(with(found).expect("a result").contains("It snowed."));
    let pdf = json!({ "type": "document", "source": { "type": "base64", "data": "JVBERi0=" } });
    assert!(with(pdf).is_err());
    assert!(with(json!({ "type": "image" })).is_err());
    assert!(with(json!({ "type": "tool_use", "id": "a", "name": "f", "input": {} })).is_err());
}

#[test]
fn thinking_of_an_unknown_kind_is_refused() {
    let of = |kind: &str| {
        let body = json!({ "messages": [], "thinking": { "type": kind } });
        let request: MessagesRequest = serde_json::from_value(body).expect("a request");
        request.check()
    };
    for kind in ["enabled", "adaptive", "disabled"] {
        assert!(of(kind).is_ok(), "{kind}");
    }
    assert!(of("between_tools").is_err());
}

#[test]
fn an_effort_is_read_and_does_not_turn_thinking_on() {
    let request = request(
        r#"{"messages":[],"thinking":{"type":"disabled"},"output_config":{"effort":"max"}}"#,
    );
    assert_eq!(request.effort(), Some("max"));
    assert!(!request.thinking_enabled(true));
    // Nor off: a template that has such a level would close the reasoning
    // that the reply is read as beginning in.
    for level in ["no_think", "off", "none"] {
        let body = json!({ "messages": [], "output_config": { "effort": level } });
        let request: MessagesRequest = serde_json::from_value(body).expect("a request");
        assert_eq!(request.effort(), None, "{level}");
        assert!(request.thinking_enabled(true));
    }
}
