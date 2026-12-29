use serde_json::json;

use super::chat::{ChatDelta, ChatTemplateKwargs, chat_finish_reason, reasoning, tool_call_value};
use super::completions::{Prompt, prompt_of};
use super::history::{ChatMessage, conversation, replayed_tool_calls};
use super::*;
use crate::http::chat::{Content, Turn};
use crate::http::options::Offer;
use crate::http::tools::ParsedToolCall;

/// Whether a chat request thinks and at what effort: the template
/// argument decides whether when it is there, a named effort otherwise,
/// and the server's default when the request names neither.
#[test]
fn a_named_effort_decides_thinking_unless_the_switch_is_given() {
    let kwargs = |json: &str| serde_json::from_str::<ChatTemplateKwargs>(json).unwrap();
    let level = |s: &str| Some(s.to_owned());
    assert_eq!(reasoning(None, None, true), (true, None));
    assert_eq!(reasoning(None, None, false), (false, None));
    assert_eq!(
        reasoning(None, level("xhigh"), false),
        (true, level("xhigh"))
    );
    assert_eq!(reasoning(None, level("none"), true), (false, None));
    assert_eq!(reasoning(None, level("off"), true), (false, level("off")));
    let both = kwargs(r#"{"enable_thinking": false, "reasoning_effort": "low"}"#);
    assert_eq!(reasoning(Some(&both), None, true), (false, level("low")));
    // OpenAI's field is read before the template argument.
    assert_eq!(
        reasoning(Some(&both), level("xhigh"), true),
        (false, level("xhigh"))
    );
    let level_only = kwargs(r#"{"reasoning_effort": "xhigh"}"#);
    assert_eq!(
        reasoning(Some(&level_only), None, false),
        (true, level("xhigh"))
    );
    // `no_think` is a level only by name: it says not to.
    let no_think = kwargs(r#"{"reasoning_effort": "no_think"}"#);
    assert_eq!(reasoning(Some(&no_think), None, true), (false, None));
    assert_eq!(reasoning(None, level("no_think"), true), (false, None));
}

fn message(role: &str, content: &str) -> ChatMessage {
    ChatMessage {
        role: role.to_owned(),
        content: Some(Content::Text(content.to_owned())),
        ..ChatMessage::default()
    }
}

#[test]
fn leading_system_messages_merge_and_the_rest_become_turns() {
    let conversation = conversation(vec![
        message("system", "Be terse."),
        message("developer", "Answer in English."),
        message("user", "Hi"),
    ])
    .expect("a system-led conversation should fold");
    assert_eq!(
        conversation.system.as_deref(),
        Some("Be terse.\nAnswer in English.")
    );
    assert_eq!(conversation.turns.len(), 1);
}

#[test]
fn a_late_system_message_becomes_a_system_turn() {
    let conv = conversation(vec![message("user", "Hi"), message("system", "Be terse.")])
        .expect("a system message after a turn should become a system turn");
    assert_eq!(conv.turns.len(), 2);
    assert!(
        conv.render(true)
            .contains("<|im_start|>system\nBe terse.<|im_end|>\n")
    );
}

#[test]
fn a_tool_message_becomes_a_tool_response_turn() {
    let folded = conversation(vec![
        message("user", "Weather?"),
        message("assistant", "checking"),
        message("tool", "Sunny"),
        message("tool", "Windy"),
    ])
    .expect("tool messages fold");
    // Consecutive tool messages share one turn, as the template merges
    // them into one user turn of <tool_response> blocks.
    assert_eq!(folded.turns.len(), 3);
    assert!(matches!(
        &folded.turns[2],
        Turn::ToolResults(results) if results == &["Sunny".to_owned(), "Windy".to_owned()]
    ));
}

#[test]
fn generated_calls_round_trip_through_sandbox_and_replay() {
    use llmcuda_server::sandbox::{ToolDialect, ToolInvocation};
    let call = ParsedToolCall {
        name: "run".to_owned(),
        arguments: json!({"command":"echo ok"}).as_object().unwrap().clone(),
    };
    let wire = tool_call_value("7", 0, &call);
    let invocation = ToolInvocation::parse(&wire, ToolDialect::ChatCompletions).unwrap();
    assert_eq!(invocation.call, call);
    let result = invocation.result(json!("ok\n"));
    assert_eq!(result["role"], "tool");
    assert_eq!(result["tool_call_id"], wire["id"]);
    assert_eq!(result["content"], "ok\n");
    assert_eq!(replayed_tool_calls(Some(vec![wire])).unwrap(), vec![call]);
}

#[test]
fn replayed_tool_calls_parse_string_and_object_arguments() {
    let calls = replayed_tool_calls(Some(vec![
        json!({ "id": "call_1", "type": "function",
                    "function": { "name": "f", "arguments": r#"{"city":"Paris"}"# } }),
        json!({ "function": { "name": "g", "arguments": { "days": 3 } } }),
    ]))
    .expect("well-formed replays parse");
    assert_eq!(calls[0].name, "f");
    assert_eq!(calls[0].arguments.get("city"), Some(&json!("Paris")));
    assert_eq!(calls[1].arguments.get("days"), Some(&json!(3)));

    assert!(replayed_tool_calls(Some(vec![json!({ "function": {} })])).is_err());
    assert!(
        replayed_tool_calls(Some(vec![
            json!({ "function": { "name": "f", "arguments": "not json" } })
        ]))
        .is_err()
    );
}

#[test]
fn tool_choice_auto_and_none_work_and_forcing_is_refused() {
    let offer = |choice: Value| Offer::of_openai(Some(&choice));
    assert_eq!(Offer::of_openai(None).expect("the default"), Offer::All);
    assert_eq!(offer(json!("auto")).expect("auto offers"), Offer::All);
    assert_eq!(offer(json!("none")).expect("withholds"), Offer::Nothing);
    assert!(offer(json!("required")).is_err());
    assert!(offer(json!({ "type": "function", "function": { "name": "f" } })).is_err());
}

#[test]
fn a_finished_turn_with_calls_reports_tool_calls_but_a_truncated_one_length() {
    assert_eq!(chat_finish_reason(&Finish::EndOfTurn, 2), "tool_calls");
    assert_eq!(chat_finish_reason(&Finish::EndOfTurn, 0), "stop");
    assert_eq!(chat_finish_reason(&Finish::Length, 2), "length");
    let stopped = Finish::StopSequence("END".to_owned());
    assert_eq!(chat_finish_reason(&stopped, 1), "tool_calls");
    assert_eq!(chat_finish_reason(&stopped, 0), "stop");
}

#[test]
fn a_conversation_with_no_turns_is_refused() {
    assert!(conversation(vec![message("system", "Be terse.")]).is_err());
}

#[test]
fn a_stop_string_and_a_stop_list_are_the_same_thing() {
    let one: Option<Stop> = serde_json::from_str(r#""END""#).ok();
    let many: Option<Stop> = serde_json::from_str(r#"["END",""]"#).ok();
    assert_eq!(stop_sequences(one), vec!["END".to_owned()]);
    assert_eq!(stop_sequences(many), vec!["END".to_owned()]);
    assert!(stop_sequences(None).is_empty());
}

#[test]
fn asking_for_more_than_one_completion_is_refused() {
    assert!(reject_shape_changing(Some(2), None).is_err());
    assert!(reject_shape_changing(None, Some(4)).is_err());
    assert!(reject_shape_changing(Some(1), Some(1)).is_ok());
    assert!(reject_shape_changing(None, None).is_ok());
}

#[test]
fn a_tool_message_may_carry_an_image_and_an_assistant_one_may_not() {
    // OpenAI has no `tool_result` block, so a tool that returns an image
    // sends it as the `tool` message's own content. That renders inside a
    // user turn, which is the only place the template has vision markup —
    // an assistant turn still has none.
    /// A 1x1 PNG, small enough to inline.
    const PNG_1X1: &str = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC";
    let image = format!(
        r#"{{"type":"image_url","image_url":{{"url":"data:image/png;base64,{PNG_1X1}"}}}}"#
    );
    let tool = ChatMessage {
        role: "tool".to_owned(),
        content: Some(serde_json::from_str(&format!("[{image}]")).expect("an image part parses")),
        ..ChatMessage::default()
    };
    let folded = conversation(vec![message("user", "screenshot it"), tool])
        .expect("a tool message's image folds");
    assert_eq!(folded.images.len(), 1);
    assert!(matches!(
        folded.turns.last(),
        Some(Turn::ToolResults(results)) if results.len() == 1
    ));

    let assistant = ChatMessage {
        role: "assistant".to_owned(),
        content: Some(serde_json::from_str(&format!("[{image}]")).expect("an image part parses")),
        ..ChatMessage::default()
    };
    assert!(conversation(vec![message("user", "hi"), assistant]).is_err());
}

#[test]
fn a_turn_that_only_called_tools_carries_a_null_content_not_a_missing_one() {
    // The streaming delta omits the field, but the message writes `null`
    // as OpenAI does: a client that reads `content` as a required
    // nullable field must see the key.
    let message = ChatDelta {
        role: Some("assistant"),
        content: Some(None),
        tool_calls: Some(vec![json!({"id": "call_1_0"})]),
        ..ChatDelta::default()
    };
    let wire = serde_json::to_value(&message).expect("serializes");
    assert_eq!(wire["content"], Value::Null);
    assert!(wire.as_object().expect("object").contains_key("content"));
}

#[test]
fn a_delta_that_carries_no_text_omits_content_entirely() {
    // The other half of the same field: a streaming delta announcing a
    // tool call has no `content` key, which is what clients accumulate by.
    let delta = ChatDelta {
        tool_calls: Some(vec![json!({"index": 0})]),
        ..ChatDelta::default()
    };
    let wire = serde_json::to_value(&delta).expect("serializes");
    assert!(!wire.as_object().expect("object").contains_key("content"));
}

#[test]
fn a_prompt_is_read_in_every_shape_that_holds_one() {
    let text = || Prompt::Text("Hi".to_owned());
    let tokens = || Prompt::Tokens(vec![1, 2]);
    assert_eq!(prompt_of(json!("Hi")).expect("text"), text());
    assert_eq!(prompt_of(json!(["Hi"])).expect("one text"), text());
    assert_eq!(prompt_of(json!([1, 2])).expect("tokens"), tokens());
    assert_eq!(prompt_of(json!([[1, 2]])).expect("one list"), tokens());
    for refused in [
        json!(null),
        json!([]),
        json!([[]]),
        json!([-1]),
        json!([1.5]),
        json!([[[1]]]),
        json!(["a", 1]),
    ] {
        assert!(prompt_of(refused.clone()).is_err(), "{refused}");
    }
    let batch = prompt_of(json!(["a", "b"])).expect_err("two prompts");
    assert!(batch.message().contains("batch"));
}

/// History as clients wrote it before `tools`, and what others name a turn's
/// reasoning.
#[test]
fn older_and_other_spellings_of_an_assistant_turn_are_read() {
    let messages: Vec<ChatMessage> = serde_json::from_value(json!([
        { "role": "user", "content": "Weather?" },
        { "role": "assistant", "content": null, "reasoning": "Ask.",
          "function_call": { "name": "f", "arguments": "{\"city\":\"Paris\"}" } },
        { "role": "function", "name": "f", "content": "Sunny" },
        { "role": "assistant", "reasoning": "a", "reasoning_content": "b", "refusal": "No." },
    ]))
    .expect("messages");
    let conversation = conversation(messages).expect("a conversation");
    let Turn::Assistant {
        reasoning,
        tool_calls,
        ..
    } = &conversation.turns[1]
    else {
        panic!("{:?}", conversation.turns[1]);
    };
    assert_eq!(reasoning, "Ask.");
    assert_eq!(tool_calls[0].arguments["city"], "Paris");
    assert!(matches!(&conversation.turns[2], Turn::ToolResults(results) if results == &["Sunny"]));
    assert!(matches!(
        &conversation.turns[3],
        Turn::Assistant { reasoning, content, .. } if reasoning == "b" && content == "No."
    ));
}

#[test]
fn a_replayed_call_of_a_custom_tool_keeps_its_text() {
    let call = json!({ "id": "c", "type": "custom", "custom": { "name": "patch", "input": "+a" } });
    let calls = replayed_tool_calls(Some(vec![call])).expect("a call");
    assert_eq!(calls[0].name, "patch");
    assert_eq!(calls[0].arguments["input"], "+a");
}
