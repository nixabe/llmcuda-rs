use super::*;

fn parts(value: serde_json::Value) -> Content {
    serde_json::from_value(value).expect("content parses")
}

#[test]
fn a_refusal_part_renders_as_the_turn_s_text() {
    // `refusal` is a valid assistant content type, so a harness replaying
    // an assistant turn that contained one must not be refused.
    let folded = parts(serde_json::json!([{"type": "refusal", "refusal": "I can't help."}]))
        .fold()
        .expect("a refusal is content, not an error");
    assert_eq!(folded.text, "I can't help.");
}

#[test]
fn an_unrecognized_part_is_skipped_rather_than_failing_the_turn() {
    // A part a provider invented is its own artifact; the text beside it
    // is the conversation, and it must still serve.
    let folded = parts(serde_json::json!([
        {"type": "text", "text": "before"},
        {"type": "redacted_thinking", "data": "opaque"},
        {"type": "text", "text": "after"},
    ]))
    .fold()
    .expect("an unknown part must not fail the request");
    assert_eq!(folded.text, "before\nafter");
}

#[test]
fn content_the_server_cannot_read_is_still_refused() {
    // The exception, and the reason it is one: these carry the caller's
    // own material. Skipping a document means answering about something
    // never seen, which is worse than saying it is unsupported.
    for kind in ["input_file", "document", "input_audio"] {
        let refused = parts(serde_json::json!([{"type": kind}])).fold();
        assert!(refused.is_err(), "`{kind}` must be refused, not skipped");
    }
}

fn user(text: &str) -> Turn {
    Turn::User(text.to_owned())
}

fn assistant(reasoning: &str, content: &str) -> Turn {
    Turn::assistant_text(reasoning.to_owned(), content.to_owned())
}

#[test]
fn a_single_question_renders_the_documented_chatml() {
    let conversation = Conversation {
        system: Some("You are terse.".to_owned()),
        turns: vec![user("Hi")],
        tools: Vec::new(),
        images: Vec::new(),
        call_ids: Vec::new(),
    };
    assert_eq!(
        conversation.render(true),
        "<|im_start|>system\nYou are terse.<|im_end|>\n\
             <|im_start|>user\nHi<|im_end|>\n\
             <|im_start|>assistant\n<think>\n"
    );
}

#[test]
fn thinking_off_hands_back_a_closed_empty_think_block() {
    let conversation = Conversation {
        system: None,
        turns: vec![user("Hi")],
        tools: Vec::new(),
        images: Vec::new(),
        call_ids: Vec::new(),
    };
    assert_eq!(
        conversation.render(false),
        "<|im_start|>user\nHi<|im_end|>\n\
             <|im_start|>assistant\n<think>\n\n</think>\n\n"
    );
}

#[test]
fn reasoning_before_the_last_question_is_dropped() {
    // Replaying every past reasoning span would grow the prompt without
    // bound and is not what the model was trained to read back.
    let conversation = Conversation {
        system: None,
        turns: vec![user("First"), assistant("pondering", "One"), user("Second")],
        tools: Vec::new(),
        images: Vec::new(),
        call_ids: Vec::new(),
    };
    let rendered = conversation.render(true);
    assert!(
        !rendered.contains("pondering"),
        "an assistant turn before the last user query must not replay its reasoning"
    );
    assert!(rendered.contains("<|im_start|>assistant\nOne<|im_end|>"));
}

#[test]
fn reasoning_after_the_last_question_is_replayed() {
    let conversation = Conversation {
        system: None,
        turns: vec![user("First"), assistant("pondering", "One")],
        tools: Vec::new(),
        images: Vec::new(),
        call_ids: Vec::new(),
    };
    assert!(
        conversation
            .render(true)
            .contains("<|im_start|>assistant\n<think>\npondering\n</think>\n\nOne<|im_end|>")
    );
}

#[test]
fn an_empty_system_message_adds_no_turn() {
    let conversation = Conversation {
        system: Some("   ".to_owned()),
        turns: vec![user("Hi")],
        tools: Vec::new(),
        images: Vec::new(),
        call_ids: Vec::new(),
    };
    assert!(!conversation.render(true).contains("system"));
}

#[test]
fn content_parts_are_joined_and_reasoning_kept_apart() {
    let content: Content = serde_json::from_str(
            r#"[{"type":"thinking","thinking":"why"},{"type":"text","text":"a"},{"type":"text","text":"b"}]"#,
        )
        .expect("content parts should parse");
    assert_eq!(
        content.split().expect("known parts should fold"),
        ("a\nb".to_owned(), "why".to_owned())
    );
}

#[test]
fn a_bare_string_is_content() {
    let content: Content = serde_json::from_str(r#""hello""#).expect("string should parse");
    assert_eq!(
        content.split().expect("a string should fold"),
        ("hello".to_owned(), String::new())
    );
}

fn weather_tool() -> ToolDefinition {
    ToolDefinition::from_openai(&serde_json::json!({
        "type": "function",
        "function": {
            "name": "get_weather",
            "parameters": {
                "type": "object",
                "properties": { "city": { "type": "string" } },
            },
        },
    }))
    .expect("a well-formed tool parses")
}

fn weather_call() -> ParsedToolCall {
    ParsedToolCall {
        name: "get_weather".to_owned(),
        arguments: serde_json::json!({ "city": "Paris", "days": 3 })
            .as_object()
            .expect("object")
            .clone(),
    }
}

#[test]
fn tools_render_the_templates_system_section_with_the_system_text_after() {
    let conversation = Conversation {
        system: Some("Be terse.".to_owned()),
        turns: vec![user("Hi")],
        tools: vec![weather_tool()],
        images: Vec::new(),
        call_ids: Vec::new(),
    };
    let rendered = conversation.render(true);
    let expected_open = "<|im_start|>system\n# Tools\n\nYou have access to the following \
             functions:\n\n<tools>\n{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", \"description\": \"\", \
             \"parameters\": {\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"string\"}}}}}\
             \n</tools>";
    assert!(rendered.starts_with(expected_open), "{rendered}");
    assert!(rendered.contains("ONLY reply in the following format with NO suffix"));
    assert!(
        rendered.contains("</IMPORTANT>\n\nBe terse.<|im_end|>\n"),
        "the caller's system text must follow the tool section: {rendered}"
    );
}

#[test]
fn a_replayed_tool_call_renders_the_function_parameter_markup() {
    let conversation = Conversation {
        system: None,
        turns: vec![
            user("Weather?"),
            Turn::Assistant {
                reasoning: String::new(),
                content: String::new(),
                tool_calls: vec![weather_call()],
            },
            Turn::ToolResults(vec!["Sunny".to_owned()]),
        ],
        tools: vec![weather_tool()],
        images: Vec::new(),
        call_ids: Vec::new(),
    };
    let rendered = conversation.render(true);
    // Empty content: the call follows the header with no blank line. The
    // assistant turn is after the last real query, so its (empty)
    // reasoning is replayed, exactly as the template does.
    assert!(
        rendered.contains(
            "<|im_start|>assistant\n<think>\n\n</think>\n\n<tool_call>\n\
                 <function=get_weather>\n<parameter=city>\nParis\n</parameter>\n\
                 <parameter=days>\n3\n</parameter>\n</function>\n</tool_call><|im_end|>\n"
        ),
        "{rendered}"
    );
    assert!(
        rendered.contains("<|im_start|>user\n<tool_response>\nSunny\n</tool_response><|im_end|>\n"),
        "{rendered}"
    );
}

#[test]
fn a_call_after_content_gets_a_blank_line_and_parallel_calls_one_newline() {
    let conversation = Conversation {
        system: None,
        turns: vec![
            user("Weather?"),
            Turn::Assistant {
                reasoning: String::new(),
                content: "Checking two cities.".to_owned(),
                tool_calls: vec![weather_call(), weather_call()],
            },
        ],
        tools: Vec::new(),
        images: Vec::new(),
        call_ids: Vec::new(),
    };
    let rendered = conversation.render(true);
    assert!(
        rendered.contains("Checking two cities.\n\n<tool_call>\n"),
        "{rendered}"
    );
    assert!(
        rendered.contains("</tool_call>\n<tool_call>\n"),
        "{rendered}"
    );
}

#[test]
fn consecutive_tool_results_share_one_user_turn() {
    let conversation = Conversation {
        system: None,
        turns: vec![
            user("Go"),
            Turn::assistant_text(String::new(), "ok".to_owned()),
            Turn::ToolResults(vec!["one".to_owned(), "two".to_owned()]),
        ],
        tools: Vec::new(),
        images: Vec::new(),
        call_ids: Vec::new(),
    };
    let rendered = conversation.render(true);
    assert!(
        rendered.contains(
            "<|im_start|>user\n<tool_response>\none\n</tool_response>\n\
                 <tool_response>\ntwo\n</tool_response><|im_end|>\n"
        ),
        "{rendered}"
    );
}

#[test]
fn tool_results_do_not_count_as_the_last_query() {
    // The template's multi_step_tool rule: reasoning stays replayed
    // across an agentic loop's tool steps, because a tool response is not
    // a user question.
    let conversation = Conversation {
        system: None,
        turns: vec![
            user("Weather?"),
            Turn::Assistant {
                reasoning: "let me check".to_owned(),
                content: String::new(),
                tool_calls: vec![weather_call()],
            },
            Turn::ToolResults(vec!["Sunny".to_owned()]),
        ],
        tools: Vec::new(),
        images: Vec::new(),
        call_ids: Vec::new(),
    };
    assert!(
        conversation.render(true).contains("let me check"),
        "reasoning before a tool response must be replayed"
    );
}

#[test]
fn malformed_tool_use_cannot_silently_lose_arguments() {
    for input in [
        serde_json::json!(null),
        serde_json::json!([]),
        serde_json::json!("broken"),
        serde_json::json!("[]"),
        serde_json::json!(42),
    ] {
        assert!(
            parts(serde_json::json!([{"type":"tool_use", "name":"run", "input":input}]))
                .fold()
                .is_err()
        );
    }
    for block in [
        serde_json::json!({"type":"tool_use", "input":{}}),
        serde_json::json!({"type":"tool_use", "name":"run"}),
        serde_json::json!({"type":"tool_use", "name":"", "input":{}}),
    ] {
        assert!(parts(serde_json::json!([block])).fold().is_err());
    }
    let folded = parts(
        serde_json::json!([{"type":"tool_use", "name":"run", "input":"{\"command\":\"echo ok\"}"}]),
    )
    .fold()
    .unwrap();
    assert_eq!(folded.tool_calls[0].arguments["command"], "echo ok");
}

#[test]
fn anthropic_tool_blocks_fold_into_calls_and_results() {
    let content: Content = serde_json::from_str(
        r#"[{"type":"tool_use","id":"tu_1","name":"get_weather","input":{"city":"Paris"}},
                {"type":"text","text":"done"}]"#,
    )
    .expect("tool_use blocks parse");
    let folded = content.fold().expect("tool blocks fold");
    assert_eq!(folded.tool_calls.len(), 1);
    assert_eq!(folded.tool_calls[0].name, "get_weather");
    assert_eq!(folded.text, "done");

    let result: Content = serde_json::from_str(
            r#"[{"type":"tool_result","tool_use_id":"tu_1","content":[{"type":"text","text":"Sunny"}]}]"#,
        )
        .expect("tool_result blocks parse");
    let results = result.fold().expect("results fold").tool_results;
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].text, "Sunny");
    assert!(results[0].images.is_empty());
}

#[test]
fn split_refuses_tool_blocks_where_they_have_no_meaning() {
    let content: Content =
        serde_json::from_str(r#"[{"type":"tool_use","id":"tu_1","name":"f","input":{}}]"#)
            .expect("tool_use blocks parse");
    assert!(content.split().is_err());
}

#[test]
fn non_string_parameter_values_render_as_json() {
    assert_eq!(parameter_value(&serde_json::json!("plain")), "plain");
    assert_eq!(parameter_value(&serde_json::json!(true)), "True");
    assert_eq!(parameter_value(&serde_json::json!(false)), "False");
    assert_eq!(parameter_value(&serde_json::Value::Null), "None");
    assert_eq!(
        parameter_value(&serde_json::json!({ "a": 1 })),
        r#"{"a": 1}"#
    );
}

/// A 1x1 red PNG, small enough to inline in every image test.
const PNG_1X1: &str = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4\
                           2mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==";

/// A 2x1 PNG, so a test that cares which image landed where can tell it
/// from [`PNG_1X1`] by its width rather than by trusting the order it
/// asserts.
const PNG_2X1: &str = "iVBORw0KGgoAAAANSUhEUgAAAAIAAAABCAIAAAB7QOjdAAAADUlEQVR4\
                           nGNgYPgPRAAFAgH/wSuWnwAAAABJRU5ErkJggg==";

#[test]
fn a_tool_result_folds_its_image_to_a_marker_and_its_pixels() {
    // A tool that returns a screenshot. The marker has to sit where the
    // block sat, because that is what the pads zip against.
    let result: Content = serde_json::from_str(&format!(
            r#"[{{"type":"tool_result","tool_use_id":"tu_1","content":[
                {{"type":"text","text":"here is the page"}},
                {{"type":"image","source":{{"type":"base64","media_type":"image/png","data":"{PNG_1X1}"}}}}
            ]}}]"#
        ))
        .expect("a tool_result with an image parses");
    let results = result.fold().expect("the result folds").tool_results;
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].text, format!("here is the page\n{IMAGE_MARKER}"));
    assert_eq!(results[0].images.len(), 1);
    assert_eq!(results[0].images[0].width, 1);
}

#[test]
fn every_dialects_image_block_works_inside_a_tool_result() {
    // Anthropic `image`, OpenAI `image_url` and Responses `input_image`
    // all reach this path, because a tool result folds through the same
    // part folding every other message's content does.
    for block in [
        format!(r#"{{"type":"image","source":{{"type":"base64","data":"{PNG_1X1}"}}}}"#),
        format!(
            r#"{{"type":"image_url","image_url":{{"url":"data:image/png;base64,{PNG_1X1}"}}}}"#
        ),
        format!(r#"{{"type":"input_image","image_url":"data:image/png;base64,{PNG_1X1}"}}"#),
    ] {
        let blocks: Vec<Value> = serde_json::from_str(&format!("[{block}]")).expect("block parses");
        let folded = Content::fold_blocks(&blocks).expect("the block folds");
        assert_eq!(folded.text, IMAGE_MARKER, "in {block}");
        assert_eq!(folded.images.len(), 1, "in {block}");
    }
}

#[test]
fn a_tool_result_carrying_something_unreadable_is_still_refused() {
    // The exception the module draws holds inside a tool result too: a
    // document is the caller's own material, and folding it away would
    // answer about something never seen.
    let blocks: Vec<Value> =
        serde_json::from_str(r#"[{"type":"input_file","file_id":"f_1"}]"#).expect("parses");
    assert!(Content::fold_blocks(&blocks).is_err());
}

#[test]
fn a_tool_results_image_joins_the_conversation_ahead_of_a_later_turns() {
    // The ordering rule, and the one that is easy to get wrong: pads and
    // images zip positionally, a results turn renders before any text
    // turn pushed after it, so the result's images must be in the list
    // first. The 2x1 image is the tool result's; the 1x1 is the user's.
    let mut conversation = Conversation::default();
    let blocks: Vec<Value> = serde_json::from_str(&format!(
        r#"[{{"type":"image","source":{{"type":"base64","data":"{PNG_2X1}"}}}}]"#
    ))
    .expect("parses");
    conversation.push_tool_result(Content::fold_blocks(&blocks).expect("folds"));
    conversation.images.push(
        crate::http::vision::decode_base64_image(PNG_1X1).expect("the user's own image decodes"),
    );
    conversation
        .turns
        .push(Turn::User(format!("and this one {IMAGE_MARKER}")));

    assert_eq!(conversation.images.len(), 2);
    assert_eq!(conversation.images[0].width, 2, "the tool result's, first");
    assert_eq!(conversation.images[1].width, 1, "the user's, second");

    let rendered = conversation.render(true);
    assert_eq!(
        rendered.matches(IMAGE_MARKER).count(),
        conversation.images.len(),
        "one marker per image, or the pads misplace every span after: {rendered}"
    );
    let results_at = rendered.find("<tool_response>").expect("a results turn");
    let user_at = rendered.find("and this one").expect("a user turn");
    assert!(results_at < user_at, "results render first: {rendered}");
}

#[test]
fn each_dialects_image_part_folds_to_the_same_marker_and_pixels() {
    let openai = format!(
        r#"[{{"type":"text","text":"look"}},
                {{"type":"image_url","image_url":{{"url":"data:image/png;base64,{PNG_1X1}"}}}}]"#
    );
    let anthropic = format!(
        r#"[{{"type":"text","text":"look"}},
                {{"type":"image","source":{{"type":"base64","media_type":"image/png","data":"{PNG_1X1}"}}}}]"#
    );
    let responses = format!(
        r#"[{{"type":"input_text","text":"look"}},
                {{"type":"input_image","image_url":"data:image/png;base64,{PNG_1X1}"}}]"#
    );
    for body in [openai, anthropic, responses] {
        let content: Content = serde_json::from_str(&body).expect("image parts parse");
        let folded = content.fold().expect("image parts fold");
        assert_eq!(folded.text, format!("look\n{IMAGE_MARKER}"));
        assert_eq!(folded.images.len(), 1);
        assert_eq!(
            (folded.images[0].width, folded.images[0].height),
            (1, 1),
            "{body}"
        );
    }
}

#[test]
fn split_refuses_images_where_only_text_belongs() {
    let content: Content = serde_json::from_str(&format!(
        r#"[{{"type":"input_image","image_url":"data:image/png;base64,{PNG_1X1}"}}]"#
    ))
    .expect("the part parses");
    let failure = content.split().expect_err("split has no image channel");
    assert!(failure.contains("user messages"), "{failure}");
}

#[test]
fn an_unknown_part_is_refused_by_name() {
    // Serde would report only that no variant of an untagged enum
    // matched, which does not tell the caller what this server refused.
    for part in [
        r#"{"type":"input_file","filename":"a.pdf","file_data":"data:application/pdf;base64,AAAA"}"#,
        r#"{"type":"input_file","file_id":"x"}"#,
        r#"{"type":"input_audio","input_audio":{"data":"AAAA","format":"wav"}}"#,
    ] {
        let content: Content =
            serde_json::from_str(&format!("[{part}]")).expect("an unknown part should still parse");
        let failure = content.split().expect_err(part);
        let kind = part.split('"').nth(3).expect("a type");
        assert!(failure.contains(&format!("`{kind}`")), "{failure}");
        assert!(failure.contains("supported"), "{failure}");
    }
}

#[test]
fn a_media_part_folds_to_the_marker_of_its_kind() {
    // What it names is looked at when it is brought in, not as it folds.
    use crate::http::video::VIDEO_MARKER;
    for (part, marker) in [
        (
            r#"{"type":"video_url","video_url":{"url":"data:video/mp4;base64,AAAA"}}"#,
            VIDEO_MARKER,
        ),
        (
            r#"{"type":"input_video","input_video":{"data":"data:video/mp4;base64,AAAA"}}"#,
            VIDEO_MARKER,
        ),
        // Meta's Responses API.
        (
            r#"{"type":"input_video","video_url":"data:video/mp4;base64,AAAA"}"#,
            VIDEO_MARKER,
        ),
        (
            r#"{"type":"input_video","video_url":"https://example.com/a.mp4"}"#,
            VIDEO_MARKER,
        ),
        (
            r#"{"type":"video_url","video_url":{"url":"https://example.com/a.mp4"}}"#,
            VIDEO_MARKER,
        ),
        (
            r#"{"type":"input_video","file_id":"file-video-1"}"#,
            VIDEO_MARKER,
        ),
        (
            r#"{"type":"input_file","file_id":"file-video-1"}"#,
            VIDEO_MARKER,
        ),
        (
            r#"{"type":"input_file","file_id":"file-image-1"}"#,
            IMAGE_MARKER,
        ),
        (
            r#"{"type":"input_image","file_id":"file-image-1"}"#,
            IMAGE_MARKER,
        ),
        (
            r#"{"type":"image_url","image_url":{"url":"https://example.com/a.png"}}"#,
            IMAGE_MARKER,
        ),
        (
            r#"{"type":"image","source":{"type":"url","url":"https://example.com/a.png"}}"#,
            IMAGE_MARKER,
        ),
    ] {
        let content: Content = serde_json::from_str(&format!("[{part}]")).expect("the part parses");
        let folded = content.fold().expect(part);
        assert_eq!(folded.text, marker, "{part}");
        assert_eq!(folded.images.len(), 1);
        assert!(folded.images[0].named.is_some(), "{part}");
        assert_eq!(folded.images[0].is_video(), marker == VIDEO_MARKER);
    }
    for part in [
        r#"{"type":"video_url","video_url":{"url":"file:///etc/passwd"}}"#,
        r#"{"type":"input_video","video_url":"data:video/mp4,AAAA"}"#,
        r#"{"type":"input_video","video_url":"data:video/mp4;base64,"}"#,
    ] {
        let content: Content = serde_json::from_str(&format!("[{part}]")).expect("the part parses");
        content.fold().expect_err(part);
    }
}

#[test]
fn a_media_part_that_names_nothing_is_refused() {
    // Skipped, it would be an answer about something never seen.
    for part in [
        r#"{"type":"video_url"}"#,
        r#"{"type":"video_url","video_url":{}}"#,
        r#"{"type":"input_video"}"#,
        r#"{"type":"input_video","video_url":null}"#,
        r#"{"type":"input_video","video_url":7}"#,
        r#"{"type":"input_video","input_video":{}}"#,
        r#"{"type":"input_video","file_id":null}"#,
        r#"{"type":"input_image"}"#,
    ] {
        let content: Content = serde_json::from_str(&format!("[{part}]")).expect("the part parses");
        let failure = content.fold().expect_err(part);
        let kind = part.split('"').nth(3).expect("a type");
        assert!(
            failure.contains(kind) || failure.contains("video part"),
            "{part}: {failure}"
        );
    }
}

#[test]
fn single_object_and_string_array_contents_fold_cleanly() {
    let single_obj: Content =
        serde_json::from_str(r#"{"type":"text","text":"hello single"}"#).unwrap();
    assert_eq!(single_obj.fold().unwrap().text, "hello single");

    let single_untyped: Content = serde_json::from_str(r#"{"text":"hello untyped"}"#).unwrap();
    assert_eq!(single_untyped.fold().unwrap().text, "hello untyped");

    let string_array: Content =
        serde_json::from_str(r#"["hello part 1", "hello part 2"]"#).unwrap();
    assert_eq!(
        string_array.fold().unwrap().text,
        "hello part 1\nhello part 2"
    );
}

#[test]
fn turn_system_renders_system_chatml() {
    let conv = Conversation {
        system: None,
        turns: vec![
            Turn::User("Hi".to_owned()),
            Turn::System("Context injection".to_owned()),
        ],
        tools: Vec::new(),
        images: Vec::new(),
        call_ids: Vec::new(),
    };
    assert!(
        conv.render(true)
            .contains("<|im_start|>system\nContext injection<|im_end|>\n")
    );
}
