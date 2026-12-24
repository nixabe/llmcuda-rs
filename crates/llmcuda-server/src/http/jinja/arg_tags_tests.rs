//! A template that writes calls as `hy_v4`'s does. The model's own is
//! checked in `openai/hy_v4_tests.rs`, which needs its file.

use super::super::chat::ToolResult;
use super::super::vision::IMAGE_MARKER;
use super::*;

/// The constructs of the real template that others do not use, small enough
/// to read: tags spelled with `format`, `no_think` among its efforts, text
/// it does not trim, no turn opened after one of the assistant's.
pub(crate) const STAND_IN: &str = r#"
{%- set s = ':t' -%}
{%- set think, thought = '<think{}>'.format(s), '</think{}>'.format(s) -%}
{%- if reasoning_effort is not defined -%}
    {%- set reasoning_effort = 'high' -%}
{%- elif reasoning_effort not in ['no_think', 'high'] -%}
    {{- raise_exception('no effort ' ~ reasoning_effort) -}}
{%- endif -%}
{%- macro said(content) -%}
    {%- if content is string -%}
        {{- content -}}
    {%- else -%}
        {%- for part in content -%}
            {{- part.text if part.type == 'text' else '<｜hy_image▁pad{}｜>'.format(s) -}}
        {%- endfor -%}
    {%- endif -%}
{%- endmacro -%}
{%- for tool in tools or [] -%}
    {{- '[' ~ tool.function.name ~ ']' -}}
{%- endfor -%}
{{- '[' ~ reasoning_effort ~ ']' -}}
{%- for message in messages -%}
    {{- '<' ~ message.role ~ '>' -}}
    {%- if message.role == 'assistant' -%}
        {{- think ~ (message.reasoning_content or '') ~ thought ~ message.content -}}
        {%- if message.tool_calls -%}
            {{- '<tool_calls{}>'.format(s) -}}
            {%- for call in message.tool_calls -%}
                {{- '<tool_call{}>'.format(s) ~ call.function.name -}}
                {%- for key, value in call.function.arguments.items() -%}
                    {{- '<arg_key{}>'.format(s) ~ key ~ '</arg_key{}>'.format(s) -}}
                    {{- '<arg_value{}>'.format(s) -}}
                    {{- value if value is string else value | tojson(ensure_ascii=False) -}}
                    {{- '</arg_value{}>'.format(s) -}}
                {%- endfor -%}
                {{- '</tool_call{}>'.format(s) -}}
            {%- endfor -%}
            {{- '</tool_calls{}>'.format(s) -}}
        {%- endif -%}
    {%- elif message.role == 'tool' -%}
        {{- (message.tool_call_id or '?') ~ ':' ~ said(message.content) -}}
    {%- else -%}
        {{- said(message.content) -}}
    {%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt and messages[-1].role != 'assistant' -%}
    {{- '<assistant>' ~ think ~ (thought if reasoning_effort == 'no_think' else '') -}}
{%- endif -%}
"#;

fn stand_in() -> Arc<ChatTemplate> {
    ChatTemplate::compile(STAND_IN.to_owned()).expect("compiles")
}

fn asked(text: &str) -> Conversation {
    Conversation {
        turns: vec![Turn::User(text.to_owned())],
        ..Conversation::default()
    }
}

/// The markup is read off a call the template renders, its suffix included.
#[test]
fn a_templates_call_syntax_is_what_it_writes() {
    let expected = CallSyntax::arg_tags(":t");
    assert_eq!(**stand_in().call_syntax(), expected);
    let bare = ChatTemplate::compile(STAND_IN.replace(":t'", "'")).expect("compiles");
    assert_eq!(**bare.call_syntax(), CallSyntax::arg_tags(""));
    // GLM's writes the same tags with lines between them: another format.
    for source in [
        STAND_IN.replace("~ call.function.name -", "~ call.function.name ~ '\n' -"),
        "{{ messages[0].content }}".to_owned(),
        "{{ raise_exception('no') }}".to_owned(),
    ] {
        let template = ChatTemplate::compile(source).expect("compiles");
        assert_eq!(**template.call_syntax(), CallSyntax::Xml);
    }
}

/// `no_think` is how this template is told not to: by the server's own
/// switch as well as by name. A level it does not have is its default.
#[test]
fn thinking_off_is_the_level_named_no_think() {
    let template = stand_in();
    let render = |thinking, effort| {
        let rendered = template.render_at_or_default(&asked("x"), thinking, effort);
        rendered.expect("renders")
    };
    let open = "[high]<user>x<assistant><think:t>".to_owned();
    let closed = "[no_think]<user>x<assistant><think:t></think:t>".to_owned();
    assert_eq!(render(true, None), (open.clone(), false));
    assert_eq!(render(true, Some("high")), (open.clone(), false));
    assert_eq!(render(true, Some("medium")), (open, true));
    assert_eq!(render(false, None), (closed.clone(), false));
    assert_eq!(render(false, Some("high")), (closed, false));
}

#[test]
fn text_and_images_reach_the_template_as_they_were_sent() {
    let mut conversation = asked(&format!("  what\n\n{IMAGE_MARKER}\n{IMAGE_MARKER}\n is \n"));
    conversation.system = Some(" be terse\n".to_owned());
    conversation.turns.push(Turn::assistant_text(
        "\nhm ".to_owned(),
        " a cat\n".to_owned(),
    ));
    conversation.turns.push(Turn::User(" ok ".to_owned()));
    let rendered = stand_in().render(&conversation, true).expect("renders");
    let pad = "<｜hy_image▁pad:t｜>";
    assert_eq!(
        rendered,
        format!(
            "[high]<system> be terse\n<user>  what\n{pad}{pad} is \n\
             <assistant><think:t>\nhm </think:t> a cat\n<user> ok <assistant><think:t>"
        )
    );
}

/// A result carries the id of its call when every one of the turn has one,
/// and no image: the images are matched to the results in the order sent.
#[test]
fn results_carry_the_ids_they_came_with() {
    let result = |id: Option<&str>, text: &str| {
        ToolResult::text(text.to_owned()).answering(id.map(str::to_owned))
    };
    let rendered = |results: [ToolResult; 2]| {
        let mut conversation = asked("x");
        for result in results {
            conversation.push_tool_result(result);
        }
        let rendered = stand_in().render(&conversation, true).expect("renders");
        rendered.replace("<assistant><think:t>", "")
    };
    assert_eq!(
        rendered([result(Some("b"), "2"), result(Some("a"), "1")]),
        "[high]<user>x<tool>b:2<tool>a:1"
    );
    assert_eq!(
        rendered([result(Some("b"), "2"), result(None, "1")]),
        "[high]<user>x<tool>?:2<tool>?:1"
    );
    assert_eq!(
        rendered([result(Some("b"), IMAGE_MARKER), result(Some("a"), "1")]),
        "[high]<user>x<tool>?:<｜hy_image▁pad:t｜><tool>?:1"
    );
}

/// The template opens no turn after one of the assistant's; a reply is one.
#[test]
fn a_reply_after_an_assistant_turn_is_a_turn_of_its_own() {
    let mut conversation = asked("x");
    let said = Turn::assistant_text(String::new(), "y".to_owned());
    conversation.turns.push(said);
    let before = "<user>x<assistant><think:t></think:t>y<assistant><think:t>";
    let template = stand_in();
    assert_eq!(
        template.render(&conversation, true).expect("renders"),
        format!("[high]{before}")
    );
    assert_eq!(
        template.render(&conversation, false).expect("renders"),
        format!("[no_think]{before}</think:t>")
    );
}

#[test]
fn format_fills_plain_fields_and_refuses_others() {
    let render = |source: &str| {
        ChatTemplate::compile(source.to_owned())
            .expect("compiles")
            .render(&asked("x"), true)
    };
    assert_eq!(
        render("{{ '{}-{{}}-{}'.format('a', 2) }}").as_deref(),
        Ok("a-{}-2")
    );
    for source in [
        "{{ '{}{}'.format(1) }}",
        "{{ '{0}'.format(1) }}",
        "{{ '}'.format() }}",
    ] {
        assert!(render(source).is_err(), "{source}");
    }
}
