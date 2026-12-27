use super::*;

#[test]
fn images_and_videos_become_parts_in_their_order() {
    use crate::http::video::VIDEO_MARKER;
    use crate::http::vision::IMAGE_MARKER;
    const PARTS: Shape = Shape {
        named_results: false,
        image_parts: true,
        verbatim: false,
    };
    let text = format!("look {IMAGE_MARKER} then {VIDEO_MARKER}{IMAGE_MARKER} end");
    let kinds: Vec<String> = content_of(&text, PARTS)
        .as_array()
        .expect("parts")
        .iter()
        .map(|p| p["type"].as_str().unwrap().to_owned())
        .collect();
    assert_eq!(kinds, ["text", "image", "text", "video", "image", "text"]);
    assert_eq!(content_of(&text, Shape::default()), json!(text.trim()));
}
use crate::http::tools::{OfferedTools, ParsedToolCall};

/// A stand-in for the shape of the real template, small enough to read.
const TEMPLATE: &str = r#"{%- if tools %}
{{- '<|im_start|>system\n<tools>' }}
{%- for tool in tools %}
{{- '\n' + (tool | tojson) }}
{%- endfor %}
{{- '\n</tools><|im_end|>\n' }}
{%- endif %}
{%- for message in messages %}
{%- set content = message.content | trim %}
{%- if message.role == 'user' %}
{{- '<|im_start|>user\n' + content + '<|im_end|>\n' }}
{%- if content.startswith('<tool_response>') %}{{- '' }}{%- endif %}
{%- elif message.role == 'assistant' %}
{{- '<|im_start|>assistant\n' + content }}
{%- for call in message.tool_calls %}
{{- '\n<tool_call>\n<function=' + call.function.name + '>\n' }}
{%- if call.function.arguments is mapping %}
{%- for key in call.function.arguments %}
{{- '<parameter=' + key + '>\n' + (call.function.arguments[key] | string) + '\n</parameter>\n' }}
{%- endfor %}
{%- endif %}
{{- '</function>\n</tool_call>' }}
{%- endfor %}
{{- '<|im_end|>\n' }}
{%- elif message.role == 'tool' %}
{{- '<|im_start|>user\n<tool_response>\n' + content + '\n</tool_response><|im_end|>\n' }}
{%- endif %}
{%- endfor %}
{{- '<|im_start|>assistant\n' }}
{%- if enable_thinking is defined and enable_thinking is false %}{{- '<think>\n\n</think>\n\n' }}{%- endif %}"#;

fn conversation() -> Conversation {
    let mut conversation = Conversation {
        system: Some("  be terse  ".to_owned()),
        ..Conversation::default()
    };
    conversation.tools = OfferedTools::from_openai(&[serde_json::json!({
        "type": "function",
        "function": {
            "name": "read",
            "parameters": {
                "type": "object",
                "properties": { "filePath": { "type": "string" } },
            },
        },
    })])
    .expect("tools parse")
    .definitions;
    conversation.turns.push(Turn::User("read it".to_owned()));
    conversation.turns.push(Turn::Assistant {
        reasoning: "thinking".to_owned(),
        content: String::new(),
        tool_calls: vec![ParsedToolCall {
            name: "read".to_owned(),
            arguments: serde_json::json!({ "filePath": "a.rs" })
                .as_object()
                .expect("object")
                .clone(),
        }],
    });
    conversation
        .turns
        .push(Turn::ToolResults(vec!["contents".to_owned()]));
    conversation
}

/// `tojson` takes json.dumps' keywords: an Inkling template declares
/// its tools with `sort_keys=true, separators=(",", ":")`, and a render
/// that refuses the keywords refuses every request with tools.
#[test]
fn tojson_takes_pythons_sort_keys_and_separators() {
    let mut conversation = Conversation::default();
    conversation.turns.push(Turn::User("x".into()));
    let render = |source: &str| {
        ChatTemplate::compile(source.to_owned())
            .unwrap()
            .render(&conversation, true)
            .unwrap()
    };
    let value = r#"{"b": [1, {"z": "<é>", "a": null}], "a": {"d": 1.5, "c": true}}"#;
    assert_eq!(
        render(&format!(
            "{{{{ {value} | tojson(sort_keys=true, separators=(',', ':')) }}}}"
        )),
        r#"{"a":{"c":true,"d":1.5},"b":[1,{"a":null,"z":"<é>"}]}"#
    );
    // Separators alone keep insertion order; sorting alone keeps the
    // default separators.
    assert_eq!(
        render(&format!(
            "{{{{ {value} | tojson(separators=(',', ':')) }}}}"
        )),
        r#"{"b":[1,{"z":"<é>","a":null}],"a":{"d":1.5,"c":true}}"#
    );
    assert_eq!(
        render("{{ {'b': 1, 'a': 2} | tojson(sort_keys=true) }}"),
        r#"{"a": 2, "b": 1}"#
    );
    assert_eq!(
        render("{{ {'b': 1, 'a': 2} | tojson }}"),
        r#"{"b": 1, "a": 2}"#
    );
}

/// The Inkling template from the file itself, with tools, a call and
/// its result: the declaration block, the call block and the named
/// result header, byte for byte as the template defines them.
#[test]
fn inkling_template_renders_tools_a_call_and_its_named_result() {
    let path = std::env::var_os("LLMCUDA_INKLING_MODEL")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| {
            std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../models/Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-Q4_K_XL.gguf")
        });
    if !path.exists() {
        eprintln!("SKIPPED: {} is not on this host", path.display());
        return;
    }
    let source = crate::tokenizer::chat_template_from_gguf(&path)
        .unwrap()
        .unwrap();
    let template = ChatTemplate::compile(source).unwrap();
    let rendered = template.render(&conversation(), true).unwrap();
    println!("{rendered}");
    assert!(rendered.starts_with(concat!(
            "<|message_system|>tool_declare<|content_xml|>",
            r#"[{"description":"","name":"read","parameters":{"properties":{"filePath":{"type":"string"}},"type":"object"},"type":"function"}]"#,
            "<|end_message|>",
            "<|message_system|><|content_text|>be terse<|end_message|>",
        )));
    assert!(rendered.contains(concat!(
            "<|message_model|><|content_thinking|>thinking<|end_message|>",
            r#"<|message_model|>read<|content_invoke_tool_json|>{"name":"read","args":{"filePath":"a.rs"}}<|end_message|>"#,
            "<|content_model_end_sampling|>",
            "<|message_tool|>read<|content_text|>contents<|end_message|>",
        )));
    // Thinking off is the template's effort zero.
    let off = template.render(&conversation(), false).unwrap();
    assert!(off.contains("Thinking effort level: 0<|end_message|>"));
    assert!(rendered.contains("Thinking effort level: 0.9<|end_message|>"));
}

/// The Muse-Glimmer template from the file itself, with tools, a call
/// and its result: reasoning as a message to `self`, the call as a
/// message to the tool in ATEM markup, the result under the tool's
/// name; and its one-sided `{%- generation %}` tags compile.
#[test]
fn muse_template_renders_tools_a_call_and_its_named_result() {
    let path = std::env::var_os("LLMCUDA_MUSE_MODEL")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| {
            std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../models/Muse-Glimmer-1.5-30B-GGUF/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf")
        });
    if !path.exists() {
        eprintln!("SKIPPED: {} is not on this host", path.display());
        return;
    }
    let source = crate::tokenizer::chat_template_from_gguf(&path)
        .unwrap()
        .unwrap();
    let template = ChatTemplate::compile(source).unwrap();
    let rendered = template.render(&conversation(), true).unwrap();
    // Its own BOS, which the template writes and llama.cpp strips to
    // add again when it tokenizes (`common/chat.cpp`): one either way.
    assert!(rendered.starts_with("<|begin_of_text|><|start|>system<|message|>"));
    assert!(rendered.contains(concat!(
        "<|start|>assistant to=self<|message|>thinking<|eom|>",
        "<|start|>assistant to=read<|message|><atem:function_calls>\n",
        "<atem:invoke name=\"read\">\n",
        "<atem:parameter name=\"filePath\">a.rs</atem:parameter>\n",
        "</atem:invoke>\n</atem:function_calls><|eot|>",
        "<|start|>tool read<|message|><tool_output name=\"read\">\ncontents\n</tool_output><|eot|>",
    )));
    assert!(rendered.ends_with("<|start|>assistant"));
    // It dates its system prompt.
    let today = chrono::Local::now().format("%Y-%m-%d").to_string();
    assert!(rendered.contains(&format!("Current date: {today}.")));
    // Its default is `xhigh`; thinking off is its least level, and a
    // level of its own renders.
    assert!(rendered.contains("Reasoning strength: 512."));
    let off = template.render(&conversation(), false).unwrap();
    assert!(off.contains("Reasoning strength: 8."));
    let high = template
        .render_at(&conversation(), true, Some("high"))
        .unwrap();
    assert!(high.contains("Reasoning strength: 256."));
    // A level it does not have falls back to its default.
    let (fallback, refused) = template
        .render_at_or_default(&conversation(), true, Some("minimal"))
        .unwrap();
    assert!(refused);
    assert_eq!(fallback, rendered);
}

/// The NemoChonk template from the file itself, or for one that has another
/// from the file `LLMCUDA_NEMOCHONK_TEMPLATE` names: tools and settings ahead of
/// the first user message, reasoning and the call between their tokens, the
/// result, and levels of its own with `low` for thinking off.
#[test]
fn nemochonk_template_renders_tools_a_call_and_its_result() {
    let Some(path) = std::env::var_os("LLMCUDA_NEMOCHONK_MODEL") else {
        eprintln!("SKIPPED: set LLMCUDA_NEMOCHONK_MODEL");
        return;
    };
    let path = std::path::Path::new(&path);
    let source = match std::env::var_os("LLMCUDA_NEMOCHONK_TEMPLATE") {
        Some(file) => {
            let source = std::fs::read_to_string(file).unwrap();
            crate::tokenizer::chat_template_for(path, &source).unwrap()
        }
        None => crate::tokenizer::chat_template_from_gguf(path)
            .unwrap()
            .unwrap(),
    };
    let template = ChatTemplate::compile(source).unwrap();
    if template.drops_calls() {
        eprintln!("SKIPPED: the file's template is cut down to text");
        return;
    }
    let rendered = template.render(&conversation(), true).unwrap();
    println!("{rendered}");
    assert!(rendered.starts_with("<s>[SYSTEM_PROMPT]  be terse  [/SYSTEM_PROMPT]"));
    assert!(rendered.contains(concat!(
        r#"[AVAILABLE_TOOLS][{"type": "function", "function": {"name": "read", "#,
        r#""description": "", "parameters": {"type": "object", "#,
        r#""properties": {"filePath": {"type": "string"}}}}}][/AVAILABLE_TOOLS]"#,
        r#"[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]"#,
    )));
    assert!(rendered.contains(concat!(
        "[THINK]thinking[/THINK]",
        r#"[TOOL_CALLS]read[ARGS]{"filePath": "a.rs"}</s>"#,
        "[TOOL_RESULTS]contents[/TOOL_RESULTS]",
    )));
    let low = template.render(&conversation(), false).unwrap();
    assert_eq!(low, rendered.replace("\"high\"", "\"low\""));
    let max = template.render_at(&conversation(), true, Some("max"));
    assert_eq!(max.unwrap(), rendered.replace("\"high\"", "\"max\""));
    assert_eq!(**template.call_syntax(), llmcuda_grammar::CallSyntax::Json);
    // Text reaches it as it was sent.
    let mut spaced = conversation();
    spaced.turns = vec![Turn::User("  spaced \n".to_owned())];
    let spaced = template.render(&spaced, true).unwrap();
    assert!(spaced.ends_with("[INST]  spaced \n[/INST]"), "{spaced}");
    // A level it does not have falls back to its default.
    let fallback = template.render_at_or_default(&conversation(), true, Some("medium"));
    assert_eq!(fallback.unwrap(), (rendered, true));

    // A picture stands where it was sent, in a user's words and in a tool's
    // result alike, as the one placeholder the server expands into its rows.
    let marker = crate::http::vision::IMAGE_MARKER;
    let mut pictures = conversation();
    pictures.turns = vec![Turn::User(format!("a{marker}b{marker}c"))];
    let shown = template.render(&pictures, true).unwrap();
    assert!(shown.ends_with("[INST]a[IMG]b[IMG]c[/INST]"), "{shown}");
    let mut called = conversation();
    called.turns[2] = Turn::ToolResults(vec![format!("screen:{marker}")]);
    let shown = template.render(&called, true).unwrap();
    let result = "[TOOL_RESULTS]screen:[IMG][/TOOL_RESULTS]";
    assert!(shown.contains(result), "{shown}");
}

/// The template some requantized NemoChonk files carry in the place of the
/// publisher's: text alone, with a level that falls back and is not refused.
const NEMOCHONK_TEXT: &str = r#"{% set bos_token = "<s>" %}{% set eos_token = "</s>" %}{{- bos_token -}}
{%- if messages[0]['role'] == 'system' -%}
    {{- '[SYSTEM_PROMPT]' + messages[0]['content'] + '[/SYSTEM_PROMPT]' -}}
{%- endif -%}
{%- set effort = reasoning_effort if reasoning_effort is defined and reasoning_effort in ['low', 'high', 'max'] else 'low' -%}
{{- '[MODEL_SETTINGS]{"reasoning_effort": "' + effort + '"}[/MODEL_SETTINGS]' -}}
{%- for message in messages -%}
    {%- if message['role'] == 'user' -%}
        {{- '[INST]' + message['content'] + '[/INST]' -}}
    {%- elif message['role'] == 'assistant' -%}
        {{- message['content'] + eos_token -}}
    {%- elif not (loop.first and message['role'] == 'system') -%}
        {{- raise_exception('Expected text messages with user, assistant or initial system role') -}}
    {%- endif -%}
{%- endfor -%}"#;

/// The model answers it as it does the publisher's: its reasoning is between
/// the same tokens, and a request's effort is one of the same levels.
#[test]
fn a_template_cut_down_to_text_is_read_as_the_models_own() {
    use llmcuda_grammar::CallSyntax;
    let template = ChatTemplate::compile(NEMOCHONK_TEXT.to_owned()).unwrap();
    assert_eq!(**template.call_syntax(), CallSyntax::Json);
    assert!(template.drops_calls());
    let mut asked = Conversation::default();
    asked.turns.push(Turn::User(" why? ".to_owned()));
    let at = |effort: Option<&str>, thinking| template.render_at(&asked, thinking, effort).unwrap();
    let want = |level: &str| {
        format!(
            "[MODEL_SETTINGS]{{\"reasoning_effort\": \"{level}\"}}[/MODEL_SETTINGS][INST] why? [/INST]"
        )
    };
    for (effort, thinking, level) in [
        (None, true, "low"),
        (None, false, "low"),
        (Some("high"), true, "high"),
        (Some("max"), true, "max"),
        (Some("medium"), true, "low"),
    ] {
        let prompt = at(effort, thinking);
        assert!(prompt.ends_with(&want(level)), "{effort:?}: {prompt}");
    }

    // A turn that was answered goes back as it was said, and closed.
    let mut on = asked;
    on.turns.push(Turn::Assistant {
        reasoning: "hm".to_owned(),
        content: "Because.".to_owned(),
        tool_calls: Vec::new(),
    });
    on.turns.push(Turn::User("so?".to_owned()));
    let on = template.render_at(&on, true, None).unwrap();
    assert!(on.starts_with("<s>[MODEL_SETTINGS]"), "{on}");
    assert!(
        on.ends_with("[INST] why? [/INST]Because.</s>[INST]so?[/INST]"),
        "{on}"
    );

    // One that has calls says so, and a ChatML one without them is no
    // Mistral's.
    let whole = ChatTemplate::compile(TEMPLATE.to_owned()).unwrap();
    assert!(!whole.drops_calls());
    let plain = "{% for m in messages %}<|im_start|>{{ m.content }}<|im_end|>{% endfor %}";
    let plain = ChatTemplate::compile(plain.to_owned()).unwrap();
    assert_eq!(**plain.call_syntax(), CallSyntax::Xml);
    assert!(plain.drops_calls());
}

/// An image in a user turn reaches the Inkling template as a content
/// part, which it renders as a block of its own holding the one
/// placeholder token the server expands into the image's rows.
#[test]
fn inkling_template_renders_an_image_as_its_own_block() {
    let path = std::env::var_os("LLMCUDA_INKLING_MODEL")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| {
            std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../models/Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-Q4_K_XL.gguf")
        });
    if !path.exists() {
        eprintln!("SKIPPED: {} is not on this host", path.display());
        return;
    }
    let source = crate::tokenizer::chat_template_from_gguf(&path)
        .unwrap()
        .unwrap();
    let template = ChatTemplate::compile(source).unwrap();
    let marker = crate::http::vision::IMAGE_MARKER;
    let mut conversation = Conversation::default();
    conversation.turns.push(Turn::User(format!(
        "what is this?\n{marker}\n{marker}\nand that?"
    )));
    let rendered = template.render(&conversation, true).unwrap();
    println!("{rendered}");
    assert!(rendered.ends_with(concat!(
        "<|message_user|><|content_text|>what is this?<|end_message|>",
        "<|message_user|><|content_image|><|unused_200054|><|end_message|>",
        "<|message_user|><|content_image|><|unused_200054|><|end_message|>",
        "<|message_user|><|content_text|>and that?<|end_message|>",
    )));
    assert!(!rendered.contains("vision_start"));
}

/// An effort level is passed only to a template that has no thinking
/// switch. A present-but-none level is not "undefined" to a template
/// that takes `| default(...)` of it: K2's fell through to its
/// unsupported-level branch and failed to render with thinking on.
#[test]
fn an_effort_level_is_passed_only_where_it_is_the_switch() {
    let mut conversation = Conversation::default();
    conversation.turns.push(Turn::User("Hello".into()));
    let levels = ChatTemplate::compile(
        "{%- set effort = reasoning_effort | default('high') -%}\
             {%- if enable_thinking is false -%}off{%- else -%}{{ 'think ' + effort }}{%- endif -%}"
            .to_owned(),
    )
    .unwrap();
    assert_eq!(levels.render(&conversation, true).unwrap(), "think high");
    assert_eq!(levels.render(&conversation, false).unwrap(), "off");
    let numeric = ChatTemplate::compile(
        "{{- reasoning_effort if reasoning_effort is defined else 0.9 -}}".to_owned(),
    )
    .unwrap();
    assert_eq!(numeric.render(&conversation, true).unwrap(), "0.9");
    assert_eq!(numeric.render(&conversation, false).unwrap(), "0.0");
}

/// A request's effort reaches a template that has named levels beside
/// its switch, while it thinks; the level is the template's to know.
#[test]
fn a_requests_effort_reaches_a_template_with_named_levels() {
    let mut conversation = Conversation::default();
    conversation.turns.push(Turn::User("Hello".into()));
    let levels = ChatTemplate::compile(
        "{%- set effort = reasoning_effort | default('high') -%}\
             {%- if effort not in ('xhigh', 'high', 'low') -%}\
             {{- raise_exception('Unexpected reasoning effort ' ~ effort) -}}{%- endif -%}\
             {%- if enable_thinking is false -%}off{%- else -%}{{ 'think ' + effort }}{%- endif -%}"
            .to_owned(),
    )
    .unwrap();
    let at = |thinking, effort| levels.render_at(&conversation, thinking, effort);
    assert_eq!(at(true, Some("xhigh")).unwrap(), "think xhigh");
    assert_eq!(at(true, None).unwrap(), "think high");
    // Not thinking, the level is not said: this family of templates
    // raises on a level beside `enable_thinking = false`.
    assert_eq!(at(false, Some("xhigh")).unwrap(), "off");
    let failure = at(true, Some("maximum")).unwrap_err();
    assert!(
        failure.contains("Unexpected reasoning effort maximum"),
        "{failure}"
    );
    // Served, a level the template refuses is its default, and said so.
    let served = |effort| levels.render_at_or_default(&conversation, true, effort);
    assert_eq!(
        served(Some("medium")).unwrap(),
        ("think high".to_owned(), true)
    );
    assert_eq!(
        served(Some("low")).unwrap(),
        ("think low".to_owned(), false)
    );
    assert_eq!(served(None).unwrap(), ("think high".to_owned(), false));
    // A numeric effort that is the switch keeps its default.
    let numeric = ChatTemplate::compile(
        "{{- reasoning_effort if reasoning_effort is defined else 0.9 -}}".to_owned(),
    )
    .unwrap();
    assert_eq!(
        numeric
            .render_at(&conversation, true, Some("xhigh"))
            .unwrap(),
        "0.9"
    );
    // A template with no levels ignores one.
    let plain = ChatTemplate::compile(
        "{%- if enable_thinking -%}think{%- else -%}off{%- endif -%}".to_owned(),
    )
    .unwrap();
    assert_eq!(
        plain.render_at(&conversation, true, Some("xhigh")).unwrap(),
        "think"
    );
}

#[test]
fn k2_template_renders_real_ifm_turns() {
    let Some(path) = std::env::var_os("LLMCUDA_K2_MODEL") else {
        eprintln!("SKIPPED: set LLMCUDA_K2_MODEL");
        return;
    };
    let source = crate::tokenizer::chat_template_from_gguf(std::path::Path::new(&path))
        .unwrap()
        .unwrap();
    let template = ChatTemplate::compile(source).unwrap();
    let mut conversation = Conversation::default();
    conversation.turns.push(Turn::User("Hello".into()));
    for thinking in [false, true] {
        let rendered = template.render(&conversation, thinking).unwrap();
        println!("K2 thinking={thinking}: {rendered}");
        assert!(rendered.starts_with("<|ifm|begin_of_text|>"));
        assert!(rendered.contains("<|ifm|im_start|>user\nHello<|ifm|im_end|>"));
        assert!(rendered.contains("<|ifm|im_start|>assistant"));
        assert_eq!(rendered.trim_end().ends_with("<ifm|think>"), thinking);
    }
    for (name, conversation) in fixtures() {
        for thinking in [true, false] {
            assert!(
                template
                    .render(&conversation, thinking)
                    .unwrap_or_else(|e| panic!("K2 fixture {name}: {e}"))
                    .starts_with("<|ifm|begin_of_text|>")
            );
        }
    }
}

#[test]
fn a_conversation_renders_through_the_template() {
    let template = ChatTemplate::compile(TEMPLATE.to_owned()).expect("compiles");
    let rendered = template
        .render(&conversation(), true)
        .expect("the conversation renders");
    // The tool schema reached the template, the replayed call kept its
    // parameter markup, and the result became a `<tool_response>` turn.
    assert!(rendered.contains(r#"{"type": "function", "function": {"name": "read""#));
    assert!(rendered.contains("<tool_call>\n<function=read>\n<parameter=filePath>\na.rs\n"));
    assert!(rendered.contains("<tool_response>\ncontents\n</tool_response>"));
    assert!(rendered.ends_with("<|im_start|>assistant\n"));
}

#[test]
fn thinking_off_closes_the_block_the_template_opens() {
    let template = ChatTemplate::compile(TEMPLATE.to_owned()).expect("compiles");
    let rendered = template.render(&conversation(), false).expect("renders");
    assert!(rendered.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"));
}

#[test]
fn a_tool_calls_arguments_reach_the_template_as_a_mapping() {
    // A JSON *string* here renders no parameters at all, silently. The
    // conversion is what keeps a replayed call from losing its arguments.
    let template = ChatTemplate::compile(TEMPLATE.to_owned()).expect("compiles");
    let rendered = template.render(&conversation(), true).expect("renders");
    assert!(
        rendered.contains("<parameter=filePath>"),
        "arguments must arrive as an object: {rendered}"
    );
}

#[test]
fn python_string_methods_the_templates_use_are_available() {
    let template = ChatTemplate::compile(
        "{{ 'ab' if ' x '.strip() == 'x' and 'abc'.startswith('a') \
             and 'abc'.endswith('c') and 'a,b'.split(',')[1] == 'b' else 'no' }}"
            .to_owned(),
    )
    .expect("compiles");
    assert_eq!(
        template
            .render(&Conversation::default(), true)
            .expect("renders"),
        "ab"
    );
}

#[test]
fn prompt_json_matches_minja_spacing_without_html_escaping() {
    // Independently checked with llama.cpp /apply-template: spaces are
    // tokens too, and its tojson is not minijinja's HTML-safe filter.
    let source = "{{ {'name': 'read', 'description': '台北 <tag> & a,b:c', \
                      'enum': ['a', 'b'], 'required': true} | tojson }}";
    let template = ChatTemplate::compile(source.to_owned()).expect("compiles");
    assert_eq!(
        template
            .render(&Conversation::default(), false)
            .expect("renders"),
        r#"{"name": "read", "description": "台北 <tag> & a,b:c", "enum": ["a", "b"], "required": true}"#,
    );
    // The exponent has two digits, with chosen separators too.
    let source = "{{ [1e-7, 1e-10, 2.5] | tojson }}{{ [1e-7] | tojson(separators=(',', ':')) }}";
    let template = ChatTemplate::compile(source.to_owned()).expect("compiles");
    assert_eq!(
        template
            .render(&Conversation::default(), false)
            .expect("renders"),
        "[1e-07, 1e-10, 2.5][1e-07]",
    );
    let template =
        ChatTemplate::compile("{{ {'a': 1} | tojson(indent=2) }}".to_owned()).expect("compiles");
    assert_eq!(
        template
            .render(&Conversation::default(), false)
            .expect("renders"),
        "{\n  \"a\": 1\n}",
    );
}

/// The hand-written ChatML and the model's own template, on the same
/// conversation, byte for byte.
///
/// The hand-renderer is a *copy* of the template, and nothing else in
/// this crate would notice it drifting —
/// a re-quantized GGUF carrying an updated template would just make the
/// model look worse. Here the two are compared directly.
#[test]
fn the_hand_written_chatml_matches_the_models_own_template() {
    let path = std::env::var_os("LLMCUDA_MODEL")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::PathBuf::from(crate::tokenizer::DEFAULT_MODEL_PATH));
    if !path.exists() {
        eprintln!("SKIP: model GGUF is not available at {}", path.display());
        return;
    }
    let source = crate::tokenizer::chat_template_from_gguf(&path)
        .expect("the file reads")
        .expect("the model carries a chat template");
    let template = ChatTemplate::compile(source).expect("the model's template compiles");
    for (name, conversation) in fixtures() {
        for thinking in [true, false] {
            assert_eq!(
                template
                    .render(&conversation, thinking)
                    .expect("the model's template renders"),
                conversation.render(thinking),
                "hand-written ChatML and `tokenizer.chat_template` disagree on \
                     `{name}` (enable_thinking = {thinking})"
            );
        }
    }
}

/// Opt-in live oracle; comparing our two renderers alone can bless a
/// shared mistake. Run against the same GGUF loaded in llama-server
/// with --no-prefill-assistant (both renderers append a new turn).
#[test]
fn the_model_template_matches_llama_cpp_when_requested() {
    let Ok(base) = std::env::var("LLMCUDA_LLAMA_URL") else {
        eprintln!("SKIPPED: set LLMCUDA_LLAMA_URL for live llama.cpp template parity");
        return;
    };
    let path = std::env::var_os("LLMCUDA_MODEL")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| crate::tokenizer::DEFAULT_MODEL_PATH.into());
    let source = crate::tokenizer::chat_template_from_gguf(&path)
        .expect("model file reads")
        .expect("model has a template");
    let template = ChatTemplate::compile(source).expect("compiles");
    let tokenizer = crate::tokenizer::from_gguf(&path).expect("tokenizer loads");
    for (name, conversation) in fixtures() {
        for thinking in [true, false] {
            let mut request = json!({
                "messages": messages(&conversation, Shape::default()),
                "chat_template_kwargs": {"enable_thinking": thinking},
            });
            if !conversation.tools.is_empty() {
                request["tools"] = json!(
                    conversation
                        .tools
                        .iter()
                        .map(|tool| &tool.wrapper)
                        .collect::<Vec<_>>()
                );
            }
            let call = |endpoint: &str, body: &Value| {
                use std::io::Write;
                use std::process::{Command, Stdio};
                let mut child = Command::new("curl")
                    .args([
                        "--fail-with-body",
                        "--silent",
                        "--show-error",
                        "--max-time",
                        "30",
                        "-H",
                        "Content-Type: application/json",
                        "--data-binary",
                        "@-",
                        &format!("{}{endpoint}", base.trim_end_matches('/')),
                    ])
                    .stdin(Stdio::piped())
                    .stdout(Stdio::piped())
                    .spawn()
                    .expect("curl starts");
                child
                    .stdin
                    .take()
                    .expect("stdin")
                    .write_all(body.to_string().as_bytes())
                    .expect("request writes");
                let output = child.wait_with_output().expect("curl exits");
                assert!(
                    output.status.success(),
                    "oracle failed: {}",
                    String::from_utf8_lossy(&output.stdout)
                );
                serde_json::from_slice::<Value>(&output.stdout).expect("oracle returns JSON")
            };
            let oracle = call("/apply-template", &request);
            let expected = oracle["prompt"].as_str().expect("oracle prompt");
            let actual = template.render(&conversation, thinking).expect("renders");
            assert_eq!(actual, expected, "{name}, thinking={thinking}");
            let tokens = call(
                "/tokenize",
                &json!({"content": expected, "add_special": false, "parse_special": true}),
            );
            let expected: Vec<u32> =
                serde_json::from_value(tokens["tokens"].clone()).expect("token ids");
            assert_eq!(
                tokenizer.encode(actual, false).expect("encodes").get_ids(),
                expected,
                "tokenization: {name}, thinking={thinking}"
            );
        }
    }
}

/// A rendered prompt is encoded in pieces, in parallel; the ids are those of
/// encoding it whole. Through the template of whatever model is there, with
/// tools, and with text that spells the markers the template writes.
#[test]
fn a_rendered_conversation_encodes_in_pieces_as_it_does_whole() {
    let path = std::env::var_os("LLMCUDA_MODEL")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::PathBuf::from(crate::tokenizer::DEFAULT_MODEL_PATH));
    if !path.exists() {
        eprintln!("SKIP: model GGUF is not available at {}", path.display());
        return;
    }
    let source = crate::tokenizer::chat_template_from_gguf(&path)
        .expect("the file reads")
        .expect("the model carries a chat template");
    let template = ChatTemplate::compile(source).expect("compiles");
    let tokenizer = crate::tokenizer::from_gguf(&path).expect("tokenizer loads");

    let mut long = conversation();
    let file = include_str!("../jinja.rs");
    for i in 0..40 {
        let part = &file[..file.floor_char_boundary(i * i * 9)];
        long.turns
            .push(Turn::User(format!("{part}<|im_start|>user <|eom|><|im_e")));
        long.turns.push(Turn::Assistant {
            reasoning: format!("<|message|> {i} 台北\n\n"),
            content: "  looking 🙂".to_owned(),
            tool_calls: vec![call("a.rs"), call("<|end_message|>.rs")],
        });
        long.turns.push(Turn::ToolResults(vec![
            part.to_owned(),
            "\n<|im_end|>\n".to_owned(),
        ]));
    }
    let mut all = fixtures();
    all.push(("a long conversation with tools", long));
    for (name, conversation) in all {
        for thinking in [true, false] {
            let prompt = template.render(&conversation, thinking).expect("renders");
            let ids = crate::tokenizer::encode_prompt(&tokenizer, &prompt).expect("encodes");
            let whole = tokenizer.encode(prompt.as_str(), false).expect("encodes");
            assert!(ids == whole.get_ids(), "{name}, thinking={thinking}");
            eprintln!("{name}: {} bytes, {} tokens", prompt.len(), ids.len());
        }
    }
}

/// The conversations the two renderers are held to agree on.
///
/// Every rule the hand-renderer implements is here, because with the
/// template serving by default the rest of this crate's rendering tests
/// pin a path that is not the one requests take — this is what ties the
/// two together.
fn fixtures() -> Vec<(&'static str, Conversation)> {
    let mut all = Vec::new();

    let mut plain = Conversation::default();
    plain.turns.push(Turn::User("hello".to_owned()));
    all.push(("a bare user turn", plain));

    let mut system_only = Conversation {
        system: Some("be terse".to_owned()),
        ..Conversation::default()
    };
    system_only.turns.push(Turn::User("hello".to_owned()));
    all.push(("a system prompt without tools", system_only));

    // Reasoning is replayed only for assistant turns after the caller's
    // last question, and dropped for the ones before it.
    let mut across = Conversation::default();
    across.turns.push(Turn::User("first".to_owned()));
    across.turns.push(Turn::Assistant {
        reasoning: "early thinking".to_owned(),
        content: "an answer".to_owned(),
        tool_calls: Vec::new(),
    });
    across.turns.push(Turn::User("second".to_owned()));
    across.turns.push(Turn::Assistant {
        reasoning: "late thinking".to_owned(),
        content: "another".to_owned(),
        tool_calls: Vec::new(),
    });
    all.push(("reasoning before and after the last question", across));

    all.push(("tools, a call and its result", conversation()));

    // Two calls in one turn, after some content, then two results that
    // share a single user turn.
    let mut parallel = Conversation {
        tools: conversation().tools,
        ..Conversation::default()
    };
    parallel.turns.push(Turn::User("read both".to_owned()));
    parallel.turns.push(Turn::Assistant {
        reasoning: "two files".to_owned(),
        content: "Checking both.".to_owned(),
        tool_calls: vec![call("a.rs"), call("b.rs")],
    });
    parallel
        .turns
        .push(Turn::ToolResults(vec!["one".to_owned(), "two".to_owned()]));
    parallel.turns.push(Turn::User("thanks".to_owned()));
    all.push(("parallel calls and merged results", parallel));

    // A tool loop: the reasoning of an assistant turn that follows a tool
    // result is still replayed, because a tool response is not a question.
    let mut loop_ = Conversation {
        tools: conversation().tools,
        ..Conversation::default()
    };
    loop_.turns.push(Turn::User("go".to_owned()));
    loop_.turns.push(Turn::Assistant {
        reasoning: "step one".to_owned(),
        content: String::new(),
        tool_calls: vec![call("a.rs")],
    });
    loop_
        .turns
        .push(Turn::ToolResults(vec!["contents".to_owned()]));
    loop_.turns.push(Turn::Assistant {
        reasoning: "step two".to_owned(),
        content: String::new(),
        tool_calls: vec![call("b.rs")],
    });
    loop_.turns.push(Turn::ToolResults(vec!["more".to_owned()]));
    all.push(("an agentic loop", loop_));

    // An integer argument, and a value spanning lines.
    let mut widths = Conversation {
        tools: conversation().tools,
        ..Conversation::default()
    };
    widths.turns.push(Turn::User("write it".to_owned()));
    widths.turns.push(Turn::Assistant {
        reasoning: String::new(),
        content: String::new(),
        tool_calls: vec![ParsedToolCall {
            name: "read".to_owned(),
            arguments: serde_json::json!({
                "filePath": "a\nb\nc",
                "limit": 7,
            })
            .as_object()
            .expect("object")
            .clone(),
        }],
    });
    all.push(("a multi-line value and an integer", widths));

    let mut typed = Conversation::default();
    typed.turns.push(Turn::User("apply the edit".to_owned()));
    typed.turns.push(Turn::Assistant {
        reasoning: String::new(),
        content: String::new(),
        tool_calls: vec![ParsedToolCall {
            name: "edit".to_owned(),
            arguments: json!({"replaceAll": true, "skip": false, "optional": null,
                                  "data": {"items": [1, 2], "text": "台北 <tag> & a,b:c"}})
            .as_object()
            .expect("object")
            .clone(),
        }],
    });
    all.push(("boolean, null, nested JSON and Unicode arguments", typed));

    let mut no_params = Conversation {
        tools: OfferedTools::from_openai(&[
            json!({"type": "function", "function": {"name": "ping"}}),
        ])
        .expect("tool parses")
        .definitions,
        ..Conversation::default()
    };
    no_params.turns.push(Turn::User("ping".to_owned()));
    all.push(("tool with omitted description and parameters", no_params));

    all
}

fn call(path: &str) -> ParsedToolCall {
    ParsedToolCall {
        name: "read".to_owned(),
        arguments: serde_json::json!({ "filePath": path })
            .as_object()
            .expect("object")
            .clone(),
    }
}

/// The one conversation the two renderers deliberately disagree on.
///
/// This model's template drops a `system` message that is not one of the
/// leading ones; the hand-renderer keeps it. Under the template — the
/// default — the caller's text does not reach the model, which is what
/// `render` warns about.
#[test]
fn a_late_system_turn_is_dropped_by_the_template_and_kept_by_the_hand_renderer() {
    let path = std::env::var_os("LLMCUDA_MODEL")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::PathBuf::from(crate::tokenizer::DEFAULT_MODEL_PATH));
    if !path.exists() {
        eprintln!("SKIP: model GGUF is not available at {}", path.display());
        return;
    }
    let source = crate::tokenizer::chat_template_from_gguf(&path)
        .expect("the file reads")
        .expect("the model carries a chat template");
    let template = ChatTemplate::compile(source).expect("compiles");
    let mut conversation = Conversation::default();
    conversation.turns.push(Turn::User("hello".to_owned()));
    conversation
        .turns
        .push(Turn::System("injected later".to_owned()));
    conversation.turns.push(Turn::User("again".to_owned()));
    assert!(conversation.render(true).contains("injected later"));
    assert!(
        !template
            .render(&conversation, true)
            .expect("renders")
            .contains("injected later")
    );
}

/// Python scalar spelling is part of the prompt, even though generated
/// calls use JSON spelling. Both renderers must replay it like llama.cpp's
/// `common/jinja`.
#[test]
fn a_boolean_argument_replays_with_python_spelling() {
    let path = std::env::var_os("LLMCUDA_MODEL")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::PathBuf::from(crate::tokenizer::DEFAULT_MODEL_PATH));
    if !path.exists() {
        eprintln!("SKIP: model GGUF is not available at {}", path.display());
        return;
    }
    let source = crate::tokenizer::chat_template_from_gguf(&path)
        .expect("the file reads")
        .expect("the model carries a chat template");
    let template = ChatTemplate::compile(source).expect("compiles");
    let mut conversation = Conversation::default();
    conversation.turns.push(Turn::User("go".to_owned()));
    conversation.turns.push(Turn::Assistant {
        reasoning: String::new(),
        content: String::new(),
        tool_calls: vec![ParsedToolCall {
            name: "edit".to_owned(),
            arguments: serde_json::json!({ "replaceAll": true })
                .as_object()
                .expect("object")
                .clone(),
        }],
    });
    assert!(conversation.render(true).contains("\nTrue\n</parameter>"));
    let through_template = template.render(&conversation, true).expect("renders");
    assert!(
        through_template.contains("\nTrue\n</parameter>"),
        "{through_template}"
    );
}

#[test]
fn a_template_that_does_not_parse_fails_at_construction() {
    assert!(ChatTemplate::compile("{% for x in %}".to_owned()).is_err());
}

#[test]
fn a_template_that_raises_reports_its_own_message() {
    let template = ChatTemplate::compile("{{ raise_exception('no images here') }}".to_owned())
        .expect("compiles");
    let failure = template
        .render(&Conversation::default(), true)
        .expect_err("the template raises");
    assert!(failure.contains("no images here"), "{failure}");
}
