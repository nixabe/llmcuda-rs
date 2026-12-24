//! The [`CallSyntax::ArgTags`] grammar beside llama.cpp's.

use super::*;
use serde_json::json;

/// Three tools, one's name the beginning of another's.
fn machine(parallel: bool) -> Machine {
    let tool = |name: &str, properties: serde_json::Value, required: &[&str]| {
        ToolSpec::from_wrapper(&json!({ "type": "function", "function": {
            "name": name,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
            },
        }}))
        .expect("a named function parses")
    };
    let tools = [
        tool(
            "read",
            json!({
                "filePath": { "type": "string" },
                "limit": { "type": "integer" },
                "ratio": { "type": "number" },
                "all": { "type": "boolean" },
                "level": { "enum": [1, 2] },
                "nil": { "type": "null" },
            }),
            &["filePath"],
        ),
        tool("read_all", json!({}), &[]),
        tool(
            "move",
            json!({
                "from": { "type": "string" },
                "to": { "type": "string" },
                "opts": { "type": "object" },
            }),
            &["from", "to"],
        ),
    ];
    let syntax = CallSyntax::arg_tags(":x");
    Machine::compile(&syntax, &tools, parallel)
}

/// `text` with the suffix put on its tags: whether the machine takes it, and
/// whether the model may stop there.
fn run(machine: &Machine, text: &str) -> Option<bool> {
    let mut text = text.to_owned();
    for name in ["tool_calls", "tool_call", "arg_key", "arg_value"] {
        text = text.replace(&format!("{name}>"), &format!("{name}:x>"));
    }
    let mut scratch = StepScratch::default();
    let mut cursors = machine.start(&mut scratch);
    text.bytes()
        .all(|byte| machine.step(&mut cursors, byte, &mut scratch))
        .then(|| machine.accepts_end(&cursors))
}

fn arg(key: &str, value: &str) -> String {
    format!("<arg_key>{key}</arg_key><arg_value>{value}</arg_value>")
}

fn call(name: &str, args: &[(&str, &str)]) -> String {
    let args: String = args.iter().map(|(key, value)| arg(key, value)).collect();
    format!("<tool_call>{name}{args}</tool_call>")
}

fn turn(calls: &[String]) -> String {
    format!("<tool_calls>{}</tool_calls>", calls.concat())
}

/// What the grammar llama.cpp 79513e8 derives from the model's template for
/// the same tools (`common/chat-auto-parser-generator.cpp`) takes and
/// refuses, checked there with `llama_grammar_accept`.
#[test]
fn it_takes_and_refuses_what_llama_cpps_does() {
    let machine = machine(true);
    let path = ("filePath", "a.rs");
    let whole = [
        turn(&[call("read", &[path])]),
        turn(&[call("read_all", &[])]),
        turn(&[call("read", &[path]), call("read_all", &[])]),
        turn(&[call("read", &[path, ("limit", "12")])]),
        turn(&[call("read", &[path, ("limit", "-3")])]),
        turn(&[call("read", &[("filePath", "")])]),
        turn(&[call(
            "read",
            &[("filePath", "x\n</arg_value y < </arg_key> <arg_value>z")],
        )]),
        turn(&[call("read", &[("filePath", "世界🙂")])]),
        turn(&[call("read", &[path, ("ratio", "1.5")])]),
        turn(&[call("read", &[path, ("ratio", "-1e3")])]),
        turn(&[call("read", &[path, ("all", "true")])]),
        turn(&[call("read", &[path, ("level", "2")])]),
        turn(&[call("read", &[path, ("nil", "null")])]),
        turn(&[call("move", &[("from", "a"), ("to", "b")])]),
        turn(&[call("move", &[("from", "a"), ("to", "b"), ("opts", "{}")])]),
    ];
    for text in &whole {
        assert_eq!(run(&machine, text), Some(true), "{text}");
    }
    for text in [
        "<tool_calls>",
        "<tool_calls><tool_call>rea",
        "<tool_calls><tool_call>read_",
        "<tool_calls><tool_call>read<arg_key>file",
    ] {
        assert_eq!(run(&machine, text), Some(false), "{text}");
    }
    let refused = [
        turn(&[call("write", &[])]),
        turn(&[call("read", &[])]),
        turn(&[call("read", &[("path", "x")])]),
        turn(&[call("read", &[path, ("limit", "seven")])]),
        turn(&[call("read", &[path, ("limit", "1.5")])]),
        turn(&[call("read", &[path, ("all", "True")])]),
        turn(&[call("read", &[path, ("level", "3")])]),
        turn(&[call("read", &[path, ("nil", "None")])]),
        turn(&[call("move", &[("from", "a")])]),
        turn(&[call("read_all", &[path])]),
        turn(&[]),
        "<tool_calls><tool_call>read<arg_key>file_".to_owned(),
        "<tool_calls>x".to_owned(),
        whole[0].clone() + "x",
        whole[0].clone() + "<tool_calls>",
        call("read", &[]),
    ];
    for text in &refused {
        assert_eq!(run(&machine, text), None, "{text}");
    }
}

/// The places the module's description says the two part.
#[test]
fn it_parts_from_llama_cpps_where_it_says() {
    let machine = machine(true);
    let path = ("filePath", "a.rs");
    // Taken here and not there: required parameters in any order, and any
    // text for a value that is an object.
    for text in [
        turn(&[call("read", &[("limit", "1"), path])]),
        turn(&[call("move", &[("to", "a"), ("from", "b")])]),
        turn(&[call("move", &[("from", "a"), ("to", "b"), ("opts", "no")])]),
    ] {
        assert_eq!(run(&machine, &text), Some(true), "{text}");
    }
    // Taken there and not here: a parameter twice, whitespace between tags.
    for text in [
        turn(&[call("read", &[path, ("limit", "1"), ("limit", "2")])]),
        format!("<tool_calls>\n{}\n</tool_calls>\n", call("read_all", &[])),
    ] {
        assert_eq!(run(&machine, &text), None, "{text}");
    }
}

/// A call the model opens without the tag around all of them is held to the
/// same rules, the tag that closes them included. (llama.cpp's grammar lets
/// the turn end without it.)
#[test]
fn a_bare_call_must_still_close_the_turn() {
    let machine = machine(true);
    let bare = call("read_all", &[]);
    assert_eq!(run(&machine, &bare), Some(false));
    assert_eq!(run(&machine, &format!("{bare}</tool_calls>")), Some(true));
    assert_eq!(run(&machine, "<tool_call>write"), None);
}

#[test]
fn a_serial_grammar_admits_one_call() {
    let one = call("read_all", &[]);
    let two = turn(&[one.clone(), one.clone()]);
    assert_eq!(run(&machine(false), &turn(&[one])), Some(true));
    assert_eq!(run(&machine(false), &two), None);
    assert_eq!(run(&machine(true), &two), Some(true));
}
