use super::*;
use crate::spec::{JsonSpec, ParamSpec, ValueSpec};

fn read_tool() -> ToolSpec {
    ToolSpec {
        name: "read".to_owned(),
        params: vec![
            ParamSpec {
                name: "filePath".to_owned(),
                required: true,
                value: ValueSpec::Text,
                json: JsonSpec::String,
            },
            ParamSpec {
                name: "limit".to_owned(),
                required: false,
                value: ValueSpec::Integer,
                json: JsonSpec::Integer,
            },
        ],
    }
}

/// Feed `text` and report whether the machine survived it, and whether it
/// would let the model stop there.
fn run(machine: &Machine, text: &str) -> Option<bool> {
    let mut scratch = StepScratch::default();
    let mut cursors = machine.start(&mut scratch);
    for &byte in text.as_bytes() {
        if !machine.step(&mut cursors, byte, &mut scratch) {
            return None;
        }
    }
    Some(machine.accepts_end(&cursors))
}

#[test]
fn a_well_formed_call_runs_to_a_stopping_point() {
    let machine = Machine::compile(&CallSyntax::Xml, &[read_tool()], true);
    assert_eq!(
        run(
            &machine,
            "<tool_call>\n<function=read>\n<parameter=filePath>\nE:/a.js\n</parameter>\n</function>\n</tool_call>"
        ),
        Some(true)
    );
}

#[test]
fn a_parameter_the_schema_does_not_declare_is_refused_at_its_first_wrong_byte() {
    let machine = Machine::compile(&CallSyntax::Xml, &[read_tool()], true);
    // The reported failure: the model wrote `file_path` for a schema that
    // declares `filePath`. It cannot get past the `_`.
    assert_eq!(
        run(&machine, "<tool_call>\n<function=read>\n<parameter=file_"),
        None
    );
    assert!(
        run(&machine, "<tool_call>\n<function=read>\n<parameter=file").is_some(),
        "the shared prefix is still open"
    );
}

#[test]
fn a_tool_that_was_not_offered_cannot_be_named() {
    let machine = Machine::compile(&CallSyntax::Xml, &[read_tool()], true);
    assert_eq!(run(&machine, "<tool_call>\n<function=list_mcp"), None);
}

#[test]
fn a_call_cannot_close_before_its_required_parameters_are_written() {
    let machine = Machine::compile(&CallSyntax::Xml, &[read_tool()], true);
    // `</function>` is unreachable until `filePath` has been written.
    assert_eq!(run(&machine, "<tool_call>\n<function=read>\n</f"), None);
    assert_eq!(
        run(
            &machine,
            "<tool_call>\n<function=read>\n<parameter=limit>\n7\n</parameter>\n</f"
        ),
        None
    );
}

#[test]
fn a_parameter_cannot_be_written_twice() {
    let machine = Machine::compile(&CallSyntax::Xml, &[read_tool()], true);
    assert_eq!(
        run(
            &machine,
            "<tool_call>\n<function=read>\n<parameter=filePath>\na\n</parameter>\n<parameter=f"
        ),
        None
    );
}

#[test]
fn required_parameters_may_arrive_in_any_order() {
    let machine = Machine::compile(&CallSyntax::Xml, &[read_tool()], true);
    assert_eq!(
        run(
            &machine,
            "<tool_call>\n<function=read>\n<parameter=limit>\n7\n</parameter>\n\
                 <parameter=filePath>\na\n</parameter>\n</function>\n</tool_call>"
        ),
        Some(true)
    );
}

#[test]
fn the_opening_line_is_optional_on_the_first_call_only() {
    let machine = Machine::compile(&CallSyntax::Xml, &[read_tool()], true);
    let body = "<function=read>\n<parameter=filePath>\na\n</parameter>\n</function>\n</tool_call>";
    assert_eq!(run(&machine, body), Some(true));
    // A second call must open properly.
    assert_eq!(run(&machine, &format!("{body}<function=read>")), None);
    assert_eq!(
        run(&machine, &format!("{body}\n<tool_call>\n<function=read>")),
        Some(false)
    );
}

#[test]
fn one_call_is_all_a_serial_grammar_admits() {
    let machine = Machine::compile(&CallSyntax::Xml, &[read_tool()], false);
    let body = "<function=read>\n<parameter=filePath>\na\n</parameter>\n</function>\n</tool_call>";
    assert_eq!(run(&machine, body), Some(true));
    assert_eq!(run(&machine, &format!("{body}\n<tool_call>\n")), None);
}

#[test]
fn a_typed_value_takes_its_own_shape() {
    let machine = Machine::compile(&CallSyntax::Xml, &[read_tool()], true);
    let head = "<tool_call>\n<function=read>\n<parameter=filePath>\na\n</parameter>\n\
                    <parameter=limit>\n";
    assert!(run(&machine, &format!("{head}-12\n</parameter>\n")).is_some());
    assert_eq!(run(&machine, &format!("{head}seven")), None);
    // An integer parameter takes no fractional part.
    assert_eq!(run(&machine, &format!("{head}1.")), None);
}

#[test]
fn a_boolean_and_an_enum_take_only_their_own_spellings() {
    let tool = ToolSpec {
        name: "edit".to_owned(),
        params: vec![
            ParamSpec {
                name: "mode".to_owned(),
                required: true,
                value: ValueSpec::Literals(vec!["1".to_owned(), "2".to_owned()]),
                json: JsonSpec::Any,
            },
            ParamSpec {
                name: "replaceAll".to_owned(),
                required: false,
                value: ValueSpec::Boolean,
                json: JsonSpec::Any,
            },
        ],
    };
    let machine = Machine::compile(&CallSyntax::Xml, &[tool], true);
    let head = "<tool_call>\n<function=edit>\n<parameter=mode>\n";
    assert!(run(&machine, &format!("{head}1\n</parameter>\n")).is_some());
    assert_eq!(run(&machine, &format!("{head}3")), None);
    let with_mode = format!("{head}2\n</parameter>\n<parameter=replaceAll>\n");
    assert!(run(&machine, &format!("{with_mode}true\n</parameter>\n")).is_some());
    assert!(run(&machine, &format!("{with_mode}false\n</parameter>\n")).is_some());
    // Python's spelling, which the model sees in its own replayed
    // history under some templates, is not JSON and is not admitted.
    assert_eq!(run(&machine, &format!("{with_mode}True")), None);
}

#[test]
fn a_text_value_ends_at_its_first_delimiter() {
    let machine = Machine::compile(&CallSyntax::Xml, &[read_tool()], true);
    let head = "<tool_call>\n<function=read>\n<parameter=filePath>\n";
    // Anything at all inside the value, including markup that is not the
    // delimiter.
    assert!(
        run(
            &machine,
            &format!("{head}a </parameter> b\n</parameter>\n</function>\n</tool_call>")
        )
        .is_some()
    );
    // But once the delimiter has been written the value is over, so more
    // value bytes have nowhere to go.
    assert_eq!(run(&machine, &format!("{head}a\n</parameter>\nmore")), None);
}

/// A tool with a parameter of every kind, called in the JSON syntax.
fn json_machine(parallel: bool) -> Machine {
    let tool = serde_json::json!({
        "name": "edit",
        "parameters": {
            "type": "object",
            "properties": {
                "path": { "type": "string" },
                "line": { "type": "integer" },
                "mode": { "enum": ["add", "cut"] },
                "all": { "type": "boolean" },
                "meta": { "type": "object" },
                "tags": { "type": "array" },
                "note": { "type": ["string", "null"] },
            },
            "required": ["path", "mode"],
        },
    });
    let edit = ToolSpec::from_wrapper(&tool).unwrap();
    let now = ToolSpec::from_wrapper(&serde_json::json!({ "name": "now" })).unwrap();
    Machine::compile(&CallSyntax::Json, &[edit, now], parallel)
}

#[test]
fn json_arguments_are_held_to_the_schema() {
    let machine = json_machine(true);
    let call = |arguments: &str| run(&machine, &format!("[TOOL_CALLS]edit[ARGS]{arguments}"));
    for whole in [
        r#"{"path": "a", "mode": "cut"}"#,
        r#"{"mode":"add","path":"a \"b\" \u00e9 \\ é"}"#,
        "{\n    \"path\": \"a\",\n    \"line\": -12,\n    \"mode\": \"add\"\n}",
        r#"{"path": "a", "mode": "cut", "all": true, "note": null}"#,
        r#"{"path": "a", "mode": "cut", "meta": {"a": [1, {"b": []}, 2.5e3], "c": {}}}"#,
        r#"{"path": "a", "tags": ["x", [true, false], {}], "mode": "cut"}"#,
    ] {
        assert_eq!(call(whole), Some(true), "{whole}");
        assert!(serde_json::from_str::<serde_json::Value>(whole).is_ok());
    }
    for part in [
        // Short of a required parameter, twice the same, an unknown one.
        r#"{"path": "a"}"#,
        r#"{"path": "a", "path"#,
        r#"{"paths"#,
        r#"{}"#,
        // Of another type than the schema's.
        r#"{"line": 1."#,
        r#"{"mode": "keep"#,
        r#"{"meta": ["#,
        r#"{"tags": {"#,
        // Not JSON.
        r#"{"path": "a",}"#,
        "{\"path\": \"a\nb",
        r#"{"path": "\x"#,
        r#"{"tags": [1}"#,
        r#"{"meta": {"a": 1]"#,
        r#"{"meta": {1"#,
    ] {
        assert_eq!(call(part), None, "{part}");
    }
    // Open still, and nowhere to stop.
    assert_eq!(call(r#"{"path": "a", "mode": "cut""#), Some(false));
}

#[test]
fn json_calls_follow_one_another_and_name_an_offered_tool() {
    let two = "[TOOL_CALLS]now[ARGS]{}[TOOL_CALLS]now[ARGS]{\"any\": [1]}";
    assert_eq!(run(&json_machine(true), two), Some(true));
    assert_eq!(run(&json_machine(false), two), None);
    assert_eq!(run(&json_machine(true), "[TOOL_CALLS]later"), None);
    assert_eq!(run(&json_machine(true), "[TOOL_CALLS]now{"), None);
}

#[test]
fn json_deeper_than_the_cursor_counts_is_refused() {
    let machine = json_machine(true);
    let nested = |depth: usize| {
        let (open, close) = ("[".repeat(depth), "]".repeat(depth));
        run(
            &machine,
            &format!("[TOOL_CALLS]now[ARGS]{{\"a\": {open}{close}}}"),
        )
    };
    assert_eq!(nested(63), Some(true));
    assert_eq!(nested(64), None);
}
