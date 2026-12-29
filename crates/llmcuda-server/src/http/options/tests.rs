use serde_json::json;

use super::*;

#[test]
fn allowed_tools_are_a_shorter_list() {
    let names = |names: &[&str]| Offer::Only(names.iter().map(|&n| n.to_owned()).collect());
    // A chat completion's shape, then a response's.
    let chat = json!({ "type": "allowed_tools", "allowed_tools": { "mode": "auto", "tools": [
        { "type": "function", "function": { "name": "a" } },
    ] } });
    assert_eq!(Offer::of_openai(Some(&chat)).expect("auto"), names(&["a"]));
    let response = json!({ "type": "allowed_tools", "mode": "auto", "tools": [
        { "type": "function", "name": "a" },
        { "type": "function", "namespace": "crm", "name": "b" },
        { "type": "web_search" },
    ] });
    let allowed = Offer::of_openai(Some(&response)).expect("auto");
    assert_eq!(allowed, names(&["a", "crm.b"]));
    let forced = json!({ "type": "allowed_tools", "mode": "required", "tools": [] });
    let refused = Offer::of_openai(Some(&forced)).expect_err("forcing");
    assert!(refused.message().contains("required"), "{refused:?}");

    let tools = ["a", "c"].map(|name| json!({ "type": "function", "name": name }));
    let offered = OfferedTools::from_responses(&tools).expect("tools");
    let tools = allowed.of(offered);
    assert_eq!(tools.len(), 1);
    assert_eq!(tools[0].name, "a");
}

#[test]
fn only_a_field_that_asks_for_something_asks() {
    for nothing in [json!(null), json!(false), json!(0), json!(0.0), json!({})] {
        assert!(!asks(Some(&nothing)), "{nothing}");
    }
    for something in [json!(true), json!(1), json!(-0.5), json!("x"), json!([1])] {
        assert!(asks(Some(&something)), "{something}");
    }
    assert!(!asks(None));
}

#[test]
fn a_parameter_is_written_as_it_was_sent() {
    assert_eq!(decimal(0.7).to_string(), "0.7");
    assert_eq!(decimal(1.0).to_string(), "1.0");
}
