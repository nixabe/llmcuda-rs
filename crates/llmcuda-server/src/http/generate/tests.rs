use super::*;

/// A tool call block's body is the call's JSON; the name is the JSON's
/// and the arguments its `args` object. Anything else is not a call,
/// and the router hands it back as text.
#[test]
fn a_tool_call_block_parses_to_its_name_and_arguments() {
    let call = parse_block_call(r#" {"name":"get_weather","args":{"city":"Paris","n":2}} "#)
        .expect("a call");
    assert_eq!(call.name, "get_weather");
    assert_eq!(call.arguments_json(), r#"{"city":"Paris","n":2}"#);
    assert_eq!(
        parse_block_call(r#"{"name":"now"}"#)
            .expect("no args")
            .arguments
            .len(),
        0
    );
    for not_a_call in [
        r#"{"name":"f","args":[1]}"#,
        r#"{"args":{}}"#,
        r#"{"name":7,"args":{}}"#,
        r#"{"name":"f","args":{"#,
        "[]",
        "",
    ] {
        assert!(parse_block_call(not_a_call).is_none(), "{not_a_call}");
    }
}

#[test]
fn a_partial_stop_sequence_is_held_back() {
    let stop = vec!["<|end|>".to_owned()];
    assert_eq!(held_back_len("hello <|en", &stop), 4);
    assert_eq!(held_back_len("hello", &stop), 0);
    // A complete match is not "held back"; `earliest_stop` claims it.
    assert_eq!(
        earliest_stop("hello <|end|> more", &stop),
        Some((6, "<|end|>"))
    );
}

#[test]
fn holding_back_never_splits_a_character() {
    // The held-back suffix is measured in bytes, so a multi-byte character
    // adjacent to a stop-sequence prefix must not be sliced through.
    let stop = vec!["世界".to_owned()];
    assert_eq!(held_back_len("你好世", &stop), 3);
    assert_eq!(held_back_len("你好", &stop), 0);
}

fn neutral() -> SamplingDefaults {
    SamplingDefaults {
        temperature: 1.0,
        top_p: 1.0,
        min_p: 0.0,
        top_k: 0,
    }
}

#[test]
fn greedy_spellings_normalize_to_the_device_argmax_path() {
    // temperature 0, top_k 1, top_p 0, and min_p 1 are all argmax in
    // disguise; the engine's fast path matches on SamplingParams::GREEDY
    // exactly.
    for (temperature, top_k, top_p, min_p) in [
        (Some(0.0), None, None, None),
        (None, Some(1), None, None),
        (None, None, Some(0.0), None),
        (None, None, None, Some(1.0)),
    ] {
        let params = resolve_sampling(
            Dialect::OpenAi,
            neutral(),
            temperature,
            top_p,
            top_k,
            min_p,
            None,
        )
        .expect("greedy spellings resolve");
        assert_eq!(params, SamplingParams::GREEDY);
    }
}

#[test]
fn a_silent_request_gets_the_server_defaults() {
    let defaults = SamplingDefaults {
        temperature: 0.8,
        top_p: 0.95,
        min_p: 0.05,
        top_k: 20,
    };
    let sampled = resolve_sampling(Dialect::OpenAi, defaults, None, None, None, None, Some(7))
        .expect("defaults resolve");
    assert_eq!(sampled.temperature, 0.8);
    assert_eq!(sampled.top_p, 0.95);
    assert_eq!(sampled.min_p, 0.05);
    assert_eq!(sampled.top_k, 20);
    assert_eq!(sampled.seed, 7);
    let greedy_default = resolve_sampling(
        Dialect::OpenAi,
        SamplingDefaults {
            temperature: 0.0,
            ..neutral()
        },
        None,
        None,
        None,
        None,
        None,
    )
    .expect("defaults resolve");
    assert_eq!(greedy_default, SamplingParams::GREEDY);
}

#[test]
fn out_of_range_sampling_parameters_are_refused() {
    let bad = [
        (Some(2.5), None, None),
        (Some(-0.1), None, None),
        (Some(f32::NAN), None, None),
        (None, Some(1.5), None),
        (None, Some(-0.5), None),
        (None, None, Some(1.5)),
        (None, None, Some(-0.5)),
    ];
    for (temperature, top_p, min_p) in bad {
        assert!(
            resolve_sampling(
                Dialect::OpenAi,
                neutral(),
                temperature,
                top_p,
                None,
                min_p,
                None
            )
            .is_err(),
            "{temperature:?} {top_p:?} {min_p:?} should be refused"
        );
    }
}

#[test]
fn unpinned_seeds_differ_between_requests() {
    let a = resolve_sampling(
        Dialect::OpenAi,
        neutral(),
        Some(0.8),
        None,
        None,
        None,
        None,
    )
    .expect("resolves");
    let b = resolve_sampling(
        Dialect::OpenAi,
        neutral(),
        Some(0.8),
        None,
        None,
        None,
        None,
    )
    .expect("resolves");
    assert_ne!(a.seed, b.seed, "two unpinned requests drew the same seed");
}

#[test]
fn the_earliest_of_several_stop_sequences_wins() {
    let stop = vec!["END".to_owned(), "STOP".to_owned()];
    assert_eq!(earliest_stop("a STOP b END", &stop), Some((2, "STOP")));
    assert_eq!(earliest_stop("nothing here", &stop), None);
}
