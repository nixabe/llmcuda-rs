use super::*;

#[test]
fn the_default_is_info() {
    let parsed = parse::<[&str; 0], &str>([]).expect("empty args parse");
    assert_eq!(parsed.level, LogLevel::Info);
    assert!(
        !parsed.explicit,
        "an absent flag must not count as explicit, or RUST_LOG would never be honoured"
    );
    assert!(parsed.rest.is_empty());
}

#[test]
fn both_flag_forms_are_accepted() {
    let spaced = parse(["--log-level", "debug"]).expect("spaced form");
    let equals = parse(["--log-level=debug"]).expect("equals form");
    assert_eq!(spaced.level, LogLevel::Debug);
    assert_eq!(equals.level, LogLevel::Debug);
    assert!(spaced.explicit && equals.explicit);
}

#[test]
fn other_arguments_survive_in_order() {
    let parsed = parse([
        "model.gguf",
        "--log-level",
        "trace",
        "--tensors",
        "-n",
        "512",
    ])
    .expect("mixed args");
    assert_eq!(parsed.level, LogLevel::Trace);
    assert_eq!(
        parsed.rest,
        vec!["model.gguf", "--tensors", "-n", "512"],
        "the flag must be removed and nothing else disturbed"
    );
}

#[test]
fn a_repeated_flag_takes_the_last_value() {
    let parsed = parse(["--log-level", "trace", "--log-level=info"]).expect("repeated flag");
    assert_eq!(parsed.level, LogLevel::Info);
}

#[test]
fn a_bad_value_is_an_error_not_a_silent_default() {
    // The failure mode this guards against: accepting `warn`, filtering out
    // INFO, and leaving the user staring at a tool that printed nothing.
    assert_eq!(
        parse(["--log-level", "warn"]),
        Err(ArgError::UnknownLevel("warn".into()))
    );
    assert_eq!(
        parse(["--log-level", "verbose"]),
        Err(ArgError::UnknownLevel("verbose".into()))
    );
    assert_eq!(parse(["--log-level"]), Err(ArgError::MissingValue));
}

/// The property the whole design rests on: warnings and errors are visible
/// at every level the flag can express. If this ever fails, the module's
/// justification for not offering `--log-level warn` is void.
#[test]
fn warn_and_error_are_admitted_at_every_accepted_level() {
    for name in LogLevel::ACCEPTED {
        let level: LogLevel = name.parse().expect("ACCEPTED values must parse");
        let admitted = level.as_tracing();
        assert!(
            Level::WARN <= admitted,
            "{name} must admit WARN, or --log-level {name} could hide a warning"
        );
        assert!(
            Level::ERROR <= admitted,
            "{name} must admit ERROR, or --log-level {name} could hide an error"
        );
        assert!(
            Level::INFO <= admitted,
            "{name} must admit INFO, or --log-level {name} would suppress the tool's own \
                 output"
        );
    }
}

fn prefixed(prefix: &str, rendered: &str) -> String {
    let mut out = String::new();
    prefix_lines(prefix, rendered, &mut out).expect("String writes cannot fail");
    out
}

#[test]
fn an_unprefixed_line_is_byte_for_byte_what_println_produced() {
    // This is the whole reason tool output can live at INFO: at the
    // default level the rendering must be indistinguishable from the
    // `println!` it replaced, or every table in the workspace reflows.
    assert_eq!(prefixed("", "  q6_K   count=80"), "  q6_K   count=80\n");
}

#[test]
fn every_line_of_a_multi_line_message_is_prefixed() {
    // Prefixing only the first line would leave continuations looking
    // like output from somewhere else entirely.
    assert_eq!(
        prefixed("DEBUG t: ", "header\n  row one\n  row two"),
        "DEBUG t: header\nDEBUG t:   row one\nDEBUG t:   row two\n"
    );
}

#[test]
fn blank_separator_lines_stay_blank() {
    // Many call sites open with "\n" to put a blank line before
    // a section heading. Prefixing that empty line would print a bare
    // `DEBUG target:` with nothing after it.
    assert_eq!(
        prefixed("DEBUG t: ", "\ntensor type histogram:"),
        "\nDEBUG t: tensor type histogram:\n"
    );
    assert_eq!(
        prefixed("DEBUG t: ", "arena: 2.291 GiB\n"),
        "DEBUG t: arena: 2.291 GiB\n\n"
    );
}
