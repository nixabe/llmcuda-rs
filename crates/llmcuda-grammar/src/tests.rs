use super::*;
use serde_json::json;

fn vocab() -> Arc<Vocab> {
    // A tiny byte-level vocabulary: every ASCII byte, plus the two
    // multi-byte pieces that matter here, plus one end-of-generation
    // token at the end.
    let mut pieces: Vec<Vec<u8>> = (0u8..=127).map(|byte| vec![byte]).collect();
    pieces.push(b"<tool_call>".to_vec());
    pieces.push(b"</tool_call>".to_vec());
    pieces.push(b"filePath".to_vec());
    pieces.push(b"file_path".to_vec());
    pieces.push(b"<|im_end|>".to_vec());
    Arc::new(Vocab::new(&pieces, &[132]))
}

fn grammar() -> Arc<ToolGrammar> {
    let tool = ToolSpec::from_wrapper(&json!({
        "type": "function",
        "function": {
            "name": "read",
            "parameters": {
                "type": "object",
                "properties": { "filePath": { "type": "string" } },
                "required": ["filePath"],
            },
        },
    }))
    .expect("a named function parses");
    Arc::new(ToolGrammar::new(&CallSyntax::Xml, &[tool], true, vocab()).expect("one tool compiles"))
}

/// The token ids of the single-byte pieces spelling `text`.
fn bytes(text: &str) -> Vec<u8> {
    text.as_bytes().to_vec()
}

fn allowed(constraint: &mut ToolConstraint) -> Vec<usize> {
    let mut logits = vec![0.0f32; constraint.vocab_len()];
    constraint.mask(&mut logits);
    logits
        .iter()
        .enumerate()
        .filter(|(_, logit)| logit.is_finite())
        .map(|(index, _)| index)
        .collect()
}

#[test]
fn nothing_is_masked_until_a_trigger_appears() {
    let mut constraint = ToolConstraint::new(grammar());
    constraint.observe_bytes(&bytes("Let me look at that file."));
    assert!(!constraint.is_masking());
    let mut logits = vec![0.0f32; constraint.vocab_len()];
    constraint.mask(&mut logits);
    assert!(logits.iter().all(|logit| logit.is_finite()));
}

#[test]
fn the_trigger_arms_the_constraint_and_its_own_bytes_advance_it() {
    let mut constraint = ToolConstraint::new(grammar());
    constraint.observe_bytes(&bytes("sure <tool_call>"));
    assert!(constraint.is_masking());
    // The grammar is now inside `<tool_call>`, one byte short of the
    // newline the template writes next.
    assert_eq!(allowed(&mut constraint), vec![b'\n' as usize]);
}

#[test]
fn a_trigger_split_across_tokens_is_still_seen() {
    let mut constraint = ToolConstraint::new(grammar());
    constraint.observe_bytes(&bytes("<tool"));
    assert!(!constraint.is_masking());
    constraint.observe_bytes(&bytes("_call>"));
    assert!(constraint.is_masking());
}

#[test]
fn only_the_offered_parameter_name_survives_the_mask() {
    let mut constraint = ToolConstraint::new(grammar());
    constraint.observe_bytes(&bytes("<tool_call>\n<function=read>\n<parameter="));
    let allowed = allowed(&mut constraint);
    // `filePath` as one token is admissible; `file_path` is not, and
    // neither is the `_` that would start it.
    assert!(allowed.contains(&130), "the schema's own name is allowed");
    assert!(!allowed.contains(&131), "the model's misspelling is not");
    assert!(allowed.contains(&(b'f' as usize)));
    assert!(!allowed.contains(&(b'_' as usize)));
}

#[test]
fn end_of_generation_is_admissible_only_once_the_call_is_closed() {
    let mut constraint = ToolConstraint::new(grammar());
    constraint.observe_bytes(&bytes(
        "<tool_call>\n<function=read>\n<parameter=filePath>\na\n</parameter>\n</function>\n",
    ));
    assert!(!allowed(&mut constraint).contains(&132));
    constraint.observe_bytes(&bytes("</tool_call>"));
    assert!(allowed(&mut constraint).contains(&132));
}

#[test]
fn a_free_text_value_admits_everything_but_end_of_generation() {
    let mut constraint = ToolConstraint::new(grammar());
    constraint.observe_bytes(&bytes(
        "<tool_call>\n<function=read>\n<parameter=filePath>\n",
    ));
    let allowed = allowed(&mut constraint);
    assert!(allowed.contains(&(b'E' as usize)));
    assert!(allowed.contains(&(b'<' as usize)));
    assert!(allowed.contains(&130), "a multi-byte piece too");
    assert!(!allowed.contains(&132), "but not the end of the turn");
}

#[test]
fn a_constraint_that_is_forced_off_its_grammar_stands_down() {
    let mut constraint = ToolConstraint::new(grammar());
    constraint.observe_bytes(&bytes("<tool_call>\n<function=read>\n<parameter=file"));
    assert!(constraint.is_masking());
    // A byte the mask excluded, emitted anyway.
    constraint.observe_bytes(&bytes("_"));
    assert!(!constraint.is_masking(), "no deadlock, just no constraint");
}

/// A vocabulary with the tags as tokens of their own, as `hy_v4`'s has them.
fn tagged() -> (Arc<Vocab>, ArgTags) {
    let tags = ArgTags::new(":x");
    let mut pieces: Vec<Vec<u8>> = (0u8..=255).map(|byte| vec![byte]).collect();
    for tag in [&tags.think, &tags.calls, &tags.call, &tags.key, &tags.value] {
        pieces.push(tag.open.clone().into_bytes());
        pieces.push(tag.close.clone().into_bytes());
    }
    // Text that begins, ends and steps over the delimiter.
    for piece in [
        "</",
        "a<",
        "</arg_value:x",
        "x>",
        "><",
        "filePath",
        "file_path",
    ] {
        pieces.push(piece.as_bytes().to_vec());
    }
    pieces.push(b"<end>".to_vec());
    let end = pieces.len() as u32 - 1;
    (Arc::new(Vocab::new(&pieces, &[end])), tags)
}

fn tagged_constraint() -> (ToolConstraint, ArgTags) {
    let (vocab, tags) = tagged();
    let tool = ToolSpec::from_wrapper(&json!({ "name": "read", "parameters": {
        "properties": { "filePath": { "type": "string" }, "limit": { "type": "integer" } },
        "required": ["filePath"],
    }}))
    .expect("a named function parses");
    let syntax = CallSyntax::arg_tags(":x");
    let grammar = ToolGrammar::new(&syntax, &[tool], true, vocab).expect("one tool compiles");
    (ToolConstraint::new(Arc::new(grammar)), tags)
}

/// At every byte of two calls, a token is admitted exactly when the machine
/// survives its bytes: the trie and the free-text shortcut are ways to find
/// that out, for this delimiter as for the other.
#[test]
fn the_mask_admits_the_tokens_the_machine_survives() {
    let (mut constraint, tags) = tagged_constraint();
    let ArgTags {
        calls,
        call,
        key,
        value,
        ..
    } = &tags;
    let arg = |name: &str, text: &str| {
        [&key.open, name, &key.close, &value.open, text, &value.close].concat()
    };
    let text = [
        &*calls.open,
        &call.open,
        "read",
        &arg("filePath", "a</arg_<</arg_value b"),
        &call.close,
        &call.open,
        "read",
        &arg("limit", "-12"),
        &arg("filePath", ""),
        &call.close,
        &calls.close,
    ]
    .concat();
    let vocab = Arc::clone(&constraint.grammar.vocab);
    let end = vocab.len() - 1;
    let (first, rest) = text.split_at(calls.open.len());
    constraint.observe_bytes(first.as_bytes());
    for &byte in rest.as_bytes() {
        let admitted = allowed(&mut constraint);
        let machine = &constraint.grammar.machine;
        for token in 0..end {
            let mut cursors = constraint.cursors.clone();
            let mut scratch = StepScratch::default();
            let survives = vocab
                .piece(token)
                .iter()
                .all(|&byte| machine.step(&mut cursors, byte, &mut scratch));
            assert_eq!(admitted.contains(&token), survives, "token {token}");
        }
        assert!(!admitted.contains(&end), "the turn is not over");
        assert!(admitted.contains(&(byte as usize)));
        constraint.observe_bytes(&[byte]);
        assert!(constraint.is_masking());
    }
    assert_eq!(allowed(&mut constraint), [end]);
}

/// Nothing in the reasoning opens a call, however much it looks like one.
#[test]
fn a_constraint_waits_for_the_end_of_the_reasoning() {
    let (constraint, tags) = tagged_constraint();
    let mut constraint = constraint.after(&tags.think.close);
    let call = format!("{}{}write", tags.calls.open, tags.call.open);
    constraint.observe_bytes(format!("I would write {call}").as_bytes());
    assert!(!constraint.is_masking());
    // The closing tag in two tokens, and the call in the same one.
    let (begin, rest) = tags.think.close.split_at(5);
    constraint.observe_bytes(begin.as_bytes());
    assert!(!constraint.is_masking());
    constraint.observe_bytes(format!("{rest}ok{}", tags.calls.open).as_bytes());
    assert!(constraint.is_masking());
    let first = tags.call.open.as_bytes()[0];
    assert!(allowed(&mut constraint).contains(&(first as usize)));
    assert!(!allowed(&mut constraint).contains(&(b'w' as usize)));
}

/// Inside a JSON string the mask takes a shortcut past every token that
/// breaks nothing. It must admit what feeding each token's bytes admits.
#[test]
fn the_mask_inside_a_json_string_is_each_tokens_own_answer() {
    let pieces: Vec<Vec<u8>> = [
        "a",
        "\"",
        "b\"",
        "\",",
        "\"}",
        "\"]",
        "\\",
        "\\n",
        "\\x",
        "\\u00e9",
        "\n",
        "é",
        "{",
        "a\tb",
        "\"}[TOOL_CALLS]",
        "",
        "</s>",
    ]
    .iter()
    .map(|p| p.as_bytes().to_vec())
    .collect();
    let eog = pieces.len() as u32 - 1;
    let vocab = Arc::new(Vocab::new(&pieces, &[eog]));
    let tool = ToolSpec::from_wrapper(&serde_json::json!({
        "name": "write",
        "parameters": {
            "properties": { "text": { "type": "string" }, "tags": { "type": "array" } },
            "required": ["text"],
        },
    }))
    .unwrap();
    let grammar = ToolGrammar::new(&CallSyntax::Json, &[tool], true, vocab).unwrap();
    let grammar = Arc::new(grammar);
    for said in [
        "[TOOL_CALLS]write[ARGS]{\"text\": \"",
        "[TOOL_CALLS]write[ARGS]{\"tags\": [\"",
        "[TOOL_CALLS]write[ARGS]{\"text\": \"a\", \"tags\": [{\"k",
    ] {
        let mut at = ToolConstraint::new(Arc::clone(&grammar));
        at.observe_bytes(said.as_bytes());
        assert!(at.is_masking() && grammar.machine.is_json_text(&at.cursors));
        let mut logits = vec![0.0; pieces.len()];
        at.mask(&mut logits);
        for (piece, logit) in pieces.iter().zip(&logits) {
            let mut cursors = at.cursors.clone();
            let mut lives = !piece.is_empty() && piece != b"</s>";
            for &byte in piece {
                lives = lives && grammar.machine.step(&mut cursors, byte, &mut at.step);
            }
            let piece = String::from_utf8_lossy(piece);
            assert_eq!(logit.is_finite(), lives, "{piece:?} after {said}");
        }
    }
}
