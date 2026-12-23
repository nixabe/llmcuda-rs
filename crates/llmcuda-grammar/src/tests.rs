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
    Arc::new(ToolGrammar::new(&[tool], true, vocab()).expect("one tool compiles"))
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
