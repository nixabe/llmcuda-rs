use super::*;
use std::path::PathBuf;
use tracing::info;

#[test]
fn k2_tokenizer_matches_publisher_json() {
    let (Some(model), Some(reference)) = (
        std::env::var_os("LLMCUDA_K2_MODEL"),
        std::env::var_os("LLMCUDA_K2_TOKENIZER_JSON"),
    ) else {
        eprintln!("SKIPPED: set LLMCUDA_K2_MODEL and LLMCUDA_K2_TOKENIZER_JSON");
        return;
    };
    let actual = from_gguf(Path::new(&model)).unwrap();
    let expected = Tokenizer::from_file(reference).unwrap();
    for text in [
        "The capital of Japan is",
        "It's 2026.",
        "Hello 123456789! 你好 café\u{200d}world\n",
        "<|ifm|im_start|>user\nHi<|ifm|im_end|>",
    ] {
        for special in [false, true] {
            assert_eq!(
                actual.encode(text, special).unwrap().get_ids(),
                expected.encode(text, special).unwrap().get_ids(),
                "{text:?} special={special}"
            );
        }
    }
    let (_, eog) = pieces_from_gguf(Path::new(&model)).unwrap();
    assert!(eog.contains(&1));
    assert!(eog.contains(&250019));
}

/// An image's block is four tokens: the header, the content type, the
/// placeholder the server expands, and the end. A placeholder that
/// tokenized as text would leave the image out of the prompt silently.
#[test]
fn inkling_image_block_is_four_tokens() {
    let path = std::env::var_os("LLMCUDA_INKLING_MODEL").map_or_else(
        || {
            PathBuf::from(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../../models/Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-Q4_K_XL.gguf"
            ))
        },
        PathBuf::from,
    );
    if !path.exists() {
        eprintln!("SKIPPED: no Inkling model at {}", path.display());
        return;
    }
    let tokenizer = from_gguf(&path).unwrap();
    let ids = tokenizer
        .encode(
            "<|message_user|><|content_image|><|unused_200054|><|end_message|>",
            false,
        )
        .unwrap();
    assert_eq!(ids.get_ids(), &[200000, 200005, 200054, 200010]);
}

/// Token ids llama.cpp ae6a7ad2c produced for the same text (the
/// `api.tokens` of the capture `inkling_reference.rs` uses).
#[test]
fn inkling_tokenizer_matches_llama_cpp_on_the_capture_prompt() {
    let path = std::env::var_os("LLMCUDA_INKLING_MODEL").map_or_else(
        || {
            PathBuf::from(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../../models/Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-Q4_K_XL.gguf"
            ))
        },
        PathBuf::from,
    );
    if !path.exists() {
        eprintln!("SKIPPED: no Inkling model at {}", path.display());
        return;
    }
    let tokenizer = from_gguf(&path).unwrap();
    let ids = tokenizer
        .encode(
            "The capital of Japan is Tokyo. The capital of France is",
            false,
        )
        .unwrap();
    assert_eq!(
        ids.get_ids(),
        [
            371, 151451, 149879, 153630, 149884, 182416, 13, 149917, 151451, 149879, 151194, 149884
        ]
    );
    let (_, eog) = pieces_from_gguf(&path).unwrap();
    assert!(eog.contains(&200_006));
}

/// Token ids llama.cpp 59b716523's `llama-tokenize --no-bos` produced
/// for the same text and file. `qwen4` is the qwen35 split with
/// `ignore_merges`.
#[test]
fn qwen4_tokenizer_matches_llama_cpp() {
    let Some(path) = std::env::var_os("LLMCUDA_QWEN4_MODEL").map(PathBuf::from) else {
        eprintln!("SKIPPED: set LLMCUDA_QWEN4_MODEL");
        return;
    };
    let tokenizer = from_gguf(&path).unwrap();
    let ids = tokenizer
        .encode(
            "The capital of Japan is Tokyo. The capital of France is Paris. \
                 The capital of Italy is",
            false,
        )
        .unwrap();
    assert_eq!(
        ids.get_ids(),
        [
            760, 6511, 314, 6124, 369, 25358, 13, 561, 6511, 314, 9338, 369, 11751, 13, 561, 6511,
            314, 14898, 369
        ]
    );
    let ids = tokenizer
        .encode(
            "<|im_start|>user\nHello, wörld! 12345 don't  stop—ok?\n\tfn main() \
                 { println!(\"hi\"); }<|im_end|>\n<|im_start|>assistant\n<think>",
            false,
        )
        .unwrap();
    assert_eq!(
        ids.get_ids(),
        [
            248045, 846, 198, 9419, 11, 288, 9137, 497, 0, 220, 16, 17, 18, 19, 20, 1459, 914, 220,
            2842, 2218, 547, 30, 198, 38763, 1822, 363, 313, 13356, 16715, 5834, 4876, 333, 248046,
            198, 248045, 74455, 198, 248068
        ]
    );
}

/// Token ids llama.cpp 0fd7adf8e's `llama_tokenize` gave for a corpus:
/// `LLMCUDA_NEMOCHONK_CORPUS`, its documents separated by U+001E, and beside
/// it with the extension `ids` a count and that many ids a document, as
/// `u32`. Without one, for a line of text.
#[test]
fn nemochonk_tokenizer_matches_llama_cpp() {
    let Some(path) = std::env::var_os("LLMCUDA_NEMOCHONK_MODEL").map(PathBuf::from) else {
        eprintln!("SKIPPED: set LLMCUDA_NEMOCHONK_MODEL");
        return;
    };
    let tokenizer = from_gguf(&path).unwrap();
    let encode = |text: &str| tokenizer.encode(text, false).unwrap().get_ids().to_vec();
    let line = "[INST]It's 1234567 and 12, na\u{ef}ve\u{301} \u{65e5}\u{672c}\r\n\n  a//b[/INST]";
    assert_eq!(
        encode(line),
        [
            3, 8088, 2083, 1032, 1049, 16557, 28299, 1413, 1032, 1690, 1044, 191875, 1651, 6872,
            72127, 1013, 1266, 1032, 1263, 1518, 1098, 4
        ]
    );
    let Some(corpus) = std::env::var_os("LLMCUDA_NEMOCHONK_CORPUS").map(PathBuf::from) else {
        eprintln!("SKIPPED the corpus: set LLMCUDA_NEMOCHONK_CORPUS");
        return;
    };
    let text = std::fs::read_to_string(&corpus).unwrap();
    let ids = std::fs::read(corpus.with_extension("ids")).unwrap();
    let mut ids = ids
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&b| u32::from_le_bytes(b));
    let mut tokens = 0;
    for (i, document) in text.split('\u{1e}').enumerate() {
        let count = ids.next().unwrap() as usize;
        let want: Vec<u32> = ids.by_ref().take(count).collect();
        assert!(encode(document) == want, "document {i}: {document:?}");
        tokens += count;
    }
    println!("{tokens} tokens the same");
    let (_, eog) = pieces_from_gguf(&path).unwrap();
    assert_eq!(eog, [2]);
}

#[test]
fn special_tokens_follow_types_even_below_the_old_cutoff() {
    assert_eq!(
        special_flags(&[3, 1, 4, 6, 5, 2], 6).unwrap(),
        vec![true, false, true, false, true, true]
    );
    assert!(special_flags(&[3], 2).is_err());
    assert!(special_flags(&[0], 1).is_err());
}

/// The grammar, against the real vocabulary, on the call that failed.
///
/// OpenCode offers a `read` tool whose only required parameter is
/// `filePath`; the model wrote `file_path` and the call came back
/// "Missing key at [filePath]". With the grammar attached that spelling
/// is not reachable.
#[test]
fn the_tool_grammar_masks_the_real_vocabulary() {
    use llmcuda_grammar::{CallSyntax, ToolConstraint, ToolGrammar, ToolSpec, Vocab};
    use std::sync::Arc;

    let path = std::env::var_os("LLMCUDA_MODEL")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(DEFAULT_MODEL_PATH));
    if !path.exists() {
        eprintln!("SKIP: model GGUF is not available at {}", path.display());
        return;
    }
    let tokenizer = from_gguf(&path).expect("tokenizer metadata should be valid");
    let (pieces, eog) = pieces_from_gguf(&path).expect("piece table");
    assert!(
        !eog.is_empty(),
        "the vocabulary must name an end-of-turn token"
    );
    // The piece table must agree with the tokenizer it was read beside,
    // or the mask would be over the wrong bytes.
    for text in ["Hello, world!", "E:/dfans-plugin/manifest.minimal.json"] {
        let ids = tokenizer.encode(text, false).expect("encodes");
        let joined: Vec<u8> = ids
            .get_ids()
            .iter()
            .flat_map(|&id| pieces[id as usize].clone())
            .collect();
        assert_eq!(
            String::from_utf8(joined).expect("byte-level pieces rejoin"),
            text
        );
    }

    let tool = ToolSpec::from_wrapper(&serde_json::json!({
        "type": "function",
        "function": {
            "name": "read",
            "parameters": {
                "type": "object",
                "properties": {
                    "filePath": { "type": "string" },
                    "limit": { "type": "number" },
                },
                "required": ["filePath"],
            },
        },
    }))
    .expect("a named function parses");
    let vocab = Arc::new(Vocab::new(&pieces, &eog));
    let grammar = Arc::new(
        ToolGrammar::new(&CallSyntax::Xml, &[tool], true, Arc::clone(&vocab)).expect("compiles"),
    );

    let mut constraint = ToolConstraint::new(Arc::clone(&grammar));
    let opening = "<tool_call>\n<function=read>\n<parameter=";
    for id in tokenizer.encode(opening, false).expect("encodes").get_ids() {
        constraint.observe(*id as i32);
    }
    assert!(constraint.is_masking(), "the opener arms the constraint");

    let mut logits = vec![0.0f32; pieces.len()];
    let started = std::time::Instant::now();
    constraint.mask(&mut logits);
    let elapsed = started.elapsed();
    let admitted = |text: &str| {
        let ids = tokenizer.encode(text, false).expect("encodes");
        let first = ids.get_ids()[0] as usize;
        logits[first].is_finite()
    };
    assert!(
        admitted("filePath"),
        "the schema's own spelling is reachable"
    );
    assert!(
        !admitted("_path"),
        "the misspelling the model actually wrote is not"
    );
    assert!(!admitted("limits"), "and neither is a name near a real one");
    let live = logits.iter().filter(|logit| logit.is_finite()).count();
    info!(
        tokens = pieces.len(),
        admitted = live,
        micros = elapsed.as_micros() as u64,
        "tool grammar mask over the real vocabulary"
    );
    assert!(
        live < 64,
        "only a parameter name may start here, got {live}"
    );
}

/// Two converters' files of one model name its split `inkling2` and
/// `llama4`; the text's tokens are the same. Needs both files
/// (`LLMCUDA_MUSE_MODEL`, `LLMCUDA_MUSE_LLAMA4_MODEL`).
#[test]
fn muse_glimmers_two_split_names_give_the_same_tokens() {
    let file = |var| std::env::var_os(var).map(PathBuf::from);
    let (Some(a), Some(b)) = (
        file("LLMCUDA_MUSE_MODEL"),
        file("LLMCUDA_MUSE_LLAMA4_MODEL"),
    ) else {
        eprintln!("SKIP: LLMCUDA_MUSE_MODEL and LLMCUDA_MUSE_LLAMA4_MODEL are not both set");
        return;
    };
    let (a, b) = (from_gguf(&a).unwrap(), from_gguf(&b).unwrap());
    let source = include_str!("../tokenizer.rs");
    for text in [
        source,
        "Ünïcode words, 12345.678 and 中文字\u{5b57}符 — it's we'LL\r\n\t//path/to\n\n  \u{1f680}!",
    ] {
        let (a, b) = (
            a.encode(text, false).unwrap(),
            b.encode(text, false).unwrap(),
        );
        assert_eq!(a.get_ids(), b.get_ids());
    }
}

#[test]
fn real_qwen_tokenizer_matches_llama_cpp_oracle() {
    let path = std::env::var_os("LLMCUDA_MODEL")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(DEFAULT_MODEL_PATH));
    if !path.exists() {
        eprintln!("SKIP: model GGUF is not available at {}", path.display());
        return;
    }
    let tokenizer = from_gguf(&path).expect("tokenizer metadata should be valid");
    let encoding = tokenizer
        .encode("Hello, world!", false)
        .expect("test prompt should encode");
    assert_eq!(encoding.get_ids(), &[9419, 11, 1814, 0]);
    assert_eq!(
        tokenizer
            .decode(encoding.get_ids(), false)
            .expect("test tokens should decode"),
        "Hello, world!"
    );
}
