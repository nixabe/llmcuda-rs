//! The `hy_v4` tokenizer against llama.cpp's.
//!
//! `hy_v4_tokens.json` is what llama.cpp 79513e8 makes of 123 short texts:
//! the pieces its pre-tokenizer cuts each into
//! (`llama_vocab_regex_split`), which need no model to check, and the ids
//! of Hy4.1-flash's vocabulary (`common_tokenize`, special tokens parsed),
//! which do. A text that holds special tokens has its ids alone.

use super::*;
use std::path::PathBuf;
use tokenizers::{OffsetReferential, OffsetType, PreTokenizedString, PreTokenizer};

#[derive(serde::Deserialize)]
struct Case {
    #[serde(default)]
    text: String,
    #[serde(default)]
    pieces: Vec<String>,
    ids: Vec<u32>,
}

/// Each text, the pieces it is cut into if they are known, and its ids.
fn cases() -> Vec<(String, Vec<String>, Vec<u32>)> {
    let cases: Vec<Case> = serde_json::from_str(include_str!("hy_v4_tokens.json")).unwrap();
    assert_eq!(cases.len(), 123);
    cases
        .into_iter()
        .map(|case| (case.text + &case.pieces.concat(), case.pieces, case.ids))
        .collect()
}

/// A Hy4.1-flash file, or one of its metadata alone.
fn model() -> Option<PathBuf> {
    let path = std::env::var_os("LLMCUDA_HY4_MODEL").map_or_else(
        || {
            PathBuf::from(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../../models/Hy4.1-flash-GGUF/Hy4.1-flash-IQ3_S-00001-of-00002.gguf"
            ))
        },
        PathBuf::from,
    );
    if path.exists() {
        return Some(path);
    }
    eprintln!("SKIPPED: no Hy4.1-flash model at {}", path.display());
    None
}

/// The pieces `split` cuts `text` into.
fn cut<'a>(split: &impl PreTokenizer, text: &'a str) -> Vec<&'a str> {
    let mut cut = PreTokenizedString::from(text);
    split.pre_tokenize(&mut cut).unwrap();
    cut.get_splits(OffsetReferential::Original, OffsetType::Byte)
        .into_iter()
        .map(|(_, (from, to), _)| &text[from..to])
        .collect()
}

#[test]
fn text_is_cut_where_llama_cpp_cuts_it() {
    let (tokenizer, _) = prompt_tests::of_bytes("hy_v4", &["<end>".to_owned()]);
    let split = tokenizer.get_pre_tokenizer().unwrap();
    for (text, pieces, _) in cases() {
        if !pieces.is_empty() {
            assert_eq!(cut(split, &text), pieces);
        }
    }
}

/// [`HY_V4_PATTERN`] is three splits written as one. Here are the three, as
/// in the publisher's tokenizer.json, on texts drawn from characters of
/// every class the patterns tell apart.
#[test]
fn one_pattern_cuts_as_the_three_it_stands_for() {
    let three = [
        r"\p{N}{1,3}",
        r"[\x{4E00}-\x{9FA5}\x{3040}-\x{309F}\x{30A0}-\x{30FF}]+",
        r##"[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"##,
    ]
    .map(|pattern| {
        let pattern = SplitPattern::Regex(pattern.to_owned());
        let split = Split::new(pattern, SplitDelimiterBehavior::Isolated, false);
        split.unwrap().into()
    });
    let three = Sequence::new(three.to_vec());
    let one = SplitPattern::Regex(HY_V4_PATTERN.to_owned());
    let one = Split::new(one, SplitDelimiterBehavior::Isolated, false).unwrap();
    // Letters of several scripts, marks, digits, ideographs in the runs'
    // class and out of it, kana with their marks, signs and unassigned
    // places, punctuation and symbols, spaces, line ends, and characters in
    // none of these.
    let characters: Vec<char> =
        "aZéж\u{301}\u{93e}7٣Ⅷ½中龥かヿ\u{3099}\u{309b}゠・\u{3097}\u{3040}\
         㐀\u{9fa6}'.-，。$+€\u{1f680}  \t\u{3000}\u{a0}\n\r\u{200d}\u{0}\u{feff}\u{e000}"
            .chars()
            .collect();
    // A generator of its own, so that a failure repeats.
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let mut next = |below: usize| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 33) as usize % below
    };
    for _ in 0..50_000 {
        let length = 1 + next(12);
        let text: String = (0..length)
            .map(|_| characters[next(characters.len())])
            .collect();
        assert_eq!(cut(&one, &text), cut(&three, &text), "{text:?}");
    }
}

#[test]
fn ids_are_llama_cpps_and_decode_to_the_text() {
    let Some(path) = model() else { return };
    let tokenizer = from_gguf(&path).unwrap();
    for (text, _, ids) in cases() {
        assert_eq!(encode_prompt(&tokenizer, &text).unwrap(), ids, "{text:?}");
        assert_eq!(tokenizer.decode(&ids, false).unwrap(), text);
    }
    // `<｜hy_end｜>` alone ends a turn, as in the publisher's
    // generation_config.json and llama.cpp's `llama_vocab_is_eog`.
    let (pieces, ends) = pieces_from_gguf(&path).unwrap();
    assert_eq!(ends, [120_025]);
    assert_eq!(pieces[120_025], "<｜hy_end:opensource｜>".as_bytes());
    assert_eq!(pieces[120_040], b"<arg_key:opensource>");
}

/// Any corpus: `LLMCUDA_HY4_TEXTS` names files of JSON strings, one a line,
/// and beside each `X.jsonl` is `X.llama.jsonl`, the `{"ids": [..]}`
/// llama.cpp gave each line.
#[test]
fn a_capture_of_llama_cpps_ids_is_reproduced() {
    let Some(texts) = std::env::var_os("LLMCUDA_HY4_TEXTS") else {
        eprintln!("SKIPPED: set LLMCUDA_HY4_TEXTS");
        return;
    };
    let Some(path) = model() else { return };
    let tokenizer = from_gguf(&path).unwrap();
    let mut wrong = 0;
    for file in std::env::split_paths(&texts) {
        let read = |path: &Path| std::fs::read_to_string(path).unwrap();
        let (texts, ids) = (read(&file), read(&file.with_extension("llama.jsonl")));
        let texts: Vec<String> = texts
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        let ours = tokenizer.encode_batch_fast(texts.clone(), false).unwrap();
        assert_eq!(ids.lines().count(), texts.len());
        let before = wrong;
        for ((text, ours), line) in texts.iter().zip(&ours).zip(ids.lines()) {
            let line: serde_json::Value = serde_json::from_str(line).unwrap();
            let expected: Vec<u32> = serde_json::from_value(line["ids"].clone()).unwrap();
            if ours.get_ids() != expected {
                wrong += 1;
                eprintln!("DIFFERS {}", serde_json::to_string(text).unwrap());
            }
            assert_eq!(&tokenizer.decode(&expected, false).unwrap(), text);
        }
        let wrong = wrong - before;
        eprintln!("{}: {} texts, {wrong} differ", file.display(), texts.len());
    }
    assert_eq!(wrong, 0);
}
