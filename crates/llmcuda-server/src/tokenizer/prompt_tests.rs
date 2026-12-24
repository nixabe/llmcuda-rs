//! [`encode_prompt`] gives the ids of `encode(prompt, false)`, whatever is in
//! the prompt.

use super::*;
use std::path::PathBuf;

/// Merges that reach over whitespace, punctuation and the bytes of one
/// character, so that a cut where encoding would not make one shows.
const MERGES: &[&str] = &[
    "Ċ Ċ",
    "Ġ Ġ",
    "> Ċ",
    ">Ċ Ċ",
    "< |",
    "| >",
    "i m",
    "<| im",
    "u s",
    "e r",
    "us er",
    "a b",
    "ab b",
    "b a",
    "Ã ©",
    "ð Ł",
    "ðŁ Ļ",
    "ðŁĻ Ĥ",
    "Ġ a",
    "Ġ <",
    "Ġ <|",
];

/// The markers of a ChatML vocabulary.
const CHAT: &[&str] = &[
    "<|im_start|>",
    "<|im_end|>",
    "<think>",
    "</think>",
    "<tool_call>",
];

/// Markers that begin, contain and overlap one another. No vocabulary is this
/// bad; the rule for which one counts is the same.
const TANGLED: &[&str] = &[
    "<|im_start|>",
    "<|im_start|>user",
    "<|im",
    "<|im_end|>",
    "|im_end|>\n<|im_start",
    "|><|",
    "\n<",
    "aab",
    "abba",
    "bbaab",
    "é🙂",
    "🙂<|",
];

/// A tokenizer as [`from_gguf`] builds it: the 256 bytes, what [`MERGES`]
/// makes of them, and `special`.
fn small(pre: &str, special: &[&str], bos: bool) -> Tokenizer {
    let mut tokens: Vec<String> = byte_of_char().keys().map(char::to_string).collect();
    tokens.sort();
    tokens.extend(MERGES.iter().map(|merge| merge.replace(' ', "")));
    let normal = tokens.len();
    tokens.extend(special.iter().map(|&token| token.to_owned()));
    of_vocabulary(pre, &tokens, normal, MERGES, bos)
}

/// A tokenizer of the 256 bytes and `special`, and what each token spells.
pub(crate) fn of_bytes(pre: &str, special: &[String]) -> (Tokenizer, Vec<Vec<u8>>) {
    let mut alphabet: Vec<(char, u8)> = byte_of_char().into_iter().collect();
    alphabet.sort_unstable();
    let mut tokens: Vec<String> = alphabet.iter().map(|(ch, _)| ch.to_string()).collect();
    let mut pieces: Vec<Vec<u8>> = alphabet.iter().map(|&(_, byte)| vec![byte]).collect();
    tokens.extend_from_slice(special);
    pieces.extend(special.iter().map(|token| token.clone().into_bytes()));
    let merges: [&str; 0] = [];
    let tokenizer = of_vocabulary(pre, &tokens, alphabet.len(), &merges, false);
    (tokenizer, pieces)
}

/// The tokenizer of a file that holds `tokens`, those from `normal` on
/// special, and `merges`.
fn of_vocabulary<S: AsRef<str>>(
    pre: &str,
    tokens: &[String],
    normal: usize,
    merges: &[S],
    bos: bool,
) -> Tokenizer {
    fn string(out: &mut Vec<u8>, text: &str) {
        out.extend((text.len() as u64).to_le_bytes());
        out.extend(text.as_bytes());
    }
    // A value is its type and then its bytes; 4 is u32, 5 i32, 7 bool, 8 a
    // string, 9 an array of the type that follows.
    fn key(out: &mut Vec<u8>, name: &str, types: &[u32]) {
        string(out, &format!("tokenizer.ggml.{name}"));
        types.iter().for_each(|t| out.extend(t.to_le_bytes()));
    }
    fn strings<S: AsRef<str>>(out: &mut Vec<u8>, name: &str, values: &[S]) {
        key(out, name, &[9, 8]);
        out.extend((values.len() as u64).to_le_bytes());
        values.iter().for_each(|value| string(out, value.as_ref()));
    }
    let mut out = b"GGUF".to_vec();
    out.extend(3u32.to_le_bytes());
    out.extend(0u64.to_le_bytes());
    out.extend(7u64.to_le_bytes());
    key(&mut out, "model", &[8]);
    string(&mut out, "gpt2");
    key(&mut out, "pre", &[8]);
    string(&mut out, pre);
    strings(&mut out, "tokens", tokens);
    strings(&mut out, "merges", merges);
    key(&mut out, "token_type", &[9, 5]);
    out.extend((tokens.len() as u64).to_le_bytes());
    for id in 0..tokens.len() {
        out.extend(if id < normal { 1i32 } else { 3 }.to_le_bytes());
    }
    key(&mut out, "add_bos_token", &[7]);
    out.push(u8::from(bos));
    key(&mut out, "bos_token_id", &[4]);
    out.extend((normal as u32).to_le_bytes());
    from_metadata(&GgufFile::from_bytes(out).expect("a well-formed file")).expect("a tokenizer")
}

fn whole(tokenizer: &Tokenizer, prompt: &str) -> Vec<u32> {
    let encoding = tokenizer.encode(prompt, false).expect("encodes");
    encoding.get_ids().to_vec()
}

/// Where encoding all of `prompt` finds a special token.
fn matches(tokenizer: &Tokenizer, prompt: &str) -> Vec<usize> {
    tokenizer
        .get_added_vocabulary()
        .extract_and_normalize(tokenizer.get_normalizer(), prompt)
        .get_splits(OffsetReferential::Original, OffsetType::Byte)
        .iter()
        .filter(|(_, _, token)| token.is_some())
        .map(|(_, (from, _), _)| *from)
        .collect()
}

/// Everything asked of one prompt: the ids, and where it is cut with blocks
/// and pieces small enough that every rule about their edges is met.
fn check(tokenizer: &Tokenizer, prompt: &str) {
    let expected = whole(tokenizer, prompt);
    let got = encode_prompt(tokenizer, prompt).expect("encodes");
    assert_eq!(got, expected, "{prompt:?}");

    let mut starts = matches(tokenizer, prompt);
    starts.retain(|&at| at > 0);
    for scan in [1, 2, 3, 7, 12, 31, 100, 1000] {
        // Pieces of one byte and up: a cut at every match and nowhere else.
        let mut at = 0;
        let mut cuts = Vec::new();
        for piece in cut(tokenizer, prompt, 1, scan) {
            cuts.push(at);
            at += piece.len();
        }
        assert_eq!(at, prompt.len());
        assert_eq!(cuts[1..], starts, "scan {scan}: {prompt:?}");
        for piece in [5, 40] {
            let pieces = cut(tokenizer, prompt, piece, scan);
            assert_eq!(pieces.concat(), prompt);
            let (_, all_but_last) = pieces.split_last().expect("at least one piece");
            assert!(all_but_last.iter().all(|text| text.len() >= piece));
            let ids: Vec<u32> = pieces
                .iter()
                .flat_map(|text| whole(tokenizer, text))
                .collect();
            assert_eq!(ids, expected, "scan {scan}, piece {piece}: {prompt:?}");
        }
    }
}

/// SplitMix64, for prompts that are the same on every run.
struct Random(u64);

impl Random {
    fn below(&mut self, n: usize) -> usize {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) % n as u64) as usize
    }

    fn pick<'a>(&mut self, from: &[&'a str]) -> &'a str {
        from[self.below(from.len())]
    }

    /// `parts` pieces of text run together: special tokens, spellings of them
    /// cut short at either end, and `TEXT`.
    fn prompt(&mut self, special: &[&str], parts: usize) -> String {
        const TEXT: &[&str] = &[
            "user\n",
            "a",
            "b",
            "aabba",
            " a",
            "  ",
            " ",
            "\n",
            "\n\n",
            "\r\n",
            "\t",
            "é",
            "🙂",
            "e\u{301}",
            "中文",
            "\u{200d}",
            "it's",
            "12345",
            "<",
            "|",
            ">",
            "<|",
            "|>",
            "fn f() {}",
        ];
        let mut out = String::new();
        for _ in 0..parts {
            let token = self.pick(special);
            let mut middle = self.below(token.len());
            while !token.is_char_boundary(middle) {
                middle -= 1;
            }
            out.push_str(match self.below(8) {
                0..=2 => token,
                3 => &token[..middle],
                4 => &token[middle..],
                _ => self.pick(TEXT),
            });
        }
        out
    }
}

#[test]
fn a_cut_prompt_encodes_as_the_whole_does() {
    for (pre, special, bos) in [("qwen35", CHAT, false), ("inkling2", TANGLED, true)] {
        let tokenizer = small(pre, special, bos);
        for prompt in [
            "",
            "user",
            "<|im_start|>",
            "<|im_start|><|im_end|><|im_start|>",
            "<|im_start|>user\nhi<|im_end|>",
            "<|im_st",
            "<|im_start|",
            "|im_start|>",
            "<|im_start|><|im_st",
            "<|im_start<|im_start|>|>",
            "a <|im_start|> a\n\n<|im_end|>\n\n\n<|im_start|>  \n",
            "🙂<|im_start|>🙂é<|im_end|>é\u{301}<|im_start|>\u{301}",
            "aabbaab<|im_end|>\n<|im_start|>user",
        ] {
            check(&tokenizer, prompt);
        }
        let mut random = Random(2026);
        for case in 0..400 {
            check(&tokenizer, &random.prompt(special, 1 + case % 40));
        }
    }
}

/// Prompts long enough to be cut by [`encode_prompt`] itself.
#[test]
fn long_prompts_encode_as_the_whole_does() {
    for (pre, special, bos) in [("qwen4", CHAT, false), ("k2-horizon", TANGLED, true)] {
        let tokenizer = small(pre, special, bos);
        let mut random = Random(7);
        let message = |text: &str| format!("<|im_start|>user\n{text}<|im_end|>\n");
        let tiny = message("a").repeat(3000);
        let long = "a line of it's text\n\n  é, 🙂 ".repeat(4000);
        let mixed: String = (0..60)
            .map(|i| message(&random.prompt(special, 1 << (i % 11))))
            .collect();
        for (name, prompt) in [
            ("many tiny messages", tiny.clone()),
            (
                "a long one between short ones",
                tiny[..9000].to_owned() + &message(&long) + &tiny,
            ),
            ("messages of all lengths", mixed),
        ] {
            let pieces = cut(&tokenizer, &prompt, PIECE_BYTES, SCAN_BYTES).len();
            assert!(pieces > 8, "{name}: {pieces} pieces");
            let got = encode_prompt(&tokenizer, &prompt).expect("encodes");
            assert!(got == whole(&tokenizer, &prompt), "{name}");
        }
        // Nothing to cut at: one piece, whatever its length.
        assert_eq!(cut(&tokenizer, &long, PIECE_BYTES, SCAN_BYTES).len(), 1);
        let got = encode_prompt(&tokenizer, &long).expect("encodes");
        assert!(got == whole(&tokenizer, &long));
    }
}

/// The same over a model's own vocabulary and all of its special tokens.
#[test]
fn a_real_vocabulary_encodes_a_cut_prompt_as_the_whole() {
    let path = std::env::var_os("LLMCUDA_MODEL")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(DEFAULT_MODEL_PATH));
    if !path.exists() {
        eprintln!("SKIP: model GGUF is not available at {}", path.display());
        return;
    }
    let tokenizer = from_gguf(&path).expect("tokenizer metadata should be valid");
    let vocabulary = tokenizer.get_added_vocabulary().get_vocab();
    let mut special: Vec<&str> = vocabulary.keys().map(String::as_str).collect();
    special.sort_unstable();
    let mut random = Random(41);
    for case in 0..200 {
        check(&tokenizer, &random.prompt(&special, 1 + case % 40));
    }
    // Every special token once, between texts of all lengths.
    let source = include_str!("../tokenizer.rs");
    let mut prompt = String::new();
    for (i, token) in special.iter().enumerate() {
        let text = &source[..source.floor_char_boundary((i * 37) % 1000)];
        prompt.extend([token, text]);
    }
    let pieces = cut(&tokenizer, &prompt, PIECE_BYTES, SCAN_BYTES).len();
    let expected = whole(&tokenizer, &prompt);
    assert!(pieces > 1);
    assert!(encode_prompt(&tokenizer, &prompt).expect("encodes") == expected);
    eprintln!(
        "{} special tokens; {} tokens in {pieces} pieces",
        special.len(),
        expected.len()
    );
}
