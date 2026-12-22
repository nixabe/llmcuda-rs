//! Byte BPE tokenizer construction from the vocabulary embedded in GGUF.

use std::path::Path;

use llmcuda_gguf::GgufFile;
use tokenizers::decoders::byte_level::ByteLevel as ByteLevelDecoder;
use tokenizers::models::bpe::{BPE, Vocab};
use tokenizers::pre_tokenizers::byte_level::ByteLevel;
use tokenizers::pre_tokenizers::sequence::Sequence;
use tokenizers::pre_tokenizers::split::{Split, SplitPattern};
use tokenizers::{AddedToken, SplitDelimiterBehavior, Tokenizer};

const QWEN35_PATTERN: &str = r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

// IFM tokenizer.json: triple-digit number chunks and joiner-aware words.
const K2_PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?(?:\p{L}|\p{M}|\x{200C}|\x{200D})+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

// `inkling2`: the o200k split from the publisher's tokenizer.json, which
// llama.cpp's LLAMA_VOCAB_PRE_TYPE_GPT4O quotes before its own rewrite of it
// (src/llama-vocab.cpp). Case-aware words with an optional contraction,
// numbers in chunks of three, and a slash allowed after punctuation.
const INKLING2_PATTERN: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

#[derive(Debug)]
pub enum TokenizerError {
    Gguf(llmcuda_gguf::GgufError),
    Missing(&'static str),
    InvalidMerge(String),
    InvalidMetadata(String),
    Build(tokenizers::Error),
}

impl core::fmt::Display for TokenizerError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Gguf(error) => write!(f, "could not read GGUF tokenizer: {error}"),
            Self::Missing(key) => write!(f, "GGUF tokenizer metadata `{key}` is missing"),
            Self::InvalidMetadata(reason) => write!(f, "invalid GGUF tokenizer metadata: {reason}"),
            Self::InvalidMerge(merge) => write!(f, "invalid tokenizer merge `{merge}`"),
            Self::Build(error) => write!(f, "could not construct tokenizer: {error}"),
        }
    }
}

impl core::error::Error for TokenizerError {}

impl From<llmcuda_gguf::GgufError> for TokenizerError {
    fn from(value: llmcuda_gguf::GgufError) -> Self {
        Self::Gguf(value)
    }
}

/// The model a test falls back to when `LLMCUDA_MODEL` is unset.
#[cfg(test)]
pub const DEFAULT_MODEL_PATH: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../models/Qwen3.6-35B-A3B-GGUF/Qwen3.6-35B-A3B-UD-Q6_K_XL.gguf"
);

/// GGUF token types, not vocabulary positions, determine verbatim tokens.
fn special_flags(types: &[i32], count: usize) -> Result<Vec<bool>, TokenizerError> {
    if types.len() != count || types.iter().any(|t| !(1..=6).contains(t)) {
        return Err(TokenizerError::InvalidMetadata(
            "token_type must contain one valid GGUF type per token".into(),
        ));
    }
    // UNKNOWN, CONTROL, USER_DEFINED, UNUSED; NORMAL and BYTE use byte BPE.
    Ok(types.iter().map(|t| (2..=5).contains(t)).collect())
}

fn special_tokens(gguf: &GgufFile, count: usize) -> Result<Vec<bool>, TokenizerError> {
    let types = gguf
        .get_i32_array("tokenizer.ggml.token_type")
        .ok_or(TokenizerError::Missing("tokenizer.ggml.token_type"))?;
    special_flags(types, count)
}

/// The GPT-2 byte-level alphabet, as a char-to-byte map.
///
/// A byte-level BPE writes each of the 256 bytes as one printable character,
/// so a token's stored spelling is not its bytes. Reversing that is what lets
/// a grammar be matched against the vocabulary
/// (`crate::http::tools` hands the result to `llmcuda-grammar`).
fn byte_of_char() -> std::collections::HashMap<char, u8> {
    let mut direct: Vec<u8> = (b'!'..=b'~')
        .chain(0xA1..=0xAC)
        .chain(0xAE..=0xFF)
        .collect();
    let mut points: Vec<u32> = direct.iter().map(|&byte| u32::from(byte)).collect();
    let mut extra = 0u32;
    for byte in 0u8..=255 {
        if !direct.contains(&byte) {
            direct.push(byte);
            points.push(256 + extra);
            extra += 1;
        }
    }
    direct
        .into_iter()
        .zip(points)
        .filter_map(|(byte, point)| char::from_u32(point).map(|ch| (ch, byte)))
        .collect()
}

/// The byte spelling of every token in the vocabulary, in id order, and the
/// ids that end a turn.
///
/// Constrained decoding matches a byte grammar against candidate tokens, so
/// it needs the bytes each token actually contributes to the output — which
/// for a byte-level BPE is not the token's stored spelling. Special tokens
/// are the exception: they are stored, and emitted, verbatim.
pub fn pieces_from_gguf(path: &Path) -> Result<(Vec<Vec<u8>>, Vec<u32>), TokenizerError> {
    let gguf = GgufFile::open(path)?;
    let tokens = gguf
        .get_string_array("tokenizer.ggml.tokens")
        .ok_or(TokenizerError::Missing("tokenizer.ggml.tokens"))?;
    let special = special_tokens(&gguf, tokens.len())?;
    let map = byte_of_char();
    let mut pieces = Vec::with_capacity(tokens.len());
    let mut eog = Vec::new();
    for key in ["tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id"] {
        if let Some(id) = gguf.get_u32(key) {
            if id as usize >= tokens.len() {
                return Err(TokenizerError::InvalidMetadata(format!(
                    "{key} is outside vocabulary"
                )));
            }
            eog.push(id);
        }
    }
    for (id, token) in tokens.iter().enumerate() {
        if special[id] {
            // `<|im_end|>` ends a turn; `<tool_call>` and `</tool_call>` are
            // markup the grammar itself writes, and reach it as their own
            // bytes like any other piece.
            if (token == "<|im_end|>" || token == "<|endoftext|>" || token == "<|ifm|im_end|>")
                && !eog.contains(&(id as u32))
            {
                eog.push(id as u32);
            }
            pieces.push(token.as_bytes().to_vec());
            continue;
        }
        pieces.push(
            token
                .chars()
                .filter_map(|ch| map.get(&ch).copied())
                .collect(),
        );
    }
    Ok((pieces, eog))
}

/// The model's own `tokenizer.chat_template`, if the file carries one.
///
/// What `--jinja` renders prompts with instead of the hand-written ChatML in
/// `http::chat`. A GGUF without the key cannot serve that mode, which is a
/// startup failure rather than a per-request one.
pub fn chat_template_from_gguf(path: &Path) -> Result<Option<String>, TokenizerError> {
    let gguf = GgufFile::open(path)?;
    let Some(source) = gguf.get_str("tokenizer.chat_template") else {
        return Ok(None);
    };
    let tokens = gguf
        .get_string_array("tokenizer.ggml.tokens")
        .ok_or(TokenizerError::Missing("tokenizer.ggml.tokens"))?;
    // Bind the exact file's special tokens for templates such as K2's which
    // explicitly emit bos_token. Tokenization of rendered chat uses no postprocessor.
    let mut prefix = String::new();
    for (name, key) in [
        ("bos_token", "tokenizer.ggml.bos_token_id"),
        ("eos_token", "tokenizer.ggml.eos_token_id"),
    ] {
        if let Some(id) = gguf.get_u32(key) {
            let token = tokens.get(id as usize).ok_or_else(|| {
                TokenizerError::InvalidMetadata(format!("{key} is outside vocabulary"))
            })?;
            prefix.push_str(&format!(
                "{{% set {name} = {} %}}",
                serde_json::to_string(token).expect("token string serializes")
            ));
        }
    }
    Ok(Some(prefix + source))
}

/// Load the GPT-2 byte-level BPE from a GGUF file, split by its
/// `tokenizer.ggml.pre` (`qwen35`, `qwen4`, `k2-horizon`, `inkling2` or `llama4`).
pub fn from_gguf(path: &Path) -> Result<Tokenizer, TokenizerError> {
    let gguf = GgufFile::open(path)?;
    let tokens = gguf
        .get_string_array("tokenizer.ggml.tokens")
        .ok_or(TokenizerError::Missing("tokenizer.ggml.tokens"))?;
    let special = special_tokens(&gguf, tokens.len())?;
    // The third field: a piece that is itself a token is emitted whole,
    // whatever the merge table would do with it (llama.cpp's
    // `ignore_merges`).
    let (pattern, invert, ignore_merges) = match gguf.get_str("tokenizer.ggml.pre") {
        Some("qwen35") => (QWEN35_PATTERN, true, false),
        // llama.cpp reads `qwen4` as the qwen35 split with `ignore_merges`
        // (`llama_vocab::impl::load`, src/llama-vocab.cpp).
        Some("qwen4") => (QWEN35_PATTERN, true, true),
        Some("k2-horizon") => (K2_PATTERN, false, false),
        Some("inkling2") => (INKLING2_PATTERN, false, true),
        // The same split under the name other `muse-glimmer` converters
        // write; llama.cpp reads it without `ignore_merges`.
        Some("llama4") => (INKLING2_PATTERN, false, false),
        _ => {
            return Err(TokenizerError::InvalidMetadata(
                "unsupported GGUF pre-tokenizer".into(),
            ));
        }
    };
    if gguf.get_str("tokenizer.ggml.model") != Some("gpt2") {
        return Err(TokenizerError::InvalidMetadata(
            "only gpt2 byte BPE is implemented".into(),
        ));
    }
    let merge_strings = gguf
        .get_string_array("tokenizer.ggml.merges")
        .ok_or(TokenizerError::Missing("tokenizer.ggml.merges"))?;

    let vocab: Vocab = tokens
        .iter()
        .enumerate()
        .map(|(id, token)| (token.clone(), id as u32))
        .collect();
    let merges = merge_strings
        .iter()
        .map(|merge| {
            merge
                .split_once(' ')
                .map(|(left, right)| (left.to_owned(), right.to_owned()))
                .ok_or_else(|| TokenizerError::InvalidMerge(merge.clone()))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let bpe = BPE::builder()
        .vocab_and_merges(vocab, merges)
        .ignore_merges(ignore_merges)
        .build()
        .map_err(TokenizerError::Build)?;

    let split = Split::new(
        SplitPattern::Regex(pattern.to_owned()),
        SplitDelimiterBehavior::Isolated,
        invert,
    )
    .map_err(TokenizerError::Build)?;
    let mut tokenizer = Tokenizer::new(bpe);
    tokenizer.with_pre_tokenizer(Some(Sequence::new(vec![
        split.into(),
        ByteLevel::new(false, false, false).into(),
    ])));
    tokenizer.with_decoder(Some(ByteLevelDecoder::new(false, false, false)));

    // Special tokens must remain indivisible when they occur in prompts.
    let special_tokens = tokens
        .iter()
        .enumerate()
        .filter(|(id, _)| special[*id])
        .map(|(_, token)| AddedToken::from(token.clone(), true))
        .collect::<Vec<_>>();
    tokenizer.add_special_tokens(&special_tokens);
    if matches!(
        gguf.get("tokenizer.ggml.add_bos_token"),
        Some(llmcuda_gguf::GgufValue::Bool(true))
    ) {
        let id = gguf
            .get_u32("tokenizer.ggml.bos_token_id")
            .ok_or(TokenizerError::Missing("tokenizer.ggml.bos_token_id"))?;
        let bos = tokens.get(id as usize).ok_or_else(|| {
            TokenizerError::InvalidMetadata("BOS id is outside vocabulary".into())
        })?;
        let processor = tokenizers::processors::template::TemplateProcessing::builder()
            .try_single(format!("{bos} $A"))
            .map_err(|e| TokenizerError::InvalidMetadata(e.to_string()))?
            .special_tokens(vec![(bos.clone(), id)])
            .build()
            .map_err(|e| TokenizerError::InvalidMetadata(e.to_string()))?;
        tokenizer.with_post_processor(Some(processor));
    }
    Ok(tokenizer)
}

#[cfg(test)]
mod tests {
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
                371, 151451, 149879, 153630, 149884, 182416, 13, 149917, 151451, 149879, 151194,
                149884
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
                760, 6511, 314, 6124, 369, 25358, 13, 561, 6511, 314, 9338, 369, 11751, 13, 561,
                6511, 314, 14898, 369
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
                248045, 846, 198, 9419, 11, 288, 9137, 497, 0, 220, 16, 17, 18, 19, 20, 1459, 914,
                220, 2842, 2218, 547, 30, 198, 38763, 1822, 363, 313, 13356, 16715, 5834, 4876,
                333, 248046, 198, 248045, 74455, 198, 248068
            ]
        );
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
        use llmcuda_grammar::{ToolConstraint, ToolGrammar, ToolSpec, Vocab};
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
        let grammar =
            Arc::new(ToolGrammar::new(&[tool], true, Arc::clone(&vocab)).expect("compiles"));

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
        let source = include_str!("tokenizer.rs");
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
}
