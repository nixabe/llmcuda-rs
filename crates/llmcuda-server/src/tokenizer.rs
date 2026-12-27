//! Byte BPE tokenizer construction from the vocabulary embedded in GGUF.

use std::path::Path;

use llmcuda_gguf::GgufFile;
use tokenizers::decoders::byte_level::ByteLevel as ByteLevelDecoder;
use tokenizers::models::bpe::{BPE, Vocab};
use tokenizers::pre_tokenizers::byte_level::ByteLevel;
use tokenizers::pre_tokenizers::sequence::Sequence;
use tokenizers::pre_tokenizers::split::{Split, SplitPattern};
use tokenizers::{
    AddedToken, Encoding, OffsetReferential, OffsetType, SplitDelimiterBehavior, Tokenizer,
};

const QWEN35_PATTERN: &str = r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

// IFM tokenizer.json: triple-digit number chunks and joiner-aware words.
const K2_PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?(?:\p{L}|\p{M}|\x{200C}|\x{200D})+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

// `inkling2`: the o200k split from the publisher's tokenizer.json, which
// llama.cpp's LLAMA_VOCAB_PRE_TYPE_GPT4O quotes before its own rewrite of it
// (src/llama-vocab.cpp). Case-aware words with an optional contraction,
// numbers in chunks of three, and a slash allowed after punctuation.
const INKLING2_PATTERN: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

// `hy_v4`: the publisher's tokenizer.json, which is llama.cpp's
// LLAMA_VOCAB_PRE_TYPE_HY_V4 (`llama_vocab_get_bpe_pre`, src/llama-vocab.cpp,
// `num3`, `cjk_run`, `deepseek3`). Theirs are three splits, each applied to
// every piece of the one before: numbers, then runs of kana and ideographs,
// then words, signs and whitespace. This is the three as one, which takes
// less time. No match crosses the edge of a number or of such a run, so
// what the last split says of a character is said twice, for those outside
// the runs and those in them, and whitespace before an edge is whitespace
// at the end of a text. `tokenizer/hy_v4_tests.rs` holds it to the three.
const HY_V4_PATTERN: &str = concat!(
    r##"[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+"##,
    r"|[^\r\n\p{L}\p{P}\p{S}\p{N}\x{3040}-\x{30FF}]?[\p{L}\p{M}&&[^\x{3040}-\x{30FF}\x{4E00}-\x{9FA5}]]+",
    r"|[\x{3040}-\x{30FF}&&[^\p{L}\p{P}\p{S}]]?[\p{L}\p{M}&&[\x{3040}-\x{30FF}\x{4E00}-\x{9FA5}]]+",
    r"|[\p{P}\p{S}&&[\x{3040}-\x{30FF}]]+",
    // The kana block's unassigned places, which no split matches: a piece
    // that ends where the next match begins.
    r"|[\x{3040}\x{3097}\x{3098}]+(?![\p{L}\p{M}&&[\x{3040}-\x{30FF}\x{4E00}-\x{9FA5}]])",
    r"|\p{N}{1,3}",
    r"| ?[\p{P}\p{S}&&[^\x{3040}-\x{30FF}]]+[\r\n]*",
    r"|\s*[\r\n]+",
    r"|\s+(?![^\s\p{N}\x{3040}-\x{30FF}\x{4E00}-\x{9FA5}])",
    r"|\s+",
);

// `tekken-num3`: Mistral's tekken.json split, as llama.cpp's
// LLAMA_VOCAB_PRE_TYPE_TEKKEN_NUM3 reads it (src/llama-vocab.cpp). The words
// of `inkling2` without a contraction, and numbers in groups of three counted
// from the right: 1234567 is 1, 234, 567.
const TEKKEN_NUM3_PATTERN: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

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
    let source = gguf.get_str("tokenizer.chat_template");
    source
        .map(|source| naming_its_tokens(&gguf, source))
        .transpose()
}

/// The chat template `source` for the model at `path`, in the place of its
/// own.
pub fn chat_template_for(path: &Path, source: &str) -> Result<String, TokenizerError> {
    naming_its_tokens(&GgufFile::open(path)?, source)
}

/// `source`, with `bos_token` and `eos_token` bound to the file's.
fn naming_its_tokens(gguf: &GgufFile, source: &str) -> Result<String, TokenizerError> {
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
    Ok(prefix + source)
}

/// Load the GPT-2 byte-level BPE from a GGUF file, split by its
/// `tokenizer.ggml.pre` (`qwen35`, `qwen4`, `k2-horizon`, `inkling2`, `llama4`,
/// `hy_v4` or `tekken-num3`).
pub fn from_gguf(path: &Path) -> Result<Tokenizer, TokenizerError> {
    from_metadata(&GgufFile::open(path)?)
}

fn from_metadata(gguf: &GgufFile) -> Result<Tokenizer, TokenizerError> {
    let tokens = gguf
        .get_string_array("tokenizer.ggml.tokens")
        .ok_or(TokenizerError::Missing("tokenizer.ggml.tokens"))?;
    let special = special_tokens(gguf, tokens.len())?;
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
        Some("hy_v4") => (HY_V4_PATTERN, false, false),
        Some("tekken-num3") => (TEKKEN_NUM3_PATTERN, false, true),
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

/// The least text [`pieces`] makes a piece of. On 16 threads and prompts up to
/// 64 KB, pieces of half or twice this came within a millisecond of it, those
/// of twice mostly the slower. A prompt with less than two of them is encoded
/// whole: that takes under a millisecond.
const PIECE_BYTES: usize = 1024;

/// How much text [`cut`] looks for special tokens in at a time. The search
/// allocates 16 bytes for each of text, and over a megabyte at once it took
/// about three times as long as in blocks of this size.
const SCAN_BYTES: usize = 16 * 1024;

/// A rendered prompt in pieces whose token ids ([`encode_pieces`]), one after
/// another, are those of `encode(prompt, false)`.
///
/// Encoding cuts the text at its special tokens before anything else and
/// treats what is between them separately, so a prompt cut at the same places
/// gives the same ids. Text without a special token is one piece however long
/// it is: a cut at a space or a newline could part what a token spans. Prompts
/// that begin alike are cut alike as far as they do, but for the last piece.
pub fn pieces<'a>(tokenizer: &Tokenizer, prompt: &'a str) -> Vec<&'a str> {
    if prompt.len() < 2 * PIECE_BYTES {
        vec![prompt]
    } else {
        cut(tokenizer, prompt, PIECE_BYTES, SCAN_BYTES)
    }
}

/// Each piece's encoding by itself, several in parallel.
///
/// The threads are rayon's, through the `tokenizers` crate. With
/// `TOKENIZERS_PARALLELISM=false` in the environment that crate starts none,
/// and the pieces are encoded one after another on the caller's.
pub fn encode_pieces(
    tokenizer: &Tokenizer,
    pieces: Vec<&str>,
) -> Result<Vec<Encoding>, tokenizers::Error> {
    // The `fast` calls leave out the offsets, which nothing here reads.
    if let [whole] = pieces[..] {
        return Ok(vec![tokenizer.encode_fast(whole, false)?]);
    }
    tokenizer.encode_batch_fast(pieces, false)
}

/// The token ids of a rendered prompt.
#[cfg(test)]
pub fn encode_prompt(tokenizer: &Tokenizer, prompt: &str) -> Result<Vec<u32>, tokenizers::Error> {
    let encodings = encode_pieces(tokenizer, pieces(tokenizer, prompt))?;
    let ids: Vec<&[u32]> = encodings.iter().map(Encoding::get_ids).collect();
    Ok(ids.concat())
}

/// `prompt` in pieces of at least `piece` bytes, but for the last, each after
/// the first beginning with a special token that encoding all of `prompt`
/// would find there.
///
/// It is the tokenizer's own search that finds them, so which of two
/// overlapping tokens counts is not decided again here: from the left, the
/// earliest, and of those the longest. That search has no memory but where the
/// last match ended. Resuming it there, or where no match has begun, gives
/// the matches of one search over the whole, and so does cutting there. It
/// would not for a token with `single_word` or a strip flag, which look at the
/// text around them; [`from_gguf`] makes none.
fn cut<'a>(tokenizer: &Tokenizer, prompt: &'a str, piece: usize, scan: usize) -> Vec<&'a str> {
    let special = tokenizer.get_added_vocabulary();
    let longest = special.get_vocab().keys().map(String::len).max();
    // The first place from `at` on where the text may be sliced.
    let boundary = |at: usize| {
        (at..prompt.len())
            .find(|&at| prompt.is_char_boundary(at))
            .unwrap_or(prompt.len())
    };
    let mut pieces = Vec::new();
    let (mut start, mut at) = (0, 0);
    while at < prompt.len() {
        // A block settles the tokens that begin before `settled`, and reads on
        // far enough to hold the longest of them whole.
        let settled = boundary(at + scan);
        let end = boundary(settled + longest.unwrap_or(0));
        let block = special.extract_and_normalize(tokenizer.get_normalizer(), &prompt[at..end]);
        let mut next = settled;
        for (_, (from, to), token) in
            block.get_splits(OffsetReferential::Original, OffsetType::Byte)
        {
            let (from, to) = (at + from, at + to);
            if from >= settled {
                break;
            }
            if token.is_none() {
                continue;
            }
            if from - start >= piece {
                pieces.push(&prompt[start..from]);
                start = from;
            }
            next = next.max(to);
        }
        at = next;
    }
    pieces.push(&prompt[start..]);
    pieces
}

#[cfg(test)]
#[path = "tokenizer/tests.rs"]
mod tests;

#[cfg(test)]
#[path = "tokenizer/prompt_tests.rs"]
pub(crate) mod prompt_tests;

#[cfg(test)]
#[path = "tokenizer/hy_v4_tests.rs"]
mod hy_v4_tests;
