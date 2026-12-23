//! Token pieces into text, and where text has to stop.

use std::sync::Arc;

use tokenizers::Tokenizer;

/// Turns a token stream into a text stream, one token at a time.
///
/// A byte-level BPE token is not a string: a multi-byte character can span
/// two tokens, and decoding each token alone yields replacement characters at
/// the seam. So each step decodes a short window ending at the new token and
/// emits only what that window added, which is the standard incremental
/// scheme. The window bounds the work, so the cost per token does not grow
/// with the length of the response.
pub(super) struct Detokenizer {
    pub(super) tokenizer: Arc<Tokenizer>,
    pub(super) tokens: Vec<u32>,
    prefix_offset: usize,
    read_offset: usize,
}

impl Detokenizer {
    pub(super) fn new(tokenizer: Arc<Tokenizer>, capacity: usize) -> Self {
        Self {
            tokenizer,
            tokens: Vec::with_capacity(capacity),
            prefix_offset: 0,
            read_offset: 0,
        }
    }

    fn decode(&self, range: std::ops::Range<usize>) -> String {
        self.tokenizer
            .decode(&self.tokens[range], false)
            .unwrap_or_default()
    }

    pub(super) fn push(&mut self, token: u32) -> String {
        self.tokens.push(token);
        let prefix = self.decode(self.prefix_offset..self.read_offset);
        let whole = self.decode(self.prefix_offset..self.tokens.len());
        // A trailing replacement character means the window ends mid-character
        // and the next token will complete it; hold everything back until it
        // does.
        if whole.len() <= prefix.len() || whole.ends_with('\u{fffd}') {
            return String::new();
        }
        let delta = whole
            .strip_prefix(prefix.as_str())
            .map_or(whole.clone(), str::to_owned);
        self.prefix_offset = self.read_offset;
        self.read_offset = self.tokens.len();
        delta
    }
}

/// The longest suffix of `text` that is a proper prefix of some stop
/// sequence, and so cannot be emitted yet without risking a stop sequence
/// being split across two chunks.
pub(super) fn held_back_len(text: &str, stop: &[impl AsRef<str>]) -> usize {
    let mut held = 0;
    for sequence in stop {
        let sequence = sequence.as_ref();
        for (end, _) in sequence.char_indices().skip(1) {
            if text.len() >= end && text.is_char_boundary(text.len() - end) {
                let candidate = &text[text.len() - end..];
                if candidate == &sequence[..end] {
                    held = held.max(end);
                }
            }
        }
    }
    held
}

/// Where the earliest stop sequence begins in `text`, and which one it was.
pub(super) fn earliest_stop<'a>(text: &str, stop: &'a [String]) -> Option<(usize, &'a str)> {
    stop.iter()
        .filter_map(|sequence| {
            text.find(sequence.as_str())
                .map(|at| (at, sequence.as_str()))
        })
        .min_by_key(|&(at, _)| at)
}
