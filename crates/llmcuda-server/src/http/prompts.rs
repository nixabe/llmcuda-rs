//! Rendered prompts to token ids, each message's text once.
//!
//! A conversation comes back whole with every turn, and all but its end was
//! tokenized for the turn before. Tokenizing runs at some 1.4 MB/s a message
//! (each has a thread, the parts of one do not), so a
//! question about a document of a million tokens waited 2.4 s to have the
//! document tokenized again, and a few milliseconds for the model.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError};

use tokenizers::{Error, Tokenizer};

use crate::tokenizer::{encode_pieces, pieces};

/// The most bytes of text and ids kept: some eight prompts of a million
/// tokens, or a few thousand messages.
const KEPT_BYTES: usize = 64 << 20;

/// The tokenizer of the served model, and what it made of the pieces of the
/// prompts it saw last.
pub(super) struct Prompts {
    tokenizer: Arc<Tokenizer>,
    known: Mutex<Known>,
}

/// Pieces and their ids. A piece is looked up by the whole of its text, not
/// by a hash of it alone.
#[derive(Default)]
struct Known {
    pieces: HashMap<Box<str>, Piece>,
    bytes: usize,
    /// Prompts seen, which is what a piece's age is counted in.
    turn: u64,
}

struct Piece {
    ids: Arc<[u32]>,
    used: u64,
}

impl Prompts {
    pub(super) fn new(tokenizer: Arc<Tokenizer>) -> Self {
        Self {
            tokenizer,
            known: Mutex::default(),
        }
    }

    /// The token ids of a rendered prompt. The same piece has the same ids in
    /// every prompt, so those of a piece kept are as good as new ones.
    pub(super) fn encode(&self, prompt: &str) -> Result<Vec<u32>, Error> {
        let pieces = pieces(&self.tokenizer, prompt);
        let mut ids = self.lock().find(&pieces);
        let missing = |ids: &[Option<Arc<[u32]>>]| -> Vec<usize> {
            (0..ids.len()).filter(|&i| ids[i].is_none()).collect()
        };
        let new = missing(&ids);
        if !new.is_empty() {
            // Not under the lock: another request's prompt need not wait.
            let text = new.iter().map(|&i| pieces[i]).collect();
            for (&i, encoded) in new.iter().zip(encode_pieces(&self.tokenizer, text)?) {
                ids[i] = Some(encoded.get_ids().into());
            }
            let mut known = self.lock();
            for &i in &new {
                let made = ids[i].as_ref().expect("made above");
                known.keep(pieces[i], made, KEPT_BYTES);
            }
        }
        let ids: Vec<&[u32]> = ids.iter().flatten().map(|ids| &ids[..]).collect();
        Ok(ids.concat())
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Known> {
        // Whatever a panic left half done, a piece's ids are right or absent.
        self.known.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl Known {
    /// The ids of those of `pieces` that are kept, for one more prompt.
    fn find(&mut self, pieces: &[&str]) -> Vec<Option<Arc<[u32]>>> {
        self.turn += 1;
        let ids = pieces.iter().map(|&text| {
            let piece = self.pieces.get_mut(text)?;
            piece.used = self.turn;
            Some(piece.ids.clone())
        });
        ids.collect()
    }

    /// Keep a piece's ids. If that makes more than `most` bytes, let go of
    /// those longest unused, an eighth of all at least, so that a full store
    /// does not look for its oldest at every piece.
    fn keep(&mut self, text: &str, ids: &Arc<[u32]>, most: usize) {
        let bytes = Self::bytes(text, ids);
        if bytes > most || self.pieces.contains_key(text) {
            return;
        }
        if self.bytes + bytes > most {
            self.forget((self.bytes + bytes - most).max(most / 8));
        }
        self.bytes += bytes;
        let (ids, used) = (ids.clone(), self.turn);
        self.pieces.insert(text.into(), Piece { ids, used });
    }

    /// Let go of at least `bytes`, the longest unused first and those of one
    /// prompt together.
    fn forget(&mut self, bytes: usize) {
        let sizes = self.pieces.iter();
        let mut sizes: Vec<(u64, usize)> = sizes
            .map(|(text, piece)| (piece.used, Self::bytes(text, &piece.ids)))
            .collect();
        sizes.sort_unstable();
        let mut gone = 0;
        let last = sizes.iter().find(|(_, size)| {
            gone += size;
            gone >= bytes
        });
        let last = last.map_or(self.turn, |&(used, _)| used);
        let kept = &mut self.bytes;
        self.pieces.retain(|text, piece| {
            let keep = piece.used > last;
            if !keep {
                *kept -= Self::bytes(text, &piece.ids);
            }
            keep
        });
    }

    fn bytes(text: &str, ids: &[u32]) -> usize {
        text.len() + size_of_val(ids)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizer::encode_prompt;
    use crate::tokenizer::prompt_tests::of_bytes;

    fn prompts() -> Prompts {
        let special = ["<|a|>", "<|b|>"].map(str::to_owned);
        Prompts::new(Arc::new(of_bytes("qwen35", &special).0))
    }

    fn message(role: &str, word: &str, bytes: usize) -> String {
        format!("<|{role}|>{}", word.repeat(bytes / word.len()))
    }

    #[test]
    fn a_conversation_has_the_same_ids_at_every_turn() {
        let prompts = prompts();
        let mut text = String::new();
        for turn in 0..12 {
            // Short messages share a piece, long ones are more than one.
            let bytes = [40, 700, 5000, 90_000][turn % 4];
            text += &message("a", &format!("question {turn} "), bytes);
            text += &message("b", &format!("answer {turn}, "), bytes / 2);
            let whole = encode_prompt(&prompts.tokenizer, &text).unwrap();
            assert_eq!(prompts.encode(&text).unwrap(), whole, "turn {turn}");
            assert_eq!(prompts.encode(&text).unwrap(), whole, "again {turn}");
        }
        // A turn that was changed is another text.
        let changed = text.replacen("question 2", "question X", 1);
        assert_eq!(
            prompts.encode(&changed).unwrap(),
            encode_prompt(&prompts.tokenizer, &changed).unwrap()
        );
        assert!(prompts.encode("").unwrap().is_empty());
    }

    #[test]
    fn what_was_encoded_once_is_not_encoded_again() {
        let prompts = prompts();
        let first = message("a", "some words ", 20_000) + &message("b", "more words ", 20_000);
        prompts.encode(&first).unwrap();
        let had = prompts.lock().pieces.len();
        let next = first.clone() + &message("a", "a new one ", 3_000);
        let cut = pieces(&prompts.tokenizer, &next);
        let found = prompts.lock().find(&cut);
        assert!(found[..had].iter().all(Option::is_some));
        assert_eq!(found.iter().filter(|ids| ids.is_none()).count(), 1);
    }

    #[test]
    fn the_longest_unused_go_first_and_no_more_is_kept_than_allowed() {
        let mut known = Known::default();
        let ids: Arc<[u32]> = Arc::new([1; 5]);
        let text = |i: usize| format!("{i:080}");
        // A hundred bytes each, a thousand in all.
        for i in 0..10 {
            known.find(&[]);
            known.keep(&text(i), &ids, 1000);
        }
        assert_eq!((known.pieces.len(), known.bytes), (10, 1000));
        assert!(known.find(&[&text(0)])[0].is_some());
        known.keep(&text(10), &ids, 1000);
        assert!(known.bytes <= 1000);
        let kept: Vec<usize> = (0..11)
            .filter(|&i| known.pieces.contains_key(&*text(i)))
            .collect();
        assert_eq!(kept, [0, 3, 4, 5, 6, 7, 8, 9, 10]);
        // One too large for the store leaves it as it was.
        known.keep(&"x".repeat(2000), &ids, 1000);
        assert_eq!(known.pieces.len(), kept.len());
        let counted: usize = known
            .pieces
            .iter()
            .map(|(text, piece)| Known::bytes(text, &piece.ids))
            .sum();
        assert_eq!(counted, known.bytes);
    }
}
