//! Grammar-constrained tool calling.
//!
//! When a request offers tools, llama.cpp does not merely parse whatever the
//! model produced — it constrains what the model may produce. Its server
//! attaches a lazy GBNF grammar to every `/v1/chat/completions` request that
//! carries `tools` (`tools/server/server-common.cpp`, `grammar_type =
//! "tool_calls"`), built by the initializer its template dispatches to
//! (`common/chat.cpp`). Until a trigger appears the model writes freely; from
//! the trigger to the end of the call every byte is checked against the
//! tools the caller actually offered.
//!
//! Which initializer that is comes from the *template*, never from the model
//! name: one holding `<tool_call>`, `<function=` and `<parameter=` takes the
//! XML-parameter path, and Qwen3.6-35B-A3B's template holds all three. Its
//! `<think>` block is handled on the same path — llama.cpp reads reasoning
//! support off the template too, and ends the reasoning span at `</think>`
//! or `<tool_call>`, which is what the server's `generate` does here.
//!
//! Without it the model is free to invent, and does: a parameter named
//! `file_path` where the schema says `filePath`, a tool that was never
//! offered, a `</function>` before a required parameter has been written, a
//! missing `</tool_call>` that turns the whole call back into prose. Each of
//! those reaches the client as a broken call or as no call at all.
//!
//! The pieces:
//!
//! - [`CallSyntax`] is the markup the calls are written in, one of the two
//!   this crate knows. The text above is about Qwen's.
//! - [`ToolSpec`] reads the offered schemas — which parameters exist, which
//!   are required, and which are written as raw text.
//! - [`Machine`] compiles them into the byte-level grammar and runs it.
//! - [`Vocab`] holds the token pieces and turns a grammar position into a
//!   logit mask.
//! - [`ToolConstraint`] is what a sequence carries: idle until a trigger
//!   appears in the output, masking every step after that.
//!
//! # Where this stops short of llama.cpp
//!
//! A parameter whose schema is an object or an array is constrained to its
//! surrounding markup but not inside its own value; llama.cpp runs the
//! parameter's full schema through `json_schema_to_grammar` and constrains
//! the value too. Scalars — strings, enums, booleans, numbers, `null` — are
//! constrained here as they are there. See [`spec::ValueSpec`]. Where the
//! arguments are one JSON object ([`CallSyntax::Json`]) such a value is held
//! to be an object or an array of valid JSON, and no closer.

mod machine;
mod spec;
mod syntax;
mod vocab;

pub use machine::Machine;
pub use spec::{JsonSpec, ParamSpec, ToolSpec, ValueSpec, only_strings};
pub use syntax::{ArgTags, CallSyntax, Tag};
pub use vocab::Vocab;

use std::sync::Arc;

use machine::{Cursor, StepScratch};
use vocab::MaskScratch;

/// The tool-call grammar for one request, and the vocabulary to mask it
/// against.
///
/// Compiled once per request and shared by the sequence that carries it; the
/// vocabulary is built once at startup and shared by every request.
#[derive(Debug)]
pub struct ToolGrammar {
    machine: Machine,
    vocab: Arc<Vocab>,
}

impl ToolGrammar {
    /// Compile the grammar for `tools`, called in the markup of `syntax`.
    /// `parallel` admits more than one call in a turn, llama.cpp's
    /// `parallel_tool_calls`.
    ///
    /// Returns `None` when there is nothing to constrain — no tools, so no
    /// call the model could get wrong.
    pub fn new(
        syntax: &CallSyntax,
        tools: &[ToolSpec],
        parallel: bool,
        vocab: Arc<Vocab>,
    ) -> Option<Self> {
        if tools.is_empty() {
            return None;
        }
        Some(Self {
            machine: Machine::compile(syntax, tools, parallel),
            vocab,
        })
    }
}

/// One sequence's position in its request's tool-call grammar.
///
/// Idle — and free — until one of the grammar's triggers appears in the
/// output. From there every step is masked, until the call ends and the
/// model stops.
#[derive(Debug)]
pub struct ToolConstraint {
    grammar: Arc<ToolGrammar>,
    /// What must appear in the output before a trigger counts.
    after: Option<Vec<u8>>,
    /// The tail of the output, long enough to hold the longest trigger, or
    /// `after`.
    tail: Vec<u8>,
    cursors: Vec<Cursor>,
    armed: bool,
    /// Set when a byte the machine could not take slipped through anyway,
    /// which can only happen if a token was chosen without consulting the
    /// mask. The constraint stands down rather than deadlocking the request.
    broken: bool,
    step: StepScratch,
    mask: MaskScratch,
    /// The emitted token's bytes, reused so [`Self::observe`] allocates
    /// nothing.
    piece: Vec<u8>,
    longest_trigger: usize,
}

impl ToolConstraint {
    pub fn new(grammar: Arc<ToolGrammar>) -> Self {
        let longest_trigger = grammar
            .machine
            .triggers()
            .iter()
            .map(Vec::len)
            .max()
            .unwrap_or(0);
        Self {
            grammar,
            after: None,
            tail: Vec::with_capacity(longest_trigger),
            cursors: Vec::new(),
            armed: false,
            broken: false,
            step: StepScratch::default(),
            mask: MaskScratch::default(),
            piece: Vec::new(),
            longest_trigger,
        }
    }

    /// Look for a trigger only once `text` has appeared: the end of the
    /// model's reasoning, for a format whose reasoning a call does not end.
    /// llama.cpp keeps a lazy grammar out of the reasoning the same way
    /// (`common/sampling.cpp`, `grammar_should_apply`).
    #[must_use]
    pub fn after(mut self, text: &str) -> Self {
        self.after = Some(text.as_bytes().to_vec());
        self
    }

    /// Whether the grammar is currently constraining output, and so whether
    /// this step needs its logits on the host at all.
    pub fn is_masking(&self) -> bool {
        self.armed && !self.broken
    }

    /// How many tokens the mask covers, which is the vocabulary width the
    /// logits row must have.
    pub fn vocab_len(&self) -> usize {
        self.grammar.vocab.len()
    }

    /// Exclude every token the grammar cannot take next.
    ///
    /// A no-op while the constraint is idle. Callers should gate on
    /// [`Self::is_masking`] rather than pay for the logits read-back.
    pub fn mask(&mut self, logits: &mut [f32]) {
        if !self.is_masking() {
            return;
        }
        self.grammar
            .vocab
            .mask(&self.grammar.machine, &self.cursors, &mut self.mask, logits);
    }

    /// Feed back the bytes of the token that was actually emitted.
    ///
    /// Before the constraint is armed this watches for a trigger; after it,
    /// this is what advances the grammar. The trigger's own bytes are
    /// replayed into the machine, exactly as llama.cpp applies the matched
    /// trigger word to a lazy grammar before constraining the next token.
    pub fn observe(&mut self, token: i32) {
        if token < 0 {
            return;
        }
        // The piece is looked up rather than passed in: the decode loop
        // holds token ids and no tokenizer, and the vocabulary is right
        // here. Through a buffer the constraint owns, so a step on the
        // decode path allocates nothing.
        let mut piece = std::mem::take(&mut self.piece);
        piece.clear();
        piece.extend_from_slice(self.grammar.vocab.piece(token as usize));
        self.observe_bytes(&piece);
        self.piece = piece;
    }

    fn observe_bytes(&mut self, piece: &[u8]) {
        if self.broken {
            return;
        }
        if self.armed {
            for &byte in piece {
                if !self
                    .grammar
                    .machine
                    .step(&mut self.cursors, byte, &mut self.step)
                {
                    self.broken = true;
                    return;
                }
            }
            return;
        }
        // Idle: keep just enough of the tail that a trigger split across
        // tokens is still seen whole.
        self.tail.extend_from_slice(piece);
        if let Some(after) = &self.after {
            let Some(at) = find(&self.tail, after) else {
                self.keep(after.len() - 1);
                return;
            };
            self.tail.drain(..at + after.len());
            self.after = None;
        }
        if let Some(at) = self.trigger_at() {
            let matched = self.tail[at..].to_vec();
            self.cursors = self.grammar.machine.start(&mut self.step);
            self.armed = true;
            self.tail.clear();
            self.observe_bytes(&matched);
            return;
        }
        self.keep(self.longest_trigger.saturating_sub(1));
    }

    /// Drop all of the tail but its last `bytes`.
    fn keep(&mut self, bytes: usize) {
        self.tail.drain(..self.tail.len().saturating_sub(bytes));
    }

    /// Where in the tail the earliest trigger starts.
    fn trigger_at(&self) -> Option<usize> {
        self.grammar
            .machine
            .triggers()
            .iter()
            .filter_map(|trigger| find(&self.tail, trigger))
            .min()
    }
}

fn find(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || haystack.len() < needle.len() {
        return None;
    }
    (0..=haystack.len() - needle.len()).find(|&at| &haystack[at..at + needle.len()] == needle)
}

#[cfg(test)]
mod tests;
