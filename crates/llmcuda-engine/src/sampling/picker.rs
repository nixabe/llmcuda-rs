//! How a sequence picks its tokens, and what became of them: the part of
//! serving a sequence that no model does differently.

use llmcuda_gguf::GgufFile;
use llmcuda_grammar::ToolConstraint;
use llmcuda_sched::request::RequestId;
use smallvec::SmallVec;

use super::{Sampler, SamplingParams};

/// The most likely token in a logits row.
///
/// The device kernel's verdict for an unconstrained sequence; this is the
/// host copy, for a row the grammar has just masked. Non-finite logits lose
/// to everything, which is exactly how a masked-out token should behave.
pub(crate) fn argmax(logits: &[f32]) -> i32 {
    let mut best = 0usize;
    let mut best_logit = f32::NEG_INFINITY;
    for (index, &logit) in logits.iter().enumerate() {
        if logit > best_logit {
            best_logit = logit;
            best = index;
        }
    }
    best as i32
}

/// One sequence's sampler and grammar, either of which it may lack.
pub struct TokenPicker {
    sampler: Option<Sampler>,
    constraint: Option<Box<ToolConstraint>>,
}

impl TokenPicker {
    /// Of a sequence that has written nothing yet.
    pub fn new(sampling: SamplingParams, constraint: Option<Box<ToolConstraint>>) -> Self {
        Self {
            sampler: (!sampling.is_greedy()).then(|| Sampler::new(sampling)),
            constraint,
        }
    }

    /// Whether this sequence takes the likeliest token of the unmasked row,
    /// which a device can choose without the row crossing to the host.
    pub(crate) fn greedy(&self) -> bool {
        self.sampler.is_none() && self.constraint.is_none()
    }

    /// Whether this sequence draws its tokens at random.
    pub(crate) fn samples(&self) -> bool {
        self.sampler.is_some()
    }

    /// Advance the grammar over a token emitted without a pick.
    pub(crate) fn observe(&mut self, token: i32) {
        if let Some(constraint) = self.constraint.as_mut() {
            constraint.observe(token);
        }
    }

    /// Pick a token from a row of logits, the grammar applied first, and
    /// advance the grammar over it.
    pub fn pick(&mut self, logits: &mut [f32], scratch: &mut Vec<(f32, u32)>) -> i32 {
        if let Some(constraint) = self.constraint.as_mut() {
            constraint.mask(logits);
        }
        let token = match self.sampler.as_mut() {
            Some(sampler) => sampler.sample(logits, scratch),
            None => argmax(logits),
        };
        self.observe(token);
        token
    }
}

/// Tokens a step generated, by request.
pub(crate) type Generated = SmallVec<[(RequestId, i32); 16]>;
/// Requests a step ended with an end-of-sequence token.
pub(crate) type Stopped = SmallVec<[RequestId; 3]>;

/// How far a sequence's output has come.
pub(crate) struct Output {
    /// The token the next decode step consumes: the last one emitted.
    next_token: Option<i32>,
    emitted: u32,
    max: u32,
}

impl Output {
    /// Nothing yet, of at most `max` tokens.
    pub(crate) fn new(max: u32) -> Self {
        Self {
            next_token: None,
            emitted: 0,
            max,
        }
    }

    /// The token the next decode step consumes, or `None` for a request that
    /// has finished, or not started.
    pub(crate) fn next_token(&self) -> Option<i32> {
        self.next_token.filter(|_| !self.finished())
    }

    /// Whether no more tokens are wanted.
    pub(crate) fn finished(&self) -> bool {
        self.emitted >= self.max
    }

    /// Whether any token is wanted at all.
    pub(crate) fn wanted(&self) -> bool {
        self.max > 0
    }

    /// Tokens still wanted.
    pub(crate) fn left(&self) -> usize {
        self.max.saturating_sub(self.emitted) as usize
    }

    /// Record a chosen token: one of `ends` ends the request and is not
    /// emitted; anything else is, and feeds the next step.
    pub(crate) fn emit(
        &mut self,
        ends: &[i32],
        id: RequestId,
        token: i32,
        generated: &mut Generated,
        stopped: &mut Stopped,
    ) {
        if ends.contains(&token) {
            self.emitted = self.max;
            self.next_token = None;
            stopped.push(id);
        } else {
            generated.push((id, token));
            self.emitted += 1;
            self.next_token = Some(token);
        }
    }
}

/// The tokens that end a sequence, as the model file names them: its end of
/// sequence and its end of turn. None when `stop` is false.
pub(crate) fn end_tokens(file: &GgufFile, stop: bool) -> SmallVec<[i32; 2]> {
    let mut ends: SmallVec<[i32; 2]> = SmallVec::new();
    if stop {
        for key in ["tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id"] {
            if let Some(token) = file.get_u32(key)
                && !ends.contains(&(token as i32))
            {
                ends.push(token as i32);
            }
        }
    }
    ends
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_output_ends_at_its_length_or_at_an_end_token() {
        let (id, ends) = (RequestId(7), [2]);
        let (mut generated, mut stopped) = (Generated::new(), Stopped::new());
        let mut output = Output::new(3);
        assert_eq!((output.next_token(), output.left()), (None, 3));
        output.emit(&ends, id, 11, &mut generated, &mut stopped);
        assert_eq!((output.next_token(), output.left()), (Some(11), 2));
        output.emit(&ends, id, 2, &mut generated, &mut stopped);
        assert!(output.finished() && output.next_token().is_none());
        assert_eq!((&generated[..], &stopped[..]), (&[(id, 11)][..], &[id][..]));

        let mut output = Output::new(1);
        output.emit(&ends, id, 5, &mut generated, &mut stopped);
        assert!(output.finished() && output.next_token().is_none());
        assert_eq!(stopped.len(), 1, "its length ended it, not a token");
        assert!(!Output::new(0).wanted());
    }

    #[test]
    fn an_unconstrained_greedy_pick_is_the_argmax_and_masked_rows_lose() {
        let mut picker = TokenPicker::new(SamplingParams::GREEDY, None);
        assert!(picker.greedy());
        let mut row = [0.5, f32::NEG_INFINITY, 2.0, f32::NAN, 1.0];
        assert_eq!(picker.pick(&mut row, &mut Vec::new()), 2);
    }
}
