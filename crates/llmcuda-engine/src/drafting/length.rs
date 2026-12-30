//! How long a draft is, and how many of its tokens are worth verifying.
//!
//! A row more in a pass costs a sixth of a pass or so, for it reads experts
//! that the others do not, so a draft is not worth verifying whole by
//! itself. The drafter says of each token how likely the model is to agree,
//! given it did so far. The product of the first `n` of those is the chance
//! that the `n`th is kept, and so what its row is expected to yield. A row
//! pays while that is more than what the same time yields spent on whole
//! steps: the rate the text is running at.
//!
//! Drafting costs too, whether or not the tokens are verified, and what a
//! draft was worth says much of the next: a text goes easily for a while and
//! then does not. So the next is one longer than was worth verifying of the
//! last. Whatever passes cost, that is as good as the best fixed length.
//!
//! And the drafter can be wrong about itself for a whole text, a list of
//! random words or one drawn at a high temperature: sure of tokens of which
//! one in twenty is kept. Its first token can be judged at every step, for a
//! step says what the model chose there whether or not it was verified. So
//! what it says counts for as much as its first tokens were worth in this
//! text, and where drafts keep costing more than they bring it is asked only
//! now and then.
//!
//! What passes and drafts cost is taken from the server's own steps, since
//! it is the machine's and grows with the sequence.

use smallvec::SmallVec;

/// What is known of a model and its drafter before a step has been timed.
#[derive(Debug, Clone, Copy)]
pub struct Prior {
    /// Milliseconds of a pass by its rows from one on, each row's choice on
    /// the host.
    pub passes: &'static [f32],
    /// Milliseconds of a draft by its tokens from one on. The longest has a
    /// pass that verifies it, a row wider.
    pub drafts: &'static [f32],
    /// The chance that the model agrees with a token: its logit is this much
    /// of the logit of what the drafter says, and that much more.
    pub slope: f32,
    pub shift: f32,
}

impl Prior {
    fn agrees(&self, said: f32) -> f32 {
        /// Past this a drafter's logits say no more.
        const MOST: f32 = 5.0;
        let logit = (said / (1.0 - said)).ln().clamp(-MOST, MOST);
        1.0 / (1.0 + (-(self.slope * logit + self.shift)).exp())
    }
}

/// Milliseconds by a count from one on: a shape, and how the last ones
/// compare with it.
///
/// Counts are not all seen, and what one costs changes with the sequence's
/// length for all of them alike. So a time moves the scale of all, and its
/// own count's place in the shape more slowly.
#[derive(Debug, Clone)]
struct Prices {
    shape: SmallVec<[f32; 8]>,
    scale: f32,
}

impl Prices {
    /// How much of a time's difference the scale and the shape take.
    const SCALE: f32 = 0.1;
    const SHAPE: f32 = 0.05;
    /// The most one time counts for, as a logarithm: a step that waited for
    /// a page or another process says nothing about the next.
    const MOST: f32 = 0.3;

    fn new(shape: &[f32]) -> Self {
        Self {
            shape: shape.into(),
            scale: 1.0,
        }
    }

    fn of(&self, count: usize) -> f32 {
        match count {
            0 => 0.0,
            _ => self.shape[count - 1] * self.scale,
        }
    }

    fn observe(&mut self, count: usize, ms: f32) {
        if count == 0 || ms <= 0.0 {
            return;
        }
        let off = (ms / self.of(count)).ln().clamp(-Self::MOST, Self::MOST);
        self.scale *= (Self::SCALE * off).exp();
        self.shape[count - 1] *= (Self::SHAPE * off).exp();
    }
}

/// What passes and drafts cost here.
#[derive(Debug, Clone)]
pub struct Costs {
    prior: Prior,
    /// A pass by its rows, each one's choice on the host.
    passes: Prices,
    /// A draft by its tokens.
    drafts: Prices,
}

impl Costs {
    /// What `prior` has them at, until steps are timed.
    pub fn new(prior: Prior) -> Self {
        Self {
            passes: Prices::new(prior.passes),
            drafts: Prices::new(prior.drafts),
            prior,
        }
    }

    /// Tokens of the longest draft a pass verifies.
    fn longest(&self) -> usize {
        self.drafts.shape.len().min(self.passes.shape.len() - 1)
    }

    /// Milliseconds of a pass of `rows`, and of a draft of `tokens`.
    pub(super) fn pass(&self, rows: usize) -> f32 {
        self.passes.of(rows)
    }

    pub(super) fn draft(&self, tokens: usize) -> f32 {
        self.drafts.of(tokens)
    }

    pub(super) fn observe_pass(&mut self, rows: usize, ms: f32) {
        self.passes.observe(rows, ms);
    }

    pub(super) fn observe_draft(&mut self, tokens: usize, ms: f32) {
        self.drafts.observe(tokens, ms);
    }

    /// Milliseconds the row of a draft's `nth` token adds to a pass.
    fn row(&self, nth: usize) -> f32 {
        self.passes.of(nth + 1) - self.passes.of(nth)
    }
}

/// What a draft is expected to bring, by its tokens so far.
#[derive(Default)]
struct Judged {
    count: usize,
    /// The chance that the model keeps them all.
    kept: f32,
    /// Tokens they bring beyond what the time of their rows would have.
    worth: f32,
    /// The most that a stretch from the first is worth, if anything, and its
    /// tokens.
    best: (f32, usize),
}

/// What a decode step did.
#[derive(Debug, Clone, Copy, Default)]
pub struct Step {
    /// How many tokens were drafted, verified or not, and the milliseconds
    /// that took.
    pub drafted: usize,
    pub drafting: f32,
    /// Rows of the pass, and its milliseconds.
    pub rows: usize,
    pub passing: f32,
    /// Tokens the step yielded.
    pub tokens: usize,
    /// Of the first drafted token, how sure the drafter was and whether the
    /// model chose it.
    pub first: Option<(f32, bool)>,
}

/// The lengths of one text's drafts.
#[derive(Debug, Clone)]
pub struct Lengths {
    /// Tokens and milliseconds of the steps so far, the older the less.
    tokens: f32,
    ms: f32,
    /// How many tokens of the last draft were verified.
    last: usize,
    /// How many of the first tokens the model was to agree with, by what the
    /// drafter said, and how many it did, the older the less.
    claimed: f32,
    agreed: f32,
    /// Tokens a draft has brought beyond what its time would have, lately.
    gain: f32,
    /// Steps to go without a draft.
    rest: usize,
}

impl Lengths {
    /// Those of a new text, where passes and drafts cost what `costs` says by
    /// now.
    ///
    /// A row is worth its price at the rate the text runs at, so a text that
    /// began at another machine's rate would misjudge its first drafts, and
    /// a short one is over before that is made up for.
    pub fn new(costs: &Costs) -> Self {
        Self {
            // Some steps of two tokens, so that the first few do not decide.
            tokens: 20.0,
            ms: 10.0 * (costs.passes.of(3) + costs.drafts.of(2)),
            last: 2,
            claimed: 2.0,
            agreed: 2.0,
            gain: 0.3,
            rest: 0,
        }
    }
}

impl Lengths {
    /// How much of the steps before is kept at each.
    const RATE_KEPT: f32 = 0.97;
    const KEPT: f32 = 0.95;
    /// How far short of what was said the first tokens may fall before the
    /// drafter is believed less: a few misses are chance.
    const SLACK: f32 = 1.2;
    /// Drafts that lose more than this a step are given up for `REST` steps.
    /// Half as much is within the bad luck of a text whose drafts just pay.
    const LOSS: f32 = -0.1;
    const REST: usize = 12;

    /// How many tokens to draft next, at most.
    pub fn drafted(&self) -> usize {
        if self.rest > 0 { 0 } else { self.last + 1 }
    }

    /// Tokens a millisecond.
    fn rate(&self) -> f32 {
        self.tokens / self.ms
    }

    /// How much of what the drafter says counts.
    fn trust(&self) -> f32 {
        (Self::SLACK * self.agreed / self.claimed).min(1.0)
    }

    /// The chance that the model agrees with a draft's first token, of which
    /// the drafter is so `sure`.
    pub fn agrees(&self, costs: &Costs, sure: f32) -> f32 {
        self.trust() * costs.prior.agrees(sure)
    }

    /// What the tokens the drafter is so `sure` of are expected to bring.
    fn judged(&self, costs: &Costs, sure: impl IntoIterator<Item = f32>) -> Judged {
        let trust = self.trust();
        let mut judged = Judged {
            kept: 1.0,
            ..Judged::default()
        };
        for sure in sure.into_iter().take(costs.longest()) {
            judged.count += 1;
            judged.kept *= trust * costs.prior.agrees(sure);
            judged.worth += judged.kept - self.rate() * costs.row(judged.count);
            // One whose price jumps may be made up for by the next.
            if judged.worth > judged.best.0 {
                judged.best = (judged.worth, judged.count);
            }
        }
        judged
    }

    /// How many tokens of a draft to verify, given how sure the drafter is
    /// of each.
    pub fn verified(&self, costs: &Costs, sure: impl IntoIterator<Item = f32>) -> usize {
        self.judged(costs, sure).best.1
    }

    /// Whether another token is worth drafting after those the drafter is so
    /// `sure` of, where it makes them one at a time: whether the draft would
    /// be worth more with it, for all it costs to make, were the drafter
    /// certain of it. The first always is, for what it says of the text.
    pub fn goes_on(&self, costs: &Costs, sure: impl IntoIterator<Item = f32>) -> bool {
        let so_far = self.judged(costs, sure);
        let count = so_far.count;
        if count == 0 || count >= costs.longest() {
            return count == 0;
        }
        let kept = so_far.kept * self.trust() * costs.prior.agrees(1.0);
        let token = costs.drafts.of(count + 1) - costs.drafts.of(count);
        let worth = so_far.worth + kept - self.rate() * (costs.row(count + 1) + token);
        worth > so_far.best.0
    }

    /// Learn from a step of this text.
    pub fn observe(&mut self, costs: &mut Costs, step: Step) {
        costs.drafts.observe(step.drafted, step.drafting);
        costs.passes.observe(step.rows, step.passing);
        // At what the step costs by now, not at what this one happened to.
        let ms = costs.drafts.of(step.drafted) + costs.passes.of(step.rows);
        if step.drafted > 0 {
            let brought = (step.tokens - 1) as f32;
            let lost = self.rate() * (ms - costs.passes.of(1));
            self.gained(brought - lost);
            self.last = step.rows - 1;
        } else {
            self.rest = self.rest.saturating_sub(1);
        }
        if let Some((sure, chosen)) = step.first {
            self.believe(costs, sure, chosen);
        }
        self.tokens = self.tokens * Self::RATE_KEPT + step.tokens as f32;
        self.ms = self.ms * Self::RATE_KEPT + ms;
    }

    /// Learn from a step that this text shared with another
    /// ([`together`](super::together)): of the token drafted for it, if one
    /// was, how sure the drafter was and whether the model chose it, and the
    /// tokens it brought beyond what its time would have.
    pub fn observe_shared(&mut self, costs: &Costs, first: Option<(f32, bool)>, gain: f32) {
        match first {
            Some((sure, chosen)) => {
                self.gained(gain);
                self.believe(costs, sure, chosen);
            }
            None => self.rest = self.rest.saturating_sub(1),
        }
    }

    fn gained(&mut self, tokens: f32) {
        self.gain = self.gain * Self::KEPT + (1.0 - Self::KEPT) * tokens;
        self.rest = if self.gain < Self::LOSS {
            Self::REST
        } else {
            0
        };
    }

    fn believe(&mut self, costs: &Costs, sure: f32, chosen: bool) {
        self.claimed = self.claimed * Self::KEPT + costs.prior.agrees(sure);
        self.agreed = self.agreed * Self::KEPT + f32::from(u8::from(chosen));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PRIOR: Prior = Prior {
        passes: &[14.0, 16.6, 18.4, 20.1, 22.8, 25.1, 27.7, 30.0],
        drafts: &[1.94, 2.07, 2.23, 2.55, 2.93, 3.26, 3.83],
        slope: 0.81,
        shift: -1.0,
    };
    const ROWS: usize = PRIOR.passes.len();

    fn begun() -> Lengths {
        Lengths::new(&Costs::new(PRIOR))
    }

    fn verified(sure: &[f32]) -> usize {
        begun().verified(&Costs::new(PRIOR), sure.iter().copied())
    }

    #[test]
    fn a_row_is_verified_while_it_pays() {
        assert_eq!(verified(&[]), 0);
        assert_eq!(verified(&[0.05, 0.99, 0.99]), 0);
        assert_eq!(verified(&[0.9, 0.1, 0.99]), 1);
        assert_eq!(verified(&[0.99; 3]), 3);
        // Longer than any pass.
        assert!(verified(&[1.0; 20]) < ROWS);
        // The surer the drafter, the longer.
        let all: Vec<usize> = (0..=20).map(|i| verified(&[i as f32 / 20.0; 7])).collect();
        assert!(all.is_sorted() && all[0] == 0 && all[20] == 7, "{all:?}");
    }

    /// Where every step takes half as long again, a new text's drafts are as
    /// long as elsewhere.
    #[test]
    fn a_text_begins_at_the_pace_of_its_machine() {
        let mut slow = Costs::new(PRIOR);
        (slow.passes.scale, slow.drafts.scale) = (1.5, 1.5);
        let lengths = Lengths::new(&slow);
        for sure in (0..=20).map(|i| [i as f32 / 20.0; 7]) {
            assert_eq!(lengths.verified(&slow, sure), verified(&sure), "{sure:?}");
        }
    }

    /// A token at a time, the drafter goes on while the next could pay.
    #[test]
    fn a_drafter_goes_on_while_it_is_sure() {
        let (costs, lengths) = (Costs::new(PRIOR), begun());
        let on = |sure: &[f32]| lengths.goes_on(&costs, sure.iter().copied());
        assert!(on(&[]) && on(&[0.99]) && on(&[0.99; 6]));
        assert!(!on(&[0.05]) && !on(&[0.99, 0.05]) && !on(&[0.99; 7]));
        // What it goes on from is worth verifying as far as it was sure.
        for sure in (1..100).map(|i| i as f32 / 100.0) {
            assert!(!on(&[sure]) || verified(&[sure, 1.0]) == 2, "{sure}");
        }
    }

    /// A row that does not pay by itself is verified for the sake of the
    /// ones after it.
    #[test]
    fn a_dear_row_is_made_up_for() {
        let mut costs = Costs::new(PRIOR);
        costs.passes.shape = [10.0, 11.0, 30.0, 30.5, 31.0, 31.5, 32.0, 32.5].into();
        let lengths = Lengths {
            tokens: 1.0,
            ms: 10.0,
            ..begun()
        };
        assert_eq!(lengths.verified(&costs, [1.0; 2]), 1);
        assert_eq!(lengths.verified(&costs, [1.0; 7]), 7);
    }

    /// A draft grows while all of it is worth verifying, and is short right
    /// after one that was not. A step without one says nothing.
    #[test]
    fn a_draft_is_one_longer_than_the_last_was_worth() {
        let (mut costs, mut lengths) = (Costs::new(PRIOR), begun());
        assert_eq!(lengths.drafted(), 3);
        for (drafted, verified, next) in [(3, 3, 4), (4, 4, 5), (5, 1, 2), (0, 0, 2), (2, 0, 1)] {
            let step = Step {
                drafted,
                drafting: 2.0,
                rows: 1 + verified,
                passing: 20.0,
                tokens: 1 + verified,
                first: None,
            };
            lengths.observe(&mut costs, step);
            assert_eq!(lengths.drafted(), next);
        }
    }

    /// Serve `steps` steps of a text of whose tokens the drafter is `sure`
    /// and the model keeps every `one_in`th draft whole, the others not at
    /// all. How fast the last hundred went, plain decoding being one.
    fn speed(lengths: &mut Lengths, steps: usize, sure: f32, one_in: usize) -> f32 {
        let mut costs = Costs::new(PRIOR);
        let (mut tokens, mut ms) = (0, 0.0);
        for at in 0..steps {
            let drafted = lengths.drafted().min(ROWS - 1);
            let rows = 1 + lengths.verified(&costs, vec![sure; drafted]);
            let chosen = at % one_in == 0;
            let step = Step {
                drafted,
                drafting: costs.drafts.of(drafted),
                rows,
                passing: costs.passes.of(rows),
                tokens: if chosen { rows } else { 1 },
                first: (drafted > 0).then_some((sure, chosen)),
            };
            lengths.observe(&mut costs, step);
            if at + 100 >= steps {
                tokens += step.tokens;
                ms += step.drafting + step.passing;
            }
        }
        tokens as f32 / ms * costs.passes.of(1)
    }

    /// A drafter that is sure and wrong costs a text little, and once it is
    /// right again it is soon believed.
    #[test]
    fn a_drafter_that_is_wrong_about_itself_costs_little() {
        let mut lengths = begun();
        let right = speed(&mut lengths, 200, 0.95, 1);
        assert!(right > 1.5, "{right}");
        let wrong = speed(&mut lengths, 300, 0.95, 1000);
        assert!((0.97..1.0).contains(&wrong), "{wrong}");
        let again = speed(&mut lengths, 200, 0.95, 1);
        assert!(again > 0.95 * right, "{again} of {right}");
        // From the start of a text too.
        let wrong = speed(&mut begun(), 300, 0.95, 1000);
        assert!(wrong > 0.97, "{wrong}");
    }

    /// Prices follow the steps that are run, and through the scale those of
    /// the counts that are not.
    #[test]
    fn prices_follow_the_steps() {
        let (mut costs, mut lengths) = (Costs::new(PRIOR), begun());
        let true_price = |rows: usize| 1.6 * Costs::new(PRIOR).passes.of(rows);
        let step = |rows: usize, passing: f32| Step {
            drafted: 3,
            drafting: 4.0,
            rows,
            passing,
            tokens: rows,
            first: None,
        };
        for at in 0..400 {
            let rows = 1 + at % 3;
            lengths.observe(&mut costs, step(rows, true_price(rows)));
        }
        // Those that are run take a part of the change as their own.
        for (rows, most) in [(1, 0.03), (2, 0.03), (3, 0.03), (8, 0.1)] {
            let off = costs.passes.of(rows) / true_price(rows);
            assert!((off - 1.0).abs() < most, "{rows} rows: {off}");
        }
        // One step that took a second moves nothing much.
        let before = costs.passes.of(1);
        lengths.observe(&mut costs, step(1, 1000.0));
        assert!(costs.passes.of(1) / before < 1.05);
    }
}
