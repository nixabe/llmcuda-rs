//! Which drafts are worth a row beside another text's.
//!
//! Texts that share a pass leave some of its rows free. A row for a drafted
//! token costs the same whosever it is, so the tokens to verify are the ones
//! likeliest to be kept, whichever text's they are, while each is expected to
//! bring more than its row's time does at the rate all of them run at.
//!
//! A text is drafted for by one token here: a second needs the first, and
//! where there are few rows another text's first is worth more. What the
//! drafter says of a text counts for what it has been worth there, and a text
//! whose drafts keep costing more than they bring goes without for a while,
//! as by itself ([`Lengths`](super::length::Lengths)).

use smallvec::SmallVec;

use super::length::Costs;

/// A step that texts took together.
#[derive(Debug, Clone, Copy, Default)]
pub struct SharedStep {
    /// Texts drafted for, and the milliseconds that took.
    pub drafted: usize,
    pub drafting: f32,
    /// Rows of the pass, and its milliseconds.
    pub rows: usize,
    pub passing: f32,
    /// Tokens of all of them.
    pub tokens: usize,
}

/// The pace of steps that a few texts take together.
#[derive(Debug, Clone)]
pub struct Pace {
    /// Tokens and milliseconds of the steps so far, the older the less.
    tokens: f32,
    ms: f32,
    texts: usize,
    /// What drafting for one more at once costs, of what it costs for one.
    more: f32,
}

impl Pace {
    /// The most texts that are drafted for together.
    pub const MOST: usize = 3;
    const KEPT: f32 = 0.97;

    /// Of steps that `texts` take, before one has been timed.
    pub fn new(costs: &Costs, texts: usize) -> Self {
        let mut pace = Self {
            tokens: 12.0 * texts as f32,
            ms: 0.0,
            texts,
            more: 0.25,
        };
        pace.ms = 10.0 * (costs.pass(texts + 1) + pace.drafting(costs, texts));
        pace
    }

    /// Tokens a millisecond.
    fn rate(&self) -> f32 {
        self.tokens / self.ms
    }

    fn drafting(&self, costs: &Costs, texts: usize) -> f32 {
        match texts {
            0 => 0.0,
            _ => costs.draft(1) * (1.0 + self.more * (texts - 1) as f32),
        }
    }

    /// Whose drafted token to have `verified`, given the chance that the model
    /// agrees with each ([`Lengths::agrees`](super::length::Lengths::agrees)),
    /// or `None` where there is none.
    pub fn verified(&self, costs: &Costs, chances: &[Option<f32>], verified: &mut [bool]) {
        let mut order: SmallVec<[(f32, usize); Self::MOST]> = (chances.iter().enumerate())
            .filter_map(|(i, chance)| chance.map(|chance| (chance, i)))
            .collect();
        order.sort_by(|a, b| b.0.total_cmp(&a.0));
        let (mut worth, mut best) = (0.0, (0.0, 0));
        for (n, (chance, _)) in order.iter().enumerate() {
            let rows = self.texts + n + 1;
            worth += chance - self.rate() * (costs.pass(rows) - costs.pass(rows - 1));
            // A dear row may be made up for by the next.
            if worth > best.0 {
                best = (worth, n + 1);
            }
        }
        verified.fill(false);
        for &(_, i) in &order[..best.1] {
            verified[i] = true;
        }
    }

    /// Learn from a step, and give what each text's share of it cost beyond a
    /// row of its own, in tokens at the rate they run at: a drafted text's
    /// part of the drafting, and a verified token's row.
    pub fn observe(&mut self, costs: &mut Costs, step: SharedStep) -> (f32, f32) {
        costs.observe_pass(step.rows, step.passing);
        match step.drafted {
            0 => {}
            1 => costs.observe_draft(1, step.drafting),
            texts => {
                let more = (step.drafting / costs.draft(1) - 1.0) / (texts - 1) as f32;
                self.more += 0.05 * (more.clamp(0.0, 1.0) - self.more);
            }
        }
        let drafting = self.drafting(costs, step.drafted);
        let ms = drafting + costs.pass(step.rows);
        let rate = self.rate();
        self.tokens = self.tokens * Self::KEPT + step.tokens as f32;
        self.ms = self.ms * Self::KEPT + ms;
        let verified = step.rows.saturating_sub(self.texts);
        let rows = costs.pass(step.rows) - costs.pass(self.texts);
        (
            rate * drafting / step.drafted.max(1) as f32,
            rate * rows / verified.max(1) as f32,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::super::length::{Lengths, Prior};
    use super::*;

    const PRIOR: Prior = Prior {
        passes: &[9.3, 12.4, 15.2, 19.3, 21.5, 23.7],
        drafts: &[1.13, 2.25, 3.37, 4.49, 5.61],
        slope: 0.75,
        shift: -0.51,
    };

    fn verified<const N: usize>(chances: [Option<f32>; N]) -> [bool; N] {
        let costs = Costs::new(PRIOR);
        let mut verified = [true; N];
        Pace::new(&costs, N).verified(&costs, &chances, &mut verified);
        verified
    }

    #[test]
    fn the_likeliest_tokens_have_the_rows() {
        assert_eq!(verified([None, None]), [false, false]);
        assert_eq!(verified([Some(0.95), Some(0.9)]), [true, true]);
        assert_eq!(verified([Some(0.2), Some(0.9)]), [false, true]);
        assert_eq!(verified([Some(0.9), None]), [true, false]);
        assert_eq!(verified([Some(0.2), Some(0.3)]), [false, false]);
        // The third row is cheap and the fourth is not.
        assert_eq!(verified([Some(0.5), Some(0.5)]), [true, false]);
    }

    #[test]
    fn a_dear_row_is_made_up_for_by_other_texts() {
        assert_eq!(verified([None; 3]), [false; 3]);
        // The fourth row alone costs more than any token brings, and the two
        // after it are cheap.
        assert_eq!(verified([Some(0.6), None, None]), [false; 3]);
        assert_eq!(verified([Some(0.95); 3]), [true; 3]);
        assert_eq!(
            verified([Some(0.95), Some(0.1), Some(0.95)]),
            [true, false, true]
        );
    }

    /// `N` texts of which the drafter is `sure` and right `right` times in
    /// ten: tokens a millisecond over what they have without drafts.
    fn speed<const N: usize>(sure: f32, right: usize) -> f32 {
        let mut costs = Costs::new(PRIOR);
        let mut pace = Pace::new(&costs, N);
        let mut texts = [(); N].map(|()| Lengths::new(&costs));
        let (mut tokens, mut ms) = (0, 0.0);
        for at in 0..400 {
            let chances = core::array::from_fn::<_, N, _>(|i| {
                let text = &texts[i];
                (text.drafted() > 0).then(|| text.agrees(&costs, sure))
            });
            let drafted = chances.iter().flatten().count();
            let mut on = [false; N];
            pace.verified(&costs, &chances, &mut on);
            let kept = |i: usize| (at * 7 + i * 3) % 10 < right;
            let rows = N + on.iter().filter(|on| **on).count();
            let step = SharedStep {
                drafted,
                drafting: [0.0, 1.13, 1.4, 1.7][drafted],
                rows,
                passing: PRIOR.passes[rows - 1],
                tokens: N + (0..N).filter(|&i| on[i] && kept(i)).count(),
            };
            let (draft, row) = pace.observe(&mut costs, step);
            for (i, text) in texts.iter_mut().enumerate() {
                let brought = f32::from(u8::from(on[i] && kept(i)));
                let lost = draft + if on[i] { row } else { 0.0 };
                let first = chances[i].map(|_| (sure, kept(i)));
                text.observe_shared(&costs, first, brought - lost);
            }
            if at >= 200 {
                tokens += step.tokens;
                ms += step.drafting + step.passing;
            }
        }
        tokens as f32 / ms / (N as f32 / PRIOR.passes[N - 1])
    }

    #[test]
    fn good_drafts_pay_and_bad_ones_cost_little() {
        let (good, fair, wrong) = (speed::<2>(0.97, 9), speed::<2>(0.8, 7), speed::<2>(0.95, 0));
        assert!(good > 1.08, "{good}");
        assert!(fair > 0.98, "{fair}");
        assert!((0.97..1.0).contains(&wrong), "{wrong}");
        let (good, fair, wrong) = (speed::<3>(0.97, 9), speed::<3>(0.8, 7), speed::<3>(0.95, 0));
        assert!(good > 1.08, "{good}");
        assert!(fair > 0.98, "{fair}");
        assert!((0.97..1.0).contains(&wrong), "{wrong}");
    }
}
