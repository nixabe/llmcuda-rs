//! How much prompt a step may carry beside sessions that are decoding.
//!
//! A decoding session gets its next token when the step ends, so a step's
//! length is the pause between two of its tokens. A prompt piece sized for
//! throughput makes that pause over a second on the slower models. The pace
//! keeps such a step near a limit, in time and not in tokens: what a token of
//! prompt costs is the model's, the card's and the depth's, and is measured
//! here from the steps themselves.
//!
//! Short steps are not enough: with prompt in every one of them, a session
//! that decodes has a token a step, however fast it is by itself. So a step
//! with prompt is paid for with time: steps that only decode follow it until
//! the decoding sessions have had their share.
//!
//! A step with nobody decoding is not limited: there is nobody to pause.

use std::time::Duration;

use crate::config::SchedulerConfig;

/// The step limit when none is given.
pub const DEFAULT_MAX_STEP: Duration = Duration::from_millis(300);

/// The part of the time, in percent, that sessions which are decoding keep
/// beside a prompt when none is given.
pub const DEFAULT_DECODE_SHARE: u32 = 50;

/// The most of the time, in percent, that can be kept for decoding beside a
/// prompt: the prompt has to get somewhere.
pub const MAX_DECODE_SHARE: u32 = 90;

/// Prompt tokens beside decodes are a multiple of this. The passes the
/// models prebuild for the end of a prompt are powers of two, and a piece of
/// an odd length takes one for every bit of it.
const QUANTUM: u32 = 64;

/// The weight of a new measurement against those before it. Cost moves with
/// depth and with who is decoding, so the last few steps are the estimate.
const WEIGHT: f64 = 0.5;

/// Prompt tokens that make a measurement of a prompt alone count that much.
const WHOLE_WEIGHT_TOKENS: f64 = 2048.0;

/// What steps have cost, and how much prompt the next may carry.
#[derive(Debug, Clone)]
pub struct Pace {
    max_step: Duration,
    /// The least prompt a step is given, however long its decodes take.
    floor: u32,
    /// Seconds of decoding that a second of prompt beside it is paid for with.
    price: f64,
    /// Seconds of decoding still to come before the next prompt.
    owed: f64,
    /// Seconds of a step that decodes and nothing else, by how many decode:
    /// `[n - 1]`.
    decode: Vec<Option<f64>>,
    prompt: PromptCost,
}

/// Seconds a token of prompt has taken, where it was measured.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct PromptCost {
    /// Added to a step that also decodes.
    pub beside: Option<f64>,
    /// In steps that decode nothing.
    pub alone: Option<f64>,
}

/// Seconds a token of prompt and a decode step are taken to cost before one
/// was measured. Only ever compared with each other: an engine's workers
/// have the same model, and none has measured either.
const UNMEASURED_PROMPT_TOKEN: f64 = 0.5e-3;
const UNMEASURED_DECODE_STEP: f64 = 0.02;

impl Pace {
    /// `max_step` of zero limits nothing. `floor` is the least prompt a step
    /// carries, and `widest` the most sessions that decode at once.
    pub fn new(max_step: Duration, floor: u32, widest: u32) -> Self {
        Self {
            max_step,
            floor,
            price: 0.0,
            owed: 0.0,
            decode: vec![None; widest as usize],
            prompt: PromptCost::default(),
        }
    }

    /// The pace of a scheduler of `config`.
    pub fn for_config(config: &SchedulerConfig) -> Self {
        Self::new(
            config.max_step(),
            config.block_size(),
            config.max_concurrent_decodes(),
        )
        .with_decode_share(config.decode_share())
    }

    /// Leave sessions that decode `percent` of the time while there is prompt
    /// to compute beside them.
    #[must_use]
    pub fn with_decode_share(mut self, percent: u32) -> Self {
        let share = f64::from(percent.min(MAX_DECODE_SHARE)) / 100.0;
        self.price = share / (1.0 - share);
        self
    }

    /// Become a copy of `other`, whose widths are the same, in place.
    pub fn copy_from(&mut self, other: &Self) {
        let Self {
            max_step,
            floor,
            price,
            owed,
            decode,
            prompt,
        } = self;
        (*max_step, *floor) = (other.max_step, other.floor);
        (*price, *owed) = (other.price, other.owed);
        *prompt = other.prompt;
        decode.clone_from(&other.decode);
    }

    pub fn prompt_cost(&self) -> PromptCost {
        self.prompt
    }

    /// Go by `cost` from here on, as if it had been measured.
    pub fn set_prompt_cost(&mut self, cost: PromptCost) {
        self.prompt = cost;
    }

    /// Seconds a step takes that decodes for `decodes` sessions and carries
    /// no prompt.
    pub fn decode_step_seconds(&self, decodes: usize) -> f64 {
        self.decode_seconds(decodes)
            .unwrap_or(UNMEASURED_DECODE_STEP)
    }

    /// Seconds `tokens` of prompt take beside `decodes` decoding sessions.
    pub fn prompt_seconds(&self, tokens: u32, decodes: usize) -> f64 {
        let tokens = f64::from(tokens);
        let alone = self
            .prompt
            .alone
            .or(self.prompt.beside)
            .unwrap_or(UNMEASURED_PROMPT_TOKEN);
        if decodes == 0 || tokens == 0.0 {
            return tokens * alone;
        }
        let steps = match self.prompt_limit(decodes) {
            Some(limit) => (tokens / f64::from(limit)).max(1.0),
            None => 1.0,
        };
        let prompt = tokens * self.prompt.beside.unwrap_or(alone);
        let decode = steps * self.decode_step_seconds(decodes);
        prompt + decode.max(prompt * self.price)
    }

    /// Whether the next step is for the `decodes` sessions that decode, and
    /// prompt waits: they have not had their share of the time since the last
    /// step that carried some.
    ///
    /// Only time that a prompt took is owed, and every step pays, so a prompt
    /// is held up in proportion to what it has had and never for good.
    pub fn holds_prompt(&self, decodes: usize) -> bool {
        decodes > 0 && self.owed > 0.0
    }

    /// Learn from `tokens` of prompt that took `elapsed` in steps that
    /// decoded nothing, from an idle device to a waited-for one.
    ///
    /// A short prompt carries a pass's fixed cost on few tokens and says
    /// little of what a long one takes, where the estimate matters: a
    /// measurement counts by its tokens.
    pub fn observe_alone(&mut self, tokens: u32, elapsed: Duration) {
        if tokens >= self.floor {
            learn(
                &mut self.prompt.alone,
                elapsed.as_secs_f64() / f64::from(tokens),
                1.0 - (1.0 - WEIGHT).powf(f64::from(tokens) / WHOLE_WEIGHT_TOKENS),
            );
        }
    }

    /// Learn that `decodes` sessions waited `elapsed` for work of a prompt's
    /// that is no pass, its images: owed to them as a prompt's time is, and no
    /// measure of what a token of prompt costs.
    pub fn observe_apart(&mut self, decodes: usize, elapsed: Duration) {
        if decodes > 0 {
            self.owed += self.price * elapsed.as_secs_f64();
        }
    }

    pub fn max_step(&self) -> Duration {
        self.max_step
    }

    /// Seconds a step of `decodes` takes with no prompt beside them: as
    /// measured, or at the nearest narrower width that was, or not known.
    fn decode_seconds(&self, decodes: usize) -> Option<f64> {
        let most = decodes.min(self.decode.len());
        self.decode[..most].iter().rev().find_map(|cost| *cost)
    }

    /// The most prompt tokens a step decoding for `decodes` sessions may
    /// carry, or none when it is not limited. Before anything was measured
    /// that is the floor, which one step then measures.
    pub fn prompt_limit(&self, decodes: usize) -> Option<u32> {
        if decodes == 0 || self.max_step.is_zero() {
            return None;
        }
        let Some(cost) = self.prompt.beside else {
            return Some(self.floor);
        };
        let left = self.max_step.as_secs_f64() - self.decode_seconds(decodes).unwrap_or(0.0);
        // A negative or huge quotient saturates.
        let tokens = (left / cost) as u32;
        Some((tokens / QUANTUM * QUANTUM).max(self.floor))
    }

    /// Learn from a step that took `elapsed`, its device work waited for.
    pub fn observe(&mut self, decodes: usize, prompt_tokens: u32, elapsed: Duration) {
        if decodes == 0 || self.decode.is_empty() {
            // Nobody waited for it.
            self.owed = 0.0;
            return;
        }
        let seconds = elapsed.as_secs_f64();
        let decoding = match prompt_tokens {
            0 => seconds,
            _ => self.decode_seconds(decodes).unwrap_or(0.0).min(seconds),
        };
        // Decoding with no prompt about is not saved up against one to come.
        self.owed = (self.owed + self.price * (seconds - decoding) - decoding).max(0.0);
        if prompt_tokens == 0 {
            let width = decodes.min(self.decode.len());
            learn(&mut self.decode[width - 1], seconds, WEIGHT);
            return;
        }
        // Less than the floor is the end of a prompt, whose few tokens carry
        // a whole pass's fixed cost: no measure of a piece this size.
        if prompt_tokens < self.floor {
            return;
        }
        // The decodes of this step cost what such a step last did alone; one
        // never seen alone leaves its time to the prompt, which errs towards
        // shorter steps.
        let beside = seconds - self.decode_seconds(decodes).unwrap_or(0.0);
        if beside > 0.0 {
            learn(
                &mut self.prompt.beside,
                beside / f64::from(prompt_tokens),
                WEIGHT,
            );
        }
    }
}

fn learn(estimate: &mut Option<f64>, measured: f64, weight: f64) {
    *estimate = Some(match *estimate {
        Some(before) => before + weight * (measured - before),
        None => measured,
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    const MS: f64 = 1e-3;

    /// A card on which a decode step of `n` takes `10 + 2n` ms and a token
    /// of prompt `per_token` ms.
    fn step(pace: &mut Pace, decodes: usize, prompt: u32, per_token: f64) -> f64 {
        let ms = 10.0 + 2.0 * decodes as f64 + per_token * f64::from(prompt);
        pace.observe(decodes, prompt, Duration::from_secs_f64(ms * MS));
        ms
    }

    #[test]
    fn work_that_is_no_pass_is_owed_for_and_not_learned_from() {
        let mut pace = Pace::new(DEFAULT_MAX_STEP, 256, 3).with_decode_share(50);
        step(&mut pace, 1, 0, 0.0);
        let before = pace.prompt_cost();
        pace.observe_apart(1, Duration::from_millis(30));
        // 12 ms a step: the third has paid for the 30.
        for _ in 0..2 {
            step(&mut pace, 1, 0, 0.0);
            assert!(pace.holds_prompt(1));
        }
        step(&mut pace, 1, 0, 0.0);
        assert!(!pace.holds_prompt(1));
        assert_eq!(pace.prompt_cost(), before);
        // Nobody waited.
        pace.observe_apart(0, Duration::from_millis(30));
        assert!(!pace.holds_prompt(1));
    }

    #[test]
    fn a_step_nobody_waits_on_is_not_limited() {
        let mut pace = Pace::new(DEFAULT_MAX_STEP, 256, 3);
        step(&mut pace, 1, 256, 0.7);
        assert_eq!(pace.prompt_limit(0), None);
        assert_eq!(Pace::new(Duration::ZERO, 256, 3).prompt_limit(2), None);
    }

    #[test]
    fn steps_settle_under_the_limit_and_near_it() {
        // Muse's speed, a card three times as fast and one five times
        // slower: the limit is in time, so the tokens differ.
        for (per_token, least) in [(0.7, 384), (0.23, 1216)] {
            let mut pace = Pace::new(DEFAULT_MAX_STEP, 256, 3);
            let mut last = 0.0;
            let mut tokens = 0;
            for _ in 0..12 {
                step(&mut pace, 2, 0, per_token);
                tokens = pace.prompt_limit(2).unwrap();
                last = step(&mut pace, 2, tokens, per_token);
            }
            assert!(last <= 300.0, "{per_token}: {last} ms");
            assert!(tokens >= least, "{per_token}: {tokens} tokens");
            assert_eq!(tokens % 64, 0);
        }
    }

    #[test]
    fn a_prompt_always_moves() {
        // A token costs so much that one block is over the limit, and a
        // decode step is over it alone.
        let mut pace = Pace::new(Duration::from_millis(20), 256, 3);
        step(&mut pace, 3, 0, 0.0);
        step(&mut pace, 3, 256, 5.0);
        assert_eq!(pace.prompt_limit(3), Some(256));
        pace.observe(1, 0, Duration::from_secs(1));
        assert_eq!(pace.prompt_limit(1), Some(256));
    }

    /// Steps of one session that decodes beside a prompt without end: the part
    /// of the time that went to decoding, and the longest step.
    fn share_of(percent: u32, per_token: f64) -> (f64, f64) {
        let mut pace = Pace::new(DEFAULT_MAX_STEP, 256, 3).with_decode_share(percent);
        step(&mut pace, 1, 0, 0.0);
        let (mut decoding, mut all, mut longest) = (0.0, 0.0, 0.0f64);
        for _ in 0..4000 {
            let prompt = match pace.holds_prompt(1) {
                true => 0,
                false => pace.prompt_limit(1).unwrap(),
            };
            let ms = step(&mut pace, 1, prompt, per_token);
            decoding += ms - per_token * f64::from(prompt);
            all += ms;
            longest = longest.max(ms);
        }
        (decoding / all, longest)
    }

    #[test]
    fn decoding_has_its_share_of_the_time_beside_a_prompt() {
        for percent in [25, 50, 75, 90] {
            for per_token in [0.3, 0.7, 3.0] {
                let (share, _) = share_of(percent, per_token);
                let wanted = f64::from(percent) / 100.0;
                assert!(
                    (share - wanted).abs() < 0.03,
                    "{percent}, {per_token}: {share}"
                );
            }
        }
        // With none kept for it, what a step's one token takes: 12 of 300 ms.
        let (share, longest) = share_of(0, 0.3);
        assert!(share < 0.06, "{share}");
        assert!(longest <= 300.0);
    }

    #[test]
    fn a_prompt_is_never_held_for_good() {
        let mut pace = Pace::new(DEFAULT_MAX_STEP, 256, 3).with_decode_share(100);
        step(&mut pace, 1, 0, 0.0);
        step(&mut pace, 1, 256, 1.0);
        let held = (0..).find(|_| {
            let held = pace.holds_prompt(1);
            step(&mut pace, 1, 0, 0.0);
            !held
        });
        // Nine times 256 ms, less the 12 it had, in steps of 12.
        assert_eq!(held, Some(191));
    }

    #[test]
    fn nothing_is_owed_to_who_is_gone_nor_saved_up_before() {
        let mut pace = Pace::new(DEFAULT_MAX_STEP, 256, 3).with_decode_share(50);
        for _ in 0..100 {
            step(&mut pace, 1, 0, 0.0);
        }
        step(&mut pace, 1, 256, 1.0);
        assert!(pace.holds_prompt(1), "earlier steps do not count");
        assert!(!pace.holds_prompt(0), "nobody waits");
        pace.observe(0, 2048, Duration::from_millis(600));
        assert!(!pace.holds_prompt(1), "a new session is owed nothing");
    }

    #[test]
    fn a_prompt_is_expected_to_take_as_long_as_it_will() {
        let mut pace = Pace::new(DEFAULT_MAX_STEP, 256, 3);
        step(&mut pace, 1, 0, 0.0);
        step(&mut pace, 1, 256, 0.5);
        let alone = pace.prompt_seconds(10_000, 1);
        let shared = pace.clone().with_decode_share(50);
        let seconds = shared.prompt_seconds(10_000, 1);
        assert!((seconds - 10.0).abs() < 0.1, "{seconds}");
        assert!(alone < 5.5, "{alone}");
    }

    #[test]
    fn a_prompt_that_gets_dearer_with_depth_is_followed() {
        let mut pace = Pace::new(DEFAULT_MAX_STEP, 64, 1);
        step(&mut pace, 1, 0, 0.0);
        let mut worst = 0.0f64;
        for depth in 0..200 {
            let per_token = 0.2 + 0.005 * f64::from(depth);
            let tokens = pace.prompt_limit(1).unwrap();
            let ms = step(&mut pace, 1, tokens, per_token);
            if depth > 3 {
                worst = worst.max(ms);
            }
        }
        assert!(worst < 330.0, "{worst} ms");
    }

    #[test]
    fn a_short_prompt_says_little_of_a_long_one() {
        let mut pace = Pace::new(DEFAULT_MAX_STEP, 256, 1);
        // 200 ms a pass and 0.25 ms a token.
        let mut prompt = |tokens: u32| {
            let ms = 200.0 + 0.25 * f64::from(tokens);
            pace.observe_alone(tokens, Duration::from_secs_f64(ms * MS));
            pace.prompt_seconds(20_480, 0)
        };
        let long = prompt(2048);
        assert!(prompt(256) < 1.3 * long);
        assert!(prompt(2048) < 1.2 * long);
    }

    #[test]
    fn a_width_not_seen_alone_goes_by_a_narrower_one() {
        let mut pace = Pace::new(DEFAULT_MAX_STEP, 64, 3);
        step(&mut pace, 1, 0, 0.0);
        assert_eq!(pace.decode_seconds(3), pace.decode_seconds(1));
        step(&mut pace, 3, 0, 0.0);
        assert!(pace.decode_seconds(3) > pace.decode_seconds(1));
        assert_eq!(pace.decode_seconds(2), pace.decode_seconds(1));
    }
}
