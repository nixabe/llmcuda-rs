//! What a scheduler looks like from outside: whether it could take a
//! request, and how soon it would answer it.
//!
//! The router asks every worker, and a worker's scheduler is held for the
//! length of a step. So the scheduler leaves an [`Outlook`] of itself behind
//! after each, and the answers are computed from that. Admission's rule is
//! [`Capacity`]'s for both.

use crate::config::SchedulerConfig;
use crate::error::AdmissionError;
use crate::pace::Pace;
use crate::request::NewRequest;

/// Tokens a request is taken to generate before any has finished.
const TYPICAL_OUTPUT: u32 = 256;

/// What a scheduler can hold, whatever it holds now.
#[derive(Debug, Clone, Copy)]
pub struct Capacity {
    pub config: SchedulerConfig,
    /// Attention blocks in its pool.
    pub blocks: u32,
}

impl Capacity {
    /// The blocks a request of `full_seq_len` tokens in all reserves.
    pub fn blocks_needed(&self, full_seq_len: u32) -> u32 {
        // Speculative decode's verify pass writes its whole fixed window of
        // K/V rows before acceptance truncates anything, so a drafting
        // engine's true per-sequence footprint is `full_seq_len` plus one
        // draft window of scratch. Reserving it here keeps rule 4 honest:
        // the blocks a sequence will actually touch are the blocks reserved.
        (full_seq_len + self.config.draft_tokens_per_step()).div_ceil(self.config.block_size())
    }

    /// The longest sequence one slot may *speculatively* reserve: the pool
    /// divided by the concurrent-decode width, less the drafting margin.
    ///
    /// A request reserves `prompt + max_output_tokens` of KV up front and
    /// holds it for its whole life (rule 4), and the pool hands out real
    /// pages for it — 5 MiB each on this model. `max_output_tokens` is a
    /// caller's speculative ceiling, though, not a prediction: a client that
    /// asks for 65,536 tokens "just in case" and then emits fifty has taken
    /// 256 pages away from its neighbours for nothing. Capping what output
    /// may reserve at one slot's share is what keeps every slot admissible
    /// at once. It is a cap on the *reservation*, so a sequence that really
    /// does run that long simply stops on it, the way llama.cpp stops when
    /// a slot's context fills.
    pub fn per_slot_token_ceiling(&self) -> u32 {
        let slots = self.config.max_concurrent_decodes().max(1);
        let share = self.blocks / slots;
        (share.saturating_mul(self.config.block_size()))
            .saturating_sub(self.config.draft_tokens_per_step())
    }

    /// `req` as it would be held: its output ceiling at most a slot's share.
    ///
    /// `max_output_tokens` is reserved in full, up front, and backed by real
    /// pages — so an agent that asks for 65,536 tokens and emits fifty holds
    /// 1.28 GiB of this card hostage for its whole life, and two of them are
    /// enough to make the third session queue behind them. The cap is on the
    /// reservation only: a sequence that genuinely runs that long stops on
    /// it and reports `length`, which is what llama.cpp does when a slot's
    /// context fills — it checks the prompt against the slot and treats
    /// `n_predict` purely as a stopping condition
    /// (`tools/server/server-context.cpp`, `slot.task->n_tokens() >=
    /// slot.n_ctx` and `server_slot::n_remaining`).
    ///
    /// A prompt that is already longer than the ceiling keeps a floor of one
    /// block, so this only ever lowers a speculative ceiling and never turns
    /// an admissible request into one that cannot generate at all. A request
    /// that asks for no output, a decision, is left as it is.
    pub fn capped(&self, req: &NewRequest) -> NewRequest {
        let headroom = self
            .per_slot_token_ceiling()
            .saturating_sub(req.prompt_tokens)
            .max(self.config.block_size());
        NewRequest {
            max_output_tokens: req.max_output_tokens.min(headroom),
            ..*req
        }
    }

    /// Why a request can never be held here, or cannot be queued behind
    /// `waiting` others; none if it can.
    ///
    /// Rule 4: by its full potential lifetime against the whole pool, not by
    /// its first chunk.
    pub fn refusal(&self, req: &NewRequest, waiting: usize) -> Option<AdmissionError> {
        let full_seq_len = req.full_seq_len();
        let needed_blocks = self.blocks_needed(full_seq_len);
        if needed_blocks > self.blocks {
            return Some(AdmissionError::ExceedsTotalCapacity {
                full_seq_len,
                needed_blocks,
                total_blocks: self.blocks,
            });
        }
        let capacity = self.config.max_waiting_requests();
        (waiting as u32 >= capacity).then_some(AdmissionError::WaitingQueueFull { capacity })
    }
}

/// One request of an [`Outlook`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Session {
    /// Prompt tokens still to compute; none for one that is generating.
    pub prompt_left: u32,
    pub generated: u32,
    /// The most it may still generate.
    pub output_left: u32,
    /// Attention blocks it holds or, waiting, will.
    pub blocks: u32,
}

/// When a worker would have a request's first token.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FirstToken {
    pub seconds: f64,
    /// Whether it could start at once: a free slot, and cache space.
    pub room: bool,
}

/// A scheduler as it was after its last step.
#[derive(Debug, Clone)]
pub struct Outlook {
    pub capacity: Capacity,
    pub free_blocks: u32,
    pub running: Vec<Session>,
    pub waiting: Vec<Session>,
    /// What steps have cost.
    pub pace: Pace,
    /// Tokens requests lately generated before they ended.
    pub typical_output: Option<u32>,
}

impl Outlook {
    /// Nothing running, in a pool of `capacity`.
    pub fn idle(capacity: Capacity) -> Self {
        let config = capacity.config;
        Self {
            capacity,
            free_blocks: capacity.blocks,
            running: Vec::with_capacity(config.max_concurrent_decodes() as usize),
            waiting: Vec::with_capacity(config.max_waiting_requests() as usize),
            pace: Pace::for_config(&config),
            typical_output: None,
        }
    }

    /// Requests it has, waiting ones too.
    pub fn sessions(&self) -> usize {
        self.running.len() + self.waiting.len()
    }

    /// A request about to be admitted, as one that waits.
    pub fn expect(&mut self, req: &NewRequest, uncached: u32) -> Session {
        let session = Session {
            prompt_left: uncached,
            generated: 0,
            output_left: req.max_output_tokens,
            blocks: self.capacity.blocks_needed(req.full_seq_len()),
        };
        self.waiting.push(session);
        session
    }

    /// When `req`, `uncached` tokens of whose prompt have to be computed,
    /// would have its first token here.
    ///
    /// Its own prompt at the speed prompts have run, sharing the steps with
    /// those already there: one ahead of it takes from it no more than an
    /// equal part, as the scheduler rotates, so a short prompt does not wait
    /// out a long one. Beside sessions that are generating a prompt runs at
    /// the pace that keeps their steps short. Where it could not start at
    /// once, the wait for enough others to end is added.
    pub fn first_token(&self, req: &NewRequest, uncached: u32) -> FirstToken {
        let slots = self.capacity.config.max_concurrent_decodes() as usize;
        let decoding = self.running.iter().filter(|s| s.prompt_left == 0).count();
        let ahead: u32 = self
            .running
            .iter()
            .chain(&self.waiting)
            .map(|s| s.prompt_left.min(uncached))
            .sum();
        let compute = self
            .pace
            .prompt_seconds(uncached.saturating_add(ahead), decoding);

        let watermark = if self.sessions() == 0 {
            0
        } else {
            let config = &self.capacity.config;
            config.watermark_blocks(self.capacity.blocks)
        };
        // What has to come free: a slot and its blocks for each that waits,
        // which go first, and then for this one.
        let queued: u32 = self.waiting.iter().map(|s| s.blocks).sum();
        let blocks = self.capacity.blocks_needed(req.full_seq_len()) + watermark + queued;
        let short_blocks = blocks.saturating_sub(self.free_blocks);
        let short_slots = (self.sessions() + 1).saturating_sub(slots);
        let room = short_blocks == 0 && short_slots == 0;
        let wait = if room {
            0.0
        } else {
            self.until_freed(short_slots, short_blocks, decoding)
        };
        FirstToken {
            seconds: compute + wait,
            room,
        }
    }

    /// Seconds until `slots` running requests have ended and given `blocks`
    /// back, each taken to generate what others lately have.
    fn until_freed(&self, slots: usize, blocks: u32, decoding: usize) -> f64 {
        let typical = self.typical_output.unwrap_or(TYPICAL_OUTPUT);
        let step = self.pace.decode_step_seconds(self.running.len());
        let mut ends: Vec<(f64, u32)> = self
            .running
            .iter()
            .map(|s| {
                // One past what is typical is on its way to an unknown end:
                // some more, not none.
                let more = typical.saturating_sub(s.generated).max(typical / 4);
                let left = more.min(s.output_left).max(1);
                let prompt = self.pace.prompt_seconds(s.prompt_left, decoding);
                (prompt + f64::from(left) * step, s.blocks)
            })
            .collect();
        ends.sort_by(|a, b| a.0.total_cmp(&b.0));
        let (mut ended, mut freed, mut last) = (0, 0, 0.0);
        for (at, held) in ends {
            if ended >= slots && freed >= blocks {
                break;
            }
            (ended, freed, last) = (ended + 1, freed + held, at);
        }
        // Not enough by the end of all of them: those that wait run first.
        let rounds = slots.saturating_sub(ended).max(usize::from(freed < blocks));
        last + rounds as f64 * f64::from(typical) * step
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;
    use crate::request::RequestId;

    /// Three slots over 400 blocks of 256, whose prompts run at 1,000
    /// tokens a second and whose decode steps take 20 ms.
    fn outlook() -> Outlook {
        let config = SchedulerConfig::new(4096, 256, 3, 0.0, 0)
            .unwrap()
            .with_max_step(Duration::from_millis(300));
        let mut outlook = Outlook::idle(Capacity {
            config,
            blocks: 400,
        });
        for _ in 0..8 {
            let pace = &mut outlook.pace;
            pace.observe_alone(2048, Duration::from_millis(2048));
            for decodes in 1..=3 {
                pace.observe(decodes, 0, Duration::from_millis(20));
                pace.observe(decodes, 256, Duration::from_millis(276));
            }
        }
        outlook
    }

    fn req(prompt: u32) -> NewRequest {
        NewRequest {
            id: RequestId(1),
            prompt_tokens: prompt,
            max_output_tokens: 256,
        }
    }

    fn generating(generated: u32) -> Session {
        Session {
            prompt_left: 0,
            generated,
            output_left: 4096,
            blocks: 100,
        }
    }

    fn loading(prompt_left: u32) -> Session {
        Session {
            prompt_left,
            generated: 0,
            output_left: 4096,
            blocks: 100,
        }
    }

    fn near(a: f64, b: f64) -> bool {
        (a - b).abs() < 0.05 * b
    }

    #[test]
    fn an_idle_worker_takes_as_long_as_what_it_has_to_compute() {
        let o = outlook();
        let cold = o.first_token(&req(30_000), 30_000);
        assert!(cold.room && near(cold.seconds, 30.0), "{cold:?}");
        let cached = o.first_token(&req(30_000), 1000);
        assert!(near(cached.seconds, 1.0), "{cached:?}");
    }

    #[test]
    fn a_short_prompt_does_not_wait_out_a_long_one() {
        let mut o = outlook();
        o.running.push(loading(60_000));
        assert!(near(o.first_token(&req(500), 500).seconds, 1.0));
        // An equal one does take half of every step.
        assert!(near(o.first_token(&req(60_000), 60_000).seconds, 120.0));
    }

    #[test]
    fn beside_a_decoding_session_a_prompt_is_slower() {
        let mut o = outlook();
        o.running.push(generating(10));
        // 256 tokens of prompt in each 276 ms.
        let beside = o.first_token(&req(10_000), 10_000);
        assert!(beside.room);
        assert!((10.4..11.5).contains(&beside.seconds), "{beside:?}");
    }

    #[test]
    fn a_full_worker_is_one_to_wait_for() {
        let mut o = outlook();
        o.typical_output = Some(100);
        o.free_blocks = 400 - 300;
        o.running
            .extend([generating(10), generating(60), generating(20)]);
        let full = o.first_token(&req(100), 100);
        // The second has 40 of 100 left at 20 ms.
        assert!(!full.room);
        assert!((0.8..1.1).contains(&full.seconds), "{full:?}");
        // One more in line waits for the next to end.
        o.expect(&req(100), 100);
        let behind = o.first_token(&req(100), 100);
        assert!(behind.seconds > full.seconds + 0.5, "{behind:?}");
    }

    #[test]
    fn a_free_slot_without_cache_space_is_no_room() {
        let mut o = outlook();
        o.running.push(generating(10));
        o.free_blocks = 50;
        assert!(o.first_token(&req(5000), 5000).room);
        assert!(!o.first_token(&req(20_000), 100).room);
    }

    #[test]
    fn before_anything_is_measured_less_to_compute_is_still_sooner() {
        let config = SchedulerConfig::new(4096, 256, 3, 0.0, 0).unwrap();
        let o = Outlook::idle(Capacity {
            config,
            blocks: 400,
        });
        let seconds = |uncached| o.first_token(&req(30_000), uncached).seconds;
        assert!(seconds(100) < seconds(5000) && seconds(5000) < seconds(30_000));
    }
}
