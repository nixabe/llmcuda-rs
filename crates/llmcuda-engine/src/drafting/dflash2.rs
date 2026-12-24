//! What a DFlash2 draft pass works out on the host, for every trunk and
//! backend that runs one.

use llmcuda_model::Dflash2Config;

/// Rows a draft pass over several blocks takes at most, and so blocks.
pub(crate) const MAX_BLOCK_ROWS: usize = 16;

/// The drafter's sizes and constants, as its launches take them.
#[derive(Debug, Clone, Copy)]
pub(crate) struct DraftSizes {
    /// Hidden width.
    pub(crate) n: usize,
    pub(crate) heads: usize,
    pub(crate) kv_heads: usize,
    /// Of one head.
    pub(crate) dim: usize,
    /// Of a row's queries.
    pub(crate) qd: usize,
    /// Of a row's keys, and of its values.
    pub(crate) kv: usize,
    pub(crate) ffn: usize,
    /// Of a row's dynamic convolution weights.
    pub(crate) conv: usize,
    /// Channels that share one.
    pub(crate) group: usize,
    /// Positions a row attends, itself among them.
    pub(crate) window: usize,
    /// Of the selector's pairwise term.
    pub(crate) rank: usize,
    /// Candidates a row.
    pub(crate) top_k: usize,
    pub(crate) vocab: usize,
    pub(crate) eps: f32,
    pub(crate) theta: f32,
}

impl DraftSizes {
    pub(crate) fn new(c: &Dflash2Config) -> Self {
        Self {
            n: c.hidden_size as usize,
            heads: c.num_q_heads as usize,
            kv_heads: c.num_kv_heads as usize,
            dim: c.head_dim as usize,
            qd: c.q_dim() as usize,
            kv: c.kv_dim() as usize,
            ffn: c.ffn_size as usize,
            conv: c.conv_dim() as usize,
            group: c.conv_group as usize,
            window: c.sliding_window as usize,
            rank: c.selector_rank as usize,
            top_k: c.selector_top_k as usize,
            vocab: c.vocab_size as usize,
            eps: c.rms_eps,
            theta: c.rope_theta,
        }
    }
}

/// One sequence's block, as asked for.
pub(crate) struct WantedBlock {
    /// The committed token: the block's first row.
    pub(crate) id_last: i32,
    /// Tokens to draft after it.
    pub(crate) n_draft: usize,
    /// Whether its context reaches its position.
    pub(crate) reached: bool,
}

/// One block that drafts, and where its rows are among the pass's.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct LiveBlock {
    /// Its index among the blocks asked for.
    pub(crate) index: usize,
    pub(crate) first: usize,
    /// The committed token and its drafts.
    pub(crate) rows: usize,
}

/// The blocks of a pass that draft.
#[derive(Debug)]
pub(crate) struct BlockLayout {
    live: [LiveBlock; MAX_BLOCK_ROWS],
    lives: usize,
    /// Rows of all of them.
    pub(crate) rows: usize,
}

impl BlockLayout {
    /// Lay the blocks that draft one after another: those that ask for
    /// tokens and whose context reaches them. At most one trained block of
    /// rows in all.
    pub(crate) fn new(
        c: &Dflash2Config,
        wanted: impl Iterator<Item = WantedBlock>,
    ) -> Result<Self, &'static str> {
        let block_size = c.block_size as usize;
        let mut layout = Self {
            live: [LiveBlock::default(); MAX_BLOCK_ROWS],
            lives: 0,
            rows: 0,
        };
        for (index, block) in wanted.enumerate() {
            if block.n_draft == 0 || !block.reached {
                continue;
            }
            if block.n_draft >= block_size {
                return Err("a draft is between one token and the block less one");
            }
            if block.id_last < 0 || block.id_last as u32 >= c.vocab_size {
                return Err("the committed token is outside the vocabulary");
            }
            let rows = block.n_draft + 1;
            if layout.rows + rows > block_size.min(MAX_BLOCK_ROWS) {
                return Err("more rows than one draft pass takes");
            }
            layout.live[layout.lives] = LiveBlock {
                index,
                first: layout.rows,
                rows,
            };
            layout.lives += 1;
            layout.rows += rows;
        }
        Ok(layout)
    }

    pub(crate) fn blocks(&self) -> &[LiveBlock] {
        &self.live[..self.lives]
    }
}

/// Which positions a sequence's context caches hold: what a context is
/// beside its buffers.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct HeldPositions {
    /// The position of the buffers' first row, which goes up as they slide.
    pub(crate) base: usize,
    /// Where the context was started.
    start: usize,
    /// One past the last injected position.
    pub(crate) end: usize,
}

impl HeldPositions {
    /// The first position held: a row before it has slid out, or was never
    /// this sequence's.
    pub(crate) fn first(&self) -> usize {
        self.start.max(self.base)
    }

    /// Whether the context reaches `position` with something behind it.
    pub(crate) fn reaches(&self, position: usize) -> bool {
        self.end == position && self.end > self.start
    }

    /// Hold nothing, and expect context from `position` on.
    pub(crate) fn restart(&mut self, position: usize) {
        self.base = position;
        self.start = position;
        self.end = position;
    }

    /// Go back to `position`, for a sequence that begins as the one that was
    /// held did, up to there. Where nothing before `position` is held any
    /// more, or it was never reached, the context starts over there: left
    /// as it was it would still name rows past `position`, which are the
    /// other sequence's, and a later resume could take them for its own.
    pub(crate) fn resume(&mut self, position: usize) {
        if self.first() < position && position <= self.end {
            self.end = position;
        } else {
            self.restart(position);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config() -> Dflash2Config {
        Dflash2Config {
            num_layers: 1,
            hidden_size: 256,
            num_q_heads: 4,
            num_kv_heads: 2,
            head_dim: 64,
            ffn_size: 512,
            rms_eps: 1e-6,
            rope_theta: 1e4,
            sliding_window: 128,
            causal: false,
            target_layers: vec![1],
            block_size: 8,
            conv_kernel: 3,
            conv_group: 32,
            selector_rank: 16,
            selector_top_k: 8,
            mask_token: 9,
            vocab_size: 10,
        }
    }

    fn wanted(id_last: i32, n_draft: usize, reached: bool) -> WantedBlock {
        WantedBlock {
            id_last,
            n_draft,
            reached,
        }
    }

    #[test]
    fn blocks_that_draft_nothing_take_no_rows() {
        let asked = [
            wanted(1, 0, true),
            wanted(2, 3, true),
            wanted(3, 2, false),
            wanted(4, 2, true),
        ];
        let layout = BlockLayout::new(&config(), asked.into_iter()).unwrap();
        let laid: Vec<_> = layout
            .blocks()
            .iter()
            .map(|b| (b.index, b.first, b.rows))
            .collect();
        assert_eq!(laid, [(1, 0, 4), (3, 4, 3)]);
        assert_eq!(layout.rows, 7);
    }

    #[test]
    fn a_pass_takes_one_trained_block_of_rows() {
        let c = config();
        let lay = |asked: Vec<WantedBlock>| BlockLayout::new(&c, asked.into_iter());
        assert!(lay(vec![wanted(1, 7, true)]).is_ok());
        assert!(lay(vec![wanted(1, 8, true)]).is_err());
        assert!(lay(vec![wanted(1, 4, true), wanted(1, 3, true)]).is_err());
        assert!(lay(vec![wanted(10, 1, true)]).is_err());
        assert!(lay(vec![wanted(-1, 1, true)]).is_err());
    }

    const WINDOW: usize = 128;
    const PIECE: usize = 32;
    /// `Dflash2Config::cache_rows` for that window, pieces and a block of 8.
    const CAP: usize = WINDOW + 2 * (PIECE + 8);

    /// A context without its buffers: which token each position's row was
    /// last made from. A sequence is its tokens, and two that share a prefix
    /// have other tokens after it.
    #[derive(Clone)]
    struct Context {
        held: HeldPositions,
        rows: Vec<i32>,
    }

    impl Context {
        /// A step's or a piece's rows given to it, as the serving runtime
        /// does (`Drafter::keep`) and the buffers take them (`make_room`).
        fn keep(&mut self, tokens: &[i32], from: usize, to: usize) {
            if self.held.end != from {
                self.held.restart(from);
            }
            if to - self.held.base > CAP {
                self.held.base = from - (WINDOW - 1);
            }
            self.rows[from..to].copy_from_slice(&tokens[from..to]);
            self.held.end = to;
            self.check(tokens);
        }

        /// Prefill `tokens[from..to]` of the prompt `tokens`, whose last
        /// window alone is given to the drafter.
        fn prefill(&mut self, tokens: &[i32], from: usize, to: usize) {
            let tapped = tokens.len().saturating_sub(WINDOW);
            let mut at = from;
            while at < to {
                let end = (at + PIECE).min(to);
                if tapped < end {
                    self.keep(tokens, at.max(tapped), end);
                }
                at = end;
            }
        }

        /// Every row that counts as context is `tokens`' own.
        fn check(&self, tokens: &[i32]) {
            let held = self.held.first()..self.held.end;
            assert_eq!(self.rows[held.clone()], tokens[held.clone()], "{held:?}");
        }
    }

    /// A sequence of a 600-token prompt and 400 decoded one a step, ended.
    fn ended() -> Context {
        let tokens = vec![1; 1000];
        let mut context = Context {
            held: HeldPositions::default(),
            rows: vec![0; 4000],
        };
        context.prefill(&tokens[..600], 0, 600);
        assert_eq!(context.held.first(), 600 - WINDOW);
        for at in 600..1000 {
            context.keep(&tokens, at, at + 1);
        }
        assert!(context.held.first() + WINDOW - 1 <= 999);
        context
    }

    /// A prompt that shares `shared` tokens with the one before it and has
    /// `new` of its own.
    fn prompt(before: &[i32], shared: usize, new: usize) -> Vec<i32> {
        let own = before.last().expect("not empty") + 1;
        let mut tokens = before[..shared].to_vec();
        tokens.resize(shared + new, own);
        tokens
    }

    #[test]
    fn a_resumed_sequence_drafts_from_the_context_before_it() {
        let ended = ended();
        let first = ended.held.first();
        let resumed = |at: usize, new: usize| {
            let tokens = prompt(&[1; 1000], at, new);
            let mut context = ended.clone();
            context.held.resume(at);
            context.check(&tokens);
            assert_eq!(context.held.reaches(at), at > first);
            context.prefill(&tokens, at, tokens.len());
            assert!(context.held.reaches(tokens.len()));
            context.held.first()
        };
        // Where the sequence ended or a little before, and text within a
        // window: rows from before it stay, and a window of them in all.
        assert_eq!(resumed(1000, 1), first);
        for (at, new) in [(1000, 1), (990, 40), (1000, WINDOW)] {
            assert!(resumed(at, new) < at);
            assert!(resumed(at, new) + WINDOW - 1 <= at + new);
        }
        // More text than a window: the prompt's last window alone, whose
        // rows do not follow those behind it.
        assert_eq!(resumed(1000, WINDOW + 1), 1001);
        assert_eq!(resumed(990, 500), 1490 - WINDOW);
        // Further back than the context holds: from there on, though the
        // tapped window begin where the ended sequence's rows stop.
        assert_eq!(resumed(400, 20), 400);
        assert_eq!(resumed(first, 20), first);
        assert_eq!(resumed(400, 600 + WINDOW), 1000);
    }

    /// A request resumed, cancelled `run` positions into its prefill, and
    /// resumed itself: whatever the first was given, no row the second
    /// counts as context is another sequence's.
    #[test]
    fn no_row_of_another_sequence_counts_as_context() {
        let ended = ended();
        for at in (1..=1000).step_by(37).chain([999, 1000]) {
            for new in [1, 20, WINDOW, 300, 1000] {
                let tokens = prompt(&[1; 1000], at, new);
                for run in [0, 1, new / 2, new] {
                    let mut cancelled = ended.clone();
                    cancelled.held.resume(at);
                    cancelled.prefill(&tokens, at, at + run);
                    let reached = at + run;
                    for back in [0, 1, 40, 200] {
                        let again = reached.saturating_sub(back).max(1);
                        for more in [1, WINDOW + 50] {
                            let tokens = prompt(&tokens, again, more);
                            let mut context = cancelled.clone();
                            context.held.resume(again);
                            context.check(&tokens);
                            context.prefill(&tokens, again, tokens.len());
                            assert!(context.held.reaches(tokens.len()));
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn a_context_never_given_a_row_reaches_nothing() {
        let mut held = HeldPositions::default();
        assert!(!held.reaches(0));
        for at in [0, 700] {
            held.resume(at);
            assert!(!held.reaches(at));
            assert_eq!((held.first(), held.end), (at, at));
        }
    }
}
