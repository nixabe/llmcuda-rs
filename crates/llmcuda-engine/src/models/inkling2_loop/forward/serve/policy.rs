//! How many tokens a step drafts, from what steps cost and drafts keep.

use llmcuda_model::DeviceBackend;

use super::super::device;

/// What a trained drafter's blocks have been worth on one sequence, and so
/// how long a block to ask it for next.
///
/// A step that verifies drafts costs more than a plain one whether or not
/// the model keeps them: the drafter's pass, and a row of the model for
/// every drafted token. This drafter has no confidence head to cut a block
/// short by (its file says so, `dflash.has_confidence_head`), so the
/// sequence's own record stands in: how often the first draft is kept, and
/// each later one given those before it. The block asked for is the length
/// with the most expected tokens for its cost, which is no block at all
/// where the model keeps too few — then one draft every few steps keeps
/// the record current, since text changes.
pub(super) struct DraftPolicy {
    /// `kept[j]`: how often draft `j` has been kept when every draft
    /// before it was, as a running average.
    pub(super) kept: [f32; Self::LONGEST],
    /// Steps since the last block, while none is worth asking for.
    idle: u32,
    /// The block to ask for because the last one was kept whole, or zero.
    pub(super) run: usize,
}

impl DraftPolicy {
    /// The longest block the record covers.
    pub(super) const LONGEST: usize = 16;
    /// Where the record starts: high enough that a new sequence drafts.
    pub(super) const PRIOR: f32 = 0.75;
    /// The weight of the newest block in the record.
    const RATE: f32 = 0.2;
    /// Whether a block kept whole is followed by a longer one than the
    /// record asks for. It is on the CUDA build, where it was measured (a
    /// prompt whose drafts were four-fifths kept: 98 tok/s by the record
    /// alone, 108 with it). On the HIP build it is not: on a Radeon RX 9070,
    /// six prompts of 300 to 400 tokens at up to seven drafts, the record
    /// alone was level or ahead on every one — 85–89 / 84–87 / 99–100 /
    /// 99–101 / 118 / 105 tok/s against 82–85 / 80–82 / 97–98 / 97–98 /
    /// 111 / 94 — and growing by two where this doubles was between the
    /// two. The two builds' costs of a block are about the same, so which
    /// is right on the CUDA cards for those prompts is not known.
    pub(super) const GROWS: bool = matches!(device::BACKEND, DeviceBackend::Cuda);
    /// With no block worth asking for, how often one draft is tried anyway.
    pub(super) const PROBE_EVERY: u32 = 8;

    pub(super) fn new() -> Self {
        Self {
            kept: [Self::PRIOR; Self::LONGEST],
            idle: 0,
            run: 0,
        }
    }

    /// Tokens a step is expected to emit with a block of `n`, for what it
    /// costs in plain steps.
    fn worth(&self, n: usize, costs: BlockCosts) -> f32 {
        let mut tokens = 1.0;
        let mut run = 1.0;
        for kept in &self.kept[..n] {
            run *= kept;
            tokens += run;
        }
        tokens / (1.0 + costs.draft + costs.row * n as f32)
    }

    /// The block to ask for this step: between `n_min` and `n_max` tokens,
    /// or none.
    ///
    /// The record's best length, or longer when the last block was kept
    /// whole: text is predictable in stretches, and inside one the record
    /// — an average over the stretches and what lies between them —
    /// undersells a long block. Measured on a prompt whose drafts were
    /// four-fifths kept, the record alone settled near blocks of four and
    /// 98 tok/s where whole blocks reached 108.
    pub(super) fn choose(&mut self, n_min: usize, n_max: usize, costs: BlockCosts) -> usize {
        let n_max = n_max.min(Self::LONGEST);
        let n_min = n_min.max(1);
        // A plain step is one token for one step.
        let mut best = (1.0f32, 0usize);
        for n in n_min..=n_max {
            let worth = self.worth(n, costs);
            if worth > best.0 {
                best = (worth, n);
            }
        }
        if self.run >= n_min && self.run > best.1 {
            best.1 = self.run.min(n_max);
        }
        if best.1 > 0 || n_min > n_max {
            self.idle = 0;
            return best.1;
        }
        self.idle += 1;
        if self.idle < Self::PROBE_EVERY {
            return 0;
        }
        self.idle = 0;
        n_min
    }

    /// The model kept `kept` of a block of `drafted`.
    pub(super) fn observe(&mut self, drafted: usize, kept: usize) {
        let drafted = drafted.min(Self::LONGEST);
        self.run = if Self::GROWS && kept >= drafted {
            2 * drafted + 1
        } else {
            0
        };
        for (j, average) in self.kept[..drafted].iter_mut().enumerate() {
            if j > kept {
                // Never verified: draft `kept` was the one rejected.
                break;
            }
            let outcome = if j < kept { 1.0 } else { 0.0 };
            *average += Self::RATE * (outcome - *average);
        }
    }
}

/// What a block of drafts costs, in plain steps: the drafter's pass, and
/// each token of it (a row the model verifies, and the drafter's own cost
/// of a slot).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct BlockCosts {
    pub(super) draft: f32,
    pub(super) row: f32,
}

impl BlockCosts {
    /// Before a server has timed its own steps. Measured on this model's
    /// serving shape, one sequence after a short prompt
    /// (docs/BENCHMARKS.md): a plain step is 14.1 ms, the drafter 4.5 ms
    /// and 0.6 a token, a verified row 3.9 — 0.32 of a step and 0.32 a
    /// token. A long block is charged a little more than that.
    pub(super) const PRIOR: Self = Self {
        draft: 0.30,
        row: 0.35,
    };
}

/// A line `y = a + b x` through weighted samples, each sample's weight
/// multiplied by [`Self::DECAY`] as a new one arrives: what a step costs
/// moves as a sequence grows, and the fit follows it.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct Line {
    w: f64,
    x: f64,
    xx: f64,
    y: f64,
    xy: f64,
}

impl Line {
    /// About the last fifty samples.
    const DECAY: f64 = 0.98;

    pub(super) fn add(&mut self, x: f64, y: f64) {
        for sum in [
            &mut self.w,
            &mut self.x,
            &mut self.xx,
            &mut self.y,
            &mut self.xy,
        ] {
            *sum *= Self::DECAY;
        }
        self.w += 1.0;
        self.x += x;
        self.xx += x * x;
        self.y += y;
        self.xy += x * y;
    }

    /// The mean of `y`, once there is a sample.
    pub(super) fn mean(&self) -> Option<f64> {
        (self.w > 0.0).then_some(self.y / self.w)
    }

    /// `(a, b)`, once the samples are spread over `x` enough to tell the
    /// slope from the intercept.
    pub(super) fn fit(&self) -> Option<(f64, f64)> {
        if self.w < 4.0 {
            return None;
        }
        let mx = self.x / self.w;
        let spread = self.xx / self.w - mx * mx;
        if spread < 0.25 {
            return None;
        }
        let b = (self.xy / self.w - mx * self.y / self.w) / spread;
        Some((self.y / self.w - b * mx, b))
    }
}

/// [`BlockCosts`] as the server's own steps have taken them, for steps of
/// one width: the model's time against the rows drafts add, and the
/// drafter's time against the tokens it drafts, each a [`Line`].
///
/// A step reads its tokens back, so a host clock around it is its time.
/// The constants it replaces were measured on one card after a short
/// prompt, and a step's parts do not grow alike with the sequence: at
/// 188,518 positions on a Radeon RX 9070 a plain step is 20.5 ms where the
/// drafter's pass, bounded by `--ctx-size-draft`, is not much longer than
/// after a short prompt, and a verify window's rows share one walk of each
/// full-attention cache.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct StepCosts {
    /// Milliseconds of a step's model against its drafted rows.
    pub(super) model: Line,
    /// Milliseconds of a drafter's pass against the tokens it drafted.
    pub(super) drafter: Line,
    /// The last costs both lines gave, kept while they cannot give more.
    pub(super) learned: Option<BlockCosts>,
}

impl StepCosts {
    /// The costs to plan a block by.
    pub(super) fn costs(&mut self) -> BlockCosts {
        if let (Some((plain, row)), Some(pass)) = (self.model.fit(), self.drafter.mean())
            && plain > 0.0
        {
            // The drafter's cost a token where its samples tell it apart
            // from its cost a pass; otherwise all of it a pass.
            let (pass, token) = self
                .drafter
                .fit()
                .filter(|(c, d)| *c >= 0.0 && *d >= 0.0)
                .unwrap_or((pass, 0.0));
            self.learned = Some(BlockCosts {
                draft: (pass / plain).clamp(0.02, 4.0) as f32,
                row: ((row.max(0.0) + token) / plain).clamp(0.02, 4.0) as f32,
            });
        }
        self.learned.unwrap_or(BlockCosts::PRIOR)
    }
}
