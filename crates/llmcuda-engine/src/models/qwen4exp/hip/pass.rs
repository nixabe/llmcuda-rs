//! A pass's public surface: reserving scratch and sequence state, and
//! running one pass or a group of them.

use std::sync::Arc;

use llmcuda_backend::Backend;
use llmcuda_hip::Hip;
use llmcuda_hip::{HipBuffer, HipDevice, HipStream};
use llmcuda_model::config::LayerKind;

use super::{
    Left, Logits, MAX_GROUP, MMA_MIN_EXPERT_POSITIONS, Profile, Qwen4Error, Qwen4Model, Qwen4Pass,
    Qwen4State, Run, Scratch, Waypoint, err, left, recent,
};

impl Qwen4Pass {
    /// A pass of `tokens` positions: grows the model's shared scratch to
    /// cover it.
    pub fn new(
        _ctx: &Arc<HipDevice>,
        stream: &Arc<HipStream>,
        model: &Qwen4Model,
        tokens: usize,
    ) -> Result<Self, Qwen4Error> {
        if tokens == 0 {
            return Err(err("a pass needs at least one position"));
        }
        let mut slot = model.scratch.borrow_mut();
        let stride = slot.as_ref().map_or(0, |s| s.index_stride);
        if slot.as_ref().is_none_or(|s| s.tokens < tokens) {
            *slot = None;
            *slot = Some(Scratch::new(stream, model, tokens, stride)?);
        }
        Ok(Self {
            tokens,
            logits: Hip::alloc_zeros::<f32>(stream, model.config.vocab_size as usize)
                .map_err(err)?,
            left: Left::Nothing,
            row_logits: None,
        })
    }

    /// Positions per pass.
    pub fn tokens(&self) -> usize {
        self.tokens
    }

    /// Whether this pass runs a piece of `rows` positions: its own width
    /// only (a group of it is [`Self::run_group`]'s).
    pub fn takes(&self, rows: usize) -> bool {
        rows == self.tokens
    }

    /// A batched decode step's head. This forward has no batched step
    /// ([`super::MAX_BATCHED_DECODES`] is one), and refuses.
    pub fn enable_batch(
        &mut self,
        _ctx: &Arc<HipDevice>,
        _stream: &Arc<HipStream>,
        _model: &Qwen4Model,
    ) -> Result<(), Qwen4Error> {
        Err(err(
            "this build's qwen4exp forward steps one sequence a pass",
        ))
    }

    /// Whether this forward chooses a greedy token on the device: it does
    /// not, and the serving runtime reads the row and chooses on the host.
    pub const CHOOSES_GREEDY: bool = false;

    /// A greedy token chosen on the device: refused, as
    /// [`Self::CHOOSES_GREEDY`] says.
    pub fn greedy(&mut self, _stream: &Arc<HipStream>) -> Result<i32, Qwen4Error> {
        Err(err("this build's qwen4exp forward chooses on the host"))
    }

    /// [`Self::greedy`] for a batched step: refused, as it is.
    pub fn greedy_batch(
        &mut self,
        _stream: &Arc<HipStream>,
        _out: &mut [i32],
    ) -> Result<(), Qwen4Error> {
        Err(err("this build's qwen4exp forward chooses on the host"))
    }

    /// No batched step ran: none.
    pub fn batch_logits(&self) -> Option<&HipBuffer<f32>> {
        None
    }

    /// A decode step of several sequences: refused, as
    /// [`Self::enable_batch`] is, and leaves no logits, as any run that
    /// fails.
    pub fn run_batch(
        &mut self,
        _stream: &Arc<HipStream>,
        _model: &Qwen4Model,
        _states: &mut [&mut Qwen4State],
        _tokens: &[u32],
    ) -> Result<(), Qwen4Error> {
        self.left = Left::Nothing;
        Err(err(
            "this build's qwen4exp forward steps one sequence a pass",
        ))
    }

    /// Make room to score the indexer blocks of sequences of up to
    /// `max_seq` positions. Grows, never shrinks.
    pub fn reserve(
        &mut self,
        stream: &Arc<HipStream>,
        model: &Qwen4Model,
        max_seq: usize,
    ) -> Result<(), Qwen4Error> {
        let ix = model.indexer;
        let blocks = max_seq / ix.block;
        let mut slot = model.scratch.borrow_mut();
        let s = slot.as_mut().expect("a pass was built");
        if blocks > ix.keep && blocks > s.index_stride {
            let rows = s.tokens.min(super::INDEX_SCORE_ROWS);
            s.index_scores = Hip::alloc_zeros::<f32>(stream, rows * blocks).map_err(err)?;
            s.index_stride = blocks;
        }
        Ok(())
    }

    /// Bytes that [`Self::reserve`] of each of `passes` would ask the device
    /// for: they share one scratch, which the first grows.
    pub fn growth<'a>(
        _passes: impl Iterator<Item = &'a Self>,
        model: &Qwen4Model,
        max_seq: usize,
    ) -> usize {
        let ix = model.indexer;
        let blocks = max_seq / ix.block;
        let slot = model.scratch.borrow();
        let s = slot.as_ref().expect("a pass was built");
        if blocks <= ix.keep || blocks <= s.index_stride {
            return 0;
        }
        size_of::<f32>() * s.tokens.min(super::INDEX_SCORE_ROWS) * blocks
    }

    /// A fresh sequence of up to `max_seq` positions.
    pub fn new_state(
        &self,
        stream: &Arc<HipStream>,
        model: &Qwen4Model,
        max_seq: usize,
    ) -> Result<Qwen4State, Qwen4Error> {
        let c = &model.config;
        let gd = c.gdn;
        let (d, vh, kh) = (
            gd.head_dim as usize,
            gd.value_heads as usize,
            gd.qk_heads as usize,
        );
        let channels = 2 * kh * d + vh * d;
        let a = c.attention;
        let ix = model.indexer;
        let f = |len: usize| Hip::alloc_zeros::<f32>(stream, len).map_err(err);
        let (mut gdn, mut kv, mut index) = (Vec::new(), Vec::new(), Vec::new());
        // The MTP block is one more attention layer, after the trunk's.
        let kinds = (0..c.num_layers)
            .map(|layer| c.layer_kind(layer))
            .chain(model.has_mtp().then_some(LayerKind::GatedAttention));
        for kind in kinds {
            match kind {
                LayerKind::GatedDeltaNet => {
                    gdn.push((f(vh * d * d)?, f(channels * (gd.conv_kernel as usize - 1))?));
                }
                LayerKind::GatedAttention => {
                    let row = c
                        .kv_cache
                        .k
                        .row_bytes(u64::from(a.kv_heads) * u64::from(a.head_dim));
                    let cache = max_seq * row as usize;
                    kv.push((
                        Hip::alloc_zeros::<u8>(stream, cache).map_err(err)?,
                        Hip::alloc_zeros::<u8>(stream, cache).map_err(err)?,
                    ));
                    index.push((f((max_seq / ix.block).max(1) * ix.dim)?, f(ix.dim)?));
                }
            }
        }
        let engram_history = match &model.engram {
            Some(e) => Some(f(e.shape.history() * model.streams.wide())?),
            None => None,
        };
        let mut state = Qwen4State {
            gdn,
            kv,
            kv_q8: model.kv_q8(),
            d_position: Hip::alloc_zeros::<i32>(stream, 2 * MAX_GROUP).map_err(err)?,
            position: 0,
            max_seq,
            engram_history,
            recent: recent::room(model.window()),
            index,
            images: None,
            mtp: match model.has_mtp() {
                true => Some(super::mtp_state::MtpState::new(stream, model)?),
                false => None,
            },
            held: super::mtp_state::Held::new(model),
        };
        // A sequence a drafter runs windows over is taken back to these.
        if model.has_mtp() || model.has_taps() {
            state.make_held(stream)?;
        }
        Ok(state)
    }

    /// That `model` has the vocabulary this pass's logits were made for.
    pub(super) fn fits(&self, model: &Qwen4Model) -> Result<(), Qwen4Error> {
        let vocab = model.config.vocab_size;
        left::made_for(self.logits.len(), 1, vocab)?;
        match &self.row_logits {
            Some(rows) => left::made_for(rows.len(), self.tokens, vocab),
            None => Ok(()),
        }
    }

    /// The logits of the last position of the last run, if it made them: not
    /// a piece that was not asked for any, a window, whose rows are
    /// [`Self::row_logits`], or a run that failed.
    pub fn logits(&self) -> Option<&HipBuffer<f32>> {
        self.left.last().is_ok().then_some(&self.logits)
    }

    /// Run `tokens` — exactly [`Self::tokens`] of them — as the next
    /// positions of `state`, leaving the last position's logits in
    /// [`Self::logits`].
    pub fn run(
        &mut self,
        stream: &Arc<HipStream>,
        model: &Qwen4Model,
        state: &mut Qwen4State,
        tokens: &[u32],
    ) -> Result<(), Qwen4Error> {
        self.run_piece(stream, model, state, tokens, true)
    }

    /// Run `tokens` — a whole number of [`Self::tokens`], at most
    /// [`MAX_GROUP`] passes' worth — as consecutive passes, layer by layer:
    /// every pass through a layer before the next layer. The same
    /// arithmetic as that many calls of [`Self::run`] and the same logits,
    /// with the work done once a layer shared across the passes: their
    /// routed experts run as one product over all their pairs, whose
    /// chunks the passes together fill where one pass leaves them mostly
    /// empty, and a host-memory layer's routed experts are copied to the
    /// device once, not once a pass. Only for passes of
    /// `MMA_MIN_EXPERT_POSITIONS` or more; [`Self::reserve_group`] first.
    pub fn run_group(
        &mut self,
        stream: &Arc<HipStream>,
        model: &Qwen4Model,
        state: &mut Qwen4State,
        tokens: &[u32],
    ) -> Result<(), Qwen4Error> {
        self.run_piece(stream, model, state, tokens, true)
    }

    /// A piece of a prompt, as [`Self::run`] takes it or, of several
    /// passes, [`Self::run_group`]. With `logits`, those of its last
    /// position are left in [`Self::logits`]. Without, as for every piece
    /// but a prompt's last, there are none, and what only they read is not
    /// run: the head, and all of the last layer that the sequence does not
    /// keep. The state is the same bits either way.
    pub fn run_piece(
        &mut self,
        stream: &Arc<HipStream>,
        model: &Qwen4Model,
        state: &mut Qwen4State,
        tokens: &[u32],
        logits: bool,
    ) -> Result<(), Qwen4Error> {
        self.run_piece_profiled(stream, model, state, tokens, logits, None)
    }

    /// [`Self::run_piece`], marking each stage's end in `profile`.
    pub fn run_piece_profiled(
        &mut self,
        stream: &Arc<HipStream>,
        model: &Qwen4Model,
        state: &mut Qwen4State,
        tokens: &[u32],
        logits: bool,
        profile: Option<&mut Profile>,
    ) -> Result<(), Qwen4Error> {
        let logits = if logits {
            Logits::Last
        } else {
            Logits::Nothing
        };
        self.run_inner(
            stream,
            model,
            state,
            tokens,
            profile,
            &mut |_, _, _| {},
            logits,
        )
    }

    /// Make room for [`Self::run_group`] over up to `passes` passes of the
    /// shared scratch's width: a residual a pass after the first, and the
    /// feed-forward's buffers for the passes together. Grows, never
    /// shrinks.
    pub fn reserve_group(
        &mut self,
        stream: &Arc<HipStream>,
        model: &Qwen4Model,
        passes: usize,
    ) -> Result<(), Qwen4Error> {
        if passes > MAX_GROUP {
            return Err(err(format!("a group of at most {MAX_GROUP} passes")));
        }
        let mut slot = model.scratch.borrow_mut();
        let s = slot.as_mut().expect("a pass was built");
        s.grow_group(stream, model, passes)?;
        Ok(())
    }

    /// As [`Self::run`], handing each named intermediate to `on` as it is
    /// produced.
    pub fn run_with_waypoints(
        &mut self,
        stream: &Arc<HipStream>,
        model: &Qwen4Model,
        state: &mut Qwen4State,
        tokens: &[u32],
        on: Waypoint<'_>,
    ) -> Result<(), Qwen4Error> {
        self.run_inner(stream, model, state, tokens, None, on, Logits::Last)
    }

    /// [`Self::run`], marking each stage's end in `profile` when given one.
    pub fn run_profiled(
        &mut self,
        stream: &Arc<HipStream>,
        model: &Qwen4Model,
        state: &mut Qwen4State,
        tokens: &[u32],
        profile: Option<&mut Profile>,
    ) -> Result<(), Qwen4Error> {
        self.run_piece_profiled(stream, model, state, tokens, true, profile)
    }

    /// Every run's body. For [`Logits::EveryRow`] the caller has made
    /// `row_logits`; of any other the tokens are the sequence's for good,
    /// and the MTP block is given them too.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_inner(
        &mut self,
        stream: &Arc<HipStream>,
        model: &Qwen4Model,
        state: &mut Qwen4State,
        tokens: &[u32],
        profile: Option<&mut Profile>,
        on: Waypoint<'_>,
        logits: Logits,
    ) -> Result<(), Qwen4Error> {
        self.left = Left::Nothing;
        self.fits(model)?;
        let t = self.tokens;
        let group = tokens.len() / t;
        if group == 0 || !tokens.len().is_multiple_of(t) {
            return Err(err(format!(
                "this pass runs {t} positions at a time, got {}",
                tokens.len()
            )));
        }
        if group > 1 && t < MMA_MIN_EXPERT_POSITIONS {
            return Err(err(format!(
                "a group is of wide passes; this one runs {t} positions"
            )));
        }
        if state.position + tokens.len() > state.max_seq {
            return Err(err(format!(
                "position {} plus {} exceeds the sequence's {} positions",
                state.position,
                tokens.len(),
                state.max_seq
            )));
        }
        let vocab = model.config.vocab_size;
        if let Some(&bad) = tokens.iter().find(|&&id| id >= vocab) {
            return Err(err(format!("token {bad} is outside the vocabulary")));
        }
        let mut slot = model.scratch.borrow_mut();
        let s = slot.as_mut().expect("a pass was built");
        if s.group_residual.len() + 1 < group {
            return Err(err(format!(
                "a group of {group} passes needs reserve_group first"
            )));
        }
        let mut run = Run {
            stream,
            m: model,
            k: &model.kernels,
            s,
            t,
            pos: state.position,
            pass: 0,
            group: 1,
            profile: profile.map(|p| &*p),
            on,
        };
        run.mark("start")?;
        run.forward(state, tokens, &mut self.logits, logits)?;
        if logits == Logits::EveryRow {
            let rows = self.row_logits.as_ref().expect("made by run_rows");
            run.head_rows(rows)?;
        }

        state.position += tokens.len();
        recent::advance(&mut state.recent, tokens, model.window());
        self.left = match logits {
            Logits::Nothing => Left::Nothing,
            Logits::Last => Left::Last,
            Logits::EveryRow => Left::Rows(t),
        };
        Ok(())
    }
}
