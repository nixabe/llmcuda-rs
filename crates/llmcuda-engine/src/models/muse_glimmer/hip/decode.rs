//! Steps of several sequences, and drafted windows, as rows of one pass.

use std::sync::Arc;

use llmcuda_hip::HipStream;
use smallvec::SmallVec;

use super::super::{Res, err};
use super::model::MuseModel;
use super::pass::{DECODE_SPANS, MAX_BATCHED_DECODES, MAX_VERIFY_ROWS, MusePass, Rows, Tap};
use super::state::MuseState;
use super::weights::MMA_MIN_COLUMNS;

impl MusePass {
    /// One decode step: `tokens[i]` is the next token of `states[i]`, each
    /// a different sequence. Leaves a row of logits a sequence.
    pub fn decode(
        &mut self,
        stream: &Arc<HipStream>,
        model: &MuseModel,
        states: &mut [&mut MuseState],
        tokens: &[u32],
    ) -> Res<()> {
        self.decode_tapped(stream, model, states, tokens, None)
    }

    /// [`Self::decode`], with `tap`, if given, shown the residual stream
    /// after each layer, a row a sequence.
    pub fn decode_tapped(
        &mut self,
        stream: &Arc<HipStream>,
        model: &MuseModel,
        states: &mut [&mut MuseState],
        tokens: &[u32],
        tap: Option<Tap<'_>>,
    ) -> Res<()> {
        self.begin(model)?;
        let m = tokens.len();
        if m == 0 || m != states.len() || m > MAX_BATCHED_DECODES {
            return Err(err(format!(
                "a decode step of {m} tokens for {} sequences",
                states.len()
            )));
        }
        let mut segs: SmallVec<[(usize, usize); MAX_BATCHED_DECODES]> = SmallVec::new();
        for (row, s) in states.iter().enumerate() {
            if s.position >= s.max_seq {
                return Err(err("a sequence at its last position"));
            }
            segs.push((row, s.position));
        }
        {
            let view: SmallVec<[&MuseState; MAX_BATCHED_DECODES]> =
                states.iter().map(|s| &**s).collect();
            self.table(stream, model, &view)?;
        }
        self.segments(stream, &segs)?;
        self.rows_pass(stream, model, tokens, m, Rows::Decode, tap)?;
        for s in states.iter_mut() {
            s.advance(1);
        }
        self.head(stream, model, 0, m, m < MMA_MIN_COLUMNS)
    }

    /// `tokens` at `state`'s next positions, a row each, by the decode
    /// step's arithmetic: the verify pass of a speculative step. At most
    /// [`MAX_BATCHED_DECODES`] rows. The state advances past every row; a
    /// caller that keeps fewer takes it back with
    /// [`MuseState::rewind_in_place`].
    pub fn verify(
        &mut self,
        stream: &Arc<HipStream>,
        model: &MuseModel,
        state: &mut MuseState,
        tokens: &[u32],
        tap: Option<Tap<'_>>,
    ) -> Res<()> {
        self.begin(model)?;
        let m = tokens.len();
        if m == 0 || m > MAX_BATCHED_DECODES {
            return Err(err(format!(
                "a verify pass of {m} rows; at most {MAX_BATCHED_DECODES}"
            )));
        }
        if state.position + m > state.max_seq {
            return Err(err(format!(
                "{} positions past a sequence of {}",
                state.position + m,
                state.max_seq
            )));
        }
        self.table(stream, model, &[&*state])?;
        self.segments(stream, &[(0, state.position)])?;
        self.rows_pass(stream, model, tokens, 1, Rows::Decode, tap)?;
        state.advance(m);
        self.head(stream, model, 0, m, m < MMA_MIN_COLUMNS)
    }

    /// Several sequences' rows in one pass: `counts[i]` of `tokens`, in
    /// order, at `states[i]`'s next positions. At most the pass's rows
    /// ([`Self::with_rows`]). Every state advances past its rows.
    pub fn verify_many(
        &mut self,
        stream: &Arc<HipStream>,
        model: &MuseModel,
        states: &mut [&mut MuseState],
        tokens: &[u32],
        counts: &[usize],
        tap: Option<Tap<'_>>,
    ) -> Res<()> {
        self.begin(model)?;
        let m = tokens.len();
        if m == 0
            || m > self.rows
            || counts.len() != states.len()
            || counts.len() > self.rows
            || counts.contains(&0)
            || counts.iter().sum::<usize>() != m
        {
            return Err(err(format!(
                "a verify pass of {m} rows in {} runs of {counts:?}; at most {}",
                states.len(),
                self.rows
            )));
        }
        let mut segs: SmallVec<[(usize, usize); MAX_VERIFY_ROWS]> = SmallVec::new();
        let mut row = 0;
        for (s, &c) in states.iter().zip(counts) {
            if s.position + c > s.max_seq {
                return Err(err(format!(
                    "{} positions past a sequence of {}",
                    s.position + c,
                    s.max_seq
                )));
            }
            segs.push((row, s.position));
            row += c;
        }
        {
            let view: SmallVec<[&MuseState; MAX_VERIFY_ROWS]> =
                states.iter().map(|s| &**s).collect();
            self.table(stream, model, &view)?;
        }
        self.segments(stream, &segs)?;
        self.rows_pass(stream, model, tokens, segs.len(), Rows::Verify, tap)?;
        for (s, &c) in states.iter_mut().zip(counts) {
            s.advance(c);
        }
        self.head(stream, model, 0, m, m < MMA_MIN_COLUMNS)
    }

    /// The layers over a decode or verify pass's rows, whose segments are
    /// set: the decode step's body.
    fn rows_pass(
        &mut self,
        stream: &Arc<HipStream>,
        model: &MuseModel,
        tokens: &[u32],
        segments: usize,
        kind: Rows,
        tap: Option<Tap<'_>>,
    ) -> Res<()> {
        let most = match kind {
            Rows::Decode => MAX_BATCHED_DECODES,
            Rows::Verify => MAX_VERIFY_ROWS,
        };
        let m = tokens.len();
        if m == 0 || m > most.min(self.rows) {
            return Err(err(format!(
                "{m} rows in a pass of {}",
                most.min(self.rows)
            )));
        }
        self.layers(
            stream,
            model,
            tokens,
            &[],
            segments,
            DECODE_SPANS,
            true,
            tap,
        )
    }
}
