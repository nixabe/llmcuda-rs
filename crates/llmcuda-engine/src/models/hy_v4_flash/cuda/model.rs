//! The model over its cards.

use std::ops::Range;
use std::sync::Arc;

use cudarc::driver::{CudaEvent, CudaStream};
use llmcuda_backend::{Backend, Collective, EventKind};
use llmcuda_cuda::Cuda;
use llmcuda_cuda::comm::{CommConfig, Team};
use llmcuda_cuda::kernels::hy4_dfly::Drafted;
use llmcuda_cuda::kernels::hy4_trunk::Best;
use llmcuda_gguf::GgufFile;
use llmcuda_kernels::hy4_vision::Hy4VisionWeights;
use llmcuda_kernels::vision::PreprocessedImage;
use llmcuda_model::{Hy4Config, Hy4VisionConfig, ModelConfig, SplitMode};

use super::dfly::Drafting;
use super::forward::{Part, Tap};
use super::found::Found;
use super::host::{HostRows, Input, Piece};
use super::scratch::MAX_OUTPUTS;
use super::share::Share;
use super::state::{HyCheckpoint, HyState};
use super::{Limits, MAX_SEQUENCES, Res, err};
use crate::cache::buffer::Home;
use crate::device::cuda::library;

/// Passes a card of a layer split may be ahead of the next one by, each
/// holding its streams in the next one's memory.
const PASSES_AHEAD: usize = 2;

/// A loaded model, on one card or split over several.
pub struct HyModel {
    /// A thread a card, each with its part.
    team: Team<Part>,
    /// Each card's stream and what it holds.
    cards: Vec<(Arc<CudaStream>, Share)>,
    host: HostRows,
    /// What the last passes upload, and which of them is the oldest.
    inputs: Vec<Input>,
    oldest: usize,
    /// How far every card has got, [`Self::steps_ahead`] times.
    marks: Vec<Vec<CudaEvent>>,
    config: Arc<ModelConfig>,
    hy: Arc<Hy4Config>,
    limits: Limits,
    /// Rows the last pass has logits of.
    outputs: usize,
    /// What each card found in them.
    found: Vec<Found>,
    drafting: Option<Drafting>,
}

/// Which layers each card has.
type Ranges = Vec<Range<usize>>;

/// How the cards of a split by `mode` are joined.
pub(crate) fn joined_by(
    config: &ModelConfig,
    hy: &Hy4Config,
    mode: SplitMode,
    limits: Limits,
) -> CommConfig {
    let words = limits.pass_rows * (hy.streams * config.hidden_size) as usize;
    match mode {
        SplitMode::Layer => CommConfig::layer(words, PASSES_AHEAD),
        SplitMode::None | SplitMode::Tensor => {
            let run = library::most_run_rows(limits.pass_rows);
            CommConfig::tensor().with_runs(run * config.hidden_size as usize)
        }
    }
}

/// The most prompt steps to have with `cards` cards at once. The cards of a
/// layer split have a step each, and the first its next; those of a tensor
/// split are all on the same one.
fn steps_ahead(mode: SplitMode, cards: usize) -> usize {
    match mode {
        _ if cards < 2 => 0,
        SplitMode::Layer => cards + 1,
        SplitMode::None | SplitMode::Tensor => 2,
    }
}

impl HyModel {
    /// Load `file` onto the cards `ordinals`, split by `mode`; a layer split
    /// gives each the layers `ranges` says.
    pub fn load(
        ordinals: &[usize],
        mode: SplitMode,
        ranges: &[Range<usize>],
        file: &Arc<GgufFile>,
        config: ModelConfig,
        limits: Limits,
    ) -> Res<Self> {
        let hy = config
            .get::<Hy4Config>()
            .cloned()
            .ok_or_else(|| err(format!("`{}` is not hy_v4_flash", config.architecture)))?;
        super::check(&config, &hy)?;
        let layers = config.num_layers as usize;
        let ranges: Ranges = match mode {
            SplitMode::Layer => ranges.to_vec(),
            SplitMode::None | SplitMode::Tensor => vec![0..layers; ordinals.len()],
        };
        let whole = mode != SplitMode::Layer
            || (ranges.first().is_some_and(|r| r.start == 0)
                && ranges.last().is_some_and(|r| r.end == layers)
                && ranges.windows(2).all(|w| w[0].end == w[1].start));
        if ranges.len() != ordinals.len() || !whole || ranges.iter().any(Range::is_empty) {
            return Err(err(format!(
                "layers {ranges:?} over {} cards",
                ordinals.len()
            )));
        }
        if limits.pass_rows == 0 || limits.pass_rows > hy.serving_pass_rows as usize {
            return Err(err(format!("a pass of {} rows", limits.pass_rows)));
        }
        let (config, hy) = (Arc::new(config), Arc::new(hy));
        let host = HostRows::new(file, &config, &hy)?;
        let comm = joined_by(&config, &hy, mode, limits);
        let mut team = Team::new(ordinals, &comm, |rank| {
            let share = Share::new(mode, rank.comm.rank(), &ranges);
            Part::load(rank, file, &config, &hy, share, limits)
        })?;
        let streams = team.run(|rank, _| Res::Ok(Arc::clone(&rank.stream)))?;
        let ahead = steps_ahead(mode, streams.len());
        // One is written while the cards have yet to read another.
        let inputs = (0..ahead.max(2)).map(|_| host.input(&streams, limits.pass_rows));
        let inputs = inputs.collect::<Res<_>>()?;
        let event = |stream: &Arc<CudaStream>| {
            Cuda::new_event(stream.context(), EventKind::Marker).map_err(err)
        };
        let marks = (0..ahead).map(|_| streams.iter().map(event).collect());
        let marks = marks.collect::<Res<_>>()?;
        let found = streams.iter().enumerate().map(|(i, stream)| {
            let share = Share::new(mode, i, &ranges);
            Found::new(stream, share.vocab(config.vocab_size as usize).len())
        });
        let found = found.collect::<Res<_>>()?;
        let cards = streams.into_iter().enumerate();
        let cards = cards.map(|(i, stream)| (stream, Share::new(mode, i, &ranges)));
        Ok(Self {
            team,
            cards: cards.collect(),
            host,
            inputs,
            oldest: 0,
            marks,
            config,
            hy,
            limits,
            outputs: 0,
            found,
            drafting: None,
        })
    }

    /// The model's configuration, its serving choices included.
    pub fn config(&self) -> &ModelConfig {
        &self.config
    }

    /// Whether two cards of a tensor split divide a wide pass's streams
    /// between them, as they do unless told not to. It changes no bit.
    pub fn divide_streams(&mut self, divide: bool) -> Res<()> {
        self.team.run(|_, part| {
            part.divides = divide;
            Res::Ok(())
        })?;
        Ok(())
    }

    /// Rows of the widest pass.
    pub fn pass_rows(&self) -> usize {
        self.limits.pass_rows
    }

    /// Positions of the longest sequence.
    pub fn positions(&self) -> usize {
        self.limits.positions
    }

    /// Positions a sequence can go back in place, whatever it has written.
    pub fn rows_back(&self) -> usize {
        super::state::rows_back(self.limits.pass_rows)
    }

    /// Device bytes of the weights, a card each.
    pub fn weight_bytes(&mut self) -> Res<Vec<usize>> {
        Ok(self.team.run(|_, part| Res::Ok(part.weight_bytes()))?)
    }

    /// Caches for a sequence of up to `max_seq` positions.
    pub fn new_state(&self, max_seq: usize) -> Res<HyState> {
        if max_seq > self.limits.positions {
            return Err(err(format!(
                "a sequence of {max_seq} positions, where passes are made for {}",
                self.limits.positions
            )));
        }
        HyState::new(
            &self.cards,
            &self.config,
            &self.hy,
            max_seq,
            self.limits.pass_rows,
        )
    }

    /// Room for a checkpoint of one of this model's sequences.
    pub fn new_checkpoint(&self, home: Home) -> Res<HyCheckpoint> {
        HyCheckpoint::new(&self.cards, &self.hy, home)
    }

    /// Save what resuming at `state`'s position needs.
    pub fn save(&self, state: &HyState, into: &mut HyCheckpoint) -> Res<()> {
        state.save(&self.cards, into)
    }

    /// Take `state` back to where `from` was saved.
    pub fn restore(&self, state: &mut HyState, from: &HyCheckpoint) -> Res<()> {
        state.restore(&self.cards, from)
    }

    /// Read the tokens of each sequence that its state has not, in one
    /// pass, and leave the logits of the pass's last `outputs` rows.
    ///
    /// `sequences` has each one's tokens from its first on. The pass is
    /// submitted and may still be running when this returns.
    pub fn forward(&mut self, sequences: &mut [(&[i32], &mut HyState)], outputs: usize) -> Res<()> {
        self.forward_tapped(sequences, outputs, None)
    }

    /// As [`Self::forward`], with `tap` shown each card's intermediate
    /// values.
    pub fn forward_tapped(
        &mut self,
        sequences: &mut [(&[i32], &mut HyState)],
        outputs: usize,
        tap: Option<&Tap<'_>>,
    ) -> Res<()> {
        if sequences.is_empty() || sequences.len() > MAX_SEQUENCES {
            return Err(err(format!("a pass of {} sequences", sequences.len())));
        }
        for (tokens, state) in sequences.iter() {
            if tokens.len() <= state.position() || tokens.len() > state.max_seq() {
                return Err(err(format!(
                    "a pass up to {} of a sequence at {} of {}",
                    tokens.len(),
                    state.position(),
                    state.max_seq()
                )));
            }
        }
        {
            let pieces: Vec<Piece<'_>> = sequences
                .iter()
                .map(|(tokens, state)| Piece {
                    tokens,
                    start: state.position(),
                    images: state.images(),
                })
                .collect();
            let at = self.oldest;
            self.oldest = (at + 1) % self.inputs.len();
            self.host.gather(&pieces, &mut self.inputs[at])?;
            let states: Vec<&HyState> = sequences.iter().map(|(_, state)| &**state).collect();
            let input = &self.inputs[at];
            // The cards start on the layers before the first that hashes,
            // and wait where one reads rows that are still held.
            let held = input.hold();
            let (host, mut gathered) = (&self.host, Ok(()));
            self.team.run_beside(
                |rank, part| part.run(rank, input, &states, outputs, tap),
                || gathered = host.gather_ngrams(&pieces, held),
            )?;
            gathered?;
        }
        if let Some(drafting) = &mut self.drafting {
            drafting.keep(sequences);
        }
        for (tokens, state) in sequences.iter_mut() {
            state.advance(tokens.len() - state.position());
        }
        self.outputs = outputs;
        Ok(())
    }

    /// The likeliest token of each of the last pass's output rows, the
    /// lowest of equals.
    pub fn greedy(&mut self, out: &mut [i32]) -> Res<()> {
        let rows = out.len();
        if rows > self.outputs {
            return Err(err("more rows than the pass has logits of"));
        }
        let found = &self.found;
        self.team
            .run(|rank, part| part.best(rank, rows, &found[rank.comm.rank()]))?;
        let none = Best {
            value: f32::NEG_INFINITY,
            index: u32::MAX,
        };
        let mut best = [none; MAX_OUTPUTS];
        for (tokens, found) in self.own_tokens().zip(&self.found) {
            if tokens.is_empty() {
                continue;
            }
            found.wait()?;
            let mut own = [none; MAX_OUTPUTS];
            found.best(rows, &mut own[..rows])?;
            for (best, own) in best.iter_mut().zip(&own[..rows]) {
                let index = own.index + tokens.start as u32;
                if own.value > best.value || (own.value == best.value && index < best.index) {
                    *best = Best { index, ..*own };
                }
            }
        }
        for (out, best) in out.iter_mut().zip(best) {
            *out = best.index as i32;
        }
        Ok(())
    }

    /// The logits of the last pass's output row `row`, a vocabulary long.
    pub fn logits(&mut self, row: usize, into: &mut [f32]) -> Res<()> {
        if row >= self.outputs || into.len() != self.config.vocab_size as usize {
            return Err(err("logits of a row the pass did not output"));
        }
        let found = &self.found;
        self.team
            .run(|rank, part| part.logits(rank, row, &found[rank.comm.rank()]))?;
        for (tokens, found) in self.own_tokens().zip(&self.found) {
            if !tokens.is_empty() {
                found.wait()?;
                found.logits(&mut into[tokens])?;
            }
        }
        Ok(())
    }

    /// The tokens each card has the logits of: none without the head.
    fn own_tokens(&self) -> impl Iterator<Item = Range<usize>> {
        let (layers, vocab) = (self.config.num_layers, self.config.vocab_size);
        self.cards.iter().map(move |(_, share)| {
            let last = share.layers.end == layers as usize;
            if last {
                share.vocab(vocab as usize)
            } else {
                0..0
            }
        })
    }

    /// The most prompt steps to have with the cards at once, where there are
    /// several.
    pub fn steps_ahead(&self) -> usize {
        self.marks.len()
    }

    /// Note how far the cards' work goes now as mark `slot`, one of
    /// [`Self::steps_ahead`].
    pub fn mark(&mut self, slot: usize) -> Res<()> {
        let cards = self.cards.iter().zip(&self.marks[slot]);
        cards
            .map(|((stream, _), event)| Cuda::record_event(event, stream))
            .try_for_each(|noted| noted.map_err(err))
    }

    /// Wait for every card to get as far as mark `slot` was noted at.
    pub fn reach(&self, slot: usize) -> Res<()> {
        let mut events = self.marks[slot].iter();
        events.try_for_each(|event| Cuda::synchronize_event(event).map_err(err))
    }

    /// Wait for every card to finish what it was given.
    pub fn synchronize(&self) -> Res<()> {
        for (stream, _) in &self.cards {
            Cuda::synchronize(stream).map_err(err)?;
        }
        Ok(())
    }
}

impl HyModel {
    /// Read images from here on, with the projector in `file`, of up to
    /// `max_patches` patches each. The tower goes onto the first card.
    pub fn add_vision(&mut self, file: &GgufFile, max_patches: usize) -> Res<()> {
        let cfg = Hy4VisionConfig::from_gguf(file, &self.config).map_err(err)?;
        let weights = Hy4VisionWeights::from_gguf(file, &cfg).map_err(err)?;
        self.team
            .run(|rank, part| part.add_vision(rank, &cfg, &weights, max_patches))?;
        let stream = &self.cards[0].0;
        for input in &mut self.inputs {
            self.host
                .read_images(stream, input, self.limits.pass_rows)?;
        }
        Ok(())
    }

    /// The rows the model reads of `image`, `[tokens][hidden]`, a newline's
    /// at the end of each line. For [`HyState::set_images`].
    pub fn encode(&mut self, image: &PreprocessedImage) -> Res<Arc<[f32]>> {
        let of_each = self.team.run(|_, part| part.encode(image))?;
        let rows = of_each.into_iter().flatten().next();
        rows.map(Arc::from)
            .ok_or_else(|| err("an image, and no projector was loaded"))
    }

    /// Draft with the DFly drafter in `file` from here on; `target` is this
    /// model's own file.
    pub fn add_drafter(&mut self, file: &GgufFile, target: &GgufFile) -> Res<()> {
        let config = llmcuda_model::DflyConfig::from_gguf(file, &self.config).map_err(err)?;
        let embeddings = target.tensor_bytes("token_embd.weight");
        let embeddings = embeddings.ok_or_else(|| err("the file has no token embedding"))?;
        self.team
            .run(|rank, part| part.add_drafter(rank, file, embeddings))?;
        let found = self.cards.iter().map(|(stream, _)| Found::new(stream, 0));
        self.drafting = Some(Drafting::new(found.collect::<Res<_>>()?, &config));
        Ok(())
    }

    /// Device bytes of the drafter's weights, a card each.
    pub fn drafter_bytes(&mut self) -> Res<Vec<usize>> {
        Ok(self.team.run(|_, part| Res::Ok(part.drafter_bytes()))?)
    }

    /// The most tokens a draft has; none without a drafter.
    pub fn max_draft_tokens(&self) -> usize {
        self.drafting.as_ref().map_or(0, Drafting::most)
    }

    /// Draft `out.len()` tokens after `last`, the token that follows what
    /// `state` has read. `false` where that cannot be: the last pass did not
    /// have the state's last row among its last eight.
    pub fn draft(&mut self, state: &HyState, last: i32, out: &mut [Drafted]) -> Res<bool> {
        let Some(drafting) = &self.drafting else {
            return Ok(false);
        };
        let Some(kept) = drafting.row_of(state) else {
            return Ok(false);
        };
        if out.is_empty() {
            return Ok(false);
        }
        self.team.run(|rank, part| {
            let found = &drafting.found[rank.comm.rank()];
            part.draft(rank, state, kept, last as u32, out.len(), found)
        })?;
        // Every card with the head has them all.
        drafting.read(out)?;
        Ok(true)
    }
}
