//! One card's part of a pass.
//!
//! Every card of a model runs this same code. Under a layer split it runs
//! the layers a card has, between taking the streams from the card before
//! and giving them to the one after. Under a tensor split it runs every
//! layer on a part of its heads and channels, and the cards sum their parts
//! of a block's output, which is all they exchange: the sum has the same
//! bits on each, so the streams, and with them the cache rows, the routing
//! and the indexer's picks, are the same on each. Two cards divide the
//! streams of a wide pass by its rows and exchange the blocks' inputs too
//! ([`in_halves`]).

use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream};
use llmcuda_backend::{Backend, Collective};
use llmcuda_cuda::Cuda;
use llmcuda_cuda::comm::Rank;
use llmcuda_cuda::kernels::hy4::{LayerCaches, RowFormat};
use llmcuda_cuda::kernels::hy4_trunk::GEMV_MAX_ROWS;
use llmcuda_gguf::GgufFile;
use llmcuda_kernels::hy4_vision::Hy4VisionWeights;
use llmcuda_kernels::vision::PreprocessedImage;
use llmcuda_model::{Hy4Config, Hy4VisionConfig, ModelConfig};
use smallvec::SmallVec;

use super::dfly::{Drafter, Job, Target};
use super::divided::in_halves;
use super::engram::Hashing;
use super::found::Found;
use super::host::{Input, Placed};
use super::kernels::Kernels;
use super::loader::Loader;
use super::scratch::{MAX_OUTPUTS, Scratch};
use super::share::Share;
use super::state::{HyState, ring, row_format};
use super::steps::{Card, Owed};
use super::vision::HyVision;
use super::weights::{HeadWeights, LayerWeights};
use super::{Limits, Res, err};
use crate::device::cuda::library;

/// An intermediate value of a pass, on one card.
pub struct Seen<'a> {
    pub rank: usize,
    pub stream: &'a Arc<CudaStream>,
    /// llama.cpp's name for it, where it has one.
    pub name: &'a str,
    pub layer: usize,
    /// The value is its first `elements`.
    pub buffer: &'a CudaSlice<f32>,
    pub elements: usize,
}

/// Is shown a pass's intermediate values, from every card's thread. For the
/// tests; a served pass has none.
pub type Tap<'a> = dyn Fn(Seen<'_>) + Sync + 'a;

/// One card's weights, kernels and buffers. Lives on its card's thread.
pub(super) struct Part {
    config: Arc<ModelConfig>,
    hy: Arc<Hy4Config>,
    share: Share,
    kernels: Kernels,
    layers: Vec<LayerWeights>,
    head: Option<HeadWeights>,
    scratch: Scratch,
    /// On the cards with the head, where the server drafts with one.
    drafter: Option<Drafter>,
    /// On the first card, where the model reads images.
    tower: Option<HyVision>,
    /// Positions of a sliding layer's ring.
    ring: usize,
    format: RowFormat,
    /// Whether a layer has a matrix in fp32.
    floats32: bool,
    /// Whether a wide pass's streams are divided between two cards.
    pub divides: bool,
}

impl Part {
    pub fn load(
        rank: &Rank,
        file: &GgufFile,
        config: &Arc<ModelConfig>,
        hy: &Arc<Hy4Config>,
        share: Share,
        limits: Limits,
    ) -> Res<Self> {
        let stream = &rank.stream;
        let loader = Loader {
            stream,
            file,
            config,
            hy,
            share: &share,
        };
        let routed = share
            .layers
            .clone()
            .filter(|&l| l >= hy.leading_dense as usize);
        let formats: Vec<_> = routed.map(|l| loader.formats(l)).collect::<Res<_>>()?;
        let kernels = Kernels::new(rank, config, hy, &share, &formats)?;
        let layers = loader.layers()?;
        let head = match share.layers.end == config.num_layers as usize {
            true => Some(loader.head()?),
            false => None,
        };
        let (rows, positions) = (limits.pass_rows, limits.positions);
        let dense = layers.iter().flat_map(LayerWeights::products);
        let mut dense: Vec<_> = dense.map(|w| (w.rows, w.k)).collect();
        dense.sort_unstable();
        dense.dedup();
        let scratch = Scratch::new(
            stream, &kernels, config, hy, &share, rows, positions, &dense,
        )?;
        Cuda::synchronize(stream).map_err(err)?;
        Ok(Self {
            config: Arc::clone(config),
            hy: Arc::clone(hy),
            kernels,
            floats32: layers.iter().any(LayerWeights::has_fp32_matrix),
            layers,
            head,
            scratch,
            drafter: None,
            tower: None,
            ring: ring(rows),
            format: row_format(config.kv_cache.k)?,
            share,
            divides: true,
        })
    }

    /// Device bytes of the weights.
    pub fn weight_bytes(&self) -> usize {
        let layers = self.layers.iter().map(LayerWeights::bytes);
        layers.sum::<usize>() + self.head.as_ref().map_or(0, HeadWeights::bytes)
    }

    /// Submit the pass `input` over the caches of `states`, and the logits
    /// of its last `outputs` rows.
    pub fn run(
        &mut self,
        rank: &Rank,
        input: &Input,
        states: &[&HyState],
        outputs: usize,
        tap: Option<&Tap<'_>>,
    ) -> Res<()> {
        let stream = &rank.stream;
        let rows = input.rows;
        let pass = input.pass.as_ref().ok_or_else(|| err("an empty pass"))?;
        if rows == 0 || rows > self.scratch.rows || outputs > MAX_OUTPUTS.min(rows) {
            return Err(err(format!(
                "a pass of {rows} rows, {outputs} of them output"
            )));
        }
        let hidden = self.config.hidden_size as usize;
        let streams = self.hy.streams as usize;
        let state_len = rows * streams * hidden;
        let up = &mut self.scratch;
        Cuda::copy_from_host(stream, pass.table(), &mut up.table, 0).map_err(err)?;
        Cuda::copy_from_host(stream, &input.positions, &mut up.positions, 0).map_err(err)?;
        self.kernels
            .attention
            .turns(
                stream,
                &up.positions,
                &mut up.sparse_turns,
                &mut up.window_turns,
                rows,
            )
            .map_err(err)?;
        // They come before a card waits for the one before it, and are done
        // by the time the streams are here.
        let first = self.share.layers.start == 0;
        if first {
            let bytes = rows * input.token_row;
            Cuda::copy_from_pinned(stream, &input.tokens, 0, &mut up.tokens, 0, bytes)
                .map_err(err)?;
            if let Some(rows) = &mut up.images {
                input.upload_images(stream, rows, hidden)?;
            }
        }
        // The n-gram rows come later: they are being gathered.
        let module = |l: &LayerWeights| l.engram.as_ref().map(|e| e.module);
        let last_hashing = self.layers.iter().filter_map(module).next_back();
        if last_hashing.is_some() {
            Cuda::copy_from_host(stream, &input.live, &mut up.live, 0).map_err(err)?;
        } else {
            input.uploaded(rank.comm.rank(), stream)?;
        }
        if first {
            let trunk = &self.kernels.trunk;
            trunk
                .embed(stream, &up.tokens, &mut up.streams, hidden, streams, rows)
                .map_err(err)?;
            for &Placed { from, at, count } in &input.placed {
                let Some(rows) = &up.images else {
                    return Err(err("an image, and no projector was loaded"));
                };
                trunk
                    .place(
                        stream,
                        rows,
                        from,
                        &mut up.streams,
                        at,
                        hidden,
                        streams,
                        count,
                    )
                    .map_err(err)?;
            }
        } else {
            rank.comm.recv_prev(&mut up.streams, 0, state_len)?;
        }

        up.x.always_full = self.floats32 || tap.is_some();
        let (slots, slots_each) = up.slots(stream, rank.comm.rank(), states)?;
        let divided = self.divides
            && tap.is_none()
            && !up.x.always_full
            && rows >= library::RUNS_FROM
            && up.products.by_runs().is_some();
        let divided = divided
            .then(|| in_halves(&rank.comm, rows, hidden))
            .flatten();
        let mut card = Card {
            rank,
            hy: &self.hy,
            kernels: &self.kernels,
            s: &mut self.scratch,
            hidden,
            rows,
            eps: self.hy.rms_eps(),
            partial: self.share.is_partial(),
            apart: false,
            tap,
            divided,
        };
        if self.share.layers.start == 0 {
            card.seen("hc_init", 0, |s| &s.streams, streams * hidden);
        }
        // Whether a layer's n-gram embedding is made in the layer before.
        let ahead = rows <= GEMV_MAX_ROWS;
        let mut owed: Owed<'_> = None;
        for (i, w) in self.layers.iter().enumerate() {
            let layer = self.share.layers.start + i;
            if let Some(engram) = Hashing::of(w, input, last_hashing) {
                match ahead && i > 0 {
                    true => self.kernels.beside.join(stream)?,
                    false => card.hash(stream, engram)?,
                }
                card.end(owed.take(), layer)?;
                card.engram(engram.weights, layer)?;
            }
            let written = owed.is_some();
            card.turn(owed.take(), Some((&w.attn_gate, &w.attn_norm)))?;
            if written {
                card.seen("l_out", layer - 1, |s| &s.streams, streams * hidden);
            }
            card.seen("attn_norm", layer, |s| &s.x.full, hidden);
            let caches = LayerCaches {
                slots: slots.byte_add(i * slots_each),
                format: match w.attn.sliding {
                    true => RowFormat::Half,
                    false => self.format,
                },
                ring: if w.attn.sliding { self.ring } else { 0 },
            };
            card.attention(&w.attn, pass, &caches, layer)?;
            if let Some(drafter) = &mut self.drafter
                && pass.selects()
            {
                drafter.keep_picks(stream, layer, &card.s.hy.picks, rows)?;
            }
            card.turn(Some(&w.attn_post_norm), Some((&w.ffn_gate, &w.ffn_norm)))?;
            card.seen("hc_attn_out", layer, |s| &s.streams, streams * hidden);
            card.seen("ffn_norm", layer, |s| &s.x.full, hidden);
            let next = self.layers.get(i + 1).filter(|_| ahead);
            let next = next.and_then(|w| Hashing::of(w, input, last_hashing));
            card.feed_forward(&w.ffn, layer, next)?;
            owed = Some(&w.ffn_post_norm);
        }
        match &self.head {
            None => {
                card.end(owed, self.share.layers.end)?;
                rank.comm.send_next(&self.scratch.streams, 0, state_len)?;
            }
            Some(head) => {
                card.head_turn(owed, head)?;
                let last = self.share.layers.end - 1;
                card.seen("l_out", last, |s| &s.streams, streams * hidden);
                card.seen("result_norm", 0, |s| &s.x.full, hidden);
                if let Some(drafter) = &mut self.drafter {
                    drafter.keep_hidden(stream, &card.s.x.full, rows)?;
                }
                if outputs > 0 {
                    card.logits(head, outputs)?;
                }
            }
        }
        Ok(())
    }

    /// Find the largest logit of each of the last pass's first `rows` output
    /// rows among this card's tokens, and send them to `found`.
    pub fn best(&mut self, rank: &Rank, rows: usize, found: &Found) -> Res<()> {
        let Some(head) = &self.head else {
            return Ok(());
        };
        let (s, stream) = (&mut self.scratch, &rank.stream);
        let trunk = &self.kernels.trunk;
        trunk
            .best(stream, &s.vocabulary, &mut s.best, head.vocab.len(), rows)
            .map_err(err)?;
        let into = &mut found.best.lock();
        s.best.send(stream, rows, into).map_err(err)?;
        found.sent(stream)
    }

    /// Send this card's logits of output row `row` to `found`.
    pub fn logits(&self, rank: &Rank, row: usize, found: &Found) -> Res<()> {
        let Some(head) = &self.head else {
            return Ok(());
        };
        let (from, stream) = (&self.scratch.vocabulary, &rank.stream);
        let len = head.vocab.len();
        let into = &mut found.logits.lock();
        Cuda::copy_to_pinned(stream, from, row * len, into, 0, len).map_err(err)?;
        found.sent(stream)
    }
}

impl Part {
    /// Make room for the images of a pass on a card that embeds, and load
    /// the tower for images of up to `max_patches` onto the first.
    pub fn add_vision(
        &mut self,
        rank: &Rank,
        cfg: &Hy4VisionConfig,
        weights: &Hy4VisionWeights,
        max_patches: usize,
    ) -> Res<()> {
        let stream = &rank.stream;
        if self.share.layers.start == 0 {
            let room = self.scratch.rows * self.config.hidden_size as usize;
            self.scratch.images = Some(Cuda::alloc_zeros(stream, room).map_err(err)?);
        }
        if rank.comm.rank() == 0 {
            self.tower = Some(HyVision::new(stream, cfg, weights, max_patches)?);
        }
        Cuda::synchronize(stream).map_err(err)
    }

    /// The rows of an image, on the card with the tower.
    pub fn encode(&mut self, image: &PreprocessedImage) -> Res<Option<Vec<f32>>> {
        let trunk = &self.kernels.trunk;
        let tower = self.tower.as_mut();
        tower.map(|tower| tower.encode(trunk, image)).transpose()
    }

    /// Load the drafter `file`, on a card with the head: `embeddings` are the
    /// target's. The cards of a tensor split divide its layers as they do the
    /// target's.
    pub fn add_drafter(&mut self, rank: &Rank, file: &GgufFile, embeddings: &[u8]) -> Res<()> {
        let Some(head) = &self.head else {
            return Ok(());
        };
        let (vocab, cards) = (head.vocab.clone(), self.share.parts);
        let (config, share) = (&self.config, self.share.clone());
        let drafter = Drafter::load(&rank.stream, file, config, embeddings, share, vocab, cards)?;
        let here = |&&l: &&u32| self.share.layers.contains(&(l as usize));
        if let Some(layer) = drafter.target_layers().iter().find(|l| !here(l)) {
            return Err(err(format!(
                "the drafter reads layer {layer}, and the card with the head has layers {:?}",
                self.share.layers
            )));
        }
        self.drafter = Some(drafter);
        Ok(())
    }

    /// Device bytes of the drafter's weights.
    pub fn drafter_bytes(&self) -> usize {
        self.drafter.as_ref().map_or(0, Drafter::weight_bytes)
    }

    /// Submit a draft of `tokens` tokens after `last`, which follows the row
    /// at `state`'s last position, the last pass's kept row `kept`, and send
    /// them to `found`.
    pub fn draft(
        &mut self,
        rank: &Rank,
        state: &HyState,
        kept: usize,
        last: u32,
        tokens: usize,
        found: &Found,
    ) -> Res<()> {
        let (Some(head), Some(drafter)) = (&self.head, &mut self.drafter) else {
            return Ok(());
        };
        let stream = &rank.stream;
        let caches = state.ranks[rank.comm.rank()].lock();
        let first = self.share.layers.start;
        let latents = drafter.target_layers().iter().map(|&layer| {
            let slot = caches.slots(stream).nth(layer as usize - first);
            slot.expect("checked at load").latent
        });
        let latents: SmallVec<[_; 8]> = latents.collect();
        let target = Target {
            trunk: &self.kernels.trunk,
            attention: &self.kernels.attention,
            head: self.kernels.head.as_ref().expect("made with the head"),
            output: &head.output,
        };
        let job = Job {
            tokens,
            last,
            source: state.position() - 1,
            time: state.images.time(state.position()),
            kept,
            sequence: state.id,
            latents: &latents,
            format: self.format,
        };
        drafter.draft(rank, &target, &job)?;
        let into = &mut found.best.lock();
        Cuda::copy_to_pinned(stream, drafter.drafted(), 0, into, 0, tokens * 2).map_err(err)?;
        found.sent(stream)
    }
}
