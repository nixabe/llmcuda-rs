//! The vision tower on the device: a preprocessed image to the rows the
//! language model takes in place of its placeholders' embeddings.
//!
//! The reference, and the tower's provenance in llama.cpp, is
//! [`llmcuda_kernels::pixtral_vision`]. This is that pipeline with
//! contractions of binary16 by binary16 on the vendor library, their sums in
//! fp32, and the residual stream in fp32 throughout. What the reference does
//! by moving rows, this does by where rows sit: they are in cell order, the
//! four patches of a 2×2 cell together, so that a cell is one long row of
//! the merger, whose columns are put in that order as it is loaded, and the
//! tokens come out in raster order by themselves.
//!
//! **Memory.** The tower runs between two steps, never beside a pass, so it
//! works in the pass's scratch ([`NemoPass::scratch`](super::NemoPass)), and
//! its rows leave for the host, where the embeddings of a prompt's tokens are
//! too. What it holds itself is its weights, the blocks' matrices as the file
//! stores them; or, on demand, not even those: they stay in page-locked host
//! memory and pass through the scratch a block at a time.
//!
//! **Two cards** with half of every layer each may have half of every block
//! of the tower too: half of the heads, and half of the feed-forward's inner
//! columns. Both have the whole residual stream, the same bits of it, and add
//! to it what the two of them made (`encode.rs`).

mod encode;
mod side;
mod weights;

use std::collections::HashMap;
use std::sync::Arc;

use cudarc::driver::CudaStream;
use half::f16;
use llmcuda_backend::{Backend, Gemm};
use llmcuda_cuda::Cuda;
use llmcuda_cuda::comm::Pair;
use llmcuda_cuda::kernels::pixtral::PixtralKernels;
use llmcuda_cuda::kernels::vision::VisionKernels;
use llmcuda_cuda::kernels::vision_attention::{RowRuns, VisionAttention};
use llmcuda_cuda::{Comm, CommConfig};
use llmcuda_gguf::GgufFile;
use llmcuda_kernels::vision::PreprocessedImage;
use llmcuda_model::PixtralConfig;

use super::scratch::{Layout, Part, Scratch};
use super::{Res, err};
use crate::cache::buffer::Home;
pub(in crate::models::nemochonk) use weights::Share;
use weights::Weights;

/// Scratch offered to the library.
const WORKSPACE_BYTES: usize = 4 << 20;
/// Elements a run of a sum may have between the cards of [`Workspace`]: what
/// those of a server's passes have room for.
const RUN_ELEMENTS: usize = 768 * 3072;

/// The parts of the scratch an encode works in, for images of up to
/// [`Self::patches`]. The same on both of two cards.
struct Parts {
    patches: usize,
    /// The residual stream `[patches][hidden]`.
    x: Part<f32>,
    /// What a block reads of it.
    normed: Part<f16>,
    /// Of two cards: what this one has made of what is added to the stream,
    /// and the sum of both.
    made: Part<u16>,
    summed: Part<f32>,
    /// The two matrices at hand in binary16.
    halves: [Part<u16>; 2],
    /// A block's matrices, on demand.
    staged: Part<u8>,
    /// Pixels, and their embedding before its norm.
    pixels: Part<f16>,
    embedded: Part<f32>,
    /// `[patches][queries, keys, values]`, and the attention's output.
    qkv: Part<f16>,
    mixed: Part<f16>,
    /// `[patches][gate, up]`, and what comes of them.
    gated: Part<f16>,
    inner: Part<f16>,
    /// The merger's rows, the adapter's inner ones and its output.
    merged: Part<u16>,
    adapted: Part<f16>,
    out: Part<f32>,
}

impl Parts {
    fn new(
        to: &mut Layout,
        cfg: &PixtralConfig,
        cards: usize,
        patches: usize,
        staged: usize,
    ) -> Self {
        let (h, p) = (cfg.hidden_size as usize, cfg.projection_dim as usize);
        let (own, f) = (h / cards, cfg.ffn_size as usize / cards);
        let cells = patches / 4;
        let (x, normed) = (to.part(patches * h), to.part(patches * h));
        let both = if cards > 1 { patches * h } else { 0 };
        let (made, summed) = (to.part(both), to.part(both));
        let halves = [to.part((3 * own).max(2 * f) * h), to.part(own.max(f) * h)];
        let staged = to.part(staged);
        let (pixels, embedded) = to.over(|to| {
            let elems = cfg.patch_elems() as usize;
            (to.part(patches * elems), to.part(patches * h))
        });
        let (qkv, mixed) = to.over(|to| (to.part(patches * 3 * own), to.part(patches * own)));
        let (gated, inner) = to.over(|to| (to.part(patches * 2 * f), to.part(patches * f)));
        let (merged, adapted, out) =
            to.over(|to| (to.part(cells * h), to.part(cells * p), to.part(cells * p)));
        Self {
            patches,
            x,
            normed,
            made,
            summed,
            halves,
            staged,
            pixels,
            embedded,
            qkv,
            mixed,
            gated,
            inner,
            merged,
            adapted,
            out,
        }
    }
}

/// What a card's share of a tower costs, for a plan.
#[derive(Debug, Clone, Copy)]
pub(in crate::models::nemochonk) struct TowerBytes {
    /// Its weights with the blocks on the card.
    pub(in crate::models::nemochonk) weights: usize,
    /// The part of them that on demand is in host memory.
    pub(in crate::models::nemochonk) blocks: usize,
    /// The scratch an encode works in, on demand and not.
    pub(in crate::models::nemochonk) scratch: [usize; 2],
}

/// What one card has of a tower.
struct Side {
    stream: Arc<CudaStream>,
    weights: Weights,
    kernels: PixtralKernels,
    vision: VisionKernels,
    attention: VisionAttention,
    /// All of an image's rows, which attend to each other.
    whole: RowRuns,
    library: <Cuda as Gemm>::GemmLibrary,
    /// By shape, as images bring them.
    plans: HashMap<side::Product, <Cuda as Gemm>::GemmPlan>,
}

/// Where a card's part of an encode works, and how it meets the other's.
#[derive(Clone, Copy)]
pub(super) struct Place<'a> {
    pub(super) scratch: &'a Scratch,
    pub(super) comm: Option<&'a Comm>,
}

/// A `pixtral` tower, on one card or by halves on two.
pub struct NemoVision {
    cfg: PixtralConfig,
    sides: Vec<Side>,
    parts: Parts,
    scratch_bytes: usize,
    /// Pixels in the device's order.
    staged: Vec<f16>,
}

impl NemoVision {
    /// The projector in `file` for images of up to `cells` tokens, on the
    /// card of the one stream or by halves on those of two; with `on_demand`
    /// its blocks stay in host memory.
    pub fn load(
        streams: &[Arc<CudaStream>],
        file: &GgufFile,
        cfg: &PixtralConfig,
        cells: usize,
        on_demand: bool,
    ) -> Res<Self> {
        let of = streams.len();
        if !(1..=2).contains(&of) {
            return Err(err(format!("a tower on {of} cards")));
        }
        let home = match on_demand {
            true => Home::Locked,
            false => Home::Device,
        };
        let (layout, parts) = plan(file, cfg, cells, on_demand, Share { card: 0, of })?;
        let side = |(card, stream): (usize, &Arc<CudaStream>)| {
            let ctx = Cuda::stream_device(stream);
            let (heads, d) = (cfg.num_heads as usize / of, cfg.head_dim() as usize);
            let attention = VisionAttention::new(ctx, heads, d).map_err(err)?;
            Ok(Side {
                weights: Weights::load(stream, file, cfg, Share { card, of }, home)?,
                kernels: PixtralKernels::new(ctx)?,
                vision: VisionKernels::new(ctx, stream.clone()).map_err(err)?,
                whole: attention.room(stream, parts.patches).map_err(err)?,
                attention,
                library: Cuda::gemm_library(stream, WORKSPACE_BYTES).map_err(err)?,
                plans: HashMap::new(),
                stream: Arc::clone(stream),
            })
        };
        Ok(Self {
            cfg: *cfg,
            sides: streams.iter().enumerate().map(side).collect::<Res<_>>()?,
            scratch_bytes: layout.bytes(),
            parts,
            staged: Vec::new(),
        })
    }

    pub fn config(&self) -> &PixtralConfig {
        &self.cfg
    }

    /// Cards that have a part of it: the first ones.
    pub(super) fn cards(&self) -> usize {
        self.sides.len()
    }

    /// The scratch an encode works in, on each card.
    pub(in crate::models::nemochonk) fn scratch_bytes(&self) -> usize {
        self.scratch_bytes
    }

    /// Memory for encodes alone, for a caller that has no pass to share
    /// one with.
    pub fn own_scratch(&self) -> Res<Workspace> {
        let scratch = |side: &Side| Scratch::new(&side.stream, self.scratch_bytes);
        let pair = match &self.sides[..] {
            [first, second] => {
                let config = CommConfig::tensor().with_runs(RUN_ELEMENTS);
                let streams = [&first.stream, &second.stream];
                Some(Pair::new(streams, &config).map_err(err)?)
            }
            _ => None,
        };
        Ok(Workspace {
            pair,
            scratch: self.sides.iter().map(scratch).collect::<Res<_>>()?,
        })
    }

    /// The rows of `image`, `[cells][projection]` in raster order, in memory
    /// of an encode's own; with `blocks` the residual stream after that many
    /// of them, `[patches][hidden]` in raster order: what a test holds to the
    /// reference.
    #[doc(hidden)]
    pub fn encode_in(
        &mut self,
        work: &Workspace,
        image: &PreprocessedImage,
        blocks: Option<usize>,
    ) -> Res<Vec<f32>> {
        let place = |(card, scratch)| Place {
            scratch,
            comm: work.pair.as_ref().map(|pair| pair.end(card)),
        };
        let places: Vec<_> = work.scratch.iter().enumerate().map(place).collect();
        let done = self.encode(&places, image, blocks);
        let Some(pair) = &work.pair else {
            return done;
        };
        let done = done.and_then(|rows| {
            let mut ends = (0..2).map(|card| pair.end(card).check());
            ends.try_for_each(|end| end.map_err(err))?;
            Ok(rows)
        });
        if done.is_err() {
            pair.reset().map_err(err)?;
        }
        done
    }

    /// Bytes that `share` of [`Self::load`] and an encode take on a card.
    pub(in crate::models::nemochonk) fn bytes_for(
        file: &GgufFile,
        cfg: &PixtralConfig,
        cells: usize,
        share: Share,
    ) -> Res<TowerBytes> {
        let (weights, blocks) = Weights::bytes(file, cfg, share)?;
        let scratch =
            |on_demand| plan(file, cfg, cells, on_demand, share).map(|(to, _)| to.bytes());
        Ok(TowerBytes {
            weights,
            blocks,
            scratch: [scratch(false)?, scratch(true)?],
        })
    }
}

/// Memory of an encode's own, and what joins its cards.
pub struct Workspace {
    /// Dropped first: its ends wait for their cards.
    pair: Option<Pair>,
    scratch: Vec<Scratch>,
}

/// Where an encode's buffers lie.
fn plan(
    file: &GgufFile,
    cfg: &PixtralConfig,
    cells: usize,
    on_demand: bool,
    share: Share,
) -> Res<(Layout, Parts)> {
    let block = weights::matrices(file, cfg, share)?.1;
    let mut layout = Layout::default();
    let staged = if on_demand { block } else { 0 };
    let parts = Parts::new(&mut layout, cfg, share.of, 4 * cells.max(1), staged);
    Ok((layout, parts))
}
