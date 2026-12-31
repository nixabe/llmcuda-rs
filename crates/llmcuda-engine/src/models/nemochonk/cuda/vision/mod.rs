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
//! **Memory.** The tower runs between two steps, never beside a pass, so it works in the pass's scratch
//! ([`NemoPass::scratch`](super::NemoPass)), and its rows leave for the
//! host, where the embeddings of a prompt's tokens are too. What it holds
//! itself is its weights, the blocks' matrices as the file stores them; or,
//! on demand, not even those: they stay in page-locked host memory and pass
//! through the scratch a block at a time.

mod encode;
mod weights;

use std::collections::HashMap;
use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaStream};
use half::f16;
use llmcuda_backend::Gemm;
use llmcuda_cuda::Cuda;
use llmcuda_cuda::kernels::pixtral::PixtralKernels;
use llmcuda_cuda::kernels::vision::VisionKernels;
use llmcuda_cuda::kernels::vision_attention::{RowRuns, VisionAttention};
use llmcuda_gguf::GgufFile;
use llmcuda_model::PixtralConfig;

use super::scratch::{Layout, Part, Scratch};
use super::{Res, err};
use crate::cache::buffer::Home;
use weights::Weights;

/// Rows the feed-forward block takes at a time.
const RUN: usize = 1024;
/// Scratch offered to the library.
const WORKSPACE_BYTES: usize = 4 << 20;

/// The parts of the scratch an encode works in, for images of up to
/// [`Self::patches`].
struct Parts {
    patches: usize,
    /// The residual stream `[patches][hidden]`.
    x: Part<f32>,
    /// What a block reads of it.
    normed: Part<u16>,
    /// The two matrices at hand in binary16.
    halves: [Part<u16>; 2],
    /// A block's matrices, on demand.
    staged: Part<u8>,
    /// Pixels, and their embedding before its norm.
    pixels: Part<u16>,
    embedded: Part<f32>,
    /// `[patches][queries, keys, values]`, and the attention's output.
    qkv: Part<f16>,
    mixed: Part<f16>,
    /// `[RUN][gate, up]`, and what comes of them.
    gated: Part<f32>,
    inner: Part<u16>,
    /// The merger's rows, the adapter's inner ones and its output.
    merged: Part<u16>,
    adapted: Part<f16>,
    out: Part<f32>,
}

impl Parts {
    fn new(to: &mut Layout, cfg: &PixtralConfig, patches: usize, staged: usize) -> Self {
        let (h, f) = (cfg.hidden_size as usize, cfg.ffn_size as usize);
        let p = cfg.projection_dim as usize;
        let (cells, run) = (patches / 4, patches.min(RUN));
        let (x, normed) = (to.part(patches * h), to.part(patches * h));
        let halves = [to.part((3 * h).max(2 * f) * h), to.part(h.max(f) * h)];
        let staged = to.part(staged);
        let (pixels, embedded) = to.over(|to| {
            let elems = cfg.patch_elems() as usize;
            (to.part(patches * elems), to.part(patches * h))
        });
        let (qkv, mixed) = to.over(|to| (to.part(patches * 3 * h), to.part(patches * h)));
        let (gated, inner) = to.over(|to| (to.part(run * 2 * f), to.part(run * f)));
        let (merged, adapted, out) =
            to.over(|to| (to.part(cells * h), to.part(cells * p), to.part(cells * p)));
        Self {
            patches,
            x,
            normed,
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

/// What one tower costs, for a plan.
#[derive(Debug, Clone, Copy)]
pub(in crate::models::nemochonk) struct TowerBytes {
    /// Its weights with the blocks on the card.
    pub(in crate::models::nemochonk) weights: usize,
    /// The part of them that on demand is in host memory.
    pub(in crate::models::nemochonk) blocks: usize,
    /// The scratch an encode works in, on demand and not.
    pub(in crate::models::nemochonk) scratch: [usize; 2],
}

/// A `pixtral` tower.
pub struct NemoVision {
    cfg: PixtralConfig,
    weights: Weights,
    parts: Parts,
    scratch_bytes: usize,
    kernels: PixtralKernels,
    vision: VisionKernels,
    attention: VisionAttention,
    /// All of an image's rows, which attend to each other.
    whole: RowRuns,
    library: <Cuda as Gemm>::GemmLibrary,
    /// By shape, as images bring them.
    plans: HashMap<encode::Product, <Cuda as Gemm>::GemmPlan>,
    /// Pixels in the device's order.
    staged: Vec<u16>,
}

impl NemoVision {
    /// The projector in `file` for images of up to `cells` tokens; with
    /// `on_demand` its blocks stay in host memory.
    pub fn load(
        ctx: &Arc<CudaContext>,
        stream: &Arc<CudaStream>,
        file: &GgufFile,
        cfg: &PixtralConfig,
        cells: usize,
        on_demand: bool,
    ) -> Res<Self> {
        let home = match on_demand {
            true => Home::Locked,
            false => Home::Device,
        };
        let weights = Weights::load(stream, file, cfg, home)?;
        let (layout, parts) = plan(file, cfg, cells, on_demand)?;
        let (heads, d) = (cfg.num_heads as usize, cfg.head_dim() as usize);
        let attention = VisionAttention::new(ctx, heads, d).map_err(err)?;
        Ok(Self {
            whole: attention.room(stream, parts.patches).map_err(err)?,
            attention,
            cfg: *cfg,
            weights,
            parts,
            scratch_bytes: layout.bytes(),
            kernels: PixtralKernels::new(ctx)?,
            vision: VisionKernels::new(ctx, stream.clone()).map_err(err)?,
            library: Cuda::gemm_library(stream, WORKSPACE_BYTES).map_err(err)?,
            plans: HashMap::new(),
            staged: Vec::new(),
        })
    }

    pub fn config(&self) -> &PixtralConfig {
        &self.cfg
    }

    /// The scratch an encode works in.
    pub(in crate::models::nemochonk) fn scratch_bytes(&self) -> usize {
        self.scratch_bytes
    }

    /// Memory for encodes alone, for a caller that has no pass to share
    /// one with.
    pub fn own_scratch(&self, stream: &Arc<CudaStream>) -> Res<Workspace> {
        Scratch::new(stream, self.scratch_bytes).map(Workspace)
    }

    /// Bytes [`Self::load`] and an encode take on the card.
    pub(in crate::models::nemochonk) fn bytes_for(
        file: &GgufFile,
        cfg: &PixtralConfig,
        cells: usize,
    ) -> Res<TowerBytes> {
        let (weights, blocks) = Weights::bytes(file, cfg)?;
        let scratch = |on_demand| plan(file, cfg, cells, on_demand).map(|(to, _)| to.bytes());
        Ok(TowerBytes {
            weights,
            blocks,
            scratch: [scratch(false)?, scratch(true)?],
        })
    }
}

/// Scratch of an encode's own.
pub struct Workspace(Scratch);

/// Where an encode's buffers lie.
fn plan(
    file: &GgufFile,
    cfg: &PixtralConfig,
    cells: usize,
    on_demand: bool,
) -> Res<(Layout, Parts)> {
    let block = weights::matrices(file, cfg)?.1;
    let mut layout = Layout::default();
    let staged = if on_demand { block } else { 0 };
    let parts = Parts::new(&mut layout, cfg, 4 * cells.max(1), staged);
    Ok((layout, parts))
}
