//! The vision tower on a card: an image's patches to the rows the model
//! reads in place of its tokens' embeddings.
//!
//! [`llmcuda_kernels::hy4_vision`] is the reference and says what the tower
//! is. Its blocks are [`VisionBlocks`], the Qwen towers' without rotary
//! positions; before them are a matrix over each patch and the position
//! grid, resized on the host, and after them a norm and two matrices over
//! each cell of four patches. Weights and activations are binary16, the
//! file's Q8_0 matrices widened to it.
//!
//! The rows go back to the host, where the newline's are put among them: a
//! pass reads its images' rows from host memory as it reads its tokens'
//! (`host`), so the card that has the tower need not be the one that reads
//! them, and a sequence's images take none of a card's memory.

use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream};
use half::f16;
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_cuda::kernels::hy4_trunk::TrunkKernels;
use llmcuda_kernels::hy4_vision::{Hy4VisionWeights, position_embedding};
use llmcuda_kernels::vision::PreprocessedImage;
use llmcuda_model::Hy4VisionConfig;
use llmcuda_model::hy4_vision::{Gelu, Hy4VisionWeightSchema};

use super::{Res, err};
use crate::models::qwen35moe::vision::cuda::{Activation, VisionBlocks, upload_half};

/// The tower, and room for an image of its most patches.
pub struct HyVision {
    cfg: Hy4VisionConfig,
    max_patches: usize,
    stream: Arc<CudaStream>,
    blocks: VisionBlocks,

    patch_embed: CudaSlice<f16>,
    patch_bias: CudaSlice<f16>,
    pre_norm: CudaSlice<f32>,
    fc1_w: CudaSlice<f16>,
    fc1_b: CudaSlice<f16>,
    fc2_w: CudaSlice<f16>,
    fc2_b: CudaSlice<f16>,
    /// The position grid and the newline's row, which only the host reads.
    pos_embed: Vec<f32>,
    newline: Vec<f32>,

    patches: CudaSlice<f16>,
    positions: CudaSlice<f16>,
    middle: CudaSlice<f16>,
    out: CudaSlice<f16>,
    out_full: CudaSlice<f32>,
}

impl HyVision {
    /// Upload `weights` and allocate for images of up to `max_patches`.
    pub fn new(
        stream: &Arc<CudaStream>,
        cfg: &Hy4VisionConfig,
        weights: &Hy4VisionWeights,
        max_patches: usize,
    ) -> Res<Self> {
        let c = &cfg.tower;
        let cell = c.merge_factor() as usize;
        if max_patches == 0 || !max_patches.is_multiple_of(cell) {
            return Err(err(format!("images of up to {max_patches} patches")));
        }
        let cells = max_patches / cell;
        let half = |values: &[f32]| upload_half(stream, values).map_err(err);
        let zeros = |len: usize| Cuda::alloc_zeros::<f16>(stream, len).map_err(err);
        let blocks = VisionBlocks::new(stream.context(), stream, c, &weights.blocks, max_patches);
        Ok(Self {
            blocks: blocks.map_err(err)?,
            patch_embed: half(&weights.patch_embed)?,
            patch_bias: half(&weights.patch_bias)?,
            pre_norm: Cuda::upload(stream, &weights.pre_norm).map_err(err)?,
            fc1_w: half(&weights.fc1_w)?,
            fc1_b: half(&weights.fc1_b)?,
            fc2_w: half(&weights.fc2_w)?,
            fc2_b: half(&weights.fc2_b)?,
            pos_embed: weights.pos_embed.clone(),
            newline: weights.newline.clone(),
            patches: zeros(max_patches * c.patch_elems() as usize)?,
            positions: zeros(max_patches * c.hidden_size as usize)?,
            middle: zeros(cells * cfg.adapter_size as usize)?,
            out: zeros(cells * c.projection_dim as usize)?,
            out_full: Cuda::alloc_zeros(stream, cells * c.projection_dim as usize).map_err(err)?,
            cfg: *cfg,
            max_patches,
            stream: Arc::clone(stream),
        })
    }

    /// Device bytes of the weights, and of the buffers for images of up to
    /// `max_patches`.
    pub fn planned_bytes(cfg: &Hy4VisionConfig, max_patches: usize) -> (usize, usize) {
        let schema = Hy4VisionWeightSchema::new(cfg);
        let on_host = ["v.position_embd.weight", "v.image_newline"];
        let on_card = schema.specs().iter();
        let on_card = on_card.filter(|spec| !on_host.contains(&spec.name.as_str()));
        let elements: u64 = on_card.map(|spec| spec.dims.iter().product::<u64>()).sum();
        let c = &cfg.tower;
        let cells = max_patches / c.merge_factor() as usize;
        let rows = max_patches * (c.patch_elems() + c.hidden_size) as usize
            + cells * (cfg.adapter_size + 3 * c.projection_dim) as usize;
        (
            elements as usize * size_of::<f16>(),
            VisionBlocks::scratch_bytes(c, max_patches) + rows * size_of::<f16>(),
        )
    }

    pub fn config(&self) -> &Hy4VisionConfig {
        &self.cfg
    }

    /// Encode an image into its rows, a newline's at the end of each line of
    /// cells, and wait for them. `trunk` is the card's.
    pub fn encode(&mut self, trunk: &TrunkKernels, image: &PreprocessedImage) -> Res<Vec<f32>> {
        let (cfg, c) = (&self.cfg, &self.cfg.tower);
        let n = (image.grid_h * image.grid_w) as usize;
        let (hidden, elements) = (c.hidden_size as usize, c.patch_elems() as usize);
        let whole = |edge: u32| edge > 0 && edge.is_multiple_of(c.spatial_merge);
        if n > self.max_patches || !whole(image.grid_h) || !whole(image.grid_w) {
            return Err(err(format!(
                "an image of {} by {} patches, of {} at most",
                image.grid_h, image.grid_w, self.max_patches
            )));
        }
        if image.patches.len() != n * elements {
            return Err(err("an image without all of its patches"));
        }
        let stream = &self.stream;
        let half =
            |values: &[f32]| -> Vec<f16> { values.iter().copied().map(f16::from_f32).collect() };
        let edge = c.pos_grid_edge() as usize;
        let positions =
            position_embedding(&self.pos_embed, hidden, edge, image.grid_h, image.grid_w);
        Cuda::copy_from_host(stream, &half(&image.patches), &mut self.patches, 0).map_err(err)?;
        Cuda::copy_from_host(stream, &half(&positions), &mut self.positions, 0).map_err(err)?;

        let rows = &mut self.blocks;
        rows.kernels
            .proj(
                &self.patches,
                &self.patch_embed,
                Some(&self.patch_bias),
                &mut rows.x,
                n,
                elements,
                hidden,
                0.0,
            )
            .map_err(err)?;
        rows.kernels
            .add_assign(stream, &mut rows.x, &self.positions, n * hidden)
            .map_err(err)?;
        let act = match cfg.gelu {
            Gelu::Exact => Activation::Exact,
            Gelu::Tanh => Activation::Tanh,
        };
        rows.run(n, None, act).map_err(err)?;

        // Four patches' rows, one after another, are a cell's.
        let (cell, middle) = (c.merger_input_dim() as usize, cfg.adapter_size as usize);
        let (cells, width) = (n * hidden / cell, c.projection_dim as usize);
        trunk
            .norm_half(
                stream,
                &rows.x,
                &self.pre_norm,
                &mut rows.normed,
                hidden,
                n,
                c.ln_eps,
            )
            .map_err(err)?;
        rows.kernels
            .proj(
                &rows.normed,
                &self.fc1_w,
                Some(&self.fc1_b),
                &mut self.middle,
                cells,
                cell,
                middle,
                0.0,
            )
            .map_err(err)?;
        rows.kernels
            .gelu_erf(stream, &mut self.middle, cells * middle)
            .map_err(err)?;
        rows.kernels
            .proj(
                &self.middle,
                &self.fc2_w,
                Some(&self.fc2_b),
                &mut self.out,
                cells,
                middle,
                width,
                0.0,
            )
            .map_err(err)?;
        rows.kernels
            .to_f32(stream, &self.out, &mut self.out_full, cells * width)
            .map_err(err)?;

        let mut encoded = vec![0.0f32; cells * width];
        Cuda::copy_to_host(stream, &self.out_full, 0, &mut encoded).map_err(err)?;
        Cuda::synchronize(stream).map_err(err)?;
        let line = (image.grid_w / c.spatial_merge) as usize * width;
        Ok(encoded
            .chunks_exact(line)
            .flat_map(|line| line.iter().chain(&self.newline).copied())
            .collect())
    }
}
