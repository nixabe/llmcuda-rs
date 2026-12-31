//! Device-resident vision tower: encodes preprocessed images into
//! language-model embedding rows.
//!
//! Orchestrates [`VisionBlocks`] and their kernels into the full
//! `qwen3vl_merger` pipeline whose reference and provenance live in
//! [`llmcuda_kernels::vision`]. One instance per worker device, constructed at
//! startup with every device and host buffer pre-allocated for
//! [`VisionForward::max_patches`] (AGENTS.md rule 6) — encoding allocates
//! nothing.
//!
//! The pass runs on the worker's stream *between* engine steps, at
//! admission time. It is never captured: prefill itself is not captured
//! either, and the decode graphs never see any of these buffers, which is
//! what keeps this feature structurally off the text hot path.

use super::device::Device;
use llmcuda_backend::Backend;
use std::sync::Arc;

use super::device::{Buffer, Context, Stream};
use half::f16;
use half::slice::HalfFloatSliceExt;

use super::blocks::{Activation, VisionBlocks, upload_half};
use super::device::kernels::vision::VisionError;
use llmcuda_gguf::GgufFile;
use llmcuda_kernels::quant::{QK8_0, dequantize_row_q8_0};
use llmcuda_kernels::vision::tower::{VisionBlockWeights, VisionWeights, resized_pos_embed};
use llmcuda_kernels::vision::{PreprocessedImage, cell_order_index};
use llmcuda_model::VisionConfig;
use llmcuda_model::vision::{VisionRole, VisionWeightSchema};

/// Load and widen the mmproj's tensors into the reference weight layout.
///
/// Everything becomes f32 host-side (the file mixes f16 matrices with f32
/// vectors); [`VisionForward::new`] rounds back to f16 on upload, so the
/// device sees exactly the file's f16 matrix values. The two temporal
/// patch-conv slices are summed here — still images feed both the same
/// frame (see `llmcuda_kernels::vision::tower::VisionWeights`) — and kept
/// apart too for a tower that takes `video`.
///
/// Q8_0 matrices (a `convert_hf_to_gguf.py --mmproj --outtype q8_0` export:
/// `attn_qkv`, `attn_out`, `ffn_up` and the merger; `ffn_down` stays f16
/// there because 4304 is not a whole number of 32-blocks) dequantize to
/// ggml's exact `q * d`. That product needs up to 18 significant bits, so
/// the f16 upload rounds it: at most `127 * 2^-11 * d ≈ 0.06 d`, against
/// Q8_0's own `d / 2`, and bit-identical to llama.cpp's CUDA `to_fp16`
/// (`dequantize_block_q8_0_f16`, one correctly rounded `__hmul2`). The
/// device tower therefore stays f16: a Q8_0 file saves disk, not VRAM.
pub fn load_vision_weights(
    file: &GgufFile,
    cfg: &VisionConfig,
    video: bool,
) -> Result<VisionWeights, String> {
    let schema = VisionWeightSchema::new(cfg);
    if let Err(errors) = schema.resolve(file) {
        let mut msg = format!(
            "mmproj does not match the vision schema ({}):",
            errors.len()
        );
        for e in errors.iter().take(8) {
            msg.push_str(&format!("\n  {e}"));
        }
        return Err(msg);
    }

    let tensor_f32 = |role: VisionRole, layer: Option<u32>| -> Result<Vec<f32>, String> {
        let spec = schema
            .find(role, layer)
            .expect("schema covers every role it was built from");
        let info = file
            .tensor(&spec.name)
            .expect("resolve() checked existence");
        let bytes = file
            .tensor_bytes(&spec.name)
            .expect("resolve() checked existence");
        match info.ggml_type {
            llmcuda_gguf::GgmlType::F32 => Ok(bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()),
            llmcuda_gguf::GgmlType::F16 => Ok(bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| f16::from_le_bytes([c[0], c[1]]).to_f32())
                .collect()),
            // Blocks run along `ne0`, so a flat dequant is row-major only
            // when rows are whole blocks; the parser checks just the total
            // count, ggml (`gguf.cpp`) rejects the rest.
            llmcuda_gguf::GgmlType::Q8_0 if info.dims[0].is_multiple_of(QK8_0 as u64) => {
                dequantize_row_q8_0(bytes).map_err(|e| format!("{}: {e}", spec.name))
            }
            other => Err(format!("{}: unsupported tensor type {other:?}", spec.name)),
        }
    };

    use VisionRole::*;
    let slices = [
        tensor_f32(PatchEmbed0, None)?,
        tensor_f32(PatchEmbed1, None)?,
    ];
    let sum = slices[0].iter().zip(&slices[1]).map(|(a, b)| a + b);
    Ok(VisionWeights {
        patch_embed: sum.collect(),
        patch_embed_frames: video.then_some(slices),
        patch_bias: tensor_f32(PatchBias, None)?,
        pos_embed: tensor_f32(PositionEmbed, None)?,
        blocks: (0..cfg.num_layers)
            .map(|l| {
                Ok(VisionBlockWeights {
                    ln1_w: tensor_f32(Ln1Weight, Some(l))?,
                    ln1_b: tensor_f32(Ln1Bias, Some(l))?,
                    qkv_w: tensor_f32(AttnQkvWeight, Some(l))?,
                    qkv_b: tensor_f32(AttnQkvBias, Some(l))?,
                    out_w: tensor_f32(AttnOutWeight, Some(l))?,
                    out_b: tensor_f32(AttnOutBias, Some(l))?,
                    ln2_w: tensor_f32(Ln2Weight, Some(l))?,
                    ln2_b: tensor_f32(Ln2Bias, Some(l))?,
                    up_w: tensor_f32(FfnUpWeight, Some(l))?,
                    up_b: tensor_f32(FfnUpBias, Some(l))?,
                    down_w: tensor_f32(FfnDownWeight, Some(l))?,
                    down_b: tensor_f32(FfnDownBias, Some(l))?,
                })
            })
            .collect::<Result<Vec<_>, String>>()?,
        post_ln_w: tensor_f32(PostLnWeight, None)?,
        post_ln_b: tensor_f32(PostLnBias, None)?,
        fc1_w: tensor_f32(MergerFc1Weight, None)?,
        fc1_b: tensor_f32(MergerFc1Bias, None)?,
        fc2_w: tensor_f32(MergerFc2Weight, None)?,
        fc2_b: tensor_f32(MergerFc2Bias, None)?,
    })
}

/// Errors constructing or running the device vision tower.
#[derive(Debug)]
pub enum VisionForwardError {
    /// The kernels or a launch failed.
    Kernels(VisionError),
    /// The driver failed.
    Driver(super::device::DeviceError),
    /// An image exceeds the pre-allocated patch budget.
    TooManyPatches { patches: usize, max: usize },
    /// A pair of video frames, and the tower was loaded for images alone.
    NoVideo,
    /// The weights disagree with the config's shapes.
    WrongWeights { what: &'static str },
}

impl std::fmt::Display for VisionForwardError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Kernels(e) => write!(f, "vision kernels: {e}"),
            Self::Driver(e) => write!(f, "driver: {e}"),
            Self::NoVideo => f.write_str("the tower was not loaded for video"),
            Self::TooManyPatches { patches, max } => write!(
                f,
                "image has {patches} patches, above the pre-allocated budget of {max}"
            ),
            Self::WrongWeights { what } => write!(f, "vision weights: bad {what}"),
        }
    }
}

impl std::error::Error for VisionForwardError {}

impl From<VisionError> for VisionForwardError {
    fn from(e: VisionError) -> Self {
        Self::Kernels(e)
    }
}

impl From<super::device::DeviceError> for VisionForwardError {
    fn from(e: super::device::DeviceError) -> Self {
        Self::Driver(e)
    }
}

/// What two frames of a video take beside an image: a slice of the patch
/// embedding each, and room for the second one's patches.
struct Frames {
    slices: [Buffer<f16>; 2],
    second_in: Buffer<f16>,
}

/// The vision tower resident on one device.
pub struct VisionForward {
    blocks: VisionBlocks,
    stream: Arc<Stream>,
    cfg: VisionConfig,
    max_patches: usize,

    // Weights, f16.
    patch_embed: Buffer<f16>,
    /// What a pair of video frames needs, in a tower that takes them.
    frames: Option<Frames>,
    patch_bias: Buffer<f16>,
    post_ln_w: Buffer<f16>,
    post_ln_b: Buffer<f16>,
    fc1_w: Buffer<f16>,
    fc1_b: Buffer<f16>,
    fc2_w: Buffer<f16>,
    fc2_b: Buffer<f16>,
    /// Raw 48×48 grid kept on the host for per-image bilinear resize.
    pos_embed_host: Vec<f32>,

    // Activations, pre-sized to `max_patches`.
    patches_in: Buffer<f16>,
    pos_embed_img: Buffer<f16>,
    positions: Buffer<i32>,
    /// The grid that `pos_embed_img` and `positions` are of.
    laid_out: Option<(u32, u32)>,
    merged_mid: Buffer<f16>,
    out_f16: Buffer<f16>,
    out_f32: Buffer<f32>,

    // Reused host staging (rule 6: no per-image allocation).
    stage_f16: Vec<f16>,
    stage_pos: Vec<i32>,
    stage_f32: Vec<f32>,
}

impl VisionForward {
    /// Upload `weights` and pre-allocate every buffer for images up to
    /// `max_patches` patches (`max_patches / 4` output tokens).
    pub fn new(
        ctx: &Arc<Context>,
        stream: Arc<Stream>,
        cfg: &VisionConfig,
        weights: &VisionWeights,
        max_patches: usize,
    ) -> Result<Self, VisionForwardError> {
        let hidden = cfg.hidden_size as usize;
        let patch_len = (cfg.patch_elems() / cfg.temporal_patch_size) as usize;
        let merged = cfg.merger_input_dim() as usize;
        let proj = cfg.projection_dim as usize;
        let merge = cfg.merge_factor() as usize;
        assert!(
            max_patches.is_multiple_of(merge) && max_patches > 0,
            "max_patches must be a positive multiple of the merge factor"
        );

        let check = |what: &'static str, got: usize, want: usize| {
            if got == want {
                Ok(())
            } else {
                Err(VisionForwardError::WrongWeights { what })
            }
        };
        check("patch_embed", weights.patch_embed.len(), patch_len * hidden)?;
        check("pos_embed", weights.pos_embed.len(), {
            let edge = cfg.pos_grid_edge() as usize;
            edge * edge * hidden
        })?;
        let up = |v: &[f32]| upload_half(&stream, v);
        let max_tokens = max_patches / merge;
        let frames = match &weights.patch_embed_frames {
            Some([first, second]) => {
                check("patch_embed_frames", first.len(), patch_len * hidden)?;
                check("patch_embed_frames", second.len(), patch_len * hidden)?;
                Some(Frames {
                    slices: [up(first)?, up(second)?],
                    second_in: Device::alloc_zeros(&stream, max_patches * patch_len)?,
                })
            }
            None => None,
        };

        Ok(Self {
            patch_embed: up(&weights.patch_embed)?,
            frames,
            patch_bias: up(&weights.patch_bias)?,
            blocks: VisionBlocks::new(ctx, &stream, cfg, &weights.blocks, max_patches)?,
            post_ln_w: up(&weights.post_ln_w)?,
            post_ln_b: up(&weights.post_ln_b)?,
            fc1_w: up(&weights.fc1_w)?,
            fc1_b: up(&weights.fc1_b)?,
            fc2_w: up(&weights.fc2_w)?,
            fc2_b: up(&weights.fc2_b)?,
            pos_embed_host: weights.pos_embed.clone(),
            patches_in: Device::alloc_zeros(&stream, max_patches * patch_len)?,
            pos_embed_img: Device::alloc_zeros(&stream, max_patches * hidden)?,
            positions: Device::alloc_zeros(&stream, 2 * max_patches)?,
            laid_out: None,
            merged_mid: Device::alloc_zeros(&stream, max_tokens * merged)?,
            out_f16: Device::alloc_zeros(&stream, max_tokens * proj)?,
            out_f32: Device::alloc_zeros(&stream, max_tokens * proj)?,
            stage_f16: Vec::with_capacity(max_patches * patch_len),
            stage_pos: Vec::with_capacity(2 * max_patches),
            stage_f32: Vec::with_capacity(max_tokens * proj),
            stream,
            cfg: *cfg,
            max_patches,
        })
    }

    /// The patch budget this instance was allocated for.
    pub fn max_patches(&self) -> usize {
        self.max_patches
    }

    /// The tower's structural config.
    pub fn config(&self) -> &VisionConfig {
        &self.cfg
    }

    /// Encode one preprocessed image, or a pair of video frames, whose
    /// patches are the first one's and then the second's; the embeddings land
    /// in the returned device buffer's first `output_tokens * projection_dim`
    /// floats.
    ///
    /// Synchronizes the stream before returning, so the buffer is
    /// immediately consumable (and re-entrant use of the shared activation
    /// buffers is safe).
    pub fn encode(
        &mut self,
        image: &PreprocessedImage,
    ) -> Result<&Buffer<f32>, VisionForwardError> {
        let cfg = self.cfg;
        let hidden = cfg.hidden_size as usize;
        let patch_len = (cfg.patch_elems() / cfg.temporal_patch_size) as usize;
        let (gh, gw) = (image.grid_h, image.grid_w);
        let n = (gh * gw) as usize;
        if n > self.max_patches {
            return Err(VisionForwardError::TooManyPatches {
                patches: n,
                max: self.max_patches,
            });
        }
        let (first, second) = match image.patches.len() {
            len if len == n * patch_len => (&image.patches[..], None),
            len if len == 2 * n * patch_len => {
                let (first, second) = image.patches.split_at(n * patch_len);
                let frames = self.frames.as_mut();
                (
                    first,
                    Some((second, frames.ok_or(VisionForwardError::NoVideo)?)),
                )
            }
            len => panic!("{len} floats of patches for a grid of {gh}x{gw}"),
        };
        let stream = &self.stream;

        // Host-side per-image inputs, in cell order: patches, and what is of
        // the grid alone, the resized position grid and (row, col) rope
        // positions, which stay for the next image of the same grid.
        self.stage_f16.resize(first.len(), f16::ZERO);
        self.stage_f16.convert_from_f32_slice(first);
        Device::copy_from_host(stream, &self.stage_f16, &mut self.patches_in, 0)?;
        let pair = match second {
            Some((second, frames)) => {
                self.stage_f16.convert_from_f32_slice(second);
                Device::copy_from_host(stream, &self.stage_f16, &mut frames.second_in, 0)?;
                Some(&*frames)
            }
            None => None,
        };

        if self.laid_out != Some((gh, gw)) {
            // Not laid out if an upload here fails.
            self.laid_out = None;
            let edge = cfg.pos_grid_edge() as usize;
            let pos = resized_pos_embed(&self.pos_embed_host, hidden, edge, gh, gw);
            self.stage_f16.resize(pos.len(), f16::ZERO);
            self.stage_f16.convert_from_f32_slice(&pos);
            Device::copy_from_host(stream, &self.stage_f16, &mut self.pos_embed_img, 0)?;

            self.stage_pos.clear();
            self.stage_pos.resize(2 * n, 0);
            for y in 0..gh {
                for x in 0..gw {
                    let i = cell_order_index(x, y, gw);
                    self.stage_pos[2 * i] = y as i32;
                    self.stage_pos[2 * i + 1] = x as i32;
                }
            }
            Device::copy_from_host(stream, &self.stage_pos, &mut self.positions, 0)?;
            self.laid_out = Some((gh, gw));
        }

        // Patch embedding + position embedding.
        let rows = &mut self.blocks;
        rows.kernels.proj(
            &self.patches_in,
            pair.map_or(&self.patch_embed, |frames| &frames.slices[0]),
            Some(&self.patch_bias),
            &mut rows.x,
            n,
            patch_len,
            hidden,
            0.0,
        )?;
        if let Some(frames) = pair {
            // The second frame's on top of the first one's.
            rows.kernels.proj(
                &frames.second_in,
                &frames.slices[1],
                None,
                &mut rows.x,
                n,
                patch_len,
                hidden,
                1.0,
            )?;
        }
        rows.kernels
            .add_assign(stream, &mut rows.x, &self.pos_embed_img, n * hidden)?;
        rows.run(n, Some(&self.positions), Activation::Tanh)?;

        // Post-LN, then the 2×2 merge is a free reinterpretation: four
        // consecutive `hidden`-wide rows are one `4*hidden`-wide row.
        rows.kernels.layer_norm(
            stream,
            &rows.x,
            &mut rows.normed,
            &self.post_ln_w,
            &self.post_ln_b,
            n,
            hidden,
            cfg.ln_eps,
        )?;
        let merge = cfg.merge_factor() as usize;
        let merged_dim = cfg.merger_input_dim() as usize;
        let proj_dim = cfg.projection_dim as usize;
        let tokens = n / merge;
        rows.kernels.proj(
            &rows.normed,
            &self.fc1_w,
            Some(&self.fc1_b),
            &mut self.merged_mid,
            tokens,
            merged_dim,
            merged_dim,
            0.0,
        )?;
        rows.kernels
            .gelu(stream, &mut self.merged_mid, tokens * merged_dim)?;
        rows.kernels.proj(
            &self.merged_mid,
            &self.fc2_w,
            Some(&self.fc2_b),
            &mut self.out_f16,
            tokens,
            merged_dim,
            proj_dim,
            0.0,
        )?;
        rows.kernels
            .to_f32(stream, &self.out_f16, &mut self.out_f32, tokens * proj_dim)?;
        Device::synchronize(stream)?;
        Ok(&self.out_f32)
    }

    /// [`Self::encode`], read back to the host — the differential tests'
    /// entry point.
    pub fn encode_to_host(
        &mut self,
        image: &PreprocessedImage,
    ) -> Result<Vec<f32>, VisionForwardError> {
        let tokens = image.output_tokens(&self.cfg) as usize;
        let proj = self.cfg.projection_dim as usize;
        self.encode(image)?;
        self.stage_f32.clear();
        self.stage_f32.resize(tokens * proj, 0.0);
        Device::copy_to_host(&self.stream, &self.out_f32, 0, &mut self.stage_f32)?;
        Device::synchronize(&self.stream)?;
        Ok(self.stage_f32.clone())
    }
}
