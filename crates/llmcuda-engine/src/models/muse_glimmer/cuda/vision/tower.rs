//! The tower: its weights in host memory and on the device.

use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaSlice, CudaStream};
use half::f16;
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_cuda::kernels::vision::VisionKernels;
use llmcuda_cuda::kernels::vision_attention::{RowRuns, VisionAttention};
use llmcuda_kernels::muse_vision::MuseVisionWeights;
use llmcuda_model::MuseVisionConfig;

use super::encode::RowPlan;
use crate::models::qwen35moe::vision::cuda::VisionForwardError;

/// The factor the residual stream is carried at: see the module
/// documentation.
pub const RESIDUAL_SCALE: f32 = 1.0 / 16.0;

/// A block's tensors, `T` a host vector or a device buffer.
pub(super) struct Block<T> {
    pub(super) ln1_w: T,
    pub(super) ln1_b: T,
    pub(super) qkv_w: T,
    pub(super) qkv_b: T,
    pub(super) out_w: T,
    pub(super) out_b: T,
    pub(super) ln2_w: T,
    pub(super) ln2_b: T,
    pub(super) up_w: T,
    pub(super) up_b: T,
    pub(super) down_w: T,
    pub(super) down_b: T,
}

/// Every weight the device reads, binary16, in the layout it reads them.
pub(super) struct Weights<T> {
    /// Both patch convolutions summed: an image's embedding.
    pub(super) patch_sum: T,
    /// The first frame's and the second's, for a pair; `None` without video.
    pub(super) patch_frames: Option<(T, T)>,
    pub(super) pre_ln_w: T,
    pub(super) pre_ln_b: T,
    pub(super) blocks: Vec<Block<T>>,
    pub(super) post_ln_w: T,
    pub(super) post_ln_b: T,
    /// `mm.0` over a token's four rows.
    pub(super) mm0_image: T,
    /// `mm.0` over a pair token's sixteen rows, the pool folded in.
    pub(super) mm0_video: Option<T>,
    pub(super) mm1: T,
    pub(super) mm2: T,
}

/// What the encoder holds on the device.
pub(super) struct Device {
    pub(super) w: Weights<CudaSlice<f16>>,
    pub(super) patches_in: CudaSlice<f16>,
    pub(super) pos_embed_img: CudaSlice<f16>,
    pub(super) positions: CudaSlice<i32>,
    /// The grid that `pos_embed_img`, `positions` and the encoder's order of
    /// rows are of: its width and height, and what is pooled.
    pub(super) laid_out: Option<(u32, u32, u32)>,
    pub(super) embedded: CudaSlice<f16>,
    pub(super) x: CudaSlice<f16>,
    pub(super) normed: CudaSlice<f16>,
    pub(super) qkv: CudaSlice<f16>,
    pub(super) attn: CudaSlice<f16>,
    pub(super) ffn: CudaSlice<f16>,
    /// All rows, for the blocks that attend over them, and the windows of
    /// the others.
    pub(super) whole: RowRuns,
    pub(super) windows: RowRuns,
    pub(super) mid_a: CudaSlice<f16>,
    pub(super) mid_b: CudaSlice<f16>,
    /// The adapter's output, tokens in window order.
    pub(super) out_f16: CudaSlice<f16>,
    /// The same in raster order: what [`MuseVisionForward::encode_half`]
    /// returns.
    pub(super) out16: CudaSlice<f16>,
    /// The same widened: what [`MuseVisionForward::encode`] returns.
    pub(super) out: CudaSlice<f32>,
}

/// The encoder on one device: resident, or on demand.
pub struct MuseVisionForward {
    pub(super) kernels: VisionKernels,
    pub(super) stream: Arc<CudaStream>,
    pub(super) cfg: MuseVisionConfig,
    pub(super) max_patches: usize,
    pub(super) attention: VisionAttention,
    host: Option<Weights<Vec<f16>>>,
    pub(super) device: Option<Device>,
    pub(super) pos_embed_host: Vec<f32>,
    pub(super) video: bool,
    pub(super) stage_f16: Vec<f16>,
    pub(super) stage_pos: Vec<i32>,
    pub(super) plan: RowPlan,
}

/// Where dim `d` of a head goes so that `vision_rope_qk`'s pairs are
/// llama.cpp's: see [`crate::models::inkling2_loop::cuda::vision`].
fn rope_slot(d: usize, head_dim: usize) -> usize {
    let (half_dim, quarter) = (head_dim / 2, head_dim / 4);
    let (axis, within) = (d / half_dim, d % half_dim);
    axis * quarter + within / 2 + (within % 2) * half_dim
}

/// Convert to binary16, refusing a value past its range.
fn half(
    what: &'static str,
    values: impl IntoIterator<Item = f32>,
) -> Result<Vec<f16>, VisionForwardError> {
    values
        .into_iter()
        .map(|v| {
            let h = f16::from_f32(v);
            if h.is_finite() {
                Ok(h)
            } else {
                Err(VisionForwardError::WrongWeights { what })
            }
        })
        .collect()
}

impl MuseVisionForward {
    /// Upload `weights` and allocate for inputs of up to `max_patches`
    /// patches a frame. `video` builds what a frame pair needs.
    pub fn new(
        ctx: &Arc<CudaContext>,
        stream: Arc<CudaStream>,
        cfg: &MuseVisionConfig,
        weights: &MuseVisionWeights,
        max_patches: usize,
        video: bool,
    ) -> Result<Self, VisionForwardError> {
        let mut tower = Self::on_demand(ctx, stream, cfg, weights, max_patches, video)?;
        tower.device = Some(tower.upload()?);
        tower.host = None;
        Ok(tower)
    }

    /// [`Self::new`], but nothing is uploaded or allocated on the device
    /// until an input is encoded, and [`Self::release`] gives all of it
    /// back. The weights are kept on the host, converted.
    pub fn on_demand(
        ctx: &Arc<CudaContext>,
        stream: Arc<CudaStream>,
        cfg: &MuseVisionConfig,
        weights: &MuseVisionWeights,
        max_patches: usize,
        video: bool,
    ) -> Result<Self, VisionForwardError> {
        let hidden = cfg.hidden_size as usize;
        let ffn = cfg.ffn_size as usize;
        let d_head = cfg.head_dim() as usize;
        let heads = cfg.num_heads as usize;
        let patch_len = cfg.patch_elems() as usize;
        let adapter = cfg.adapter_size as usize;
        let proj = cfg.projection_dim as usize;
        let merge = cfg.merge_factor() as usize;
        assert!(
            max_patches > 0 && max_patches.is_multiple_of(merge),
            "max_patches must be a positive multiple of the merge factor"
        );
        let check = |what: &'static str, got: usize, want: usize| {
            if got == want {
                Ok(())
            } else {
                Err(VisionForwardError::WrongWeights { what })
            }
        };
        check("patch_embd", weights.patch0.len(), patch_len * hidden)?;
        check("patch_embd.1", weights.patch1.len(), patch_len * hidden)?;
        check("blocks", weights.blocks.len(), cfg.num_layers as usize)?;
        check("mm.0", weights.mm0_w.len(), adapter * merge * hidden)?;
        check("mm.1", weights.mm1_w.len(), adapter * adapter)?;
        check("mm.2", weights.mm2_w.len(), proj * adapter)?;
        check("head_dim", d_head % 4, 0)?;
        let edge = cfg.pos_grid as usize;
        check(
            "position_embd",
            weights.pos_embed.len(),
            edge * edge * hidden,
        )?;

        let kernels = VisionKernels::new(ctx, stream.clone())?;
        let blocks = weights
            .blocks
            .iter()
            .map(|b| {
                check("attn_q", b.q_w.len(), hidden * hidden)?;
                check("ffn_up", b.up_w.len(), ffn * hidden)?;
                let mut qkv_w = vec![0.0f32; 3 * hidden * hidden];
                let mut qkv_b = vec![0.0f32; 3 * hidden];
                for (part, (w, bias)) in [(&b.q_w, &b.q_b), (&b.k_w, &b.k_b), (&b.v_w, &b.v_b)]
                    .into_iter()
                    .enumerate()
                {
                    for row in 0..hidden {
                        let to = if part < 2 {
                            row / d_head * d_head + rope_slot(row % d_head, d_head)
                        } else {
                            row
                        };
                        let at = (part * hidden + to) * hidden;
                        qkv_w[at..at + hidden]
                            .copy_from_slice(&w[row * hidden..(row + 1) * hidden]);
                        qkv_b[part * hidden + to] = bias[row];
                    }
                }
                let c = |what, v: &[f32]| half(what, v.iter().copied());
                let scaled = |what, v: &[f32]| half(what, v.iter().map(|x| x * RESIDUAL_SCALE));
                Ok(Block {
                    ln1_w: c("ln1", &b.ln1_w)?,
                    ln1_b: c("ln1", &b.ln1_b)?,
                    qkv_w: half("attn_qkv", qkv_w)?,
                    qkv_b: half("attn_qkv", qkv_b)?,
                    out_w: scaled("attn_out", &b.out_w)?,
                    out_b: scaled("attn_out", &b.out_b)?,
                    ln2_w: c("ln2", &b.ln2_w)?,
                    ln2_b: c("ln2", &b.ln2_b)?,
                    up_w: c("ffn_up", &b.up_w)?,
                    up_b: c("ffn_up", &b.up_b)?,
                    down_w: scaled("ffn_down", &b.down_w)?,
                    down_b: scaled("ffn_down", &b.down_b)?,
                })
            })
            .collect::<Result<Vec<_>, VisionForwardError>>()?;

        // mm.0's column `c * merge + s` becomes `s * hidden + c`; with the
        // pool, each of a group's `pool²` rows takes a quarter of it.
        let mm0_in = merge * hidden;
        let mm0_image = half(
            "mm.0",
            (0..adapter).flat_map(|o| {
                let row = &weights.mm0_w[o * mm0_in..(o + 1) * mm0_in];
                (0..mm0_in).map(move |col| row[(col % hidden) * merge + col / hidden])
            }),
        )?;
        let pool = (cfg.video_pool * cfg.video_pool) as usize;
        let mm0_video = video
            .then(|| {
                let wide = pool * mm0_in;
                half(
                    "mm.0",
                    (0..adapter).flat_map(|o| {
                        let row = &weights.mm0_w[o * mm0_in..(o + 1) * mm0_in];
                        (0..wide).map(move |col| {
                            let (s, c) = (col / hidden / pool, col % hidden);
                            row[c * merge + s] / pool as f32
                        })
                    }),
                )
            })
            .transpose()?;
        let c = |what, v: &[f32]| half(what, v.iter().copied());
        let patch_frames = video
            .then(|| {
                Ok::<_, VisionForwardError>((
                    c("patch_embd", &weights.patch0)?,
                    c("patch_embd.1", &weights.patch1)?,
                ))
            })
            .transpose()?;
        let host = Weights {
            patch_sum: half(
                "patch_embd",
                weights
                    .patch0
                    .iter()
                    .zip(&weights.patch1)
                    .map(|(a, b)| a + b),
            )?,
            patch_frames,
            pre_ln_w: half(
                "pre_ln",
                weights.pre_ln_w.iter().map(|x| x * RESIDUAL_SCALE),
            )?,
            pre_ln_b: half(
                "pre_ln",
                weights.pre_ln_b.iter().map(|x| x * RESIDUAL_SCALE),
            )?,
            blocks,
            post_ln_w: c("post_ln", &weights.post_ln_w)?,
            post_ln_b: c("post_ln", &weights.post_ln_b)?,
            mm0_image,
            mm0_video,
            mm1: c("mm.1", &weights.mm1_w)?,
            mm2: c("mm.2", &weights.mm2_w)?,
        };
        Ok(Self {
            kernels,
            stream,
            cfg: *cfg,
            max_patches,
            attention: VisionAttention::new(ctx, heads, d_head)?,
            host: Some(host),
            device: None,
            pos_embed_host: weights.pos_embed.clone(),
            video,
            stage_f16: Vec::with_capacity(2 * max_patches * patch_len.max(hidden)),
            stage_pos: Vec::with_capacity(2 * max_patches),
            plan: RowPlan::default(),
        })
    }

    /// Everything the device holds, from the weights on the host.
    pub(super) fn upload(&self) -> Result<Device, VisionForwardError> {
        let host = self.host.as_ref().expect("the weights are on the host");
        let stream = &self.stream;
        let up = |v: &Vec<f16>| -> Result<CudaSlice<f16>, VisionForwardError> {
            Ok(Cuda::upload(stream, v)?)
        };
        let cfg = &self.cfg;
        let hidden = cfg.hidden_size as usize;
        let ffn = cfg.ffn_size as usize;
        let patch_len = cfg.patch_elems() as usize;
        let adapter = cfg.adapter_size as usize;
        let proj = cfg.projection_dim as usize;
        let rows = self.max_patches;
        let tokens = rows / cfg.merge_factor() as usize;
        let blocks = host
            .blocks
            .iter()
            .map(|b| {
                Ok(Block {
                    ln1_w: up(&b.ln1_w)?,
                    ln1_b: up(&b.ln1_b)?,
                    qkv_w: up(&b.qkv_w)?,
                    qkv_b: up(&b.qkv_b)?,
                    out_w: up(&b.out_w)?,
                    out_b: up(&b.out_b)?,
                    ln2_w: up(&b.ln2_w)?,
                    ln2_b: up(&b.ln2_b)?,
                    up_w: up(&b.up_w)?,
                    up_b: up(&b.up_b)?,
                    down_w: up(&b.down_w)?,
                    down_b: up(&b.down_b)?,
                })
            })
            .collect::<Result<Vec<_>, VisionForwardError>>()?;
        let frames = if self.video { 2 } else { 1 };
        Ok(Device {
            w: Weights {
                patch_sum: up(&host.patch_sum)?,
                patch_frames: host
                    .patch_frames
                    .as_ref()
                    .map(|(a, b)| Ok::<_, VisionForwardError>((up(a)?, up(b)?)))
                    .transpose()?,
                pre_ln_w: up(&host.pre_ln_w)?,
                pre_ln_b: up(&host.pre_ln_b)?,
                blocks,
                post_ln_w: up(&host.post_ln_w)?,
                post_ln_b: up(&host.post_ln_b)?,
                mm0_image: up(&host.mm0_image)?,
                mm0_video: host.mm0_video.as_ref().map(up).transpose()?,
                mm1: up(&host.mm1)?,
                mm2: up(&host.mm2)?,
            },
            patches_in: Cuda::alloc_zeros(stream, frames * rows * patch_len)?,
            pos_embed_img: Cuda::alloc_zeros(stream, rows * hidden)?,
            positions: Cuda::alloc_zeros(stream, 2 * rows)?,
            laid_out: None,
            embedded: Cuda::alloc_zeros(stream, rows * hidden)?,
            x: Cuda::alloc_zeros(stream, rows * hidden)?,
            normed: Cuda::alloc_zeros(stream, rows * hidden)?,
            qkv: Cuda::alloc_zeros(stream, rows * 3 * hidden)?,
            attn: Cuda::alloc_zeros(stream, rows * hidden)?,
            ffn: Cuda::alloc_zeros(stream, rows * ffn)?,
            whole: self.attention.room(stream, rows)?,
            windows: self.attention.room(stream, rows)?,
            mid_a: Cuda::alloc_zeros(stream, tokens * adapter)?,
            mid_b: Cuda::alloc_zeros(stream, tokens * adapter)?,
            out_f16: Cuda::alloc_zeros(stream, tokens * proj)?,
            out16: Cuda::alloc_zeros(stream, tokens * proj)?,
            // Also the residual stream widened, for `encode_through`.
            out: Cuda::alloc_zeros(stream, (tokens * proj).max(rows * hidden))?,
        })
    }

    /// For an encoder on demand, give back everything it holds on the
    /// device; the next encode uploads it again. A resident one keeps it.
    pub fn release(&mut self) {
        if self.host.is_some() {
            self.device = None;
        }
    }

    /// The encoder's configuration.
    pub fn config(&self) -> &MuseVisionConfig {
        &self.cfg
    }

    /// The most patches a frame may have.
    pub fn max_patches(&self) -> usize {
        self.max_patches
    }

    /// Whether frame pairs are taken.
    pub fn takes_video(&self) -> bool {
        self.video
    }
}
