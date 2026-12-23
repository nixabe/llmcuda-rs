//! Muse Glimmer 1.5's perception encoder on the device: preprocessed images
//! and video frame pairs to the rows the language model takes in place of
//! token embeddings.
//!
//! The reference, and the encoder's provenance in llama.cpp, is
//! [`llmcuda_kernels::muse_vision`]. This is that pipeline over
//! [`VisionKernels`], with binary16 weights and activations. What the
//! reference does by moving rows, this does by choosing where rows sit, at
//! load and per image:
//!
//! - **Row order.** The blocks see their rows window by window, and the
//!   mask of a windowed block is block-diagonal over windows, so each window
//!   is a contiguous run of rows and a windowed block is plain attention
//!   within each run. Positions are explicit, so the order inside a window
//!   is free: rows go token cell by token cell, a cell's patches
//!   consecutive (2×2 for an image, 4×4 for a frame pair).
//! - **Pixel shuffle.** A token is then four consecutive rows read as one;
//!   the reference's channel-outer concatenation (`c * 4 + s`) is a
//!   permutation of `mm.0`'s columns, made at load.
//! - **Video pool.** A pair's 2×2 average pool precedes `mm.0` with nothing
//!   between, and both are linear: it is folded into a second copy of
//!   `mm.0` that reads a token's sixteen rows, each pooled group's four
//!   columns a quarter of the one they replace. That copy is 4× the
//!   first's size (201 MB), and is built only for a tower that takes video.
//! - **Rotary layout.** As in [`crate::models::inkling2_loop::cuda::vision`]: llama.cpp rotates
//!   adjacent pairs, x in the first half of a head and y in the second;
//!   `vision_rope_qk` rotates `(j, j + head_dim / 2)`, so the query and key
//!   rows are permuted to match.
//! - **Residual scale.** The last block's feed-forward output reaches
//!   about 156,000 and its residual 194,000 on every capture here, past
//!   binary16's 65,504. Every LayerNorm that reads the residual is
//!   scale-invariant once its epsilon scales with the variance, so the
//!   stream is carried at [`RESIDUAL_SCALE`]: the pre-norm's affine and
//!   each block's output and feed-forward projections are scaled at load,
//!   and those norms take `eps * scale²`. Exact in real arithmetic; it moves
//!   the peak to about 12,000. The feed-forward's own intermediate, which a
//!   scale cannot reach past its GELU, peaks at 6,136.
//! - **Two temporal kernels.** An image is one frame seen by both patch
//!   convolutions: their sum is one matrix, made at load. A pair's frames
//!   take one each, the second accumulated onto the first.
//!
//! The encoder's tokens come out in window order and are copied to raster
//! order, a run at a time.
//!
//! One instance per worker, every buffer allocated at construction for
//! `max_patches`; encoding allocates nothing on the device. Built with
//! [`MuseVisionForward::on_demand`], the weights stay converted on the host
//! and the device holds them only from an encode to the next
//! [`MuseVisionForward::release`]: about 3.9 GB not held between images.

use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaSlice, CudaStream};
use half::f16;
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_cuda::kernels::vision::VisionKernels;
use llmcuda_kernels::inkling_vision::resized_position_embedding;
use llmcuda_kernels::muse_vision::{MuseVisionWeights, PreprocessedMuseImage};
use llmcuda_model::MuseVisionConfig;

use crate::models::qwen35moe::vision::cuda::VisionForwardError;

/// The factor the residual stream is carried at: see the module
/// documentation.
pub const RESIDUAL_SCALE: f32 = 1.0 / 16.0;

/// A block's tensors, `T` a host vector or a device buffer.
struct Block<T> {
    ln1_w: T,
    ln1_b: T,
    qkv_w: T,
    qkv_b: T,
    out_w: T,
    out_b: T,
    ln2_w: T,
    ln2_b: T,
    up_w: T,
    up_b: T,
    down_w: T,
    down_b: T,
}

/// Every weight the device reads, binary16, in the layout it reads them.
struct Weights<T> {
    /// Both patch convolutions summed: an image's embedding.
    patch_sum: T,
    /// The first frame's and the second's, for a pair; `None` without video.
    patch_frames: Option<(T, T)>,
    pre_ln_w: T,
    pre_ln_b: T,
    blocks: Vec<Block<T>>,
    post_ln_w: T,
    post_ln_b: T,
    /// `mm.0` over a token's four rows.
    mm0_image: T,
    /// `mm.0` over a pair token's sixteen rows, the pool folded in.
    mm0_video: Option<T>,
    mm1: T,
    mm2: T,
}

/// What the encoder holds on the device.
struct Device {
    w: Weights<CudaSlice<f16>>,
    patches_in: CudaSlice<f16>,
    pos_embed_img: CudaSlice<f16>,
    positions: CudaSlice<i32>,
    embedded: CudaSlice<f16>,
    x: CudaSlice<f16>,
    normed: CudaSlice<f16>,
    qkv: CudaSlice<f16>,
    attn: CudaSlice<f16>,
    ffn: CudaSlice<f16>,
    scores: CudaSlice<f16>,
    mid_a: CudaSlice<f16>,
    mid_b: CudaSlice<f16>,
    /// The adapter's output, tokens in window order.
    out_f16: CudaSlice<f16>,
    /// The same in raster order: what [`MuseVisionForward::encode_half`]
    /// returns.
    out16: CudaSlice<f16>,
    /// The same widened: what [`MuseVisionForward::encode`] returns.
    out: CudaSlice<f32>,
}

/// The encoder on one device: resident, or on demand.
pub struct MuseVisionForward {
    kernels: VisionKernels,
    stream: Arc<CudaStream>,
    cfg: MuseVisionConfig,
    max_patches: usize,
    head_chunk: usize,
    host: Option<Weights<Vec<f16>>>,
    device: Option<Device>,
    pos_embed_host: Vec<f32>,
    video: bool,
    stage_f16: Vec<f16>,
    stage_pos: Vec<i32>,
    plan: RowPlan,
}

/// Where dim `d` of a head goes so that `vision_rope_qk`'s pairs are
/// llama.cpp's: see [`crate::models::inkling2_loop::cuda::vision`].
fn rope_slot(d: usize, head_dim: usize) -> usize {
    let (half_dim, quarter) = (head_dim / 2, head_dim / 4);
    let (axis, within) = (d / half_dim, d % half_dim);
    axis * quarter + within / 2 + (within % 2) * half_dim
}

/// The device's row order for one input.
#[derive(Default)]
struct RowPlan {
    /// Raster patch index of each device row.
    rows: Vec<u32>,
    /// Rows in each window, in order.
    windows: Vec<usize>,
    /// `(device token, raster token, length)`: runs of tokens consecutive
    /// in both orders.
    runs: Vec<(usize, usize, usize)>,
}

impl RowPlan {
    /// Order the rows of a `grid_w × grid_h` patch grid: windows of
    /// `window` patches a side in raster order; inside each, token cells in
    /// raster order; inside each cell, `merge × merge` groups in raster
    /// order, each `pool × pool` patches in raster order.
    fn build(&mut self, grid_w: u32, grid_h: u32, window: u32, merge: u32, pool: u32) {
        let cell = merge * pool;
        let (tw, th) = (grid_w / cell, grid_h / cell);
        self.rows.clear();
        self.windows.clear();
        self.runs.clear();
        let mut token = 0usize;
        let mut last: Option<usize> = None;
        for wy in 0..grid_h.div_ceil(window) {
            for wx in 0..grid_w.div_ceil(window) {
                let before = self.rows.len();
                let cells_x = (wx * window / cell)..((wx + 1) * window / cell).min(tw);
                let cells_y = (wy * window / cell)..((wy + 1) * window / cell).min(th);
                for cy in cells_y {
                    for cx in cells_x.clone() {
                        for sy in 0..merge {
                            for sx in 0..merge {
                                for py in 0..pool {
                                    for px in 0..pool {
                                        let x = cx * cell + sx * pool + px;
                                        let y = cy * cell + sy * pool + py;
                                        self.rows.push(y * grid_w + x);
                                    }
                                }
                            }
                        }
                        let raster = (cy * tw + cx) as usize;
                        match (self.runs.last_mut(), last) {
                            (Some(run), Some(prev)) if raster == prev + 1 => run.2 += 1,
                            _ => self.runs.push((token, raster, 1)),
                        }
                        last = Some(raster);
                        token += 1;
                    }
                }
                if self.rows.len() > before {
                    self.windows.push(self.rows.len() - before);
                }
            }
        }
    }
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
            head_chunk: heads.min(4),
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
    fn upload(&self) -> Result<Device, VisionForwardError> {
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
            embedded: Cuda::alloc_zeros(stream, rows * hidden)?,
            x: Cuda::alloc_zeros(stream, rows * hidden)?,
            normed: Cuda::alloc_zeros(stream, rows * hidden)?,
            qkv: Cuda::alloc_zeros(stream, rows * 3 * hidden)?,
            attn: Cuda::alloc_zeros(stream, rows * hidden)?,
            ffn: Cuda::alloc_zeros(stream, rows * ffn)?,
            scores: Cuda::alloc_zeros(stream, self.head_chunk * rows * rows)?,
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

    /// Encode an image or a frame pair: its tokens' rows of
    /// `projection_dim` floats, raster order over the output grid, at the
    /// start of the returned buffer. The stream is synchronized.
    pub fn encode(
        &mut self,
        image: &PreprocessedMuseImage,
    ) -> Result<&CudaSlice<f32>, VisionForwardError> {
        self.run(image, None)?;
        let tokens = image.tokens(&self.cfg) * self.cfg.projection_dim as usize;
        let d = self.device.as_mut().expect("encoded");
        self.kernels
            .to_f32(&self.stream, &d.out16, &mut d.out, tokens)?;
        Cuda::synchronize(&self.stream)?;
        Ok(&d.out)
    }

    /// [`Self::encode`] in binary16, as the adapter produced it: nothing is
    /// lost against the fp32 rows, which are these widened. Ordered on the
    /// encoder's stream, which is not synchronized: work queued after on
    /// that stream sees the rows.
    pub fn encode_half(
        &mut self,
        image: &PreprocessedMuseImage,
    ) -> Result<&CudaSlice<f16>, VisionForwardError> {
        self.run(image, None)?;
        Ok(&self.device.as_ref().expect("encoded").out16)
    }

    /// Widen `n` binary16 values from `src` at `src_at` into `dst` at
    /// `dst_at`, ordered on this encoder's stream: for rows kept in
    /// binary16 and read as fp32.
    pub fn widen(
        &self,
        src: &CudaSlice<f16>,
        src_at: usize,
        dst: &mut CudaSlice<f32>,
        dst_at: usize,
        n: usize,
    ) -> Result<(), VisionForwardError> {
        assert!(
            src_at + n <= src.len() && dst_at + n <= dst.len(),
            "widen out of bounds"
        );
        // SAFETY: both views lie inside their buffers (asserted), and are
        // used only by the launch below, ordered on this stream while both
        // buffers are borrowed.
        let (from, mut to) = unsafe {
            (
                crate::device::cuda::viewslice::subslice(&self.stream, src, src_at, n),
                crate::device::cuda::viewslice::subslice(&self.stream, dst, dst_at, n),
            )
        };
        self.kernels.to_f32(&self.stream, &from, &mut to, n)?;
        Ok(())
    }

    /// The residual stream after the first `blocks` blocks, unscaled,
    /// `[patches][hidden]` in raster order: for locating a difference from
    /// the reference, not for serving.
    #[doc(hidden)]
    pub fn encode_through(
        &mut self,
        image: &PreprocessedMuseImage,
        blocks: usize,
    ) -> Result<Vec<f32>, VisionForwardError> {
        self.run(image, Some(blocks))?;
        let hidden = self.cfg.hidden_size as usize;
        let rows = image.n_patches();
        let d = self.device.as_ref().expect("encoded");
        let mut window = vec![0.0f32; rows * hidden];
        Cuda::copy_to_host(&self.stream, &d.out, 0, &mut window)?;
        let mut raster = vec![0.0f32; rows * hidden];
        for (row, &r) in window.chunks_exact(hidden).zip(&self.plan.rows) {
            for (to, v) in raster[r as usize * hidden..][..hidden].iter_mut().zip(row) {
                *to = v / RESIDUAL_SCALE;
            }
        }
        Ok(raster)
    }

    /// The pipeline, into `out16`; with `stop`, only that many blocks, the
    /// residual left in `out` as fp32 in device row order.
    fn run(
        &mut self,
        image: &PreprocessedMuseImage,
        stop: Option<usize>,
    ) -> Result<(), VisionForwardError> {
        let cfg = self.cfg;
        let hidden = cfg.hidden_size as usize;
        let heads = cfg.num_heads as usize;
        let d_head = cfg.head_dim() as usize;
        let ffn = cfg.ffn_size as usize;
        let patch_len = cfg.patch_elems() as usize;
        let adapter = cfg.adapter_size as usize;
        let proj = cfg.projection_dim as usize;
        let (gw, gh) = (image.grid_w, image.grid_h);
        let patches = image.n_patches();
        if patches > self.max_patches {
            return Err(VisionForwardError::TooManyPatches {
                patches,
                max: self.max_patches,
            });
        }
        if image.video && !self.video {
            return Err(VisionForwardError::WrongWeights {
                what: "video: this encoder was built for images only",
            });
        }
        let pool = if image.video { cfg.video_pool } else { 1 };
        let cell = cfg.spatial_merge * pool;
        assert!(
            gw.is_multiple_of(cell) && gh.is_multiple_of(cell),
            "whole token cells"
        );
        assert_eq!(
            image.patches.len(),
            image.frames() * patches * patch_len,
            "patch buffer size"
        );
        if self.device.is_none() {
            self.device = Some(self.upload()?);
        }
        let Self {
            kernels,
            stream,
            device,
            stage_f16,
            stage_pos,
            pos_embed_host,
            head_chunk,
            plan,
            ..
        } = self;
        let d = device.as_mut().expect("uploaded above");
        plan.build(gw, gh, cfg.window_edge(), cfg.spatial_merge, pool);
        let rows = patches;

        // Pixels of each frame, the resized position grid, and each row's
        // one-indexed (x, y), all in device row order.
        stage_f16.clear();
        for f in 0..image.frames() {
            let frame = image.frame(f, patch_len);
            for &raster in &plan.rows {
                let patch = &frame[raster as usize * patch_len..][..patch_len];
                stage_f16.extend(patch.iter().map(|&v| f16::from_f32(v)));
            }
        }
        Cuda::copy_from_host(stream, stage_f16, &mut d.patches_in, 0)?;
        let pos = resized_position_embedding(pos_embed_host, hidden, cfg.pos_grid as usize, gw, gh);
        stage_f16.clear();
        for &raster in &plan.rows {
            let row = &pos[raster as usize * hidden..][..hidden];
            stage_f16.extend(row.iter().map(|&v| f16::from_f32(v)));
        }
        Cuda::copy_from_host(stream, stage_f16, &mut d.pos_embed_img, 0)?;
        stage_pos.clear();
        for &raster in &plan.rows {
            stage_pos.push((raster % gw) as i32 + 1);
            stage_pos.push((raster / gw) as i32 + 1);
        }
        Cuda::copy_from_host(stream, stage_pos, &mut d.positions, 0)?;

        // Patch embedding (no bias): the summed kernels over an image, one
        // kernel a frame over a pair.
        if image.video {
            let (w0, w1) = d.w.patch_frames.as_ref().expect("built with video");
            kernels.proj(
                &d.patches_in,
                w0,
                None,
                &mut d.embedded,
                rows,
                patch_len,
                hidden,
                0.0,
            )?;
            // The second frame's pixels follow the first's.
            // SAFETY: the view lies inside `patches_in`, which holds two
            // frames of `max_patches >= rows` patches, and is read only by
            // the launch below, ordered on `stream` with the buffer alive.
            let second = unsafe {
                crate::device::cuda::viewslice::subslice(
                    stream,
                    &d.patches_in,
                    rows * patch_len,
                    rows * patch_len,
                )
            };
            kernels.proj(
                &second,
                w1,
                None,
                &mut d.embedded,
                rows,
                patch_len,
                hidden,
                1.0,
            )?;
        } else {
            kernels.proj(
                &d.patches_in,
                &d.w.patch_sum,
                None,
                &mut d.embedded,
                rows,
                patch_len,
                hidden,
                0.0,
            )?;
        }
        kernels.add_assign(stream, &mut d.embedded, &d.pos_embed_img, rows * hidden)?;
        kernels.layer_norm(
            stream,
            &d.embedded,
            &mut d.x,
            &d.w.pre_ln_w,
            &d.w.pre_ln_b,
            rows,
            hidden,
            cfg.ln_eps,
        )?;

        let scale = 1.0 / (d_head as f32).sqrt();
        let whole = [rows];
        // The norms that read the scaled residual: see the module
        // documentation.
        let residual_eps = cfg.ln_eps * RESIDUAL_SCALE * RESIDUAL_SCALE;
        for (il, blk) in d.w.blocks.iter().enumerate() {
            if stop == Some(il) {
                break;
            }
            kernels.layer_norm(
                stream,
                &d.x,
                &mut d.normed,
                &blk.ln1_w,
                &blk.ln1_b,
                rows,
                hidden,
                residual_eps,
            )?;
            kernels.proj(
                &d.normed,
                &blk.qkv_w,
                Some(&blk.qkv_b),
                &mut d.qkv,
                rows,
                hidden,
                3 * hidden,
                0.0,
            )?;
            kernels.rope_qk(
                stream,
                &mut d.qkv,
                &d.positions,
                rows,
                hidden,
                d_head,
                cfg.rope_theta,
            )?;
            // A global block attends over every row; a windowed one within
            // each window's run.
            let segments: &[usize] = if cfg.is_global(il as u32) {
                &whole
            } else {
                &plan.windows
            };
            let mut r0 = 0usize;
            for &len in segments {
                let mut h0 = 0usize;
                while h0 < heads {
                    let chunk = (*head_chunk).min(heads - h0);
                    let qkv_at = r0 * 3 * hidden + h0 * d_head;
                    kernels.attn_scores(
                        &d.qkv,
                        qkv_at,
                        qkv_at + hidden,
                        &mut d.scores,
                        len,
                        3 * hidden,
                        d_head,
                        chunk,
                        scale,
                    )?;
                    kernels.softmax_rows(stream, &mut d.scores, chunk * len, len)?;
                    kernels.attn_output(
                        &d.scores,
                        &d.qkv,
                        qkv_at + 2 * hidden,
                        &mut d.attn,
                        r0 * hidden + h0 * d_head,
                        len,
                        3 * hidden,
                        hidden,
                        d_head,
                        chunk,
                    )?;
                    h0 += chunk;
                }
                r0 += len;
            }
            kernels.proj(
                &d.attn,
                &blk.out_w,
                Some(&blk.out_b),
                &mut d.x,
                rows,
                hidden,
                hidden,
                1.0,
            )?;
            kernels.layer_norm(
                stream,
                &d.x,
                &mut d.normed,
                &blk.ln2_w,
                &blk.ln2_b,
                rows,
                hidden,
                residual_eps,
            )?;
            kernels.proj(
                &d.normed,
                &blk.up_w,
                Some(&blk.up_b),
                &mut d.ffn,
                rows,
                hidden,
                ffn,
                0.0,
            )?;
            kernels.gelu_erf(stream, &mut d.ffn, rows * ffn)?;
            kernels.proj(
                &d.ffn,
                &blk.down_w,
                Some(&blk.down_b),
                &mut d.x,
                rows,
                ffn,
                hidden,
                1.0,
            )?;
        }

        if stop.is_some() {
            kernels.to_f32(stream, &d.x, &mut d.out, rows * hidden)?;
            Cuda::synchronize(stream)?;
            return Ok(());
        }
        // Post-norm, then a token's consecutive rows into the adapter.
        kernels.layer_norm(
            stream,
            &d.x,
            &mut d.normed,
            &d.w.post_ln_w,
            &d.w.post_ln_b,
            rows,
            hidden,
            residual_eps,
        )?;
        let per_token = (cell * cell) as usize;
        let tokens = rows / per_token;
        let mm0 = if image.video {
            d.w.mm0_video.as_ref().expect("built with video")
        } else {
            &d.w.mm0_image
        };
        kernels.proj(
            &d.normed,
            mm0,
            None,
            &mut d.mid_a,
            tokens,
            per_token * hidden,
            adapter,
            0.0,
        )?;
        kernels.gelu_erf(stream, &mut d.mid_a, tokens * adapter)?;
        kernels.proj(
            &d.mid_a,
            &d.w.mm1,
            None,
            &mut d.mid_b,
            tokens,
            adapter,
            adapter,
            0.0,
        )?;
        kernels.gelu_erf(stream, &mut d.mid_b, tokens * adapter)?;
        kernels.proj(
            &d.mid_b,
            &d.w.mm2,
            None,
            &mut d.out_f16,
            tokens,
            adapter,
            proj,
            0.0,
        )?;
        for &(from, to, len) in &plan.runs {
            Cuda::copy(
                stream,
                &d.out_f16,
                from * proj,
                &mut d.out16,
                to * proj,
                len * proj,
            )?;
        }
        Ok(())
    }

    /// [`Self::encode`], read back to the host.
    pub fn encode_to_host(
        &mut self,
        image: &PreprocessedMuseImage,
    ) -> Result<Vec<f32>, VisionForwardError> {
        let len = image.tokens(&self.cfg) * self.cfg.projection_dim as usize;
        let stream = Arc::clone(&self.stream);
        let out = self.encode(image)?;
        let mut host = vec![0.0f32; len];
        Cuda::copy_to_host(&stream, out, 0, &mut host)?;
        Ok(host)
    }
}

#[cfg(test)]
mod tests {
    use super::RowPlan;

    #[test]
    fn a_plan_covers_each_patch_once_and_each_window_in_one_run() {
        // 70x42 patches: six windows of 32, four of them partial.
        let mut plan = RowPlan::default();
        plan.build(70, 42, 32, 2, 1);
        assert_eq!(plan.windows, [1024, 1024, 192, 320, 320, 60]);
        let mut seen = plan.rows.clone();
        seen.sort_unstable();
        assert_eq!(seen, (0..70 * 42).collect::<Vec<_>>());
        // A token's four rows are its 2x2 cell, raster.
        assert_eq!(&plan.rows[..4], &[0, 1, 70, 71]);
        // Every output token is placed once.
        let mut tokens: Vec<usize> = plan
            .runs
            .iter()
            .flat_map(|&(_, to, len)| to..to + len)
            .collect();
        tokens.sort_unstable();
        assert_eq!(tokens, (0..35 * 21).collect::<Vec<_>>());
    }

    #[test]
    fn a_pair_s_token_is_four_pooled_groups_of_four() {
        let mut plan = RowPlan::default();
        plan.build(8, 4, 32, 2, 2);
        // Token 0 covers columns 0..4 of rows 0..4; its first group is the
        // top-left 2x2, its second the top-right.
        assert_eq!(&plan.rows[..8], &[0, 1, 8, 9, 2, 3, 10, 11]);
        assert_eq!(plan.runs, [(0, 0, 2)]);
    }
}
