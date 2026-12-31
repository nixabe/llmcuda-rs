//! The `inkling2v` vision tower on the device: preprocessed images to the
//! rows the language model takes in place of token embeddings.
//!
//! The reference, and the tower's provenance in llama.cpp, is
//! [`llmcuda_kernels::inkling_vision`]. This is that pipeline over
//! [`VisionKernels`], the kernel set of the `qwen3vl_merger` tower, with
//! binary16 activations as there. Three things are arranged at load so
//! those kernels fit a different tower:
//!
//! - **Token order.** The transformer has no mask and takes its positions
//!   explicitly, so the order of its rows is free. Patches go in 2x2-cell
//!   order with the class token *last*: the merge is then four consecutive
//!   rows read as one, and the class token is simply not among them.
//! - **Rotary layout.** llama.cpp rotates adjacent pairs, dims `[0, 32)` of
//!   a head by x and `[32, 64)` by y. `vision_rope_qk` rotates pairs
//!   `(j, j + 32)`, the first sixteen by one position and the rest by the
//!   other. The rows of the query and key projections are permuted to
//!   match (dim `2i` to slot `i`, `2i + 1` to `i + 32`, and the y half
//!   beside them); `q . k` does not see a permutation both share.
//! - **Layer scale.** A block's `ls1` and `ls2` multiply the output of its
//!   output projection and of its feed-forward, per channel; they are
//!   folded into those projections' rows and biases, so the projection can
//!   accumulate straight onto the residual.
//!
//! One instance per worker, every buffer allocated at construction for
//! `max_patches`; encoding allocates nothing on the device. Built with
//! [`InklingVisionForward::on_demand`] instead, the tower keeps its weights
//! converted in host memory and its device buffers only from an encode to
//! the next [`InklingVisionForward::release`]: about a gigabyte of device
//! memory, at 4,096 patches, that is not held between images.

use super::device::Device;
use llmcuda_backend::Backend;
use std::sync::Arc;

use super::device::{Buffer, Context, Stream};
use half::f16;

use super::device::kernels::vision::VisionKernels;
use llmcuda_kernels::inkling_vision::{
    InklingVisionWeights, PreprocessedInklingImage, resized_position_embedding,
};
use llmcuda_kernels::vision::cell_order_index;
use llmcuda_model::InklingVisionConfig;

use super::super::qwen_vision::VisionForwardError;

/// A transformer block's tensors, `T` a host vector or a device buffer.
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

/// Every weight the device reads, as binary16 in the order and layout it
/// reads them: on the host, or uploaded.
struct Weights<T> {
    patch_embed: T,
    pre_ln_w: T,
    pre_ln_b: T,
    blocks: Vec<Block<T>>,
    mm1_w: T,
    mm2_w: T,
}

/// What the tower holds on the device: its weights and the activations of
/// an image of up to `max_patches` patches.
struct Resident {
    w: Weights<Buffer<f16>>,
    patches_in: Buffer<f16>,
    embedded: Buffer<f16>,
    x: Buffer<f16>,
    normed: Buffer<f16>,
    qkv: Buffer<f16>,
    attn: Buffer<f16>,
    ffn: Buffer<f16>,
    scores: Buffer<f16>,
    pos_embed_img: Buffer<f16>,
    positions: Buffer<i32>,
    merged_mid: Buffer<f16>,
    out_f16: Buffer<f16>,
    out_f32: Buffer<f32>,
}

/// The tower on one device: resident, or on demand.
pub struct InklingVisionForward {
    kernels: VisionKernels,
    stream: Arc<Stream>,
    cfg: InklingVisionConfig,
    max_patches: usize,
    head_chunk: usize,

    /// The weights on the host, kept only by a tower on demand.
    host: Option<Weights<Vec<f16>>>,
    /// Everything on the device: always present for a resident tower; for
    /// one on demand, from an encode to the next release.
    device: Option<Resident>,
    /// The learned position grid, resized per image on the host.
    pos_embed_host: Vec<f32>,
    /// The class token's row: its embedding plus its position embedding.
    class_row: Vec<f16>,

    stage_f16: Vec<f16>,
    stage_pos: Vec<i32>,
}

fn half(values: impl IntoIterator<Item = f32>) -> Vec<f16> {
    values.into_iter().map(f16::from_f32).collect()
}

/// Where dim `d` of a head goes so that `vision_rope_qk`'s pairs are
/// llama.cpp's: see the module documentation.
fn rope_slot(d: usize, head_dim: usize) -> usize {
    let (half_dim, quarter) = (head_dim / 2, head_dim / 4);
    let (axis, within) = (d / half_dim, d % half_dim);
    axis * quarter + within / 2 + (within % 2) * half_dim
}

impl InklingVisionForward {
    /// Upload `weights` and allocate for images of up to `max_patches`
    /// patches (`max_patches / 4` output rows).
    pub fn new(
        ctx: &Arc<Context>,
        stream: Arc<Stream>,
        cfg: &InklingVisionConfig,
        weights: &InklingVisionWeights,
        max_patches: usize,
    ) -> Result<Self, VisionForwardError> {
        let mut tower = Self::on_demand(ctx, stream, cfg, weights, max_patches)?;
        tower.device = Some(tower.upload()?);
        tower.host = None;
        Ok(tower)
    }

    /// [`Self::new`], but nothing is uploaded or allocated on the device
    /// until an image is encoded, and [`Self::release`] gives all of it
    /// back. The weights are kept on the host, converted.
    pub fn on_demand(
        ctx: &Arc<Context>,
        stream: Arc<Stream>,
        cfg: &InklingVisionConfig,
        weights: &InklingVisionWeights,
        max_patches: usize,
    ) -> Result<Self, VisionForwardError> {
        let hidden = cfg.hidden_size as usize;
        let ffn = cfg.ffn_size as usize;
        let d_head = cfg.head_dim() as usize;
        let heads = cfg.num_heads as usize;
        let patch_len = cfg.patch_elems() as usize;
        let merged = cfg.merger_input_dim() as usize;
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
        check("patch_embed", weights.patch_embed.len(), patch_len * hidden)?;
        check("blocks", weights.blocks.len(), cfg.num_layers as usize)?;
        check("mm1", weights.mm1_w.len(), merged * merged)?;
        check("mm2", weights.mm2_w.len(), merged * proj)?;
        check("head_dim", d_head % 4, 0)?;
        let edge = cfg.pos_grid_edge() as usize;
        check("pos_embed", weights.pos_embed.len(), edge * edge * hidden)?;

        let kernels = VisionKernels::new(ctx, stream.clone())?;
        let up = |v: Vec<f16>| -> Result<Vec<f16>, VisionForwardError> { Ok(v) };
        let plain = |v: &[f32]| half(v.iter().copied());
        // Rows of a projection scaled per output channel.
        let scaled = |w: &[f32], scale: &[f32], n_in: usize| {
            half(
                w.chunks_exact(n_in)
                    .zip(scale)
                    .flat_map(|(row, s)| row.iter().map(move |v| v * s)),
            )
        };
        let blocks = weights
            .blocks
            .iter()
            .map(|b| {
                check("attn_q", b.q_w.len(), hidden * hidden)?;
                check("ls1", b.ls1.len(), hidden)?;
                check("ls2", b.ls2.len(), hidden)?;
                // The fused projection: query and key rows in rotary
                // order, value rows as stored.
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
                Ok(Block {
                    ln1_w: up(plain(&b.ln1_w))?,
                    ln1_b: up(plain(&b.ln1_b))?,
                    qkv_w: up(plain(&qkv_w))?,
                    qkv_b: up(plain(&qkv_b))?,
                    out_w: up(scaled(&b.out_w, &b.ls1, hidden))?,
                    out_b: up(half(b.out_b.iter().zip(&b.ls1).map(|(v, s)| v * s)))?,
                    ln2_w: up(plain(&b.ln2_w))?,
                    ln2_b: up(plain(&b.ln2_b))?,
                    up_w: up(plain(&b.up_w))?,
                    up_b: up(plain(&b.up_b))?,
                    down_w: up(scaled(&b.down_w, &b.ls2, ffn))?,
                    down_b: up(half(b.down_b.iter().zip(&b.ls2).map(|(v, s)| v * s)))?,
                })
            })
            .collect::<Result<Vec<_>, VisionForwardError>>()?;

        let head_chunk = heads.min(4);
        Ok(Self {
            host: Some(Weights {
                patch_embed: plain(&weights.patch_embed),
                pre_ln_w: plain(&weights.pre_ln_w),
                pre_ln_b: plain(&weights.pre_ln_b),
                blocks,
                mm1_w: plain(&weights.mm1_w),
                mm2_w: plain(&weights.mm2_w),
            }),
            device: None,
            pos_embed_host: weights.pos_embed.clone(),
            class_row: half(
                weights
                    .class_embed
                    .iter()
                    .zip(&weights.class_pos_embed)
                    .map(|(a, b)| a + b),
            ),
            stage_f16: Vec::with_capacity(max_patches * patch_len.max(hidden)),
            stage_pos: Vec::with_capacity(2 * (max_patches + 1)),
            kernels,
            stream,
            cfg: *cfg,
            max_patches,
            head_chunk,
        })
    }

    /// Everything the device holds, from the weights on the host.
    fn upload(&self) -> Result<Resident, VisionForwardError> {
        let host = self.host.as_ref().expect("the weights are on the host");
        let stream = &self.stream;
        let up = |v: &Vec<f16>| -> Result<Buffer<f16>, VisionForwardError> {
            Ok(Device::upload(stream, v)?)
        };
        let cfg = &self.cfg;
        let hidden = cfg.hidden_size as usize;
        let ffn = cfg.ffn_size as usize;
        let patch_len = cfg.patch_elems() as usize;
        let merged = cfg.merger_input_dim() as usize;
        let proj = cfg.projection_dim as usize;
        let max_patches = self.max_patches;
        let rows = max_patches + 1;
        let max_tokens = max_patches / cfg.merge_factor() as usize;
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
        Ok(Resident {
            w: Weights {
                patch_embed: up(&host.patch_embed)?,
                pre_ln_w: up(&host.pre_ln_w)?,
                pre_ln_b: up(&host.pre_ln_b)?,
                blocks,
                mm1_w: up(&host.mm1_w)?,
                mm2_w: up(&host.mm2_w)?,
            },
            patches_in: Device::alloc_zeros(stream, max_patches * patch_len)?,
            embedded: Device::alloc_zeros(stream, rows * hidden)?,
            x: Device::alloc_zeros(stream, rows * hidden)?,
            normed: Device::alloc_zeros(stream, rows * hidden)?,
            qkv: Device::alloc_zeros(stream, rows * 3 * hidden)?,
            attn: Device::alloc_zeros(stream, rows * hidden)?,
            ffn: Device::alloc_zeros(stream, rows * ffn)?,
            scores: Device::alloc_zeros(stream, self.head_chunk * rows * rows)?,
            pos_embed_img: Device::alloc_zeros(stream, max_patches * hidden)?,
            positions: Device::alloc_zeros(stream, 2 * rows)?,
            merged_mid: Device::alloc_zeros(stream, max_tokens * merged)?,
            out_f16: Device::alloc_zeros(stream, max_tokens * proj)?,
            out_f32: Device::alloc_zeros(stream, max_tokens * proj)?,
        })
    }

    /// For a tower on demand, give back everything it holds on the device;
    /// the next encode uploads it again. A resident tower keeps it.
    pub fn release(&mut self) {
        if self.host.is_some() {
            self.device = None;
        }
    }

    /// Whether it keeps what it holds on the device between images.
    pub fn is_resident(&self) -> bool {
        self.host.is_none()
    }

    /// The tower's configuration.
    pub fn config(&self) -> &InklingVisionConfig {
        &self.cfg
    }

    /// Encode one image: its `(grid_w / 2) * (grid_h / 2)` rows of
    /// `projection_dim` floats, in raster order over the merged grid, at
    /// the start of the returned buffer. The stream is synchronized.
    pub fn encode(
        &mut self,
        image: &PreprocessedInklingImage,
    ) -> Result<&Buffer<f32>, VisionForwardError> {
        let cfg = self.cfg;
        let hidden = cfg.hidden_size as usize;
        let heads = cfg.num_heads as usize;
        let d_head = cfg.head_dim() as usize;
        let ffn = cfg.ffn_size as usize;
        let patch_len = cfg.patch_elems() as usize;
        let (gw, gh) = (image.grid_w, image.grid_h);
        let patches = (gw * gh) as usize;
        if patches > self.max_patches {
            return Err(VisionForwardError::TooManyPatches {
                patches,
                max: self.max_patches,
            });
        }
        assert_eq!(
            image.patches.len(),
            patches * patch_len,
            "patch buffer size"
        );
        assert!(
            gw.is_multiple_of(2) && gh.is_multiple_of(2),
            "whole 2x2 cells"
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
            class_row,
            head_chunk,
            ..
        } = self;
        let d = device.as_mut().expect("uploaded above");
        let rows = patches + 1;

        // Per-image inputs in cell order: pixels, the resized position
        // grid, and each row's (x + 1, y + 1); the class token sits last,
        // at (0, 0).
        let cell = |raster: usize| cell_order_index(raster as u32 % gw, raster as u32 / gw, gw);
        stage_f16.clear();
        stage_f16.resize(patches * patch_len, f16::ZERO);
        for (raster, patch) in image.patches.chunks_exact(patch_len).enumerate() {
            let at = cell(raster) * patch_len;
            for (to, v) in stage_f16[at..at + patch_len].iter_mut().zip(patch) {
                *to = f16::from_f32(*v);
            }
        }
        Device::copy_from_host(stream, stage_f16, &mut d.patches_in, 0)?;
        let pos = resized_position_embedding(
            pos_embed_host,
            hidden,
            cfg.pos_grid_edge() as usize,
            gw,
            gh,
        );
        stage_f16.clear();
        stage_f16.resize(patches * hidden, f16::ZERO);
        for (raster, row) in pos.chunks_exact(hidden).enumerate() {
            let at = cell(raster) * hidden;
            for (to, v) in stage_f16[at..at + hidden].iter_mut().zip(row) {
                *to = f16::from_f32(*v);
            }
        }
        Device::copy_from_host(stream, stage_f16, &mut d.pos_embed_img, 0)?;
        stage_pos.clear();
        stage_pos.resize(2 * rows, 0);
        for raster in 0..patches {
            let at = cell(raster);
            stage_pos[2 * at] = (raster as u32 % gw) as i32 + 1;
            stage_pos[2 * at + 1] = (raster as u32 / gw) as i32 + 1;
        }
        Device::copy_from_host(stream, stage_pos, &mut d.positions, 0)?;

        // Patch embedding (no bias) plus position embedding; the class row.
        kernels.proj(
            &d.patches_in,
            &d.w.patch_embed,
            None,
            &mut d.embedded,
            patches,
            patch_len,
            hidden,
            0.0,
        )?;
        kernels.add_assign(stream, &mut d.embedded, &d.pos_embed_img, patches * hidden)?;
        assert_eq!(class_row.len(), (rows - patches) * hidden);
        Device::copy_from_host(stream, class_row, &mut d.embedded, patches * hidden)?;
        // The residual stream starts from the pre-norm's output.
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
        for blk in &d.w.blocks {
            kernels.layer_norm(
                stream,
                &d.x,
                &mut d.normed,
                &blk.ln1_w,
                &blk.ln1_b,
                rows,
                hidden,
                cfg.ln_eps,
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
            let mut h0 = 0usize;
            while h0 < heads {
                let chunk = (*head_chunk).min(heads - h0);
                kernels.attn_scores(
                    &d.qkv,
                    h0 * d_head,
                    hidden + h0 * d_head,
                    &mut d.scores,
                    rows,
                    3 * hidden,
                    d_head,
                    chunk,
                    scale,
                )?;
                kernels.softmax_rows(stream, &mut d.scores, chunk * rows, rows)?;
                kernels.attn_output(
                    &d.scores,
                    &d.qkv,
                    2 * hidden + h0 * d_head,
                    &mut d.attn,
                    h0 * d_head,
                    rows,
                    3 * hidden,
                    hidden,
                    d_head,
                    chunk,
                )?;
                h0 += chunk;
            }
            // Output projection, layer scale folded in, onto the residual.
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
                cfg.ln_eps,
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

        // No final norm. Four consecutive rows are one merged row, and the
        // class token, last, is in none of them.
        let merge = cfg.merge_factor() as usize;
        let merged = cfg.merger_input_dim() as usize;
        let proj = cfg.projection_dim as usize;
        let tokens = patches / merge;
        kernels.proj(
            &d.x,
            &d.w.mm1_w,
            None,
            &mut d.merged_mid,
            tokens,
            merged,
            merged,
            0.0,
        )?;
        kernels.gelu_erf(stream, &mut d.merged_mid, tokens * merged)?;
        kernels.proj(
            &d.merged_mid,
            &d.w.mm2_w,
            None,
            &mut d.out_f16,
            tokens,
            merged,
            proj,
            0.0,
        )?;
        kernels.to_f32(stream, &d.out_f16, &mut d.out_f32, tokens * proj)?;
        Device::synchronize(stream)?;
        Ok(&d.out_f32)
    }

    /// [`Self::encode`], read back to the host.
    pub fn encode_to_host(
        &mut self,
        image: &PreprocessedInklingImage,
    ) -> Result<Vec<f32>, VisionForwardError> {
        let tokens = (image.grid_w / 2 * (image.grid_h / 2)) as usize;
        let len = tokens * self.cfg.projection_dim as usize;
        let stream = Arc::clone(&self.stream);
        let out = self.encode(image)?;
        let mut host = vec![0.0f32; len];
        Device::copy_to_host(&stream, out, 0, &mut host)?;
        Ok(host)
    }
}

#[cfg(test)]
mod tests {
    use super::rope_slot;

    #[test]
    fn rotary_slots_pair_adjacent_dims_across_the_half() {
        // x pairs (0, 1), (2, 3) .. fill slots (0, 32), (1, 33) ..; y pairs
        // (32, 33) .. fill (16, 48) ..: a permutation of the head.
        assert_eq!((rope_slot(0, 64), rope_slot(1, 64)), (0, 32));
        assert_eq!((rope_slot(30, 64), rope_slot(31, 64)), (15, 47));
        assert_eq!((rope_slot(32, 64), rope_slot(33, 64)), (16, 48));
        assert_eq!((rope_slot(62, 64), rope_slot(63, 64)), (31, 63));
        let mut seen = [false; 64];
        for d in 0..64 {
            seen[rope_slot(d, 64)] = true;
        }
        assert!(seen.iter().all(|s| *s));
    }
}
