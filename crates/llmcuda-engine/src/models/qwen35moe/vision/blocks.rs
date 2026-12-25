//! The blocks of a SigLIP-shaped tower on the device: pre-LayerNorm
//! attention over every patch, with rotary positions or without, and a GELU
//! MLP.
//!
//! The `qwen3vl_merger` tower ([`VisionForward`](super::VisionForward)) and
//! Hy4.1-flash's are these blocks between an embedding and a projector of
//! their own. The reference is [`llmcuda_kernels::vision::run_blocks`].
//! Everything is allocated at startup for the largest image (AGENTS.md rule
//! 6).

use std::sync::Arc;

use half::f16;
use llmcuda_backend::Backend;
use llmcuda_kernels::vision::VisionBlockWeights;
use llmcuda_model::VisionConfig;

use super::VisionForwardError;
use super::device::kernels::vision::VisionKernels;
use super::device::{Buffer, Context, Device, Stream};

/// Heads whose score matrices are made at once, which bounds their
/// `heads * patches²` elements.
const HEADS_AT_ONCE: usize = 4;

/// The MLP's activation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Activation {
    /// The tanh approximation of GELU.
    Tanh,
    /// GELU itself.
    Exact,
}

/// One block's weights, binary16.
struct DeviceBlock {
    ln1_w: Buffer<f16>,
    ln1_b: Buffer<f16>,
    qkv_w: Buffer<f16>,
    qkv_b: Buffer<f16>,
    out_w: Buffer<f16>,
    out_b: Buffer<f16>,
    ln2_w: Buffer<f16>,
    ln2_b: Buffer<f16>,
    up_w: Buffer<f16>,
    up_b: Buffer<f16>,
    down_w: Buffer<f16>,
    down_b: Buffer<f16>,
}

/// A tower's blocks, and the rows they work on.
pub struct VisionBlocks {
    /// The kernels, for what comes before and after the blocks too.
    pub kernels: VisionKernels,
    /// `[patches][hidden]`: what [`Self::run`] is given and leaves.
    pub x: Buffer<f16>,
    /// As large, and free outside of [`Self::run`].
    pub normed: Buffer<f16>,
    stream: Arc<Stream>,
    cfg: VisionConfig,
    blocks: Vec<DeviceBlock>,
    qkv: Buffer<f16>,
    attn: Buffer<f16>,
    ffn: Buffer<f16>,
    scores: Buffer<f16>,
    max_patches: usize,
}

/// `values` in binary16 on the stream's device.
pub(crate) fn upload_half(
    stream: &Arc<Stream>,
    values: &[f32],
) -> Result<Buffer<f16>, VisionForwardError> {
    let half: Vec<f16> = values.iter().map(|&v| f16::from_f32(v)).collect();
    Ok(Device::upload(stream, &half)?)
}

impl VisionBlocks {
    /// Upload `weights` and allocate for images of up to `max_patches`.
    pub fn new(
        ctx: &Arc<Context>,
        stream: &Arc<Stream>,
        cfg: &VisionConfig,
        weights: &[VisionBlockWeights],
        max_patches: usize,
    ) -> Result<Self, VisionForwardError> {
        if weights.len() != cfg.num_layers as usize {
            return Err(VisionForwardError::WrongWeights { what: "blocks" });
        }
        let (hidden, ffn) = (cfg.hidden_size as usize, cfg.ffn_size as usize);
        let up = |values: &[f32]| upload_half(stream, values);
        let block = |b: &VisionBlockWeights| -> Result<DeviceBlock, VisionForwardError> {
            Ok(DeviceBlock {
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
        };
        let heads = HEADS_AT_ONCE.min(cfg.num_heads as usize);
        let zeros = |len: usize| Device::alloc_zeros::<f16>(stream, len);
        Ok(Self {
            kernels: VisionKernels::new(ctx, stream.clone())?,
            blocks: weights.iter().map(block).collect::<Result<_, _>>()?,
            x: zeros(max_patches * hidden)?,
            normed: zeros(max_patches * hidden)?,
            qkv: zeros(max_patches * 3 * hidden)?,
            attn: zeros(max_patches * hidden)?,
            ffn: zeros(max_patches * ffn)?,
            scores: zeros(heads * max_patches * max_patches)?,
            stream: Arc::clone(stream),
            cfg: *cfg,
            max_patches,
        })
    }

    /// Bytes of the buffers that [`Self::new`] makes for `max_patches`.
    pub fn scratch_bytes(cfg: &VisionConfig, max_patches: usize) -> usize {
        let (hidden, ffn) = (cfg.hidden_size as usize, cfg.ffn_size as usize);
        let heads = HEADS_AT_ONCE.min(cfg.num_heads as usize);
        // `x`, `normed`, `attn` and the three of `qkv`; `ffn`; `scores`.
        max_patches * (6 * hidden + ffn + heads * max_patches) * size_of::<f16>()
    }

    /// Run every block over the first `n` rows of [`Self::x`], a patch each.
    /// `positions` has each row's `(row, column)` for rotary attention.
    pub fn run(
        &mut self,
        n: usize,
        positions: Option<&Buffer<i32>>,
        act: Activation,
    ) -> Result<(), VisionForwardError> {
        for layer in 0..self.blocks.len() {
            self.block(layer, n, positions, act)?;
        }
        Ok(())
    }

    /// Run block `layer` alone, as [`Self::run`] does.
    pub fn block(
        &mut self,
        layer: usize,
        n: usize,
        positions: Option<&Buffer<i32>>,
        act: Activation,
    ) -> Result<(), VisionForwardError> {
        if n > self.max_patches {
            return Err(VisionForwardError::TooManyPatches {
                patches: n,
                max: self.max_patches,
            });
        }
        let cfg = &self.cfg;
        let (kernels, stream) = (&self.kernels, &self.stream);
        let (hidden, ffn) = (cfg.hidden_size as usize, cfg.ffn_size as usize);
        let (heads, d_head) = (cfg.num_heads as usize, cfg.head_dim() as usize);
        let scale = 1.0 / (d_head as f32).sqrt();
        let blk = &self.blocks[layer];

        kernels.layer_norm(
            stream,
            &self.x,
            &mut self.normed,
            &blk.ln1_w,
            &blk.ln1_b,
            n,
            hidden,
            cfg.ln_eps,
        )?;
        kernels.proj(
            &self.normed,
            &blk.qkv_w,
            Some(&blk.qkv_b),
            &mut self.qkv,
            n,
            hidden,
            3 * hidden,
            0.0,
        )?;
        if let Some(positions) = positions {
            kernels.rope_qk(
                stream,
                &mut self.qkv,
                positions,
                n,
                hidden,
                d_head,
                cfg.rope_theta,
            )?;
        }
        for h0 in (0..heads).step_by(HEADS_AT_ONCE) {
            let chunk = HEADS_AT_ONCE.min(heads - h0);
            kernels.attn_scores(
                &self.qkv,
                h0 * d_head,
                hidden + h0 * d_head,
                &mut self.scores,
                n,
                3 * hidden,
                d_head,
                chunk,
                scale,
            )?;
            kernels.softmax_rows(stream, &mut self.scores, chunk * n, n)?;
            kernels.attn_output(
                &self.scores,
                &self.qkv,
                2 * hidden + h0 * d_head,
                &mut self.attn,
                h0 * d_head,
                n,
                3 * hidden,
                hidden,
                d_head,
                chunk,
            )?;
        }
        // Each block's last product adds to the rows.
        kernels.proj(
            &self.attn,
            &blk.out_w,
            Some(&blk.out_b),
            &mut self.x,
            n,
            hidden,
            hidden,
            1.0,
        )?;

        kernels.layer_norm(
            stream,
            &self.x,
            &mut self.normed,
            &blk.ln2_w,
            &blk.ln2_b,
            n,
            hidden,
            cfg.ln_eps,
        )?;
        kernels.proj(
            &self.normed,
            &blk.up_w,
            Some(&blk.up_b),
            &mut self.ffn,
            n,
            hidden,
            ffn,
            0.0,
        )?;
        match act {
            Activation::Tanh => kernels.gelu(stream, &mut self.ffn, n * ffn)?,
            Activation::Exact => kernels.gelu_erf(stream, &mut self.ffn, n * ffn)?,
        }
        kernels.proj(
            &self.ffn,
            &blk.down_w,
            Some(&blk.down_b),
            &mut self.x,
            n,
            ffn,
            hidden,
            1.0,
        )?;
        Ok(())
    }
}
