//! An image, or a pair of frames, through the tower.

use std::sync::Arc;

use cudarc::driver::CudaSlice;
use half::f16;
use half::slice::HalfFloatSliceExt;
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_kernels::inkling_vision::resized_position_embedding;
use llmcuda_kernels::muse_vision::PreprocessedMuseImage;

use super::tower::{MuseVisionForward, RESIDUAL_SCALE};
use crate::models::qwen35moe::vision::cuda::VisionForwardError;

/// The device's row order for one input.
#[derive(Default)]
pub(super) struct RowPlan {
    /// Raster patch index of each device row.
    pub(super) rows: Vec<u32>,
    /// Rows in each window, in order.
    pub(super) windows: Vec<usize>,
    /// `(device token, raster token, length)`: runs of tokens consecutive
    /// in both orders.
    pub(super) runs: Vec<(usize, usize, usize)>,
}

impl RowPlan {
    /// Order the rows of a `grid_w × grid_h` patch grid: windows of
    /// `window` patches a side in raster order; inside each, token cells in
    /// raster order; inside each cell, `merge × merge` groups in raster
    /// order, each `pool × pool` patches in raster order.
    pub(super) fn build(&mut self, grid_w: u32, grid_h: u32, window: u32, merge: u32, pool: u32) {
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

/// Make `to` from its element `at` on the rows of `from`, `width` values
/// each, in the order of `rows`, in binary16; and end it there.
fn stage_rows(to: &mut Vec<f16>, from: &[f32], width: usize, rows: &[u32], at: usize) {
    to.resize(at + rows.len() * width, f16::ZERO);
    for (row, &raster) in to[at..].chunks_exact_mut(width).zip(rows) {
        row.convert_from_f32_slice(&from[raster as usize * width..][..width]);
    }
}

impl MuseVisionForward {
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
            attention,
            plan,
            ..
        } = self;
        let d = device.as_mut().expect("uploaded above");
        let rows = patches;

        // What is of the grid alone stays for the next image of the same
        // grid: the order of the rows, and in it the resized position grid
        // and each row's one-indexed (x, y).
        if d.laid_out != Some((gw, gh, pool)) {
            // Not laid out if an upload here fails.
            d.laid_out = None;
            plan.build(gw, gh, cfg.window_edge(), cfg.spatial_merge, pool);
            let edge = cfg.pos_grid as usize;
            let pos = resized_position_embedding(pos_embed_host, hidden, edge, gw, gh);
            stage_rows(stage_f16, &pos, hidden, &plan.rows, 0);
            Cuda::copy_from_host(stream, stage_f16, &mut d.pos_embed_img, 0)?;
            stage_pos.clear();
            for &raster in &plan.rows {
                stage_pos.push((raster % gw) as i32 + 1);
                stage_pos.push((raster / gw) as i32 + 1);
            }
            Cuda::copy_from_host(stream, stage_pos, &mut d.positions, 0)?;
            d.laid_out = Some((gw, gh, pool));
        }
        // Pixels of each frame, in the same order.
        for f in 0..image.frames() {
            let at = f * rows * patch_len;
            stage_rows(
                stage_f16,
                image.frame(f, patch_len),
                patch_len,
                &plan.rows,
                at,
            );
        }
        Cuda::copy_from_host(stream, stage_f16, &mut d.patches_in, 0)?;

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

        attention.lay_out(stream, &mut d.whole, &[rows])?;
        attention.lay_out(stream, &mut d.windows, &plan.windows)?;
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
            let runs = match cfg.is_global(il as u32) {
                true => &mut d.whole,
                false => &mut d.windows,
            };
            attention.run(kernels, stream, runs, &d.qkv, &mut d.attn)?;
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
