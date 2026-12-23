//! The router's logits, and which kernel takes them.

use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream};
use llmcuda_backend::{Backend, KernelLaunch, LaunchDims, PushArg};
use llmcuda_cuda::Cuda;

use super::block::{MoeBlock, THREADS, check_len};
use super::error::MoeBlockError;

/// Tokens the wide router instantiation carries. Mirrors its `TT`.
const ROUTER_TT: u32 = 8;

/// Exact token tile for the serving target's three-sequence decode shape.
const ROUTER_TT_N3: u32 = 3;

/// Experts one router block covers. Mirrors `ROUTER_ET`.
///
/// The router GEMM is deeply L2-bound: a block moves
/// `(ROUTER_ET + ROUTER_TT) * hidden` floats to do `ROUTER_ET * ROUTER_TT *
/// hidden` multiply-adds, so its arithmetic intensity is the harmonic mean of
/// the two tile widths and widening the narrower one is what pays.
///
/// | experts per block | tok/s |
/// | --- | ---: |
/// | 4 | 1,693.17 |
/// | **8** | **1,721.84** |
/// | 16 | 1,707.63 |
///
/// 16 is past the knee: 128 accumulators per thread. Widening the *token*
/// tile to 16 instead measured 1,703 — same register wall, and it also
/// doubles the staged activation tile.
const ROUTER_ET: u32 = 8;

/// Contraction the router stages per trip. Mirrors `ROUTER_JC`, and **must**
/// equal [`THREADS`] — that equality is what preserves the untiled kernel's
/// per-thread summation order, which the router cannot afford to change.
const ROUTER_JC: u32 = THREADS;

/// Tokens, experts and contraction one wide router block stages. Mirror
/// `ROUTER_WIDE_TT`, `ROUTER_WIDE_ET` and `ROUTER_WIDE_KC`.
pub(super) const ROUTER_WIDE_TT: u32 = 64;

pub(super) const ROUTER_WIDE_ET: u32 = 32;

pub(super) const ROUTER_WIDE_KC: u32 = 16;

/// Warps in the wide router's every-expert block. Mirrors the `EW` of
/// `moe_block_router_logits_wide_w8`.
pub(super) const ROUTER_WIDE_FULL_WARPS: u32 = 8;

/// Token count from which the router runs as a tiled GEMM
/// (`moe_block_router_logits_wide`) instead of the register-tiled kernel.
///
/// The wide kernel pads its token tile to 64 and walks the whole contraction
/// in one block, which takes about 0.35 ms however few blocks there are, so
/// a narrow pass is faster on the register-tiled kernel. `bench_router`, ms a
/// launch on an idle RTX 8000, three alternating rounds:
///
/// | tokens | register-tiled | one warp | eight warps |
/// | ---: | ---: | ---: | ---: |
/// | 512 | 0.19 | 0.34–0.45 | 0.60 |
/// | 768 | 0.36 | 0.47 | 0.62 |
/// | 1,024 | 0.35–0.37 | 0.34–0.38 | 0.47–0.50 |
/// | 1,536 | 0.54–0.59 | 0.36–0.39 | 0.48–0.53 |
/// | 2,048 | 0.69–0.79 | 0.40–0.44 | 0.49–0.52 |
/// | 3,072 | 1.12–1.20 | 0.58–0.60 | 0.52–0.54 |
/// | 4,096 | 1.46–1.59 | 0.64–0.66 | 0.53–0.55 |
/// | 6,138 | 2.15–2.26 | 1.10–1.14 | 0.89–0.95 |
/// | 8,192 | 3.13–3.21 | 1.29–1.30 | 0.98–1.00 |
///
/// It also has to stay above the routed experts' own tensor-core threshold:
/// below that a pass may be a decode or a verify step, whose router must
/// stay bit-identical across widths.
pub const ROUTER_WIDE_MIN_TOKENS: usize = 1024;

/// Token count from which a wide router block is eight warps covering every
/// expert rather than one warp covering 32. See [`ROUTER_WIDE_MIN_TOKENS`]
/// for the measurement.
pub const ROUTER_WIDE_FULL_MIN_TOKENS: usize = 2560;

/// The width from which a pass routes through the tiled GEMM, as
/// `LLMCUDA_ROUTER_WIDE` leaves it. Read once, at construction.
///
/// - unset, or anything else: [`ROUTER_WIDE_MIN_TOKENS`].
/// - `0`: never. Every width stays on the register-tiled kernels, for
///   `bench_forward`'s `LLMCUDA_BENCH_AB` and as the way back to one router
///   order at every width.
/// - `force`: at every width that runs prefill arithmetic at all, so the
///   19-token golden prompt exercises the wide order through the whole model
///   (`tests/forward_pass.rs`), which the default threshold never lets it.
pub(super) fn router_wide_min_tokens_from_env() -> usize {
    match std::env::var("LLMCUDA_ROUTER_WIDE").as_deref() {
        Ok("0") => usize::MAX,
        Ok("force") => 0,
        _ => ROUTER_WIDE_MIN_TOKENS,
    }
}

impl MoeBlock {
    /// Move the widths from which the router runs as a tiled GEMM, and from
    /// which that GEMM's blocks cover every expert.
    ///
    /// For `bench_router`, which measures both crossovers, and for tests that
    /// need a wide kernel on a narrow pass or the narrow one on a wide pass.
    /// `usize::MAX` for the first never selects a wide kernel.
    pub fn set_router_wide_min_tokens(&mut self, wide: usize, full: usize) {
        self.router_wide_min_tokens = wide;
        self.router_wide_full_min_tokens = full;
    }

    /// Whether a pass at this geometry routes through the tiled GEMM.
    ///
    /// Only where the routed experts are on their prefill arithmetic too —
    /// tensor cores on, not the exact decode regime — and only at a shape the
    /// kernel's fixed tiles divide.
    pub fn router_is_wide(&self) -> bool {
        let g = self.geometry;
        g.max_tokens >= self.router_wide_min_tokens
            && self.moe.prefill_arithmetic()
            && g.num_experts.is_multiple_of(ROUTER_WIDE_ET as usize)
            && g.hidden.is_multiple_of(ROUTER_WIDE_KC as usize)
    }

    /// Warps in a wide router block at this geometry: eight, covering every
    /// expert, when the pass is deep enough and the expert count is eight
    /// 32-expert tiles' worth; otherwise one.
    fn router_wide_warps(&self) -> u32 {
        let g = self.geometry;
        let full = ROUTER_WIDE_ET as usize * ROUTER_WIDE_FULL_WARPS as usize;
        let half = ROUTER_WIDE_ET as usize * 4;
        if g.max_tokens >= self.router_wide_full_min_tokens && g.num_experts.is_multiple_of(full) {
            ROUTER_WIDE_FULL_WARPS
        } else if g.max_tokens >= 1536
            && g.max_tokens < self.router_wide_full_min_tokens
            && g.num_experts.is_multiple_of(half)
        {
            4
        } else {
            1
        }
    }

    /// The router projection alone: logits for the rows of `x`, into
    /// [`Self::router_logits`]. `router` is a layer's `ffn_gate_inp`,
    /// `[num_experts][hidden]`; `x` is `[max_tokens][hidden]`, and the rows
    /// written are the ones [`Self::publish_tokens`] last declared live.
    pub fn route_logits(
        &mut self,
        stream: &Arc<CudaStream>,
        router: &CudaSlice<f32>,
        x: &CudaSlice<f32>,
    ) -> Result<(), MoeBlockError> {
        let g = self.geometry;
        check_len("router", g.num_experts * g.hidden, router.len())?;
        check_len("x", g.max_tokens * g.hidden, x.len())?;
        self.launch_router(stream, router, Some(x))
    }

    /// Launch the router kernel this geometry selects, over `x` or over the
    /// block's own normalized rows.
    pub(super) fn launch_router(
        &mut self,
        stream: &Arc<CudaStream>,
        router: &CudaSlice<f32>,
        x: Option<&CudaSlice<f32>>,
    ) -> Result<(), MoeBlockError> {
        let g = self.geometry;
        let hidden_i32 = g.hidden as i32;
        let experts_i32 = g.num_experts as i32;
        let max_tokens_i32 = g.max_tokens as i32;
        let wide = self.router_is_wide();
        // Exact N=3 avoids computing the last token five extra times in the
        // wide TT=8 tile.
        let tt = if g.max_tokens == 1 {
            1
        } else if g.max_tokens == ROUTER_TT_N3 as usize {
            ROUTER_TT_N3
        } else {
            ROUTER_TT
        };
        let (f, cfg) = if wide {
            let warps = self.router_wide_warps();
            let cfg = LaunchDims {
                grid_dim: (
                    g.num_experts as u32 / (ROUTER_WIDE_ET * warps),
                    (g.max_tokens as u32).div_ceil(ROUTER_WIDE_TT),
                    1,
                ),
                block_dim: (32 * warps, 1, 1),
                shared_mem_bytes: ((ROUTER_WIDE_KC + 1) as usize
                    * (ROUTER_WIDE_ET * warps + ROUTER_WIDE_TT) as usize
                    * size_of::<f32>()) as u32,
            };
            let f = &self.router_logits_wide_fn[match warps {
                1 => 0,
                4 => 1,
                _ => 2,
            }];
            (f, cfg)
        } else {
            let cfg = LaunchDims {
                grid_dim: (
                    (g.num_experts as u32).div_ceil(ROUTER_ET),
                    (g.max_tokens as u32).div_ceil(tt),
                    1,
                ),
                // The block width *is* the contraction stride: that equality
                // is what preserves the untiled kernel's per-thread summation
                // order, and what makes the activation tile private to each
                // thread.
                block_dim: (ROUTER_JC, 1, 1),
                shared_mem_bytes: ((THREADS.div_ceil(32) * ROUTER_ET * tt) as usize
                    * size_of::<f32>()) as u32,
            };
            let f = match tt {
                1 => &self.router_logits_t1_fn,
                ROUTER_TT_N3 => &self.router_logits_t3_fn,
                _ => &self.router_logits_fn,
            };
            (f, cfg)
        };
        let mut builder = Cuda::launch(stream, f);
        builder
            .arg(router)
            .arg(x.unwrap_or(&self.normed))
            .arg(self.buffers.valid_tokens())
            .arg(&hidden_i32)
            .arg(&experts_i32)
            .arg(&max_tokens_i32)
            .arg(&mut self.logits);
        // SAFETY: `router` holds `num_experts * hidden` floats and `x`
        // `max_tokens * hidden` — checked at upload and at `new` for the
        // forward path, and in `route_logits` for a caller's buffers. Both
        // kernels clamp their token index to `max_tokens - 1`. The narrow
        // one returns for `e >= num_experts`; the wide ones are selected only
        // when their expert tile (32, or 256 for the eight-warp block)
        // divides `num_experts` and their 16-float stage divides `hidden`,
        // so `e * hidden + j` and `t * hidden + j` are in range for
        // `j < hidden` in all three. `logits` holds
        // `max_tokens * num_experts` and is written only for
        // `t < valid_tokens`. The shared request covers the narrow kernel's
        // per-warp partials and the wide kernel's two staged tiles.
        unsafe { builder.launch(cfg) }?;
        Ok(())
    }
}
