//! The feed-forward of a few rows, over the weights as split int8.

use std::sync::Arc;

use cudarc::driver::{CudaFunction, CudaSlice, CudaStream};
use llmcuda_backend::{Backend, KernelLaunch, LaunchDims, PushArg};
use llmcuda_cuda::Cuda;
use llmcuda_cuda::kernels::moe::SharedExpertInt8;

use super::block::{DenseFfnBlock, EpilogueArgs, swiglu_narrow};
use crate::models::qwen35moe::block::moe::MoeBlockError;

/// Warps per block in the split GEMV. Mirrors `GdnBlock`'s `PROJ_WARPS`.
const SPLIT_WARPS: u32 = 4;

/// Rows one warp of the split GEMV owns, per token tile.
///
/// It falls as the token tile widens for the reason
/// `GdnBlock`'s own table gives — the accumulator array is `RT * TT` floats
/// and the staged weight words another `2 * RT` — but where that block was
/// holding accumulators under a budget, this one is holding *occupancy*, and
/// on this model the two are the same constraint read from opposite ends.
/// ptxas puts `(TT, RT)` at, in registers per thread:
///
/// ```text
///        RT=1   RT=2   RT=4
/// TT=1     56     64     80
/// TT=2     64     64     96
/// TT=3     64     80    128
/// TT=4     64     80    128
/// ```
///
/// A Turing scheduler holds 16,384 registers, so 64 is the cliff: at or below
/// it eight warps fit per scheduler and the SM runs at 32 warps, at 80 it
/// runs 24 and at 128 it runs 16.
///
/// **The table is not the occupancy column.** `RT = 1` is the roomiest entry
/// at every width and the slowest at every width — 2.19 ms against `RT = 4`'s
/// 0.69 at four tokens, more than three times — because the activation
/// `float4` a lane loads feeds `RT` rows, so the activation reads per weight
/// byte are `4 * TT / RT` and that ratio, not the warp count, is what the
/// measurement follows. `RT` rises until the registers stop it: at four
/// tokens `RT = 8` runs a quarter of the warps and is still 10% faster.
/// Numbers and method in `docs/BENCHMARKS.md`.
///
/// The compiled `(TT, RT)` pairs, in increasing width.
///
/// Not every width has an entry point: past four tokens the pass is a
/// speculative verify rather than a decode step, its width is
/// `(drafts + 1) * sequences` and lands on a handful of values, and each
/// extra instantiation is NVRTC time at every model load. A pass takes the
/// narrowest entry that covers it and masks the rest — the kernel already
/// gates every token on `n_tokens`, so a four-token pass through the
/// six-wide entry is correct, just two rows' worth of arithmetic wasted.
///
/// `RT` is 8 only where the activations are staged (`TT <= 4`). Above that
/// the weights are, and eight rows' worth of them do not fit — see the
/// staging note in `dense_proj_split_rows`.
pub(super) const SPLIT_GEMV_ENTRIES: [(usize, u32); 8] = [
    (1, 4),
    (2, 4),
    (3, 8),
    (4, 8),
    (6, 4),
    (8, 4),
    (12, 4),
    (16, 4),
];

/// The narrowest compiled entry that covers a `tokens`-wide pass.
///
/// `LLMCUDA_DENSE_SPLIT_ROWS` overrides the row tile, so the table can be
/// re-measured in a single binary rather than argued about; it is ignored
/// where the chosen width has no entry point at that tile.
pub(super) fn split_entry_for(tokens: usize) -> (usize, u32) {
    let (tt, rt) = SPLIT_GEMV_ENTRIES
        .into_iter()
        .find(|&(tt, _)| tt >= tokens)
        .expect("caller checked tokens <= SPLIT_GEMV_MAX_TOKENS");
    let rt = match std::env::var("LLMCUDA_DENSE_SPLIT_ROWS")
        .ok()
        .and_then(|v| v.parse::<u32>().ok())
    {
        Some(r) if SPLIT_GEMV_ENTRIES.contains(&(tt, r)) => r,
        _ => rt,
    };
    (tt, rt)
}

/// Widest pass the split GEMV serves.
///
/// Above this the pass is a prefill chunk and `shared_expert_mma`'s GEMM tile
/// is the right shape; at or below it the tile is mostly empty and the GEMV
/// wins — 63.5 ms against 109.0 ms on a one-token Qwen3.8-27B step.
///
/// Sixteen, not four, because of the speculative verify pass. That pass is
/// `(drafts + 1) * sequences` wide — twelve at the serving target — and the
/// GEMM tile is no less empty there: measured, the block costs 1.374 ms a
/// layer at twelve tokens against 0.569 at four, a step that buys nothing
/// because the weight traffic is identical. Sixteen is the widest entry the
/// register budget reaches; above it the staged weights and `RT * TT`
/// accumulators stop fitting and the GEMM is the right shape again.
pub(super) const SPLIT_GEMV_MAX_TOKENS: usize = 16;

/// The compiled split-layout GEMV and its `[max_tokens][intermediate]`
/// scratch.
///
/// Three buffers of that shape, which is 1.1 MiB total at four tokens and
/// this model's FFN width — against the 613 MiB the tensor-core staging
/// arrays would be at a 2,048-token prefill. That asymmetry is why the two
/// paths do not both allocate.
pub(super) struct SplitGemv {
    /// The one `(TT, RT)` entry point this geometry's width selects, and the
    /// rows per warp it was compiled for — the launch grid is derived from
    /// the same number, so the two cannot drift.
    pub(super) tile: CudaFunction,
    pub(super) rows_per_warp: u32,
    /// `dense_rms_norm_narrow`, which produces `normed` and `normed_h`
    /// together and so replaces the block's first two launches with one.
    pub(super) rms_norm_narrow: CudaFunction,
    /// `dense_swiglu_narrow`, which produces `activated_h` from the gate and
    /// up projections in one pass.
    pub(super) swiglu_narrow: CudaFunction,
    pub(super) gate_out: CudaSlice<f32>,
    pub(super) up_out: CudaSlice<f32>,
    /// The GEMV's activation operands, at half width.
    pub(super) normed_h: CudaSlice<u16>,
    pub(super) activated_h: CudaSlice<u16>,
    /// One element each, for the epilogue pointers a given launch does not
    /// read. See [`EpilogueArgs`].
    pub(super) pad_f32: CudaSlice<f32>,
    pub(super) pad_f32_out: CudaSlice<f32>,
}

impl DenseFfnBlock {
    /// `down(silu(gate . normed) * (up . normed))` over the split int8
    /// layout, three GEMV launches and a SwiGLU.
    ///
    /// Every launch shape comes from the geometry. The token count does not
    /// reach the device here at all — unlike `shared_expert`, this path
    /// computes every row of the buffer, so `n_tokens` is `max_tokens` and no
    /// row is conditionally skipped. The residual add downstream is what
    /// gates on `valid_tokens`, and it is the only thing that writes `l_out`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn mlp_split_gemv(
        &mut self,
        stream: &Arc<CudaStream>,
        w: &SharedExpertInt8,
        residual: &CudaSlice<f32>,
        ffn_out: &mut CudaSlice<f32>,
        l_out: &mut CudaSlice<f32>,
    ) -> Result<(), MoeBlockError> {
        let g = self.geometry;
        let valid = self.buffers.valid_tokens();
        let split = self.split.as_mut().expect("caller checked");
        let f = &split.tile;
        let rt = split.rows_per_warp;

        let (gate_q, gate_s) = w.gate();
        let (up_q, up_s) = w.up();
        let (down_q, down_s) = w.down();

        project_split(
            stream,
            f,
            gate_q,
            gate_s,
            &split.normed_h,
            &mut split.gate_out,
            EpilogueArgs {
                kind: 0,
                residual: &split.pad_f32,
                summed: &mut split.pad_f32_out,
                valid_tokens: valid,
            },
            g.hidden,
            g.intermediate,
            g.max_tokens,
            rt,
        )?;
        project_split(
            stream,
            f,
            up_q,
            up_s,
            &split.normed_h,
            &mut split.up_out,
            EpilogueArgs {
                kind: 0,
                residual: &split.pad_f32,
                summed: &mut split.pad_f32_out,
                valid_tokens: valid,
            },
            g.hidden,
            g.intermediate,
            g.max_tokens,
            rt,
        )?;
        swiglu_narrow(
            stream,
            &split.swiglu_narrow,
            &split.gate_out,
            &split.up_out,
            &mut split.activated_h,
            g.max_tokens * g.intermediate,
        )?;
        project_split(
            stream,
            f,
            down_q,
            down_s,
            &split.activated_h,
            ffn_out,
            EpilogueArgs {
                kind: 2,
                residual,
                summed: l_out,
                valid_tokens: valid,
            },
            g.intermediate,
            g.hidden,
            g.max_tokens,
            rt,
        )
    }
}

/// One split-layout projection: `out[t][n] = sum_k dequant(wq,ws)[n][k] * x[t][k]`.
///
/// Every launch shape comes from the geometry. The token count does not reach
/// the device as a gate — unlike `shared_expert`, this path computes every row
/// of the buffer, so `n_tokens` is `max_tokens` and no row is conditionally
/// skipped. The residual add downstream is what gates on `valid_tokens`, and
/// it is the only thing that writes `l_out`.
#[allow(clippy::too_many_arguments)]
fn project_split(
    stream: &Arc<CudaStream>,
    f: &CudaFunction,
    wq: &CudaSlice<i8>,
    ws: &CudaSlice<u16>,
    x: &CudaSlice<u16>,
    out: &mut CudaSlice<f32>,
    ep: EpilogueArgs<'_>,
    k_dim: usize,
    n_rows: usize,
    tokens: usize,
    rows_per_warp: u32,
) -> Result<(), MoeBlockError> {
    let cfg = LaunchDims {
        grid_dim: ((n_rows as u32).div_ceil(SPLIT_WARPS * rows_per_warp), 1, 1),
        block_dim: (32, SPLIT_WARPS, 1),
        shared_mem_bytes: 0,
    };
    let (k_i32, n_i32, t_i32) = (k_dim as i32, n_rows as i32, tokens as i32);
    let kind = ep.kind;
    let EpilogueArgs {
        residual,
        summed,
        valid_tokens,
        ..
    } = ep;
    let mut builder = Cuda::launch(stream, f);
    builder
        .arg(wq)
        .arg(ws)
        .arg(x)
        .arg(&mut *out)
        .arg(residual)
        .arg(summed)
        .arg(valid_tokens)
        .arg(&kind)
        .arg(&k_i32)
        .arg(&n_i32)
        .arg(&t_i32);
    // SAFETY: one warp per group of `rows_per_warp` adjacent output rows over a
    // grid that covers `n_rows` and returns above it. `k_dim` is a multiple of
    // 512 and `n_rows` of `rows_per_warp` — both hold at this model's widths and
    // are asserted in the tests below — so no partially live warp group
    // exists. `wq` holds `n_rows * k_dim` quants and `ws` one scale per 32 of
    // them; `x` and `out` are `tokens` rows of `k_dim` and `n_rows`.
    unsafe { builder.launch(cfg) }?;
    Ok(())
}
