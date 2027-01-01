//! The experts over a few positions.

use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream, DriverError};
use llmcuda_backend::{Backend, KernelLaunch, LaunchDims, PushArg};

use super::format::{GEMV_FORMATS, KqActivations, KqDispatch, KqFormat, KqShape};
use super::kernels::MoeKqKernels;
use crate::backend::Cuda;

/// Output rows a block of the narrow kernels owns, one a warp. Mirrors
/// `KQ_GEMV_ROWS`.
const GEMV_ROWS: u32 = 8;

/// Rows a warp of each kernel walks. Mirror `KQ_FFN_RPW`, `KQ_DOWN_RPW`.
const FFN_RPW: u32 = 1;

const DOWN_RPW: u32 = 4;

/// Floats of the narrow kernels' value table, ahead of the activations
/// they stage. Mirrors `KQ_LUT`.
const GEMV_LUT: usize = 96;

/// Shared bytes of a narrow kernel contracting `k` activations.
const fn gemv_shared_bytes(k: usize) -> u32 {
    ((GEMV_LUT + k) * 4) as u32
}

/// The dispatch-slot ceilings the kernels are compiled at, narrow then wide.
pub(crate) const SLOT_TILES: [usize; 2] = [32, 64];

/// Warps of a block of the integer narrow kernels, and the output rows a
/// warp walks. Mirror `KQ16_WARPS`, `KQ16_FFN_RPW` and `KQ16_DOWN_RPW`.
const WARPS16: u32 = 4;

const FFN_RPW16: u32 = 2;

const DOWN_RPW16: u32 = 4;

/// Most dispatch blocks a table laid in pair order has. Mirrors
/// `KQ16_FLAT_BLOCKS`.
pub(crate) const FLAT_BLOCKS: usize = 512;

/// Groups of rows a warp of the integer down kernel walks. Mirrors
/// `KQ16_DOWN_GROUPS`.
const DOWN_GROUPS16: u32 = 2;

impl MoeKqKernels {
    /// Quantize every row `act` holds of `x`, a row a token, to 22 bits.
    fn quantize16(
        &self,
        stream: &Arc<CudaStream>,
        x: &CudaSlice<f32>,
        act: &mut KqActivations,
    ) -> Result<(), DriverError> {
        let rows = act.rows.min(x.len() / act.k);
        let k = act.k as i32;
        let cfg = LaunchDims {
            grid_dim: (rows as u32, (act.k / 256) as u32, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut builder = Cuda::launch(stream, &self.quant16);
        builder
            .arg(x)
            .arg(&mut act.hi)
            .arg(&mut act.mid)
            .arg(&mut act.lo)
            .arg(&mut act.d)
            .arg(&mut act.fsum)
            .arg(&k);
        // SAFETY: a block a superblock of a row, `rows` of them inside both
        // `x` and `act`.
        unsafe { builder.launch(cfg) }
    }

    /// Quantize the live dispatch slots' rows of `x`, a row a slot, to 22
    /// bits. A padding slot's row of `act` is left as it was.
    fn quantize16_slots(
        &self,
        stream: &Arc<CudaStream>,
        x: &CudaSlice<f32>,
        act: &mut KqActivations,
        dispatch: &KqDispatch<'_>,
        shape: KqShape,
    ) -> Result<(), DriverError> {
        let slots = shape.expert_blocks as usize * shape.block_size as usize;
        assert!(act.rows >= slots && x.len() >= slots * act.k);
        let k = act.k as i32;
        let cfg = LaunchDims {
            grid_dim: (shape.expert_blocks, (act.k / 256) as u32, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut builder = Cuda::launch(stream, &self.quant16_slots);
        builder
            .arg(x)
            .arg(&mut act.hi)
            .arg(&mut act.mid)
            .arg(&mut act.lo)
            .arg(&mut act.d)
            .arg(&mut act.fsum)
            .arg(dispatch.sorted_token_ids)
            .arg(dispatch.expert_ids)
            .arg(dispatch.valid_tokens)
            .arg(&shape.top_k)
            .arg(&shape.block_size)
            .arg(&k);
        // SAFETY: a block walks the `block_size` slots of its dispatch
        // block, of the `expert_blocks` both tables hold; each slot's row is
        // inside `x` and `act`, checked above.
        unsafe { builder.launch(cfg) }
    }

    /// Whether a narrow pass in `format` contracts in integers, and so can
    /// take its dispatch table from [`Self::quantize_flat`].
    pub(crate) fn lays_flat(&self, format: KqFormat) -> bool {
        self.integer && self.flat && format.has_gemv()
    }

    /// What [`Self::ffn_gemv`]'s integer form needs of a step, in one
    /// launch: `hidden_states` quantized into `act`, and the dispatch table
    /// laid in pair order from `topk_ids` — block `p` holding pair `p` and
    /// every later token's pair of the same expert — in place of the sorted
    /// one two launches build. The table must hold a block a pair, and a
    /// block a slot a token.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn quantize_flat(
        &self,
        stream: &Arc<CudaStream>,
        shape: KqShape,
        hidden_states: &CudaSlice<f32>,
        act: &mut KqActivations,
        topk_ids: &CudaSlice<i32>,
        valid_tokens: &CudaSlice<i32>,
        sorted_token_ids: &mut CudaSlice<i32>,
        expert_ids: &mut CudaSlice<i32>,
    ) -> Result<(), DriverError> {
        let rows = act.rows.min(hidden_states.len() / act.k);
        let k = act.k as i32;
        let blocks = shape.expert_blocks as i32;
        assert!(
            rows * shape.top_k as usize <= shape.expert_blocks as usize
                && shape.expert_blocks as usize <= FLAT_BLOCKS
                && rows <= shape.block_size as usize,
            "a table laid in pair order has a block a pair and a slot a token"
        );
        let cfg = LaunchDims {
            grid_dim: (rows as u32, (act.k / 256) as u32, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut builder = Cuda::launch(stream, &self.quant16_flat);
        builder
            .arg(hidden_states)
            .arg(&mut act.hi)
            .arg(&mut act.mid)
            .arg(&mut act.lo)
            .arg(&mut act.d)
            .arg(&mut act.fsum)
            .arg(topk_ids)
            .arg(valid_tokens)
            .arg(&shape.top_k)
            .arg(&k)
            .arg(&shape.block_size)
            .arg(&blocks)
            .arg(&shape.experts)
            .arg(sorted_token_ids)
            .arg(expert_ids);
        // SAFETY: as `quantize16`; the first block
        // writes `expert_blocks` expert ids and at most `block_size` slots
        // of each, the two tables' lengths, stages as many ids as its shared
        // array holds, and reads a pair's id only below `valid_tokens *
        // top_k`, inside `topk_ids`.
        unsafe { builder.launch(cfg) }
    }

    /// Gate, up and SwiGLU of a narrow pass: `inter`, a row a
    /// dispatch slot, as the `*_community` kernel writes it. On integer dot
    /// products where `act` is given, in fp32 otherwise. `quantized` says
    /// [`Self::quantize_flat`] has already filled `act` for this step.
    ///
    /// `gate_format` and `up_format` must each be one [`KqFormat::has_gemv`]
    /// names.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn ffn_gemv(
        &self,
        stream: &Arc<CudaStream>,
        gate_format: KqFormat,
        up_format: KqFormat,
        shape: KqShape,
        gate: &CudaSlice<u8>,
        up: &CudaSlice<u8>,
        hidden_states: &CudaSlice<f32>,
        dispatch: &KqDispatch<'_>,
        inter: &mut CudaSlice<f32>,
        act: Option<&mut KqActivations>,
        quantized: bool,
    ) -> Result<(), DriverError> {
        let pair_idx = gate_format.gemv_index() * GEMV_FORMATS.len() + up_format.gemv_index();
        if let Some(act) = act.filter(|a| self.integer && a.k == shape.hidden as usize) {
            if !quantized {
                self.quantize16(stream, hidden_states, act)?;
            }
            let cfg = LaunchDims {
                grid_dim: (
                    (shape.intermediate as u32).div_ceil(WARPS16 * FFN_RPW16),
                    shape.expert_blocks,
                    1,
                ),
                block_dim: (WARPS16 * 32, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut builder = Cuda::launch(stream, &self.ffn16[pair_idx]);
            builder
                .arg(gate)
                .arg(up)
                .arg(&act.hi)
                .arg(&act.mid)
                .arg(&act.lo)
                .arg(&act.d)
                .arg(&act.fsum)
                .arg(dispatch.sorted_token_ids)
                .arg(dispatch.expert_ids)
                .arg(dispatch.valid_tokens)
                .arg(&shape.top_k)
                .arg(&shape.block_size)
                .arg(&shape.hidden)
                .arg(&shape.intermediate)
                .arg(inter);
            // SAFETY: the fp32 launch below with the activations read from
            // `act`, a row a token as quantized just above: a warp past
            // `intermediate` returns, a block past the live dispatch region
            // returns on its inactive expert id, and a live slot's token is
            // a row `act` holds.
            return unsafe { builder.launch(cfg) };
        }
        let cfg = LaunchDims {
            grid_dim: (
                (shape.intermediate as u32).div_ceil(GEMV_ROWS * FFN_RPW),
                shape.expert_blocks,
                1,
            ),
            block_dim: (GEMV_ROWS * 32, 1, 1),
            shared_mem_bytes: if gate_format == up_format {
                gemv_shared_bytes(shape.hidden as usize)
            } else {
                (2 * GEMV_LUT * 4) as u32
            },
        };
        let mut builder = Cuda::launch(stream, &self.ffn_gemv[pair_idx]);
        builder
            .arg(gate)
            .arg(up)
            .arg(hidden_states)
            .arg(dispatch.sorted_token_ids)
            .arg(dispatch.expert_ids)
            .arg(dispatch.valid_tokens)
            .arg(&shape.top_k)
            .arg(&shape.block_size)
            .arg(&shape.hidden)
            .arg(&shape.intermediate)
            .arg(inter);
        // SAFETY: the `*_community` launch this replaces, with the same
        // tables and the same buffers: one warp an output row over a grid
        // returning past `intermediate`, a block past the live dispatch
        // region returning on its inactive expert id, and every slot's row
        // of `inter` inside the `sorted_capacity` rows the caller holds.
        unsafe { builder.launch(cfg) }
    }

    /// The down projection of a narrow pass, each slot weighted into its row
    /// of `partial`: on integer dot products where `act` is given and the
    /// format has them, in fp32 otherwise.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn down_gemv(
        &self,
        stream: &Arc<CudaStream>,
        format: KqFormat,
        shape: KqShape,
        down: &CudaSlice<u8>,
        inter: &CudaSlice<f32>,
        topk_weights: &CudaSlice<f32>,
        dispatch: &KqDispatch<'_>,
        partial: &mut CudaSlice<f32>,
        act: Option<&mut KqActivations>,
    ) -> Result<(), DriverError> {
        if let Some(act) =
            act.filter(|a| self.integer && format.has_gemv() && a.k == shape.intermediate as usize)
        {
            self.quantize16_slots(stream, inter, act, dispatch, shape)?;
            let cfg = LaunchDims {
                grid_dim: (
                    (shape.hidden as u32).div_ceil(WARPS16 * DOWN_RPW16 * DOWN_GROUPS16),
                    shape.expert_blocks,
                    1,
                ),
                block_dim: (WARPS16 * 32, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut builder = Cuda::launch(stream, &self.down16[format.gemv_index()]);
            builder
                .arg(down)
                .arg(&act.hi)
                .arg(&act.mid)
                .arg(&act.lo)
                .arg(&act.d)
                .arg(&act.fsum)
                .arg(topk_weights)
                .arg(dispatch.sorted_token_ids)
                .arg(dispatch.expert_ids)
                .arg(dispatch.valid_tokens)
                .arg(&shape.top_k)
                .arg(&shape.block_size)
                .arg(&shape.hidden)
                .arg(&shape.intermediate)
                .arg(partial);
            // SAFETY: as the integer `ffn_gemv`, the activations a row a
            // dispatch slot.
            return unsafe { builder.launch(cfg) };
        }
        let cfg = LaunchDims {
            grid_dim: (
                (shape.hidden as u32).div_ceil(GEMV_ROWS * DOWN_RPW),
                shape.expert_blocks,
                1,
            ),
            block_dim: (GEMV_ROWS * 32, 1, 1),
            shared_mem_bytes: gemv_shared_bytes(0),
        };
        let mut builder = Cuda::launch(stream, &self.down_gemv[format.gemv_index()]);
        builder
            .arg(down)
            .arg(inter)
            .arg(topk_weights)
            .arg(dispatch.sorted_token_ids)
            .arg(dispatch.expert_ids)
            .arg(dispatch.valid_tokens)
            .arg(&shape.top_k)
            .arg(&shape.block_size)
            .arg(&shape.hidden)
            .arg(&shape.intermediate)
            .arg(partial);
        // SAFETY: as `ffn_gemv`; `partial` is written only at a live pair.
        unsafe { builder.launch(cfg) }
    }
}
