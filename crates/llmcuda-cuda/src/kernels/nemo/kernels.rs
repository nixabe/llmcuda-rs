//! The module and its entry points.

use std::sync::Arc;

use llmcuda_backend::Backend;

use super::super::inkling::InklingError;
use super::plain::PLAIN_ROWS;
use super::products::{GEMV_MAX_ROWS, SINGLE_ROWS};
use super::step::Meet;
use crate::dev::{Cuda, CudaContext, CudaFunction};

const SRC: &str = concat!(
    "\n",
    include_str!("../../comm/words.cuh"),
    include_str!("../muse/planes.cuh"),
    include_str!("../hgemm/low_bit.cuh"),
    include_str!("../iq4.cuh"),
    include_str!("../muse/gemv.cuh"),
    include_str!("gemv.cuh"),
    include_str!("stack.cuh"),
    include_str!("plain.cuh"),
    include_str!("wired.cuh"),
    include_str!("rows.cuh"),
    include_str!("step.cuh"),
    include_str!("last.cuh"),
    include_str!("delta.cuh"),
    include_str!("turn.cuh"),
    include_str!("attn.cuh"),
    include_str!("index.cuh"),
    include_str!("select.cuh"),
    include_str!("deep.cuh"),
    include_str!("choose.cuh"),
    include_str!("few.cuh"),
    include_str!("draft.cuh"),
);

/// The `nemochonk` kernel set.
pub struct NemoKernels {
    pub(super) quant22: CudaFunction,
    /// By format (those of `LowBit`, then Q8_0), then by rows.
    pub(super) gemv: [[CudaFunction; SINGLE_ROWS]; 6],
    /// By format, as `gemv`.
    pub(super) half: [CudaFunction; 6],
    pub(super) gemv_bf16: CudaFunction,
    pub(super) gemv_f32: CudaFunction,
    pub(super) widen: CudaFunction,
    /// By rows of activations: of matrices in any format but Q6_K, and in
    /// any but the codebook ones.
    pub(super) stack: [[CudaFunction; GEMV_MAX_ROWS]; 2],
    /// The same of Q8_0, bf16 and fp32 alone.
    pub(super) plain: [CudaFunction; PLAIN_ROWS.len()],
    pub(super) fan_out: CudaFunction,
    pub(super) step: CudaFunction,
    /// The same of a narrow pass, a row over several blocks, which meet.
    pub(super) step_narrow: CudaFunction,
    /// The same behind the product whose output it takes.
    pub(super) last: [CudaFunction; GEMV_MAX_ROWS],
    pub(super) meet: Meet,
    pub(super) leave: CudaFunction,
    pub(super) take_planes: CudaFunction,
    pub(super) act: CudaFunction,
    pub(super) route: CudaFunction,
    pub(super) route_quant: CudaFunction,
    pub(super) norm: CudaFunction,
    pub(super) norm_sum: CudaFunction,
    pub(super) conv: CudaFunction,
    pub(super) carry: CudaFunction,
    pub(super) scan: CudaFunction,
    pub(super) gated_norm: CudaFunction,
    pub(super) turn: CudaFunction,
    pub(super) layer_norm: CudaFunction,
    pub(super) put16: CudaFunction,
    pub(super) score_wide: CudaFunction,
    pub(super) pick_digit: CudaFunction,
    pub(super) pick_settle: CudaFunction,
    pub(super) pick_count: CudaFunction,
    pub(super) pick_write: CudaFunction,
    pub(super) deep_sample: CudaFunction,
    /// For a sample of any length, and of up to half the longest.
    pub(super) deep_floor: [CudaFunction; 2],
    pub(super) deep_scan: CudaFunction,
    pub(super) deep_choose: CudaFunction,
    /// The same for a narrow pass.
    pub(super) few_sample: CudaFunction,
    pub(super) few_floor: CudaFunction,
    pub(super) few_scan: CudaFunction,
    pub(super) few_choose: CudaFunction,
    pub(super) attn: CudaFunction,
    pub(super) attn_q8: CudaFunction,
    pub(super) put_q8: CudaFunction,
    pub(super) attn_combine: CudaFunction,
    /// The same for a narrow pass, whose rows name their caches.
    pub(super) put_each: CudaFunction,
    pub(super) put_q8_each: CudaFunction,
    pub(super) index_each: CudaFunction,
    pub(super) attn_each: CudaFunction,
    pub(super) attn_q8_each: CudaFunction,
    pub(super) attn_combine_each: CudaFunction,
    pub(super) pair: CudaFunction,
    pub(super) sure: CudaFunction,
}

impl NemoKernels {
    /// Compile and load.
    pub fn new(ctx: &Arc<CudaContext>) -> Result<Self, InklingError> {
        let ptx = Cuda::compile(ctx, SRC, "nemo").map_err(|why| {
            tracing::error!("nemo kernels: {why}");
            InklingError::Shape("the nemochonk kernels failed to compile")
        })?;
        let m = Cuda::load(ctx, &ptx)?;
        let k = |name: &str| Cuda::kernel(&m, name);
        let of_rows = |name: &str, rows: usize| k(&format!("{name}_r{rows}"));
        let by_rows = |name: &str| -> Result<[CudaFunction; GEMV_MAX_ROWS], InklingError> {
            let of = |rows| of_rows(name, rows);
            Ok([of(1)?, of(2)?, of(3)?, of(4)?, of(5)?, of(6)?])
        };
        let gemv = |f: &str| -> Result<[CudaFunction; SINGLE_ROWS], InklingError> {
            let of = |rows| of_rows(&format!("nemo_gemv_{f}"), rows);
            Ok([of(1)?, of(2)?, of(3)?, of(4)?])
        };
        Ok(Self {
            quant22: k("muse_quant22")?,
            gemv: [
                gemv("iq2xxs")?,
                gemv("iq2s")?,
                gemv("iq3xxs")?,
                gemv("iq3s")?,
                gemv("q6k")?,
                gemv("q8")?,
            ],
            half: [
                k("nemo_half_iq2xxs")?,
                k("nemo_half_iq2s")?,
                k("nemo_half_iq3xxs")?,
                k("nemo_half_iq3s")?,
                k("nemo_half_q6k")?,
                k("nemo_half_q8")?,
            ],
            gemv_bf16: k("nemo_gemv_bf16")?,
            gemv_f32: k("nemo_gemv_f32")?,
            widen: k("nemo_widen")?,
            stack: [by_rows("nemo_stack")?, by_rows("nemo_stack_q6k")?],
            plain: [
                k("nemo_plain_r1")?,
                k("nemo_plain_r4")?,
                k("nemo_plain_r5")?,
                k("nemo_plain_r6")?,
            ],
            fan_out: k("nemo_fan_out")?,
            step: k("nemo_step")?,
            step_narrow: k("nemo_step_narrow")?,
            last: by_rows("nemo_last")?,
            meet: Meet::new(ctx)?,
            leave: k("nemo_leave")?,
            take_planes: k("nemo_take_planes")?,
            act: k("nemo_act")?,
            route: k("nemo_route")?,
            route_quant: k("nemo_route_quant")?,
            norm: k("nemo_norm")?,
            norm_sum: k("nemo_norm_sum")?,
            conv: k("nemo_conv")?,
            carry: k("nemo_carry")?,
            scan: k("nemo_scan")?,
            gated_norm: k("nemo_gated_norm")?,
            turn: k("nemo_turn")?,
            layer_norm: k("nemo_layer_norm")?,
            put16: k("nemo_put16")?,
            score_wide: k("nemo_score_wide")?,
            pick_digit: k("nemo_pick_digit")?,
            pick_settle: k("nemo_pick_settle")?,
            pick_count: k("nemo_pick_count")?,
            pick_write: k("nemo_pick_write")?,
            deep_sample: k("nemo_deep_sample")?,
            deep_floor: [k("nemo_deep_floor")?, k("nemo_deep_floor_half")?],
            deep_scan: k("nemo_deep_scan")?,
            deep_choose: k("nemo_deep_choose")?,
            few_sample: k("nemo_few_sample")?,
            few_floor: k("nemo_few_floor")?,
            few_scan: k("nemo_few_scan")?,
            few_choose: k("nemo_few_choose")?,
            attn: k("nemo_attn")?,
            attn_q8: k("nemo_attn_q8")?,
            put_q8: k("nemo_put_q8")?,
            attn_combine: k("nemo_attn_combine")?,
            put_each: k("nemo_put_each")?,
            put_q8_each: k("nemo_put_q8_each")?,
            index_each: k("nemo_index_each")?,
            attn_each: k("nemo_attn_each")?,
            attn_q8_each: k("nemo_attn_q8_each")?,
            attn_combine_each: k("nemo_attn_combine_each")?,
            pair: k("nemo_pair")?,
            sure: k("nemo_sure")?,
        })
    }
}
