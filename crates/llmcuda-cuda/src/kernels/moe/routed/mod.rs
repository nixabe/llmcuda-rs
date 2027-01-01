//! [`MoeKernels`] routed experts: the grouped GEMM over the dispatch tables.

mod down;
mod ffn;
mod path;

use super::*;
use path::{DownPath, FfnPath};

impl MoeKernels {
    /// The grouped GEMM over the dispatch tables, stopping at the per-(token,
    /// k) contributions in [`MoeBuffers::partial`].
    ///
    /// `hidden_states` is `[max_tokens][hidden]`. Requires [`Self::route`] and
    /// [`Self::build_dispatch`] to have run on `buffers` for this step.
    ///
    /// Callers that want the summed `[max_tokens][hidden]` result want
    /// [`Self::grouped_forward`]. This entry point exists for the one caller
    /// that folds the sum into a kernel it was going to launch anyway — the
    /// sum is one fused multiply-add per element and the launch that performs
    /// it is 2.2 us of a 9.6 ms step, so whoever can absorb it should.
    pub fn grouped_forward_partial(
        &self,
        stream: &Arc<CudaStream>,
        buffers: &mut MoeBuffers,
        gate: QuantTensor<'_>,
        up: QuantTensor<'_>,
        down: QuantTensor<'_>,
        hidden_states: &CudaSlice<f32>,
    ) -> Result<(), MoeError> {
        buffers.require_routed("grouped_forward_partial")?;
        // This pass's or nobody's: a path that does not read it drops it.
        let staged = std::mem::take(&mut buffers.input_staged);
        let g = self.geometry;
        check_stack("gate", gate, g.stack_elements())?;
        check_stack("up", up, g.stack_elements())?;
        check_stack("down", down, g.stack_elements())?;

        let (ffn, last) = self.routed_paths(gate.quant, up.quant, down.quant);
        if let (FfnPath::Kq(formats), DownPath::Kq { format, .. }) = (ffn, last)
            && self.kq.as_ref().is_some_and(MoeKqKernels::uses_fp16)
            && !buffers.xh.is_empty()
            && !buffers.ih.is_empty()
        {
            return self.routed_fp16(
                stream,
                buffers,
                (gate, up, down),
                (formats, format),
                hidden_states,
                staged,
            );
        }

        // Whether the table is in pair order, laid by the quantizer.
        let flat = matches!(ffn, FfnPath::KqGemv(_))
            && self.lays_flat_table(buffers, [gate.quant, up.quant, down.quant]);
        self.routed_ffn(stream, buffers, ffn, flat, gate, up, hidden_states)?;

        // The flat direct down kernel names every live `(token, k)` pair by
        // `blockIdx.y` and overwrites its whole hidden row. The combine reads
        // exactly that live prefix, so no stale or padding row is observable
        // and clearing it first is redundant. Bucketed and tiled paths keep
        // the defensive clear: a dispatch bug there could drop a slot and
        // otherwise surface a plausible contribution from the previous step.
        // A table laid in pair order names every live pair once as well, and
        // the narrow kernels that read it write that pair's whole row.
        let overwrites = match last {
            DownPath::Flat => true,
            DownPath::KqGemv(_) => flat,
            _ => false,
        };
        if !overwrites {
            Cuda::zero(stream, &mut buffers.partial)?;
        }
        self.routed_down(stream, buffers, last, down)
    }

    /// Wide K-quant pass on Turing's fp16 tensor cores: dequantize weights
    /// directly to fp16 in shared memory and contract against fp16
    /// activations with zero per-block scaling in the inner loop.
    fn routed_fp16(
        &self,
        stream: &Arc<CudaStream>,
        buffers: &mut MoeBuffers,
        (gate, up, down): (QuantTensor<'_>, QuantTensor<'_>, QuantTensor<'_>),
        ((gate_format, up_format), down_format): ((KqFormat, KqFormat), KqFormat),
        hidden_states: &CudaSlice<f32>,
        staged: bool,
    ) -> Result<(), MoeError> {
        let g = self.geometry;
        let kq = self.kq.as_ref().expect("the path was chosen for it");
        let kq_shape = self.kq_shape();
        if !staged {
            kq.f32_to_f16(
                stream,
                hidden_states,
                &mut buffers.xh,
                g.max_tokens * g.hidden,
            )?;
        }
        let dispatch = KqDispatch {
            sorted_token_ids: &buffers.sorted_token_ids,
            expert_ids: &buffers.expert_ids,
            valid_tokens: &buffers.valid_tokens,
        };
        kq.ffn_fp16(
            stream,
            gate_format,
            up_format,
            kq_shape,
            gate.bytes,
            up.bytes,
            &buffers.xh,
            &dispatch,
            &mut buffers.ih,
        )?;
        // No clear of `partial` first: every live pair has one slot, for the
        // router's ids are experts there are whatever its logits, and the
        // kernel writes that pair's whole row; what reads the rows stops at
        // the live ones. At 2,048 tokens it was 128 MiB a layer of writes.
        kq.down_fp16(
            stream,
            down_format,
            kq_shape,
            down.bytes,
            &buffers.ih,
            &buffers.topk_weights,
            &dispatch,
            &mut buffers.partial,
        )?;
        Ok(())
    }

    /// The sizes every kernel here takes: top-k, block size, hidden and
    /// intermediate widths.
    fn launch_sizes(&self) -> [i32; 4] {
        let g = self.geometry;
        [
            g.experts_per_token as i32,
            g.block_size as i32,
            g.hidden as i32,
            g.intermediate as i32,
        ]
    }

    /// The same, for `moe_kq`'s launchers.
    fn kq_shape(&self) -> KqShape {
        let [top_k, block_size, hidden, intermediate] = self.launch_sizes();
        KqShape {
            top_k,
            block_size,
            hidden,
            intermediate,
            expert_blocks: self.geometry.expert_block_capacity() as u32,
            experts: self.geometry.num_experts as i32,
        }
    }
}
