//! [`AttentionKernels`] query/gate split and rotary embedding.

use super::*;

impl AttentionKernels {
    /// Deinterleave the packed `attn_q` projection output into a query tensor
    /// and an output-gate tensor.
    ///
    /// `packed` is `[n_tokens][q_heads * 2 * head_dim]` in the layout
    /// `[q_h0, gate_h0, q_h1, gate_h1, ...]`; `q` and `gate` are each
    /// `[n_tokens][q_heads][head_dim]`. See the module docs for why this is a
    /// kernel and not a slice.
    pub fn split_query_and_gate(
        &self,
        stream: &Arc<CudaStream>,
        packed: &CudaSlice<f32>,
        q: &mut CudaSlice<f32>,
        gate: &mut CudaSlice<f32>,
        n_tokens: usize,
    ) -> Result<(), AttentionError> {
        let per_head = self.q_heads * self.head_dim;
        Self::expect_len("packed query/gate", packed.len(), n_tokens * per_head * 2)?;
        Self::expect_len("query", q.len(), n_tokens * per_head)?;
        Self::expect_len("gate", gate.len(), n_tokens * per_head)?;

        let cfg = LaunchDims {
            grid_dim: (n_tokens as u32, self.q_heads as u32, 1),
            block_dim: (self.head_dim as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        let q_heads = self.q_heads as i32;
        let head_dim = self.head_dim as i32;
        let mut builder = Cuda::launch(stream, &self.split);
        builder
            .arg(packed)
            .arg(q)
            .arg(gate)
            .arg(&q_heads)
            .arg(&head_dim);
        // SAFETY: the grid is (n_tokens, q_heads) with one thread per head
        // dimension, and the three buffer lengths were just checked against
        // exactly the indices `2*h` and `2*h+1` reach.
        unsafe { builder.launch(cfg) }?;
        Ok(())
    }

    /// Apply partial rotary embedding to `[n_tokens][n_heads][head_dim]`.
    ///
    /// Token `i` is rotated by position `positions[0] + i`. `n_heads` is
    /// `q_heads` for the query stream and `kv_heads` for the key stream — RoPE
    /// is applied before the GQA broadcast, so the two differ.
    ///
    /// Dimensions `[rope_dim, head_dim)` are copied through unmodified.
    ///
    /// **`positions` is a one-element device scalar, not a host number.** The
    /// position is the only thing that changes between two decode steps, so
    /// keeping it on the device is what lets a whole step be captured once as
    /// a CUDA graph and replayed — a host argument would be baked into the
    /// recorded launch. It is also `AGENTS.md` rule 5: nothing on the forward
    /// path is sized or indexed by a host-side value.
    #[allow(clippy::too_many_arguments)]
    pub fn rope(
        &self,
        stream: &Arc<CudaStream>,
        input: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        n_tokens: usize,
        n_heads: usize,
        rope_dim: usize,
        positions: &CudaSlice<i32>,
        theta_base: f32,
    ) -> Result<(), AttentionError> {
        Self::expect_len("rope position", positions.len(), 1)?;
        if !rope_dim.is_multiple_of(2) || rope_dim > self.head_dim {
            return Err(AttentionError::UnsupportedRopeDim {
                rope_dim,
                head_dim: self.head_dim,
            });
        }
        let n = n_tokens * n_heads * self.head_dim;
        Self::expect_len("rope input", input.len(), n)?;
        Self::expect_len("rope output", out.len(), n)?;

        let cfg = LaunchDims {
            grid_dim: ((n_tokens as u32).div_ceil(ROPE_TOKENS), n_heads as u32, 1),
            block_dim: (self.head_dim as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        let n_heads_i = n_heads as i32;
        let head_dim = self.head_dim as i32;
        let rope_dim_i = rope_dim as i32;
        let n_tokens_i = n_tokens as i32;
        let mut builder = Cuda::launch(stream, &self.rope);
        builder
            .arg(input)
            .arg(out)
            .arg(&n_heads_i)
            .arg(&head_dim)
            .arg(&rope_dim_i)
            .arg(positions)
            .arg(&theta_base)
            .arg(&n_tokens_i);
        // SAFETY: the grid is (ceil(n_tokens / ROPE_TOKENS), n_heads) with one
        // thread per head dimension, and `n_tokens` is passed so the band
        // stops at the last real token; both buffers were checked to hold
        // exactly that many floats, and every thread touches only its own
        // head's slice.
        unsafe { builder.launch(cfg) }?;
        Ok(())
    }

    /// Interleaved multimodal rotary over `[n_tokens][n_heads][head_dim]` —
    /// the three-component sibling of [`Self::rope`] for prefill chunks
    /// overlapping an image span.
    ///
    /// `mrope_positions` holds `(t, h, w)` i32 triples, one per token, in
    /// token order. Pair `d` reads component `d % 3` bounded by
    /// `3 * sections[1]` / `3 * sections[2]` (`h_bound` / `w_bound`), with
    /// the frequency on the global pair index — `ggml_mrope_cache_init`'s
    /// `GGML_ROPE_TYPE_IMROPE` branch; reference
    /// `llmcuda_kernels::mrope::apply_imrope`. With `t == h == w` per token
    /// this is bit-identical to [`Self::rope`], asserted by differential
    /// test. Dimensions `[rope_dim, head_dim)` are copied through.
    ///
    /// Only ever launched on uncaptured prefill passes; decode keeps the
    /// scalar kernel with a delta-adjusted base.
    #[allow(clippy::too_many_arguments)]
    pub fn rope_imrope(
        &self,
        stream: &Arc<CudaStream>,
        input: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        n_tokens: usize,
        n_heads: usize,
        rope_dim: usize,
        mrope_positions: &CudaSlice<i32>,
        sections: [u32; 3],
        theta_base: f32,
    ) -> Result<(), AttentionError> {
        if mrope_positions.len() < 3 * n_tokens {
            return Err(AttentionError::BufferShape {
                what: "imrope positions",
                expected: 3 * n_tokens,
                actual: mrope_positions.len(),
            });
        }
        if !rope_dim.is_multiple_of(2) || rope_dim > self.head_dim {
            return Err(AttentionError::UnsupportedRopeDim {
                rope_dim,
                head_dim: self.head_dim,
            });
        }
        let n = n_tokens * n_heads * self.head_dim;
        Self::expect_len("imrope input", input.len(), n)?;
        Self::expect_len("imrope output", out.len(), n)?;

        let cfg = LaunchDims {
            grid_dim: (n_tokens as u32, n_heads as u32, 1),
            block_dim: (self.head_dim as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        let n_heads_i = n_heads as i32;
        let head_dim = self.head_dim as i32;
        let rope_dim_i = rope_dim as i32;
        let h_bound = (3 * sections[1]) as i32;
        let w_bound = (3 * sections[2]) as i32;
        let n_tokens_i = n_tokens as i32;
        let mut builder = Cuda::launch(stream, &self.rope_imrope);
        builder
            .arg(input)
            .arg(out)
            .arg(&n_heads_i)
            .arg(&head_dim)
            .arg(&rope_dim_i)
            .arg(mrope_positions)
            .arg(&h_bound)
            .arg(&w_bound)
            .arg(&theta_base)
            .arg(&n_tokens_i);
        // SAFETY: grid is (n_tokens, n_heads) with one thread per head
        // dimension; both buffers hold exactly n floats and positions holds
        // at least 3*n_tokens ints (checked above); each thread touches only
        // its own head's slice.
        unsafe { builder.launch(cfg) }?;
        Ok(())
    }
}
