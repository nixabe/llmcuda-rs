//! Pieces of several prompts in one pass.

use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream};
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_cuda::kernels::layer_ops::GateShape;

use super::block::{GatedAttentionBlock, expect_len};
use super::cache::KvCache;
use super::error::AttentionBlockError;
use super::project::Proj;
use super::scratch::{AttnScratch, ROW_DECODE_MAX_QUERY, ScratchPick};

impl GatedAttentionBlock {
    /// Batched prefill for independent equal-length chunks. Weight-bound
    /// projections run over the flattened sequence-major rows; rotary, KV
    /// append, and attention remain sequence-local.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_batch_prefill(
        &mut self,
        stream: &Arc<CudaStream>,
        sc: &mut AttnScratch,
        hidden_state: &CudaSlice<f32>,
        caches: &mut [&mut KvCache],
        chunk_tokens: usize,
        pos_offsets: &[usize],
        positions: &[&CudaSlice<i32>],
        rope_positions: &[&CudaSlice<i32>],
        out: &mut CudaSlice<f32>,
    ) -> Result<(), AttentionBlockError> {
        let n = caches.len();
        if n == 0 || chunk_tokens == 0 || n * chunk_tokens != self.tokens {
            return Err(AttentionBlockError::BufferShape {
                what: "batch prefill tokens",
                expected: self.tokens,
                actual: n * chunk_tokens,
            });
        }
        if pos_offsets.len() != n || positions.len() != n {
            return Err(AttentionBlockError::BufferShape {
                what: "batch prefill positions",
                expected: n,
                actual: pos_offsets.len().min(positions.len()),
            });
        }
        let total = self.tokens;
        let hidden_elems = total * self.hidden;
        let q_dim = self.q_heads * self.head_dim;
        let kv_dim = self.kv_heads * self.head_dim;
        expect_len("block input", hidden_state.len(), hidden_elems)?;
        expect_len("block output", out.len(), hidden_elems)?;
        for (i, c) in caches.iter().enumerate() {
            if pos_offsets[i] + chunk_tokens > c.max_seq {
                return Err(AttentionBlockError::CacheExhausted {
                    position: pos_offsets[i],
                    tokens: chunk_tokens,
                    max_seq: c.max_seq,
                });
            }
            // The attention kernels take the sequence's starting position as
            // one device scalar and add the row index internally.
            expect_len("batch prefill position", positions[i].len(), 1)?;
        }
        let k = Arc::clone(&self.kernels);
        self.normalize_input(&k, stream, hidden_state, &mut sc.normed, total)?;
        if self.stages_normed(sc) {
            self.stage_activations(stream, sc, ScratchPick::Normed, total, self.hidden)?;
        }
        self.project_one(
            &k,
            stream,
            sc.half.as_mut(),
            sc.xq.as_ref(),
            &sc.normed,
            Proj::QGate,
            &mut sc.packed,
            total,
        )?;
        k.mixer
            .split_query_and_gate(stream, &sc.packed, &mut sc.query, &mut sc.gate, total)?;
        k.ops.rms_norm(
            stream,
            &sc.query,
            &self.weights.w_q_norm,
            &mut sc.query_normed,
            total * self.q_heads,
            self.head_dim,
            self.rms_eps,
        )?;
        self.project_one(
            &k,
            stream,
            sc.half.as_mut(),
            sc.xq.as_ref(),
            &sc.normed,
            Proj::K,
            &mut sc.key,
            total,
        )?;
        self.project_one(
            &k,
            stream,
            sc.half.as_mut(),
            sc.xq.as_ref(),
            &sc.normed,
            Proj::V,
            &mut sc.value,
            total,
        )?;
        k.ops.rms_norm(
            stream,
            &sc.key,
            &self.weights.w_k_norm,
            &mut sc.key_normed,
            total * self.kv_heads,
            self.head_dim,
            self.rms_eps,
        )?;
        // The per-sequence chains below — rope, the cache append, the causal
        // attention — touch disjoint scratch slices and each sequence's own
        // cache, so they are forked onto side streams and rejoined before the
        // batch-wide gate. See the `batch_fork` field for why. The fork event
        // orders them after the last shared input written above
        // (`key_normed`); each join orders the main stream after that
        // sequence's `pregate` slice is complete.
        let fork_streams = match self.batch_fork.as_ref() {
            Some((streams, fork, _)) if n > 1 => {
                Cuda::record_event(fork, stream)?;
                for side in streams.iter().take(n - 1) {
                    Cuda::wait_event(side, fork)?;
                }
                Some(streams)
            }
            _ => None,
        };
        for i in 0..n {
            // Sequence 0 stays on the main stream; the rest round-robin the
            // side streams (two cover the N=3 serving shape exactly, wider
            // batches share them and serialize pairwise, still correct).
            let seq_stream: &Arc<CudaStream> = match (i, fork_streams) {
                (0, _) | (_, None) => stream,
                (_, Some(streams)) => &streams[(i - 1) % streams.len()],
            };
            let base = i * chunk_tokens;
            let qn = unsafe {
                crate::device::cuda::viewslice::subslice(
                    stream,
                    &sc.query_normed,
                    base * q_dim,
                    chunk_tokens * q_dim,
                )
            };
            let mut qr = unsafe {
                crate::device::cuda::viewslice::subslice(
                    stream,
                    &sc.query_roped,
                    base * q_dim,
                    chunk_tokens * q_dim,
                )
            };
            let kn = unsafe {
                crate::device::cuda::viewslice::subslice(
                    stream,
                    &sc.key_normed,
                    base * kv_dim,
                    chunk_tokens * kv_dim,
                )
            };
            let mut kr = unsafe {
                crate::device::cuda::viewslice::subslice(
                    stream,
                    &sc.key_roped,
                    base * kv_dim,
                    chunk_tokens * kv_dim,
                )
            };
            k.mixer.rope(
                seq_stream,
                &qn,
                &mut qr,
                chunk_tokens,
                self.q_heads,
                self.rope_dim,
                rope_positions[i],
                self.rope_theta,
            )?;
            k.mixer.rope(
                seq_stream,
                &kn,
                &mut kr,
                chunk_tokens,
                self.kv_heads,
                self.rope_dim,
                rope_positions[i],
                self.rope_theta,
            )?;
            let val = unsafe {
                crate::device::cuda::viewslice::subslice(
                    stream,
                    &sc.value,
                    base * kv_dim,
                    chunk_tokens * kv_dim,
                )
            };
            k.mixer.append_kv(
                seq_stream,
                &kr,
                &val,
                &mut caches[i].k,
                &mut caches[i].v,
                chunk_tokens,
                caches[i].max_seq,
                positions[i],
            )?;
            let mut pg = unsafe {
                crate::device::cuda::viewslice::subslice(
                    stream,
                    &sc.pregate,
                    base * q_dim,
                    chunk_tokens * q_dim,
                )
            };
            // A narrow chunk is a speculative verify window, not a
            // prefill: see step 9 of `forward` for why those rows go one at
            // a time through the flash-decode split. `sc.decode[i]`, not
            // `[0]` — these sequences may be on side streams, and the split
            // path is the one that writes that scratch. A batch wider than
            // the scratch (which is capped at the serving maximum) takes the
            // tiled kernel for its tail rather than sharing a slot.
            if chunk_tokens > 1
                && i < sc.decode.len()
                && (self.exact_decode_regime
                    || (chunk_tokens <= ROW_DECODE_MAX_QUERY
                        && k.mixer.decode_split_is_available()))
            {
                let mut rows = unsafe {
                    crate::device::cuda::viewslice::subslice(
                        stream,
                        &sc.row_positions,
                        base,
                        chunk_tokens,
                    )
                };
                k.mixer
                    .row_positions(seq_stream, positions[i], &mut rows, chunk_tokens)?;
                for j in 0..chunk_tokens {
                    let q_j = unsafe {
                        crate::device::cuda::viewslice::subslice(stream, &qr, j * q_dim, q_dim)
                    };
                    let pos_j =
                        unsafe { crate::device::cuda::viewslice::subslice(stream, &rows, j, 1) };
                    let mut pg_j = unsafe {
                        crate::device::cuda::viewslice::subslice(stream, &pg, j * q_dim, q_dim)
                    };
                    k.mixer.forward(
                        seq_stream,
                        &mut sc.decode[i],
                        &q_j,
                        &caches[i].k,
                        &caches[i].v,
                        &mut pg_j,
                        1,
                        caches[i].max_seq,
                        pos_offsets[i] + j + 1,
                        &pos_j,
                    )?;
                }
            } else {
                k.mixer.forward(
                    seq_stream,
                    &mut sc.decode[0],
                    &qr,
                    &caches[i].k,
                    &caches[i].v,
                    &mut pg,
                    chunk_tokens,
                    caches[i].max_seq,
                    pos_offsets[i] + chunk_tokens,
                    positions[i],
                )?;
            }
        }
        if let (Some(streams), Some((_, _, joins))) = (fork_streams, self.batch_fork.as_ref()) {
            for (side, join) in streams.iter().zip(joins).take(n - 1) {
                Cuda::record_event(join, side)?;
                Cuda::wait_event(stream, join)?;
            }
        }
        k.ops.sigmoid_gate(
            stream,
            &sc.pregate,
            &sc.gate,
            &mut sc.gate_sigmoid,
            &mut sc.gated,
            total,
            q_dim,
            GateShape::Elementwise,
        )?;
        if self.stages_gated(sc) {
            self.stage_activations(stream, sc, ScratchPick::Gated, total, q_dim)?;
        }
        self.project_one(
            &k,
            stream,
            sc.half.as_mut(),
            sc.xq.as_ref(),
            &sc.gated,
            Proj::Out,
            &mut sc.projected,
            total,
        )?;
        k.ops
            .add(stream, hidden_state, &sc.projected, out, hidden_elems)?;
        Ok(())
    }
}
