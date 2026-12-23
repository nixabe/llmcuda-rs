//! Pieces of several prompts in one pass.

use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaSlice, CudaStream};
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_cuda::kernels::lm_head::{ARGMAX_BLOCKS, HeadTensor, LmHeadGeometry, LmHeadKernels};
use llmcuda_model::K2Config;
use llmcuda_model::config::LayerKind;
use smallvec::SmallVec;

use super::error::ForwardError;
use super::model::Forward;
use super::profile::WaypointStage;
use crate::models::qwen35moe::block::attention::KvCache;
use crate::models::qwen35moe::block::gdn::GdnState;
use crate::models::qwen35moe::block::moe::MoeBlockError;
use crate::models::qwen35moe::state::SequenceState;

impl Forward {
    /// Allocate the fixed output and position scratch for equal-chunk batched
    /// prefill. `self.tokens` is the total physical row count; `sequences`
    /// names how those sequence-major rows are partitioned.
    ///
    /// This is separate from [`Self::enable_batch_decode`] because decode's
    /// output width equals `self.tokens`, while prefill keeps only one last
    /// row per sequence. Allocation remains an explicit cold-path operation.
    pub fn enable_batch_prefill(
        &mut self,
        ctx: &Arc<CudaContext>,
        stream: &Arc<CudaStream>,
        sequences: usize,
    ) -> Result<(), ForwardError> {
        if sequences == 0 || !self.tokens.is_multiple_of(sequences) {
            return Err(ForwardError::BatchWidth {
                expected: self.tokens,
                got: sequences,
                what: "a divisor number of sequences",
            });
        }
        if self.batch_lm_head.is_some() {
            let output_rows = self.batch_argmax_out.as_ref().map_or(0, CudaSlice::len);
            if output_rows != sequences {
                return Err(ForwardError::BatchWidth {
                    expected: output_rows,
                    got: sequences,
                    what: "sequences",
                });
            }
            return Ok(());
        }
        self.batch_lm_head = Some(LmHeadKernels::new(
            ctx,
            LmHeadGeometry {
                hidden: self.hidden,
                vocab: self.vocab,
                max_tokens: sequences,
            },
        )?);
        self.batch_logits = Some(Cuda::alloc_zeros::<f32>(stream, sequences * self.vocab)?);
        self.batch_argmax_values =
            Some(Cuda::alloc_zeros::<f32>(stream, sequences * ARGMAX_BLOCKS)?);
        self.batch_argmax_indices =
            Some(Cuda::alloc_zeros::<i32>(stream, sequences * ARGMAX_BLOCKS)?);
        self.batch_argmax_out = Some(Cuda::alloc_zeros::<i32>(stream, sequences)?);
        self.batch_positions = Some(Cuda::alloc_zeros::<i32>(stream, 2 * sequences)?);
        self.batch_positions_host = vec![0i32; 2 * sequences];
        self.batch_zero_tokens = vec![0i32; self.tokens];
        Ok(())
    }

    /// Prefill equal-length chunks for independent sequences in one physical
    /// pass. Token ids are sequence-major and must contain exactly
    /// `self.tokens` rows. Weight-bound stages see the flattened row axis;
    /// recurrent state, rotary positions and KV caches remain per sequence.
    pub fn run_batch_prefill(
        &mut self,
        stream: &Arc<CudaStream>,
        states: &mut [SequenceState],
        token_ids: &[i32],
    ) -> Result<Vec<i32>, ForwardError> {
        self.run_batch_prefill_tagged(stream, states, token_ids, &mut |_, _, _| {})
    }

    fn run_batch_prefill_tagged(
        &mut self,
        stream: &Arc<CudaStream>,
        states: &mut [SequenceState],
        token_ids: &[i32],
        on_waypoint: &mut impl FnMut(Option<u32>, WaypointStage, &CudaSlice<f32>),
    ) -> Result<Vec<i32>, ForwardError> {
        let n = states.len();
        if n == 0 || !self.tokens.is_multiple_of(n) {
            return Err(ForwardError::BatchWidth {
                expected: self.tokens,
                got: n,
                what: "a divisor number of states",
            });
        }
        if token_ids.len() != self.tokens {
            return Err(ForwardError::WrongTokenCount {
                expected: self.tokens,
                got: token_ids.len(),
            });
        }
        let chunk_tokens = self.tokens / n;
        let (gdn_layers, attn_layers) = (self.gdn_weights.len(), self.attention.len());
        for state in states.iter() {
            if state.gdn_layers() != gdn_layers || state.attention_layers() != attn_layers {
                return Err(ForwardError::StateShape {
                    expected_gdn: gdn_layers,
                    expected_attention: attn_layers,
                    got_gdn: state.gdn_layers(),
                    got_attention: state.attention_layers(),
                });
            }
            if state.position() + chunk_tokens > state.max_seq() {
                return Err(ForwardError::CacheExhausted {
                    position: state.position(),
                    tokens: chunk_tokens,
                    max_seq: state.max_seq(),
                });
            }
        }
        if self.batch_lm_head.is_none()
            || self.batch_argmax_out.as_ref().map_or(0, |x| x.len()) != n
        {
            return Err(ForwardError::BatchPrefillNotEnabled);
        }

        Cuda::copy_from_host(stream, token_ids, &mut self.d_tokens, 0)?;
        self.moe.publish_tokens(stream, self.tokens)?;
        for state in states.iter_mut() {
            state
                .publish_position(stream)
                .map_err(ForwardError::State)?;
        }

        self.embed(stream)?;
        on_waypoint(None, WaypointStage::Embed, &self.hidden_state);
        let (mut gdn_slot, mut attn_slot) = (0usize, 0usize);
        for layer in 0..self.config.num_layers {
            match self.config.layer_kind(layer) {
                LayerKind::GatedDeltaNet => {
                    let mut gdn_states: SmallVec<[&mut GdnState; 3]> =
                        states.iter_mut().map(|s| s.gdn_mut(gdn_slot)).collect();
                    self.gdn.forward_batch_prefill(
                        stream,
                        &self.gdn_weights[gdn_slot],
                        self.gdn_int8.get(gdn_slot).and_then(Option::as_ref),
                        &mut gdn_states,
                        chunk_tokens,
                        &self.hidden_state,
                        &mut self.mixer_out,
                    )?;
                    gdn_slot += 1;
                }
                LayerKind::GatedAttention => {
                    let mut caches: SmallVec<[&mut KvCache; 3]> = SmallVec::new();
                    let mut offsets: SmallVec<[usize; 3]> = SmallVec::new();
                    let mut positions: SmallVec<[&CudaSlice<i32>; 3]> = SmallVec::new();
                    let mut rope_positions: SmallVec<[&CudaSlice<i32>; 3]> = SmallVec::new();
                    for state in states.iter_mut() {
                        offsets.push(state.position());
                        let (cache, position, rope) = state.kv_and_positions_mut(attn_slot);
                        caches.push(cache);
                        positions.push(position);
                        rope_positions.push(rope);
                    }
                    self.attention[attn_slot].forward_batch_prefill(
                        stream,
                        &mut self.attn_scratch,
                        &self.hidden_state,
                        &mut caches,
                        chunk_tokens,
                        &offsets,
                        &positions,
                        &rope_positions,
                        &mut self.mixer_out,
                    )?;
                    attn_slot += 1;
                }
            }
            on_waypoint(Some(layer), WaypointStage::Mixer, &self.mixer_out);
            self.moe.forward(
                stream,
                &self.moe_weights[layer as usize],
                &self.mixer_out,
                self.tokens,
                &mut self.ffn_out,
                &mut self.hidden_state,
            )?;
            on_waypoint(Some(layer), WaypointStage::Moe, &self.hidden_state);
        }

        if let Some(ops) = &self.k2_ops {
            ops.norm(
                stream,
                &self.hidden_state,
                &self.w_output_norm,
                &mut self.final_norm,
                self.hidden,
                self.config.get::<K2Config>().unwrap().norm_groups as usize,
                self.rms_eps,
            )
            .map_err(MoeBlockError::from)?;
        } else {
            self.layer_ops.rms_norm(
                stream,
                &self.hidden_state,
                &self.w_output_norm,
                &mut self.final_norm,
                self.tokens,
                self.hidden,
                self.rms_eps,
            )?;
        }
        for seq in 0..n {
            let source = unsafe {
                crate::device::cuda::viewslice::subslice(
                    stream,
                    &self.final_norm,
                    (seq * chunk_tokens + chunk_tokens - 1) * self.hidden,
                    self.hidden,
                )
            };
            let mut destination = unsafe {
                crate::device::cuda::viewslice::subslice(
                    stream,
                    &self.mixer_out,
                    seq * self.hidden,
                    self.hidden,
                )
            };
            Cuda::copy_all(stream, &*source, &mut *destination)?;
        }
        let lm_head = self.batch_lm_head.as_ref().expect("checked above");
        let last_rows = unsafe {
            crate::device::cuda::viewslice::subslice(stream, &self.mixer_out, 0, n * self.hidden)
        };
        lm_head.forward(
            stream,
            HeadTensor {
                bytes: &self.w_lm_head,
                format: self.lm_head_format,
            },
            &last_rows,
            n,
            self.batch_logits.as_mut().expect("checked above"),
        )?;
        self.launch_batch_argmax(stream, n)?;
        let sampled = self.read_batch_sampled(stream)?;
        for state in states {
            state.advance(chunk_tokens);
        }
        Ok(sampled)
    }

    /// Diagnostic-only sibling of [`Self::run_batch_prefill`]: the same
    /// flattened chunk, with `on_waypoint` called after the embedding gather
    /// ([`WaypointStage::Embed`]), after each layer's mixer
    /// ([`WaypointStage::Mixer`]) and after each layer's MoE
    /// ([`WaypointStage::Moe`]).
    ///
    /// Written for the wide flattened-prefill divergence — identical prompts
    /// produced batch rows differing by 2.3e-1 from each other — which needs
    /// the first diverging layer and family, and no gate exposes the
    /// per-stage buffers.
    pub fn run_batch_prefill_with_stage_waypoints(
        &mut self,
        stream: &Arc<CudaStream>,
        states: &mut [SequenceState],
        token_ids: &[i32],
        mut on_waypoint: impl FnMut(Option<u32>, WaypointStage, &CudaSlice<f32>),
    ) -> Result<Vec<i32>, ForwardError> {
        self.run_batch_prefill_tagged(stream, states, token_ids, &mut on_waypoint)
    }
}
