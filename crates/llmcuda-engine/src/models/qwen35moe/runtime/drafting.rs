//! What the trained drafters propose, and keeping them up with the sequence.

use std::sync::Arc;

use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_sched::request::RequestId;
use smallvec::SmallVec;

use super::load::Qwen35MoeRuntime;
use super::prefill::prefill_pass_in;
use super::sequence::{MtpRuntime, MtpSequence, RuntimeSequence};
use crate::models::qwen35moe::block::attention::KvCache;
use crate::serving::runtime::RuntimeError;

impl Qwen35MoeRuntime {
    /// Draft up to `drafts` tokens for every MTP-eligible scheduled
    /// sequence, greedily, in one chained batch: each round runs the draft
    /// head once at the participant width (weight-bound projections batch
    /// across sequences) and feeds its own `h_nextn` back as the next
    /// round's hidden input — the draft chain, never the target's `h`,
    /// which has not run these positions yet.
    ///
    /// Drafted ids only *propose*; the verify pass recomputes everything,
    /// so nothing here can change what is emitted — only how often drafts
    /// are accepted.
    pub(super) fn mtp_draft_chain(
        &mut self,
        owned: &mut SmallVec<[(RequestId, RuntimeSequence); 3]>,
    ) -> Result<(), RuntimeError> {
        let stream = Arc::clone(&self.stream);
        let rt = self.mtp.as_mut().expect("caller checked MTP is on");
        let MtpRuntime {
            shapes,
            h,
            positions,
            pos_host,
            drafts,
            hidden,
            ..
        } = rt;
        let (drafts, hidden) = (*drafts, *hidden);
        let p_min = self.draft_p_min;
        let parts: SmallVec<[usize; 3]> = owned
            .iter()
            .enumerate()
            .filter(|(_, (_, seq))| seq.mtp.is_some() && seq.next_token.is_some())
            .map(|(index, _)| index)
            .collect();
        let w = parts.len();
        if w == 0 || drafts == 0 {
            return Ok(());
        }
        let block_index = shapes
            .iter()
            .position(|(t, _)| *t == w)
            .expect("every draft width was prebuilt");
        let block = &mut shapes[block_index].1;

        // Seed the chain with each participant's pending target hidden row.
        for (r, &i) in parts.iter().enumerate() {
            let sm = owned[i].1.mtp.as_ref().expect("participant has a head");
            Cuda::copy(&stream, &sm.pending_h, 0, h, r * hidden, hidden)?;
        }
        let mut toks: SmallVec<[i32; 3]> = parts
            .iter()
            .map(|&i| owned[i].1.next_token.expect("participant has a token"))
            .collect();
        let base: SmallVec<[usize; 3]> = parts
            .iter()
            .map(|&i| {
                owned[i]
                    .1
                    .state
                    .as_ref()
                    .expect("resident sequence has state")
                    .position()
            })
            .collect();
        let mut active: SmallVec<[bool; 3]> = smallvec::smallvec![true; w];

        for j in 0..drafts {
            for (r, &b) in base.iter().enumerate() {
                pos_host[r] = (b + j) as i32;
            }
            Cuda::copy_from_host(&stream, &pos_host[..w], positions, 0)?;
            let pos_offsets: SmallVec<[usize; 3]> = base.iter().map(|&b| b + j).collect();
            // SAFETY: `r < w <= max_batch`, the length `positions` was
            // allocated with; `w * hidden` is within `h`'s largest-shape
            // allocation.
            let pos_views: SmallVec<[_; 3]> = (0..w)
                .map(|r| unsafe {
                    crate::device::cuda::viewslice::subslice(&stream, positions, r, 1)
                })
                .collect();
            let pos_refs: SmallVec<[&cudarc::driver::CudaSlice<i32>; 3]> =
                pos_views.iter().map(|view| &**view).collect();
            let mut caches: SmallVec<[&mut KvCache; 3]> = owned
                .iter_mut()
                .filter_map(|(_, seq)| {
                    if seq.next_token.is_some() {
                        seq.mtp.as_mut().map(|sm| &mut sm.cache)
                    } else {
                        None
                    }
                })
                .collect();
            let sampled = {
                let h_view =
                    unsafe { crate::device::cuda::viewslice::subslice(&stream, h, 0, w * hidden) };
                block.forward_batch_decode(
                    &stream,
                    &toks,
                    &h_view,
                    &mut caches,
                    &pos_offsets,
                    &pos_refs,
                )?
            }
            .expect("draft width shapes are built with the LM head");
            drop(caches);
            // llama.cpp's greedy p_min: a sequence whose drafted token falls
            // below the confidence gate stops contributing proposals. The
            // batch keeps chaining for the others; its rows just go unused.
            let probs = if p_min > 0.0 {
                Some(block.last_argmax_probs(&stream)?)
            } else {
                None
            };
            for (r, &i) in parts.iter().enumerate() {
                if active[r] {
                    if let Some(probs) = &probs
                        && probs[r] < p_min
                    {
                        active[r] = false;
                    } else {
                        owned[i].1.draft.push(sampled[r]);
                    }
                }
                toks[r] = sampled[r];
            }
            if !active.iter().any(|&still| still) {
                break;
            }
            if j + 1 < drafts {
                Cuda::copy_all(&stream, block.h_nextn(), h)?;
            }
        }
        Ok(())
    }

    /// Draft `drafts` tokens per DFlash-eligible scheduled sequence: one
    /// drafter query pass per sequence (`[id_last, MASK × n]`, one NFE
    /// regardless of `n`). Proposals only — the batched verify recomputes
    /// everything, so nothing here can change what is emitted.
    pub(super) fn dflash_draft(
        &mut self,
        owned: &mut SmallVec<[(RequestId, RuntimeSequence); 3]>,
    ) -> Result<(), RuntimeError> {
        let stream = Arc::clone(&self.stream);
        let rt = self.dflash.as_mut().expect("caller checked DFlash is on");
        let drafts = rt.drafts;
        for (_, seq) in owned.iter_mut() {
            let Some(cache) = seq.dflash.as_mut() else {
                continue;
            };
            let Some(last) = seq.next_token else {
                continue;
            };
            let position = seq
                .state
                .as_ref()
                .expect("resident sequence has state")
                .position();
            let ids = rt
                .fwd
                .draft(&stream, last, drafts, cache, position, self.draft_p_min)?;
            seq.draft.extend_from_slice(&ids);
        }
        Ok(())
    }

    /// Catch the draft head's own KV cache up over the prefill piece that
    /// just ran: pair token `p` with the target's `final_norm` row at
    /// `p - 1` (`pending_h` carries the last row across chunk boundaries,
    /// and is zero before position 0), run the same-shaped MTP block into
    /// the sequence's draft cache, and advance the carry.
    pub(super) fn mtp_catchup(
        &mut self,
        width: usize,
        piece: &[i32],
        start: usize,
        sm: &mut MtpSequence,
    ) -> Result<(), RuntimeError> {
        let Self {
            prefill,
            retention_prefill,
            prefill_tails,
            decode,
            prefill_chunk,
            retention_interval,
            mtp,
            stream,
            ..
        } = self;
        let Some(rt) = mtp.as_mut() else {
            return Ok(());
        };
        let MtpRuntime {
            shapes,
            h,
            positions,
            hidden,
            ..
        } = rt;
        let hidden = *hidden;
        let pass = prefill_pass_in(
            prefill,
            retention_prefill,
            prefill_tails,
            decode,
            *prefill_chunk,
            *retention_interval,
            width,
        );
        let fnorm = pass.final_norm();
        Cuda::copy(stream, &sm.pending_h, 0, h, 0, hidden)?;
        if width > 1 {
            Cuda::copy(stream, fnorm, 0, h, hidden, (width - 1) * hidden)?;
        }
        Cuda::copy(
            stream,
            fnorm,
            (width - 1) * hidden,
            &mut sm.pending_h,
            0,
            hidden,
        )?;
        // SAFETY: element 0 of `positions` (len `max_batch >= 1`) and the
        // first `width * hidden` elements of `h` (sized for the largest
        // shape) — both in bounds by construction.
        let mut pos0 = unsafe { crate::device::cuda::viewslice::subslice(stream, positions, 0, 1) };
        Cuda::copy_from_host(stream, &[start as i32], &mut *pos0, 0)?;
        let h_view =
            unsafe { crate::device::cuda::viewslice::subslice(stream, h, 0, width * hidden) };
        let index = shapes
            .iter()
            .position(|(t, _)| *t == width)
            .expect("every prefill shape was prebuilt for the draft head");
        shapes[index]
            .1
            .forward(stream, piece, &h_view, &mut sm.cache, start, &pos0)?;
        Ok(())
    }
}
