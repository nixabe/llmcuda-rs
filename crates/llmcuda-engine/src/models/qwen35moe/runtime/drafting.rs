//! What the trained drafters propose, and keeping them up with the sequence.

use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream};
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_sched::request::RequestId;
use smallvec::SmallVec;

use super::load::Qwen35MoeRuntime;
use super::prefill::prefill_pass_in;
use super::sequence::{DFlashRuntime, MtpRuntime, MtpSequence, RuntimeSequence};
use crate::SequenceState;
use crate::device::cuda::viewslice::subslice;
use crate::drafting::dflash::DFlashDraftCache;
use crate::drafting::{Drafter, Kept, Wanted};
use crate::models::qwen35moe::block::attention::KvCache;
use crate::serving::runtime::RuntimeError;

impl Drafter for MtpRuntime {
    type Context = MtpSequence;
    type Trunk<'a> = &'a Arc<CudaStream>;
    /// The verify pass's `final_norm` rows.
    type Rows<'a> = &'a CudaSlice<f32>;

    /// Greedily, in one chained batch: each round runs the draft head once
    /// at the participant width (weight-bound projections batch across
    /// sequences) and feeds its own `h_nextn` back as the next round's
    /// hidden input — the draft chain, never the target's `h`, which has not
    /// run these positions yet. Every sequence is asked for as many tokens.
    fn propose(
        &mut self,
        stream: &Arc<CudaStream>,
        wanted: &mut [Wanted<'_, MtpSequence>],
        p_min: f32,
    ) -> Result<(), RuntimeError> {
        let Self {
            shapes,
            h,
            positions,
            pos_host,
            hidden,
            ..
        } = self;
        let hidden = *hidden;
        let drafts = wanted.iter().map(|part| part.most).max().unwrap_or(0);
        let w = wanted.len();
        for part in wanted.iter_mut() {
            part.drafts.clear();
        }
        if drafts == 0 {
            return Ok(());
        }
        let block_index = shapes
            .iter()
            .position(|(t, _)| *t == w)
            .expect("every draft width was prebuilt");
        let block = &mut shapes[block_index].1;

        // Seed the chain with each participant's pending target hidden row.
        for (r, part) in wanted.iter().enumerate() {
            Cuda::copy(stream, &part.context.pending_h, 0, h, r * hidden, hidden)?;
        }
        let mut toks: SmallVec<[i32; 3]> = wanted.iter().map(|part| part.last).collect();
        let base: SmallVec<[usize; 3]> = wanted.iter().map(|part| part.position).collect();
        let mut active: SmallVec<[bool; 3]> = smallvec::smallvec![true; w];

        for j in 0..drafts {
            for (r, &b) in base.iter().enumerate() {
                pos_host[r] = (b + j) as i32;
            }
            Cuda::copy_from_host(stream, &pos_host[..w], positions, 0)?;
            let pos_offsets: SmallVec<[usize; 3]> = base.iter().map(|&b| b + j).collect();
            // SAFETY: `r < w <= max_batch`, the length `positions` was
            // allocated with; `w * hidden` is within `h`'s largest-shape
            // allocation.
            let pos_views: SmallVec<[_; 3]> = (0..w)
                .map(|r| unsafe { subslice(stream, positions, r, 1) })
                .collect();
            let pos_refs: SmallVec<[&CudaSlice<i32>; 3]> =
                pos_views.iter().map(|view| &**view).collect();
            let mut caches: SmallVec<[&mut KvCache; 3]> = wanted
                .iter_mut()
                .map(|part| &mut part.context.cache)
                .collect();
            let sampled = {
                let h_view = unsafe { subslice(stream, h, 0, w * hidden) };
                block.forward_batch_decode(
                    stream,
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
                Some(block.last_argmax_probs(stream)?)
            } else {
                None
            };
            for (r, part) in wanted.iter_mut().enumerate() {
                if active[r] {
                    if let Some(probs) = &probs
                        && probs[r] < p_min
                    {
                        active[r] = false;
                    } else {
                        part.drafts.push(sampled[r]);
                    }
                }
                toks[r] = sampled[r];
            }
            if !active.iter().any(|&still| still) {
                break;
            }
            if j + 1 < drafts {
                Cuda::copy_all(stream, block.h_nextn(), h)?;
            }
        }
        Ok(())
    }

    /// The next chain's seed: the target's own hidden state at the row that
    /// produced the last token. Exactness never depends on this — a stale
    /// seed can only cost acceptance rate — but this row is exact, which is
    /// the point of always routing MTP sequences through the verify step.
    fn keep(
        &mut self,
        stream: &Arc<CudaStream>,
        final_norm: &CudaSlice<f32>,
        kept: &mut [Kept<'_, MtpSequence>],
    ) -> Result<(), RuntimeError> {
        for run in kept {
            let row = (run.first + run.rows - 1) * self.hidden;
            let seed = &mut run.context.pending_h;
            Cuda::copy(stream, final_norm, row, seed, 0, self.hidden)?;
        }
        Ok(())
    }
}

impl Drafter for DFlashRuntime {
    type Context = DFlashDraftCache;
    type Trunk<'a> = &'a Arc<CudaStream>;
    /// The verify pass's waypoints staged them.
    type Rows<'a> = ();

    /// One drafter query pass per sequence (`[id_last, MASK × n]`, one NFE
    /// regardless of `n`).
    fn propose(
        &mut self,
        stream: &Arc<CudaStream>,
        wanted: &mut [Wanted<'_, DFlashDraftCache>],
        p_min: f32,
    ) -> Result<(), RuntimeError> {
        for block in wanted {
            let ids = self.fwd.draft(
                stream,
                block.last,
                block.most,
                block.context,
                block.position,
                p_min,
            )?;
            block.drafts.clear();
            block.drafts.extend_from_slice(&ids);
        }
        Ok(())
    }

    /// The freshly committed positions' tap rows become real draft-cache
    /// context, replacing whatever query-block K/V the last draft left in
    /// those slots.
    fn keep(
        &mut self,
        stream: &Arc<CudaStream>,
        (): (),
        kept: &mut [Kept<'_, DFlashDraftCache>],
    ) -> Result<(), RuntimeError> {
        for run in kept {
            self.fwd
                .inject_context(stream, run.first, run.rows, run.context, run.position)?;
        }
        Ok(())
    }
}

impl RuntimeSequence {
    /// This sequence's part of a draft of `most` tokens, where `context` is
    /// its drafter's and it has a token to go on from.
    fn wanted<'a, C>(
        context: Option<&'a mut C>,
        state: Option<&SequenceState>,
        last: Option<i32>,
        most: usize,
        drafts: &'a mut Vec<i32>,
    ) -> Option<Wanted<'a, C>> {
        Some(Wanted {
            context: context?,
            last: last?,
            position: state.expect("resident sequence has state").position(),
            most,
            drafts,
        })
    }
}

impl Qwen35MoeRuntime {
    /// Draft for every scheduled sequence the configured trained drafter
    /// keeps a context for.
    pub(super) fn propose(
        &mut self,
        owned: &mut SmallVec<[(RequestId, RuntimeSequence); 3]>,
    ) -> Result<(), RuntimeError> {
        if let Some(mtp) = self.mtp.as_mut() {
            let mut wanted: SmallVec<[Wanted<'_, MtpSequence>; 3]> = owned
                .iter_mut()
                .filter_map(|(_, seq)| {
                    RuntimeSequence::wanted(
                        seq.mtp.as_mut(),
                        seq.state.as_ref(),
                        seq.next_token,
                        mtp.drafts,
                        &mut seq.draft,
                    )
                })
                .collect();
            if !wanted.is_empty() {
                mtp.propose(&self.stream, &mut wanted, self.draft_p_min)?;
            }
        }
        if let Some(dflash) = self.dflash.as_mut() {
            let mut wanted: SmallVec<[Wanted<'_, DFlashDraftCache>; 3]> = owned
                .iter_mut()
                .filter_map(|(_, seq)| {
                    RuntimeSequence::wanted(
                        seq.dflash.as_mut(),
                        seq.state.as_ref(),
                        seq.next_token,
                        dflash.drafts,
                        &mut seq.draft,
                    )
                })
                .collect();
            dflash.propose(&self.stream, &mut wanted, self.draft_p_min)?;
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
        let mut pos0 = unsafe { subslice(stream, positions, 0, 1) };
        Cuda::copy_from_host(stream, &[start as i32], &mut *pos0, 0)?;
        let h_view = unsafe { subslice(stream, h, 0, width * hidden) };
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
