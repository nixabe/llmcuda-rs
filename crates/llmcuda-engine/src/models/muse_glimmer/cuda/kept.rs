//! Matrices kept in binary16 beside their blocks.
//!
//! A wide piece's products are the library's, over binary16, and a matrix of
//! blocks is turned into that before each one. A card with memory left over
//! keeps what comes of it: the same values, so the same bits. Narrow pieces
//! and decode steps go on reading the blocks, which have fewer bytes.
//!
//! They are had in what nobody has asked for, and are the first to go when
//! somebody does. A server leaves what its slots were planned for
//! ([`MuseModel::keep_spare`]), and that is not all they may come to: a
//! request may have more of the context than its share, those beside it get
//! caches of a whole share each, and one that resumes a longer sequence has
//! that one's. So before the card is asked for a request's memory the
//! matrices make way for it ([`MuseModel::make_way`]), and it is refused
//! nothing that it would have had without them, but for the allocator's
//! [`ROUNDING`]. They are not had back before the server starts again, so none
//! goes for a request that would be refused all the same: what its images take
//! and what its caches take is asked about together, before the first goes.

use std::sync::Arc;

use cudarc::driver::CudaStream;
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_cuda::kernels::muse::HEAD_DIM;
use llmcuda_model::{ModelConfig, MuseConfig};

use super::super::{Res, err};
use super::dflash2::MuseDflash2;
use super::model::MuseModel;
use super::pass::MusePass;
use super::state::MuseState;
use crate::device::room::{ROUNDING, has_free};
use crate::serving::runtime::RuntimeConfig;

/// Memory of a card that is left to whatever else may want some.
const LEFT: usize = 2 << 30;

/// How much of that is to be there still beside what a request asks for.
/// Less than all of it, so that the requests a server is planned for, which
/// take a little more than is counted, find nothing in their way.
const BESIDE: usize = LEFT / 2;

/// Matrices make way by so much at a time, and the card is asked again.
const AT_A_TIME: usize = 1 << 30;

impl MuseModel {
    /// [`Self::keep_halves`] in what a card has free once a server has loaded,
    /// but for [`LEFT`] and what its slots are planned for: each one's caches
    /// of a share of the context, its context of the `drafter` and the rows
    /// of its images.
    ///
    /// Nothing for a `pass` too narrow for the library, which alone reads
    /// them. And nothing beside an encoder that comes to the card on demand,
    /// which was promised the card as the plan leaves it. That is a choice of
    /// the configuration the server serves by, `config`, and not of the
    /// model's own, which is what its file says.
    pub(crate) fn keep_spare(
        &mut self,
        stream: &Arc<CudaStream>,
        pass: &MusePass,
        config: &ModelConfig,
        runtime: &RuntimeConfig,
        drafter: Option<&MuseDflash2>,
    ) -> Res<usize> {
        let images = runtime.mmproj.is_some();
        let muse = config.get::<MuseConfig>();
        let on_demand = images && muse.is_some_and(|muse| muse.vision_on_demand);
        if on_demand || pass.lib.is_none() {
            return Ok(0);
        }
        let share = runtime.sequence_ceiling.max(1);
        let rows = if images { self.row_bytes(share) } else { 0 };
        let each = self.sequence_bytes(share, drafter) + rows;
        let memory = Cuda::memory_info(Cuda::stream_device(stream)).map_err(err)?;
        let later = each.saturating_mul(runtime.max_batch).saturating_add(LEFT);
        self.keep_halves(stream, (memory.free as usize).saturating_sub(later))
    }

    /// Keep the layers' matrices in binary16 too, one after another for as
    /// long as there is `room` for them: the bytes that takes. The passes
    /// made before and after read them alike.
    pub fn keep_halves(&mut self, stream: &Arc<CudaStream>, room: usize) -> Res<usize> {
        let (hidden, q, ffn) = (self.hidden, self.q_heads * HEAD_DIM, self.ffn);
        let mut taken = 0;
        for layer in &mut self.layers {
            for (w, k) in [
                (&mut layer.gate_up, hidden),
                (&mut layer.down, ffn),
                (&mut layer.qkvg, hidden),
                (&mut layer.o, q),
            ] {
                let bytes = size_of::<u16>() * w.rows(k) * k;
                if w.kept.is_some() || taken + bytes > room {
                    continue;
                }
                let mut kept = Cuda::alloc_zeros::<u16>(stream, w.rows(k) * k).map_err(err)?;
                (self.kernels)
                    .half(stream, w.weight(), 0, &mut kept, w.rows(k), k)
                    .map_err(err)?;
                w.kept = Some(kept);
                taken += bytes;
            }
        }
        Ok(taken)
    }

    /// Bytes of the matrices that are kept in binary16.
    pub fn kept_bytes(&self) -> usize {
        let layers = self.layers.iter();
        let matrices = layers.flat_map(|l| [&l.gate_up, &l.down, &l.qkvg, &l.o]);
        let kept = matrices.filter_map(|w| w.kept.as_ref());
        kept.map(|kept| size_of::<u16>() * kept.len()).sum()
    }

    /// Give matrices that are kept back to the card, the last first, until
    /// `bytes` of them have gone or none is left: what that comes to. Their
    /// products turn the blocks into binary16 each time again, to the same
    /// bits.
    pub fn drop_halves(&mut self, stream: &Arc<CudaStream>, bytes: usize) -> Res<usize> {
        // None is dropped that a pass under way still reads.
        Cuda::synchronize(stream).map_err(err)?;
        let mut given = 0;
        for layer in self.layers.iter_mut().rev() {
            for w in [
                &mut layer.o,
                &mut layer.qkvg,
                &mut layer.down,
                &mut layer.gate_up,
            ] {
                if given >= bytes {
                    return Ok(given);
                }
                given += size_of::<u16>() * w.kept.take().map_or(0, |kept| kept.len());
            }
        }
        Ok(given)
    }

    /// Whether the card would give out `bytes` more for a request as it
    /// stands, or with the matrices gone that are kept.
    pub(crate) fn has_free(&self, stream: &Arc<CudaStream>, bytes: usize) -> bool {
        let bytes = bytes.saturating_add(ROUNDING);
        has_free::<Cuda>(stream, bytes.saturating_sub(self.kept_bytes()))
    }

    /// Have the matrices that are kept make way for all that one request takes
    /// of the card: a sequence of up to `max_seq` positions with its context
    /// of the `drafter`, unless it goes on with one that is there, and the
    /// bytes `beside` it. They go until there is that much, and [`BESIDE`], or
    /// none is left. `false` if the card would not have it with all of them
    /// gone either, and then none has.
    ///
    /// Asked in parts, the first could cost matrices and the next be refused.
    pub(crate) fn make_way(
        &mut self,
        stream: &Arc<CudaStream>,
        max_seq: Option<usize>,
        beside: usize,
        drafter: Option<&MuseDflash2>,
    ) -> Res<bool> {
        let sequence = max_seq.map_or(0, |max_seq| self.sequence_bytes(max_seq, drafter));
        let Some(bytes) = sequence.checked_add(beside) else {
            return Ok(false);
        };
        if bytes == 0 {
            return Ok(true);
        }
        let Some(wanted) = bytes.checked_add(BESIDE) else {
            return Ok(false);
        };
        let counted = || -> Res<bool> {
            let memory = Cuda::memory_info(Cuda::stream_device(stream)).map_err(err)?;
            Ok(memory.free as usize >= wanted)
        };
        let mut given = 0;
        // The driver counts what the allocator holds on to as used, so its
        // word is taken for enough and not for too little.
        while self.kept_bytes() > 0 && !counted()? && !has_free::<Cuda>(stream, wanted) {
            if given == 0 && !self.has_free(stream, bytes) {
                return Ok(false);
            }
            given += self.drop_halves(stream, AT_A_TIME)?;
        }
        if given > 0 {
            tracing::info!(
                "muse-glimmer: {} MiB of matrices kept in binary16 made way for a request, {} are left",
                given >> 20,
                self.kept_bytes() >> 20,
            );
        }
        Ok(true)
    }

    /// What a sequence of up to `max_seq` positions takes of the card, with
    /// its context of the `drafter`.
    fn sequence_bytes(&self, max_seq: usize, drafter: Option<&MuseDflash2>) -> usize {
        let drafter = drafter.map_or(0, |drafter| drafter.context_bytes() as usize);
        MuseState::bytes_for(self, max_seq) + drafter
    }

    /// Of `rows` rows of images, binary16: no more than the positions of the
    /// sequence they are in.
    pub(crate) fn row_bytes(&self, rows: usize) -> usize {
        size_of::<u16>() * self.hidden * rows
    }
}
