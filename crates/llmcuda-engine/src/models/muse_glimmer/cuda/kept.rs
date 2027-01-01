//! Matrices kept in binary16 beside their blocks.
//!
//! A wide piece's products are the library's, over binary16, and a matrix of
//! blocks is turned into that before each one. A card with memory left over
//! keeps what comes of it: the same values, so the same bits. Narrow pieces
//! and decode steps go on reading the blocks, which have fewer bytes.

use std::sync::Arc;

use cudarc::driver::CudaStream;
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_cuda::kernels::muse::HEAD_DIM;
use llmcuda_model::MuseConfig;

use super::super::{Res, err};
use super::dflash2::MuseDflash2;
use super::model::MuseModel;
use super::state::MuseState;

/// Memory of a card that is left to whatever else may want some.
const LEFT: usize = 2 << 30;

impl MuseModel {
    /// [`Self::keep_halves`] in what the card has free, but for [`LEFT`] and
    /// what is still to be asked for: the caches of `sequences` sequences of
    /// up to `max_seq` positions and, each with one, their contexts of the
    /// `drafter` and the rows of their `images`. An encoder that comes to the
    /// card on demand finds it as empty as it was planned to be: with one,
    /// nothing is kept.
    pub(crate) fn keep_spare(
        &mut self,
        stream: &Arc<CudaStream>,
        sequences: usize,
        max_seq: usize,
        drafter: Option<&MuseDflash2>,
        images: bool,
    ) -> Res<usize> {
        let muse = self.config.get::<MuseConfig>();
        if images && muse.is_some_and(|muse| muse.vision_on_demand) {
            return Ok(0);
        }
        // An image's rows are no more than a sequence's positions, binary16.
        let rows = if images { 2 * self.hidden * max_seq } else { 0 };
        let drafter = drafter.map_or(0, |drafter| drafter.context_bytes() as usize);
        let each = MuseState::bytes_for(self, max_seq) + drafter + rows;
        let memory = Cuda::memory_info(Cuda::stream_device(stream)).map_err(err)?;
        let later = each.saturating_mul(sequences).saturating_add(LEFT);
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
}
