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
use llmcuda_model::{ModelConfig, MuseConfig};

use super::super::{Res, err};
use super::dflash2::MuseDflash2;
use super::model::MuseModel;
use super::pass::MusePass;
use super::state::MuseState;
use crate::serving::runtime::RuntimeConfig;

/// Memory of a card that is left to whatever else may want some.
const LEFT: usize = 2 << 30;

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

    /// What a sequence of up to `max_seq` positions takes of the card, with
    /// its context of the `drafter`.
    fn sequence_bytes(&self, max_seq: usize, drafter: Option<&MuseDflash2>) -> usize {
        let drafter = drafter.map_or(0, |drafter| drafter.context_bytes() as usize);
        MuseState::bytes_for(self, max_seq) + drafter
    }

    /// Of `rows` rows of images, binary16: no more than the positions of the
    /// sequence they are in.
    fn row_bytes(&self, rows: usize) -> usize {
        size_of::<u16>() * self.hidden * rows
    }
}
