//! What a sequence carries between passes.

use std::mem::ManuallyDrop;
use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream};
use llmcuda_backend::{Backend, DeviceAddress};
use llmcuda_cuda::Cuda;
use llmcuda_model::config::LayerKind;

use super::super::{Qwen4Error, err, recent};
use super::model::Qwen4Model;
use super::pass::Qwen4Pass;
use super::{images, mtp_state};
use crate::models::qwen35moe::block::attention::KvCache;
use crate::models::qwen35moe::block::gdn::GdnState;

/// One sequence's carried state.
pub struct Qwen4State {
    pub(super) gdn: Vec<GdnState>,
    pub(super) kv: Vec<KvCache>,
    /// `[position, position]`: the cache slot and the rotary base, which
    /// differ only for image-bearing sequences.
    pub(super) d_position: CudaSlice<i32>,
    pub(super) slot_view: ManuallyDrop<CudaSlice<i32>>,
    pub(super) rope_view: ManuallyDrop<CudaSlice<i32>>,
    pub(crate) position: usize,
    pub(super) max_seq: usize,
    /// The n-gram convolution's history, `[history][wide]`, oldest first.
    pub(super) engram_history: Option<CudaSlice<f32>>,
    /// The last `ngram - 1` tokens, oldest first.
    pub(crate) recent: Vec<u32>,
    /// An attention layer's indexer block keys, `[max_seq / block][dim]`,
    /// and the open block's raw-key sum, `[dim]`.
    pub(super) index: Vec<(CudaSlice<f32>, CudaSlice<f32>)>,
    /// The sequence's images and the rotary positions they give its rows;
    /// `None` for text.
    pub(super) images: Option<images::Images>,
    /// What the MTP block keeps for the sequence besides its caches, which
    /// are the last of `kv` and `index`; `None` without the block.
    pub(super) mtp: Option<mtp_state::MtpState>,
    /// What a draft window is taken back to (`qwen4exp/mtp_state.rs`).
    pub(super) held: mtp_state::Held,
}

impl Qwen4State {
    /// How many positions have been written.
    pub fn position(&self) -> usize {
        self.position
    }

    /// Most positions this state can hold.
    pub fn max_seq(&self) -> usize {
        self.max_seq
    }

    /// Attention layers with caches, the MTP block's last.
    pub(crate) fn cache_layers(&self) -> usize {
        self.kv.len()
    }

    /// Bytes of a row of `layer`'s key, value and block key caches: one a
    /// position of the first two, one a block of the third.
    pub(crate) fn row_bytes(&self, layer: usize) -> [usize; 3] {
        let (k, v) = self.kv[layer].row_words();
        let (_, open) = &self.index[layer];
        [
            k * size_of::<u16>(),
            v * size_of::<u16>(),
            open.len() * size_of::<f32>(),
        ]
    }

    /// Bytes of `layer`'s block key cache.
    pub(crate) fn block_key_bytes(&self, layer: usize) -> usize {
        size_of::<f32>() * self.index[layer].0.len()
    }

    /// Where those caches start.
    pub(crate) fn caches(&self, layer: usize, stream: &Arc<CudaStream>) -> [DeviceAddress; 3] {
        let kv = &self.kv[layer];
        let (blocks, _) = &self.index[layer];
        [
            Cuda::address(&kv.k, stream),
            Cuda::address(&kv.v, stream),
            Cuda::address(blocks, stream),
        ]
    }

    /// Every buffer this state overwrites as it advances, in the order a
    /// checkpoint holds them (`checkpoint.rs`): each Gated DeltaNet layer's
    /// recurrent state and convolution inputs, each indexer's open block
    /// (the MTP block's last), the n-gram convolution's history, and the
    /// trunk residual the MTP block reads next.
    pub(crate) fn each_carried(
        &self,
        f: &mut dyn FnMut(&CudaSlice<f32>) -> Result<(), Qwen4Error>,
    ) -> Result<(), Qwen4Error> {
        for layer in &self.gdn {
            f(&layer.recurrent)?;
            f(&layer.conv)?;
        }
        for (_, open) in &self.index {
            f(open)?;
        }
        if let Some(history) = &self.engram_history {
            f(history)?;
        }
        self.mtp.as_ref().map_or(Ok(()), |m| f(&m.pending))
    }

    /// As [`Self::each_carried`], to write them.
    pub(crate) fn each_carried_mut(
        &mut self,
        f: &mut dyn FnMut(&mut CudaSlice<f32>) -> Result<(), Qwen4Error>,
    ) -> Result<(), Qwen4Error> {
        for layer in &mut self.gdn {
            f(&mut layer.recurrent)?;
            f(&mut layer.conv)?;
        }
        for (_, open) in &mut self.index {
            f(open)?;
        }
        if let Some(history) = &mut self.engram_history {
            f(history)?;
        }
        self.mtp.as_mut().map_or(Ok(()), |m| f(&mut m.pending))
    }
}

impl Qwen4Pass {
    /// A fresh sequence of up to `max_seq` positions.
    pub fn new_state(
        &self,
        stream: &Arc<CudaStream>,
        model: &Qwen4Model,
        max_seq: usize,
    ) -> Result<Qwen4State, Qwen4Error> {
        let config = &model.config;
        let ix = model.indexer;
        let mut index = Vec::new();
        let (mut gdn, mut kv) = (Vec::new(), Vec::new());
        for layer in 0..config.num_layers {
            match config.layer_kind(layer) {
                LayerKind::GatedDeltaNet => gdn.push(self.gdn.state(stream).map_err(err)?),
                LayerKind::GatedAttention => {
                    kv.push(KvCache::new(stream, config, max_seq).map_err(err)?);
                    index.push((
                        Cuda::alloc_zeros::<f32>(stream, (max_seq / ix.block).max(1) * ix.dim)
                            .map_err(err)?,
                        Cuda::alloc_zeros::<f32>(stream, ix.dim).map_err(err)?,
                    ));
                }
            }
        }
        // The MTP block is one more attention layer, after the trunk's.
        if model.has_mtp() {
            kv.push(KvCache::new(stream, config, max_seq).map_err(err)?);
            index.push((
                Cuda::alloc_zeros::<f32>(stream, (max_seq / ix.block).max(1) * ix.dim)
                    .map_err(err)?,
                Cuda::alloc_zeros::<f32>(stream, ix.dim).map_err(err)?,
            ));
        }
        let d_position = Cuda::alloc_zeros::<i32>(stream, 2).map_err(err)?;
        // SAFETY: both views are inside the two-element buffer just
        // allocated and live exactly as long as the state that owns it.
        let slot_view =
            unsafe { crate::device::cuda::viewslice::subslice(stream, &d_position, 0, 1) };
        let rope_view =
            unsafe { crate::device::cuda::viewslice::subslice(stream, &d_position, 1, 1) };
        let engram_history = match &model.engram {
            Some(e) => Some(
                Cuda::alloc_zeros::<f32>(stream, e.shape.history() * model.streams.wide())
                    .map_err(err)?,
            ),
            None => None,
        };
        let mut state = Qwen4State {
            gdn,
            kv,
            d_position,
            slot_view,
            rope_view,
            position: 0,
            max_seq,
            engram_history,
            recent: recent::room(model.window()),
            index,
            images: None,
            mtp: match model.has_mtp() {
                true => Some(mtp_state::MtpState::new(stream, model)?),
                false => None,
            },
            held: mtp_state::Held::new(model),
        };
        if model.has_mtp() {
            state.make_held(stream)?;
        }
        Ok(state)
    }
}
