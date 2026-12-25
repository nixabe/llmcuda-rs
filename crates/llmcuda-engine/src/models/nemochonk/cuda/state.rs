//! A sequence's caches and recurrent states, and what is saved of them.

use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream};
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_cuda::kernels::nemo::{
    CacheRow, DELTA_KEY, DELTA_RECORD, DELTA_VALUE, INDEX_DIM, KeyValue,
};

use llmcuda_model::KvCacheType;

use super::model::NemoModel;
use super::{NemoError, Res, err};
use crate::cache::buffer::{Buffer, Home};
use crate::cache::{Saved, SequenceSave};

/// What one layer keeps of a sequence.
pub(super) enum LayerState {
    /// Every position's key and value, and its index key in binary16.
    Attention {
        row: CacheRow,
        keys: CudaSlice<u8>,
        values: CudaSlice<u8>,
        index: CudaSlice<u16>,
    },
    /// The convolution's last three inputs `[3][channels]`, and a state a
    /// head `[heads][64][128]`.
    Recurrent {
        history: CudaSlice<f32>,
        state: CudaSlice<f32>,
    },
}

/// One sequence: its layers' states and how far it has read.
pub struct NemoState {
    pub(super) position: usize,
    pub(super) capacity: usize,
    pub(super) layers: Vec<LayerState>,
}

impl NemoState {
    /// A sequence of at most `capacity` positions, at its start, its keys
    /// and values held in `cache`.
    pub fn new(
        stream: &Arc<CudaStream>,
        model: &NemoModel,
        capacity: usize,
        cache: KvCacheType,
    ) -> Res<Self> {
        let row = match cache {
            KvCacheType::F16 => CacheRow::F16,
            KvCacheType::Q8_0 => CacheRow::Q8_0,
        };
        let rows = || Cuda::alloc_zeros::<u8>(stream, capacity * row.bytes()).map_err(err);
        let full = |n: usize| Cuda::alloc_zeros::<f32>(stream, n).map_err(err);
        let h = model.heads();
        let layers = (0..model.layers.len())
            .map(|l| {
                Ok(if model.nemo.is_attention(l as u32) {
                    LayerState::Attention {
                        row,
                        keys: rows()?,
                        values: rows()?,
                        index: Cuda::alloc_zeros::<u16>(stream, capacity * INDEX_DIM)
                            .map_err(err)?,
                    }
                } else {
                    LayerState::Recurrent {
                        history: full(3 * h * DELTA_RECORD)?,
                        state: full(h * DELTA_VALUE * DELTA_KEY)?,
                    }
                })
            })
            .collect::<Res<_>>()?;
        Ok(Self {
            position: 0,
            capacity,
            layers,
        })
    }

    /// Positions consumed.
    pub fn position(&self) -> usize {
        self.position
    }

    /// The most positions this sequence holds.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Device bytes held.
    pub fn bytes(&self) -> usize {
        let layer = |l: &LayerState| match l {
            LayerState::Attention {
                keys,
                values,
                index,
                ..
            } => keys.len() + values.len() + 2 * index.len(),
            LayerState::Recurrent { history, state } => 4 * (history.len() + state.len()),
        };
        self.layers.iter().map(layer).sum()
    }

    /// Start over at position zero. The caches keep their rows, which are
    /// written again before they are read; the recurrent states are zeroed.
    pub fn reset(&mut self, stream: &Arc<CudaStream>) -> Res<()> {
        self.position = 0;
        for l in &mut self.layers {
            if let LayerState::Recurrent { history, state } = l {
                Cuda::zero(stream, history).map_err(err)?;
                Cuda::zero(stream, state).map_err(err)?;
            }
        }
        Ok(())
    }
}

/// What resuming a sequence at a position needs besides the attention
/// caches, whose earlier rows never change: every recurrent layer's history
/// and state. Allocated once and written over each time.
pub struct NemoCheckpoint {
    position: usize,
    floats: Buffer<Cuda, f32>,
}

impl NemoCheckpoint {
    /// Room for one position of one of `model`'s sequences.
    pub fn new(stream: &Arc<CudaStream>, model: &NemoModel, home: Home) -> Res<Self> {
        Ok(Self {
            position: 0,
            floats: Buffer::new(stream, Self::floats(model), home).map_err(err)?,
        })
    }

    /// Floats one holds.
    pub fn floats(model: &NemoModel) -> usize {
        let h = model.heads();
        let recurrent = |l: &usize| !model.nemo.is_attention(*l as u32);
        let layers = (0..model.layers.len()).filter(recurrent).count();
        layers * h * (3 * DELTA_RECORD + DELTA_VALUE * DELTA_KEY)
    }

    /// The position this resumes at.
    pub fn position(&self) -> usize {
        self.position
    }
}

impl NemoState {
    /// Copy what resuming here needs into `into`.
    pub fn save(&self, stream: &Arc<CudaStream>, into: &mut NemoCheckpoint) -> Res<()> {
        let mut at = 0;
        for l in &self.layers {
            if let LayerState::Recurrent { history, state } = l {
                for part in [history, state] {
                    into.floats
                        .save(stream, at, part, 0, part.len())
                        .map_err(err)?;
                    at += part.len();
                }
            }
        }
        into.position = self.position;
        Ok(())
    }

    /// Go to the position `to` was saved at, from this state or one that
    /// held the same tokens up to there.
    pub fn restore(&mut self, stream: &Arc<CudaStream>, to: &NemoCheckpoint) -> Res<()> {
        if to.position > self.capacity {
            return Err(err(format!(
                "a checkpoint at {} for a sequence of {}",
                to.position, self.capacity
            )));
        }
        let mut at = 0;
        for l in &mut self.layers {
            if let LayerState::Recurrent { history, state } = l {
                for part in [history, state] {
                    let len = part.len();
                    to.floats.restore(stream, at, part, 0, len).map_err(err)?;
                    at += len;
                }
            }
        }
        self.position = to.position;
        Ok(())
    }
}

impl SequenceSave for NemoState {
    type With<'a> = &'a Arc<CudaStream>;
    type Saved = NemoCheckpoint;
    type Error = NemoError;

    fn position(&self) -> usize {
        self.position
    }

    fn max_seq(&self) -> usize {
        self.capacity
    }

    fn save(&self, stream: Self::With<'_>, into: &mut NemoCheckpoint) -> Res<()> {
        Self::save(self, stream, into)
    }

    fn restore(&mut self, stream: Self::With<'_>, from: &NemoCheckpoint) -> Res<()> {
        Self::restore(self, stream, from)
    }

    /// Only to where it stands: the recurrence keeps no earlier position.
    fn go_back(&mut self, _: Self::With<'_>, position: usize) -> Res<()> {
        if position == self.position {
            Ok(())
        } else {
            Err(err("a recurrent state cannot go back without a checkpoint"))
        }
    }
}

impl Saved for NemoCheckpoint {
    fn position(&self) -> usize {
        self.position
    }
}

/// An attention layer's caches as the kernels take them.
pub(super) fn key_value(
    stream: &Arc<CudaStream>,
    row: CacheRow,
    keys: &CudaSlice<u8>,
    values: &CudaSlice<u8>,
    index: &CudaSlice<u16>,
) -> KeyValue {
    KeyValue {
        row,
        keys: Cuda::address(keys, stream).raw(),
        values: Cuda::address(values, stream).raw(),
        index: Cuda::address(index, stream).raw(),
        capacity: keys.len() / row.bytes(),
    }
}
