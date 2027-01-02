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
use super::{Res, err};
use crate::cache::buffer::{Buffer, Home};
use crate::cache::residents::Footprint;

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

/// The most of the trunk's rows that wait for the MTP block. While nothing is
/// drafted it takes that many in one pass, which costs little more than one.
pub(in crate::models::nemochonk) const UNREAD_ROWS: usize = 32;

/// What the MTP block keeps of a sequence.
///
/// Its row at a position is made of the trunk's row there and the token
/// after it, so it is one behind the trunk at least.
pub(super) struct DraftState {
    pub(super) cache: LayerState,
    /// Positions it has read.
    pub(super) read: usize,
    /// The trunk's rows after those `[UNREAD_ROWS][hidden]`, and how many.
    pub(super) trunk: CudaSlice<f32>,
    pub(super) unread: usize,
}

impl DraftState {
    /// Whether it has, read or not, every row of a trunk at `position`.
    pub(super) fn whole(&self, position: usize) -> Res<()> {
        if self.read + self.unread == position {
            return Ok(());
        }
        Err(err(format!(
            "the drafter has {} rows read and {} to read of {position}",
            self.read, self.unread
        )))
    }
}

/// One sequence: the states of one device's layers and how far it has read.
pub struct NemoState {
    pub(super) position: usize,
    pub(super) capacity: usize,
    row: CacheRow,
    pub(super) layers: Vec<LayerState>,
    /// Of a sequence that is drafted for.
    pub(super) draft: Option<DraftState>,
}

fn row_of(cache: KvCacheType) -> CacheRow {
    match cache {
        KvCacheType::F16 => CacheRow::F16,
        KvCacheType::Q8_0 => CacheRow::Q8_0,
    }
}

impl NemoState {
    /// The device bytes of [`Self::new`]'s, `drafted` for or not.
    pub(super) fn bytes_for(
        model: &NemoModel,
        capacity: usize,
        cache: KvCacheType,
        drafted: bool,
    ) -> usize {
        let caches = capacity * 2 * (row_of(cache).bytes() + INDEX_DIM);
        let recurrent = 4 * model.heads() * (3 * DELTA_RECORD + DELTA_VALUE * DELTA_KEY);
        let layers = model.layers.len();
        let attention = (0..layers).filter(|&l| model.attends(l)).count();
        let draft = match drafted {
            true => caches + 4 * UNREAD_ROWS * model.hidden(),
            false => 0,
        };
        attention * caches + (layers - attention) * recurrent + draft
    }

    /// A sequence of at most `capacity` positions, at its start, its keys
    /// and values held in `cache`.
    pub fn new(
        stream: &Arc<CudaStream>,
        model: &NemoModel,
        capacity: usize,
        cache: KvCacheType,
    ) -> Res<Self> {
        let row = row_of(cache);
        let full = |n: usize| Cuda::alloc_zeros::<f32>(stream, n).map_err(err);
        let h = model.heads();
        let layers = (0..model.layers.len())
            .map(|l| {
                Ok(if model.attends(l) {
                    LayerState::attention(stream, row, capacity)?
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
            row,
            layers,
            draft: None,
        })
    }

    /// The same sequence, not begun, with what an MTP block keeps.
    pub fn drafted(mut self, stream: &Arc<CudaStream>, model: &NemoModel) -> Res<Self> {
        let trunk = UNREAD_ROWS * model.hidden();
        self.draft = Some(DraftState {
            cache: LayerState::attention(stream, self.row, self.capacity)?,
            read: 0,
            trunk: Cuda::alloc_zeros::<f32>(stream, trunk).map_err(err)?,
            unread: 0,
        });
        Ok(self)
    }

    /// Positions consumed.
    pub fn position(&self) -> usize {
        self.position
    }

    /// The last of them that an MTP block has still to read.
    pub fn unread(&self) -> usize {
        self.draft.as_ref().map_or(0, |d| d.unread)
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
        let draft = self.draft.as_ref();
        let draft = draft.map_or(0, |d| layer(&d.cache) + 4 * d.trunk.len());
        self.layers.iter().map(layer).sum::<usize>() + draft
    }

    /// Start over at position zero. The caches keep their rows, which are
    /// written again before they are read; the recurrent states are zeroed.
    pub fn reset(&mut self, stream: &Arc<CudaStream>) -> Res<()> {
        self.position = 0;
        if let Some(draft) = &mut self.draft {
            (draft.read, draft.unread) = (0, 0);
        }
        for l in &mut self.layers {
            if let LayerState::Recurrent { history, state } = l {
                Cuda::zero(stream, history).map_err(err)?;
                Cuda::zero(stream, state).map_err(err)?;
            }
        }
        Ok(())
    }
}

impl LayerState {
    /// Floats of what a recurrent layer carries.
    pub(super) fn recurrent_floats(&self) -> usize {
        match self {
            Self::Attention { .. } => 0,
            Self::Recurrent { history, state } => history.len() + state.len(),
        }
    }

    /// Bytes an attention layer's caches have for a position.
    fn position_bytes(&self) -> usize {
        match self {
            Self::Attention { row, .. } => 2 * row.bytes() + 2 * INDEX_DIM,
            Self::Recurrent { .. } => 0,
        }
    }

    /// An attention layer's caches as the kernels take them.
    pub(super) fn key_value(&self, stream: &Arc<CudaStream>) -> Res<KeyValue> {
        let Self::Attention {
            row,
            keys,
            values,
            index,
        } = self
        else {
            return Err(err("an attention layer without its caches"));
        };
        Ok(KeyValue {
            row: *row,
            keys: Cuda::address(keys, stream).raw(),
            values: Cuda::address(values, stream).raw(),
            index: Cuda::address(index, stream).raw(),
            capacity: keys.len() / row.bytes(),
        })
    }

    fn attention(stream: &Arc<CudaStream>, row: CacheRow, capacity: usize) -> Res<Self> {
        let rows = || Cuda::alloc_zeros::<u8>(stream, capacity * row.bytes()).map_err(err);
        Ok(Self::Attention {
            row,
            keys: rows()?,
            values: rows()?,
            index: Cuda::alloc_zeros::<u16>(stream, capacity * INDEX_DIM).map_err(err)?,
        })
    }
}

/// What resuming a sequence at a position needs besides the attention
/// caches, whose earlier rows never change: every recurrent layer's history
/// and state, and the trunk's rows that an MTP block has not read. Allocated
/// once and written over each time.
pub struct NemoCheckpoint {
    position: usize,
    unread: usize,
    floats: Buffer<Cuda, f32>,
}

impl NemoCheckpoint {
    /// Room for one position of one of `model`'s sequences, `drafted` for or
    /// not.
    pub fn new(
        stream: &Arc<CudaStream>,
        model: &NemoModel,
        home: Home,
        drafted: bool,
    ) -> Res<Self> {
        let floats = (Self::bytes(model, drafted) / 4) as usize;
        Ok(Self {
            position: 0,
            unread: 0,
            floats: Buffer::new(stream, floats, home).map_err(err)?,
        })
    }

    /// Bytes of one: the recurrent layers' state and, `drafted` for, the
    /// trunk's rows that the MTP block has not read.
    pub fn bytes(model: &NemoModel, drafted: bool) -> u64 {
        let rows = if drafted { UNREAD_ROWS } else { 0 };
        4 * (Self::floats(model) + rows * model.hidden()) as u64
    }

    /// Floats of the recurrent layers' in one.
    pub fn floats(model: &NemoModel) -> usize {
        let h = model.heads();
        let recurrent = |l: &usize| !model.attends(*l);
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
        into.unread = 0;
        if let Some(draft) = &self.draft {
            let trunk = &draft.trunk;
            into.floats
                .save(stream, at, trunk, 0, trunk.len())
                .map_err(err)?;
            into.unread = draft.unread;
        }
        into.position = self.position;
        Ok(())
    }

    /// Go back to `position`, the one after row `r` of the last pass, from
    /// where that pass kept its rows: see
    /// [`DeltaKept`](llmcuda_cuda::kernels::nemo::DeltaKept).
    pub(super) fn go_back_to(
        &mut self,
        stream: &Arc<CudaStream>,
        kept: &CudaSlice<f32>,
        mut at: usize,
        position: usize,
    ) -> Res<()> {
        for l in &mut self.layers {
            if let LayerState::Recurrent { history, state } = l {
                for part in [history, state] {
                    let len = part.len();
                    Cuda::copy(stream, kept, at, part, 0, len).map_err(err)?;
                    at += len;
                }
            }
        }
        self.position = position;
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
        if let Some(draft) = &mut self.draft {
            let trunk = &mut draft.trunk;
            let len = trunk.len();
            to.floats.restore(stream, at, trunk, 0, len).map_err(err)?;
            draft.unread = to.unread;
            draft.read = to.position - to.unread;
        }
        self.position = to.position;
        Ok(())
    }
}

/// On its one device.
impl Footprint for NemoState {
    fn per_position(&self, _: usize) -> usize {
        let draft = self.draft.as_ref().map(|d| &d.cache);
        let layers = self.layers.iter().chain(draft);
        layers.map(LayerState::position_bytes).sum()
    }

    fn besides(&self, device: usize) -> usize {
        self.bytes() - self.per_position(device) * self.capacity
    }
}
