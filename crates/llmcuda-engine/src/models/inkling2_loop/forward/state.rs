//! One sequence's caches and carries.

use std::sync::Arc;

use llmcuda_backend::Backend;

use super::super::device::kernels::inkling::kv_q8_row_bytes;
use super::super::device::{Buffer, Device, Stream};
use super::error::{Res, bad};
use super::model::InklingModel;

/// One layer application's share of a sequence's state.
pub(super) struct SlotState {
    /// Rows of `k` and `v` when they are a ring: position `j` at row
    /// `j % ring`. `None` when they hold every position.
    pub(super) ring: Option<usize>,
    /// Whether `k` and `v` are q8_0 rows rather than binary16 ones.
    pub(super) q8: bool,
    /// Binary16-sized units a cache row takes: the key-value width, or
    /// half a q8_0 row's bytes.
    pub(super) width: usize,
    pub(super) k: Buffer<u16>,
    pub(super) v: Buffer<u16>,
    pub(super) k_carry: Buffer<f32>,
    pub(super) v_carry: Buffer<f32>,
    pub(super) attn_carry: Buffer<f32>,
    pub(super) ffn_carry: Buffer<f32>,
}

/// One sequence: its caches, convolution carries and position.
pub struct InklingState {
    pub(super) slots: Vec<SlotState>,
    pub(super) position: usize,
    pub(super) capacity: usize,
    /// The widest pass the ring caches leave room for.
    pub(super) max_pass_rows: usize,
    pub(super) d_position: Buffer<i32>,
}

impl InklingState {
    /// An empty sequence that can grow to `capacity` positions, every
    /// layer application keeping keys and values for all of them.
    pub fn new(stream: &Arc<Stream>, model: &InklingModel, capacity: usize) -> Res<Self> {
        Self::build(stream, model, capacity, None)
    }

    /// An empty sequence that can grow to `capacity` positions in passes of
    /// at most `max_pass_rows` rows, with the sliding layers' caches bounded.
    ///
    /// A sliding layer reads `window` positions back from each row, and a
    /// pass appends its rows before it attends, so `window + max_pass_rows`
    /// rows are all it can reach. Its caches are rings of the next power of
    /// two (position `j` at row `j % ring`), instead of `capacity` rows —
    /// which at this model's 40 sliding applications of 48 is most of a
    /// long sequence's memory. Results are the same bits.
    ///
    /// The ring's size depends on `max_pass_rows` alone, not on `capacity`:
    /// sequences of any two lengths can share a decode step.
    pub fn bounded(
        stream: &Arc<Stream>,
        model: &InklingModel,
        capacity: usize,
        max_pass_rows: usize,
    ) -> Res<Self> {
        if max_pass_rows == 0 {
            return Err(bad("a pass has at least one row"));
        }
        Self::build(stream, model, capacity, Some(max_pass_rows))
    }

    pub(super) fn build(
        stream: &Arc<Stream>,
        model: &InklingModel,
        capacity: usize,
        max_pass_rows: Option<usize>,
    ) -> Res<Self> {
        let n = model.config.hidden_size as usize;
        let kv = model.kv_width();
        let carry = model.k.conv_taps as usize - 1;
        let layers = model.config.num_layers;
        let mut slots = Vec::with_capacity(model.slots());
        for slot in 0..model.slots() {
            let sliding = model.k.is_sliding(model.k.slot_layer(layers, slot as u32));
            // A ring whatever the capacity, even where `capacity` rows would
            // be fewer: a decode step takes one row mask for all its rows,
            // so every sequence that may share a step holds the same ring.
            let ring = max_pass_rows
                .filter(|_| sliding)
                .map(|pass| (model.k.sliding_window as usize + pass).next_power_of_two());
            let rows = ring.unwrap_or(capacity);
            let q8 = if sliding {
                model.k.sliding_q8
            } else {
                model.kv_q8
            };
            let width = if q8 {
                kv_q8_row_bytes(model.config.attention.kv_heads as usize) / 2
            } else {
                kv
            };
            slots.push(SlotState {
                ring,
                q8,
                width,
                k: Device::alloc_zeros::<u16>(stream, rows * width)?,
                v: Device::alloc_zeros::<u16>(stream, rows * width)?,
                k_carry: Device::alloc_zeros::<f32>(stream, kv * carry)?,
                v_carry: Device::alloc_zeros::<f32>(stream, kv * carry)?,
                attn_carry: Device::alloc_zeros::<f32>(stream, n * carry)?,
                ffn_carry: Device::alloc_zeros::<f32>(stream, n * carry)?,
            });
        }
        Ok(Self {
            slots,
            position: 0,
            capacity,
            max_pass_rows: max_pass_rows.unwrap_or(usize::MAX),
            d_position: Device::alloc_zeros::<i32>(stream, 1)?,
        })
    }

    /// Bytes of keys and values this sequence holds on the device.
    pub fn cache_bytes(&self) -> usize {
        self.slots.iter().map(|s| (s.k.len() + s.v.len()) * 2).sum()
    }

    /// Positions consumed so far.
    pub fn position(&self) -> usize {
        self.position
    }

    /// Forget everything: position zero, carries zero. The caches need no
    /// clearing; nothing past the position is ever read.
    pub fn reset(&mut self, stream: &Arc<Stream>) -> Res {
        for s in &mut self.slots {
            for c in [
                &mut s.k_carry,
                &mut s.v_carry,
                &mut s.attn_carry,
                &mut s.ffn_carry,
            ] {
                Device::zero(stream, c)?;
            }
        }
        self.position = 0;
        Ok(())
    }
}
