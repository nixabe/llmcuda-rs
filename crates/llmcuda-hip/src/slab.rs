//! Mid-sized device allocations, carved from slabs.
//!
//! The runtime's allocator rounds a request of up to 4 MiB to the next
//! power of two (measured on a Radeon RX 9070: 600 KiB takes 1 MiB of the
//! device, 2.25 MiB takes 4; past 4 MiB the rounding is to 64 KiB). An
//! engine's scratch is hundreds of buffers of a pass's rows by the model's
//! width, none of them a power of two, and `inkling2_loop` at a 256-row
//! pass lost 229 MiB of a 16 GiB card to that rounding.
//!
//! So a request in that range that the runtime would round up by a
//! sixteenth or more is carved from a 16 MiB slab instead, first fit, at
//! 4 KiB alignment. This module is the bookkeeping and nothing else: it
//! holds no device handle, and the backend supplies the slab allocations
//! and releases the ones this hands back.
//!
//! A carved range that is freed may be handed out again at once, where the
//! runtime's own free waits for queued work that still uses the memory. The
//! backend waits for the device before it returns a range here.

/// The smallest request carved from a slab. Below it the rounding costs
/// little and the requests are many.
const CARVE_MIN: usize = 128 << 10;

/// Requests of this size and up are not rounded to a power of two.
const CARVE_END: usize = 4 << 20;

/// What a slab is allocated as. Past the runtime's power-of-two range, so
/// the slab itself costs what it holds.
const SLAB_BYTES: usize = 16 << 20;

/// What a carved range is aligned and rounded to.
const ALIGN: usize = 4096;

/// Whether a request of `bytes` is carved rather than passed to the
/// runtime: in the rounded range, and rounded there by at least a
/// sixteenth of what it would take.
pub(crate) fn carves(bytes: usize) -> bool {
    if !(CARVE_MIN..CARVE_END).contains(&bytes) {
        return false;
    }
    let taken = bytes.next_power_of_two();
    (taken - bytes) * 16 >= taken
}

/// The bytes of a slab a request of `bytes` occupies.
pub(crate) fn carved_bytes(bytes: usize) -> usize {
    bytes.next_multiple_of(ALIGN)
}

struct Slab {
    base: u64,
    /// Free ranges as `(offset, bytes)`, in offset order, no two adjacent.
    free: Vec<(usize, usize)>,
}

/// One device's slabs.
pub(crate) struct Slabs {
    slabs: Vec<Slab>,
}

impl Slabs {
    pub(crate) const fn new() -> Self {
        Self { slabs: Vec::new() }
    }

    /// The address of `bytes` free bytes (a multiple of the alignment, at
    /// most a slab), from the first slab with room; `grow` allocates a new
    /// slab of the size it is given when none has.
    pub(crate) fn alloc<E>(
        &mut self,
        bytes: usize,
        grow: impl FnOnce(usize) -> Result<u64, E>,
    ) -> Result<u64, E> {
        debug_assert!(bytes > 0 && bytes.is_multiple_of(ALIGN) && bytes <= SLAB_BYTES);
        for slab in &mut self.slabs {
            if let Some(i) = slab.free.iter().position(|&(_, len)| len >= bytes) {
                let (offset, len) = slab.free[i];
                if len == bytes {
                    slab.free.remove(i);
                } else {
                    slab.free[i] = (offset + bytes, len - bytes);
                }
                return Ok(slab.base + offset as u64);
            }
        }
        let base = grow(SLAB_BYTES)?;
        let mut free = Vec::with_capacity(8);
        if bytes < SLAB_BYTES {
            free.push((bytes, SLAB_BYTES - bytes));
        }
        self.slabs.push(Slab { base, free });
        Ok(base)
    }

    /// Return the range `alloc` gave for `bytes` at `address`. `Some` is
    /// the base of a slab that now holds nothing: it is forgotten here and
    /// is the caller's to release.
    ///
    /// # Panics
    /// If the range is not one this gave out and has not had back.
    pub(crate) fn free(&mut self, address: u64, bytes: usize) -> Option<u64> {
        let index = self
            .slabs
            .iter()
            .position(|s| (s.base..s.base + SLAB_BYTES as u64).contains(&address))
            .expect("a carved range is inside a slab");
        let slab = &mut self.slabs[index];
        let offset = (address - slab.base) as usize;
        // Where the range goes in offset order, between its neighbours.
        let at = slab.free.partition_point(|&(o, _)| o < offset);
        let after = slab.free.get(at).copied();
        let before = at.checked_sub(1).map(|i| slab.free[i]);
        assert!(
            before.is_none_or(|(o, len)| o + len <= offset)
                && after.is_none_or(|(o, _)| offset + bytes <= o)
                && offset + bytes <= SLAB_BYTES,
            "a carved range is freed once"
        );
        let joins_before = before.is_some_and(|(o, len)| o + len == offset);
        let joins_after = after.is_some_and(|(o, _)| offset + bytes == o);
        match (joins_before, joins_after) {
            (true, true) => {
                slab.free[at - 1].1 += bytes + slab.free[at].1;
                slab.free.remove(at);
            }
            (true, false) => slab.free[at - 1].1 += bytes,
            (false, true) => slab.free[at] = (offset, bytes + slab.free[at].1),
            (false, false) => slab.free.insert(at, (offset, bytes)),
        }
        if slab.free.first() == Some(&(0, SLAB_BYTES)) {
            return Some(self.slabs.swap_remove(index).base);
        }
        None
    }
}

#[cfg(test)]
mod tests;
