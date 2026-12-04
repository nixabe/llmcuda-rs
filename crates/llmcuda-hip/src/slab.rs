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
mod tests {
    use super::*;

    /// Slab bases far enough apart that no two overlap.
    fn grower() -> impl FnMut(usize) -> Result<u64, ()> {
        let mut next = 0x1_0000_0000u64;
        move |bytes| {
            assert_eq!(bytes, SLAB_BYTES);
            let base = next;
            next += 2 * SLAB_BYTES as u64;
            Ok(base)
        }
    }

    #[test]
    fn what_is_carved_is_what_the_runtime_would_round_by_a_sixteenth() {
        // Too small, exact powers of two, barely under one, and too large.
        for bytes in [
            64 << 10,
            1 << 20,
            2 << 20,
            (1 << 20) - 4096,
            4 << 20,
            9 << 20,
        ] {
            assert!(!carves(bytes), "{bytes}");
        }
        // A pass's rows by the model's width, and its halves.
        for bytes in [
            256 * 2304 * 4,
            128 * 2304 * 4,
            600 << 10,
            3 << 20,
            (1 << 20) + 1,
        ] {
            assert!(carves(bytes), "{bytes}");
        }
        assert_eq!(carved_bytes((1 << 20) + 1), (1 << 20) + 4096);
        assert_eq!(carved_bytes(8192), 8192);
    }

    #[test]
    fn ranges_do_not_overlap_and_a_slab_is_filled_before_another_is_made() {
        let mut slabs = Slabs::new();
        let mut grow = grower();
        let size = carved_bytes(256 * 2304 * 4);
        let per_slab = SLAB_BYTES / size;
        let mut got: Vec<u64> = (0..2 * per_slab + 1)
            .map(|_| slabs.alloc(size, &mut grow).unwrap())
            .collect();
        assert_eq!(slabs.slabs.len(), 3);
        got.sort_unstable();
        assert!(got.windows(2).all(|w| w[0] + size as u64 <= w[1]));
        assert!(got.iter().all(|a| a.is_multiple_of(ALIGN as u64)));
    }

    #[test]
    fn freed_ranges_coalesce_and_an_empty_slab_is_handed_back() {
        let mut slabs = Slabs::new();
        let mut grow = grower();
        let size = 1 << 20;
        let ranges: Vec<u64> = (0..SLAB_BYTES / size)
            .map(|_| slabs.alloc(size, &mut grow).unwrap())
            .collect();
        let base = ranges[0];
        assert!(slabs.slabs[0].free.is_empty());
        // Every other megabyte, then the ones between: four ways to meet
        // a neighbour, and the last free empties the slab.
        for r in ranges.iter().step_by(2) {
            assert_eq!(slabs.free(*r, size), None);
        }
        assert_eq!(slabs.slabs[0].free.len(), ranges.len() / 2);
        // Three megabytes do not fit a one-megabyte hole: a second slab.
        let wide = slabs.alloc(3 * size, &mut grow).unwrap();
        assert_eq!(slabs.slabs.len(), 2);
        let odd: Vec<u64> = ranges.iter().copied().skip(1).step_by(2).collect();
        for (i, r) in odd.iter().enumerate() {
            let emptied = slabs.free(*r, size);
            assert_eq!(emptied, (i + 1 == odd.len()).then_some(base));
        }
        assert_eq!(slabs.slabs.len(), 1);
        // A freed hole is used again before the slab's tail.
        let again = slabs.alloc(size, &mut grow).unwrap();
        assert_eq!(again, wide + 3 * size as u64);
        assert_eq!(slabs.free(wide, 3 * size), None);
        assert_eq!(slabs.alloc(2 * size, &mut grow).unwrap(), wide);
    }

    #[test]
    #[should_panic(expected = "a carved range is freed once")]
    fn a_second_free_of_a_range_is_caught() {
        let mut slabs = Slabs::new();
        let mut grow = grower();
        let a = slabs.alloc(1 << 20, &mut grow).unwrap();
        let _b = slabs.alloc(1 << 20, &mut grow).unwrap();
        slabs.free(a, 1 << 20);
        slabs.free(a, 1 << 20);
    }

    #[test]
    fn a_refused_slab_is_the_callers_error_and_changes_nothing() {
        let mut slabs = Slabs::new();
        assert_eq!(
            slabs.alloc(1 << 20, |_| Err::<u64, _>("no memory")),
            Err("no memory")
        );
        assert!(slabs.slabs.is_empty());
    }
}
