//! Buffers carved from one allocation, for passes of several widths.

use std::mem::ManuallyDrop;
use std::sync::Arc;

use llmcuda_backend::Backend;

use super::super::device::viewslice::subslice;
use super::super::device::{Buffer, Device, Stream};
use super::error::{Res, bad};

/// A device buffer a weight reads: its own, or rows of one the same layer
/// owns (its decode pack), which it must not outlive.
pub(super) enum Buf<T> {
    Own(Buffer<T>),
    View(ManuallyDrop<Buffer<T>>),
}

impl<T> core::ops::Deref for Buf<T> {
    type Target = Buffer<T>;

    fn deref(&self) -> &Buffer<T> {
        match self {
            Buf::Own(slice) => slice,
            Buf::View(view) => view,
        }
    }
}

impl<T: llmcuda_backend::Element> Buf<T> {
    /// Move the buffer out of `slot`, leaving a one-element view of it
    /// there until it is put back: a borrow of one field around a call
    /// that takes `&mut self`, without allocating a placeholder.
    pub(super) fn take_out(stream: &Arc<Stream>, slot: &mut Buf<T>) -> Buf<T> {
        // SAFETY: one element of the buffer, which the caller puts back
        // before anything reads the slot.
        let stand_in = Buf::View(unsafe { subslice(stream, slot, 0, 1) });
        std::mem::replace(slot, stand_in)
    }
}

impl<T> core::ops::DerefMut for Buf<T> {
    fn deref_mut(&mut self) -> &mut Buffer<T> {
        match self {
            Buf::Own(slice) => slice,
            Buf::View(view) => view,
        }
    }
}

/// Device memory a family of passes takes its buffers from: passes of
/// different widths that never run at once.
///
/// A server prebuilds a prefill pass at every power of two up to its chunk,
/// and a decode step at every width up to its widest. Each had its own
/// activations, though only one of them runs at a time and what it writes
/// is read before another runs; the narrower ones together held as much
/// again as the widest. A family carves every member's buffers from one
/// allocation, sized for the widest member, from its start.
///
/// A member's buffers do not start zeroed: they hold what the last member
/// to run left there. Nothing a pass reads is left from an earlier run of
/// its own either, so this is no new condition.
pub struct Arena {
    memory: Buffer<u8>,
}

/// Where a pass's buffers come from, as it is built.
pub(super) enum Carve<'a> {
    /// Each buffer its own allocation.
    Own,
    /// Count the bytes the pass would carve, handing out one-element
    /// placeholders.
    Tally(usize),
    /// Views into `arena`, the next from byte `at`.
    From { arena: &'a Arc<Arena>, at: usize },
}

/// Carved buffers start at multiples of this many bytes.
const CARVE_ALIGN: usize = 256;

impl Carve<'_> {
    /// The arena a member must hold to keep its views alive, if any.
    pub(super) fn arena(&self) -> Option<Arc<Arena>> {
        match self {
            Carve::From { arena, .. } => Some(Arc::clone(arena)),
            _ => None,
        }
    }

    /// `len` elements of `T`, zeroed when they are an allocation of their
    /// own. An empty buffer is one element long.
    pub(super) fn take<T: llmcuda_backend::Element>(
        &mut self,
        stream: &Arc<Stream>,
        len: usize,
    ) -> Res<Buf<T>> {
        let len = len.max(1);
        let bytes = len * size_of::<T>();
        Ok(match self {
            Carve::Own => Buf::Own(Device::alloc_zeros::<T>(stream, len)?),
            Carve::Tally(total) => {
                *total = total.next_multiple_of(CARVE_ALIGN) + bytes;
                Buf::Own(Device::alloc_zeros::<T>(stream, 1)?)
            }
            Carve::From { arena, at } => {
                let start = at.next_multiple_of(CARVE_ALIGN);
                if start + bytes > arena.memory.len() {
                    return Err(bad(
                        "a pass carving from an arena must not be wider than the pass it was sized for",
                    ));
                }
                *at = start + bytes;
                let address = Device::address(&arena.memory, stream).byte_add(start);
                // SAFETY: `[start, start + bytes)` is inside the arena's
                // allocation, checked above, and the pass holding the view
                // holds the arena too, so the view cannot outlive it.
                Buf::View(unsafe { Device::borrow_address::<T>(stream, address, len) })
            }
        })
    }
}

/// Build a family of passes in one arena, widest first: `build` makes the
/// member of a width from a carve and the widest member, if there is one
/// yet. It is called once more beforehand, for the widest with a tally, to
/// size the arena.
pub(super) fn family<P>(
    stream: &Arc<Stream>,
    widths: &[usize],
    mut build: impl FnMut(usize, &mut Carve<'_>, Option<&P>) -> Res<P>,
) -> Res<Vec<P>> {
    let widest = *widths.first().ok_or_else(|| bad("a family of no passes"))?;
    if widths.windows(2).any(|w| w[1] > w[0]) {
        return Err(bad("a family is built widest first"));
    }
    let mut tally = Carve::Tally(0);
    drop(build(widest, &mut tally, None)?);
    let Carve::Tally(bytes) = tally else {
        unreachable!("a tally stays a tally")
    };
    let arena = Arc::new(Arena {
        memory: Device::alloc_zeros::<u8>(stream, bytes.max(1))?,
    });
    let mut members: Vec<P> = Vec::with_capacity(widths.len());
    for &width in widths {
        let mut carve = Carve::From {
            arena: &arena,
            at: 0,
        };
        let member = build(width, &mut carve, members.first())?;
        members.push(member);
    }
    Ok(members)
}
