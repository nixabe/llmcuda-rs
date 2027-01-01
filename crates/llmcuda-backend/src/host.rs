//! What is in a host buffer before anything was copied there.

use std::sync::Once;

/// Whether every byte of a page-locked buffer has been given a value.
///
/// A driver hands the memory over uninitialized, and a slice of that is
/// undefined behaviour whether or not anything reads it. Clearing it at the
/// allocation would be paid by the buffers a copy fills anyway, gigabytes of
/// them among the snapshots. So a backend keeps one of these a buffer, calls
/// [`Self::clear_if_unwritten`] before anything but a copy over the whole of
/// the buffer touches it, and [`Self::written`] once the buffer will wait for
/// one of those. What a copy left that it cannot wait for is not counted: it
/// was an error, and is cleared with the rest if the copy is known to be over.
pub struct HostContents(Once);

impl HostContents {
    /// Of memory nothing was written to.
    pub const fn unwritten() -> Self {
        Self(Once::new())
    }

    /// Every byte is written, or will have been by a copy the buffer waits
    /// for before it gives anyone a slice.
    #[inline(always)]
    pub fn written(&self) {
        self.0.call_once(|| ());
    }

    /// Zero the buffer, unless it is [`Self::written`] or was cleared before.
    ///
    /// # Safety
    /// `start` is good for writes of `bytes` bytes, which are the buffer's.
    /// Until this or [`Self::written`] was called once, no copy into the
    /// buffer is under way.
    #[inline(always)]
    pub unsafe fn clear_if_unwritten(&self, start: *mut u8, bytes: usize) {
        self.0.call_once(|| {
            if bytes > 0 {
                // SAFETY: the caller's; and the one thread in here is the
                // only one to touch memory no one has a slice of yet.
                unsafe { start.write_bytes(0, bytes) };
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::HostContents;

    #[test]
    fn a_buffer_is_cleared_once_and_not_after_it_was_written() {
        let mut memory = [7u8; 4];
        let contents = HostContents::unwritten();
        // SAFETY: the array, whole.
        unsafe { contents.clear_if_unwritten(memory.as_mut_ptr(), 4) };
        assert_eq!(memory, [0; 4]);
        memory = [5; 4];
        // SAFETY: as above.
        unsafe { contents.clear_if_unwritten(memory.as_mut_ptr(), 4) };
        assert_eq!(memory, [5; 4]);

        let contents = HostContents::unwritten();
        contents.written();
        // SAFETY: as above.
        unsafe { contents.clear_if_unwritten(memory.as_mut_ptr(), 4) };
        assert_eq!(memory, [5; 4]);
        // SAFETY: there is nothing to write.
        unsafe { HostContents::unwritten().clear_if_unwritten(std::ptr::null_mut(), 0) };
    }
}
