//! Holding ranges of a mapping in memory for as long as the file is mapped.

use std::io;

use super::{Backing, GgufFile};
use crate::error::GgufError;

/// When the pages of a locked range are held.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LockWhen {
    /// All of them by the time [`GgufFile::lock`] returns.
    Now,
    /// Each from when it is first read. Linux's alone: elsewhere it is
    /// [`Self::Now`].
    AsRead,
}

impl GgufFile {
    /// Keep `range` of the file in memory until this file is dropped: the OS
    /// may not drop its pages again once they are read (`mlock`).
    ///
    /// Without it a table read a few rows at a time through the mapping is
    /// the first thing to go when another process reads a large file, and
    /// each row then waits for the disk. The pages stay the file cache's, one
    /// copy for all who map the file. [`LockWhen::Now`] reads those that are
    /// not there a page at a time: [`Self::preload`] the range first.
    ///
    /// The bytes count against the process's limit of locked memory
    /// ([`may_lock`]). A file parsed from memory has nothing to hold.
    pub fn lock(&self, range: &[u8], when: LockWhen) -> Result<(), GgufError> {
        let of = |b: &Backing| matches!(b, Backing::Mmap(_)) && b.offset_of(range).is_some();
        if range.is_empty() || !self.shards.iter().any(of) {
            return Ok(());
        }
        lock_pages(range, when).map_err(|cause| GgufError::Lock {
            bytes: range.len() as u64,
            cause,
        })
    }
}

/// Whether this process may lock `bytes` more of memory, asked of the OS
/// without reading or using any: a server that is to hold a table finds out
/// before it loads a model, not after.
pub fn may_lock(bytes: u64) -> Result<(), GgufError> {
    probe(bytes).map_err(|cause| GgufError::Lock { bytes, cause })
}

#[cfg(unix)]
fn lock_pages(range: &[u8], when: LockWhen) -> io::Result<()> {
    let (at, len) = (range.as_ptr().cast(), range.len());
    // SAFETY: the range is live memory of this process for as long as it is
    // borrowed. Locking changes no byte of it, and ends with the mapping.
    let locked = unsafe {
        match when {
            #[cfg(target_os = "linux")]
            LockWhen::AsRead => libc::mlock2(at, len, libc::MLOCK_ONFAULT as _),
            _ => libc::mlock(at, len),
        }
    };
    match locked {
        0 => Ok(()),
        _ => Err(io::Error::last_os_error()),
    }
}

/// An empty mapping of as many bytes, locked page by page as it is touched,
/// which it never is: the OS counts all of it against the limit at once.
#[cfg(target_os = "linux")]
fn probe(bytes: u64) -> io::Result<()> {
    let len = usize::try_from(bytes).map_err(io::Error::other)?;
    if len == 0 {
        return Ok(());
    }
    // SAFETY: a new private mapping at an address the OS chooses, unmapped
    // below and not touched in between.
    unsafe {
        let at = libc::mmap(
            std::ptr::null_mut(),
            len,
            libc::PROT_READ,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE,
            -1,
            0,
        );
        if at == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        let locked = match libc::mlock2(at, len, libc::MLOCK_ONFAULT as _) {
            0 => Ok(()),
            _ => Err(io::Error::last_os_error()),
        };
        libc::munmap(at, len);
        locked
    }
}

/// Nothing to ask with: [`GgufFile::lock`] says.
#[cfg(all(unix, not(target_os = "linux")))]
fn probe(_: u64) -> io::Result<()> {
    Ok(())
}

#[cfg(not(unix))]
fn lock_pages(_: &[u8], _: LockWhen) -> io::Result<()> {
    Err(io::ErrorKind::Unsupported.into())
}

#[cfg(not(unix))]
fn probe(_: u64) -> io::Result<()> {
    Err(io::ErrorKind::Unsupported.into())
}
