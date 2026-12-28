//! Two ranks that one thread drives.
//!
//! A [`Team`](super::Team) has a thread a card. Where one thread gives two
//! cards their work by turns, both ends of the exchange are here, and each
//! operation is submitted twice, once an end. An end's waits, on its card,
//! for the other's: so between the two nothing may hold the thread, which a
//! full queue would, and a kernel that is loaded or that wants more stack
//! than any before ([`super`] has what else).

use std::rc::Rc;
use std::sync::Arc;

use cudarc::driver::CudaStream;

use super::mailbox::{Shared, Signal, mailbox_bytes, open_path};
use super::{Comm, CommConfig, CommError, Joined, MAX_RANKS};

/// Both ends of an exchange between two cards.
pub struct Pair {
    ends: [Comm; 2],
    signal: Arc<Signal>,
}

impl Pair {
    /// Join the cards of two streams, on which their ends are used.
    pub fn new(streams: [&Arc<CudaStream>; 2], config: &CommConfig) -> Result<Self, CommError> {
        let contexts = streams.map(|stream| stream.context());
        let signal = Arc::new(Signal::new(contexts[0], 2)?);
        let mailbox = |rank: usize| -> Result<Shared, CommError> {
            let from = 1 - rank;
            let direct = open_path(contexts[from], contexts[rank], config.path)?;
            let bytes = mailbox_bytes(from, rank, config.relay(), config.run());
            Ok(Shared::new(contexts[rank], bytes, !direct)?)
        };
        let made = [mailbox(0)?, mailbox(1)?];
        let at = [made[0].address(), made[1].address()];
        let of = |rank: usize, address: u64| {
            let mut to = [0; MAX_RANKS];
            to[1 - rank] = address;
            to
        };
        let end = |rank: usize, own: Shared| -> Result<Comm, CommError> {
            let links = (of(rank, at[1 - rank]), of(rank, at[rank]));
            let joined = Joined::new((rank, 2), streams[rank], config, links, &signal, vec![own])?;
            Ok(Comm {
                joined: Some(Rc::new(joined)),
            })
        };
        let [first, second] = made;
        Ok(Self {
            ends: [end(0, first)?, end(1, second)?],
            signal,
        })
    }

    /// The end of card `rank`.
    pub fn end(&self, rank: usize) -> &Comm {
        &self.ends[rank]
    }

    /// Have the kernels that wait give up, now and until [`Self::reset`].
    pub fn halt(&self) {
        self.signal.halt();
    }

    /// Release the kernels that wait for a part that is not to come, and
    /// start over once both cards are idle. What was under way is lost.
    pub fn reset(&self) -> Result<(), CommError> {
        self.signal.halt();
        let joined = || self.ends.iter().filter_map(|end| end.joined.as_ref());
        joined().try_for_each(|joined| joined.synchronize())?;
        joined().try_for_each(|joined| joined.clear())?;
        self.signal.clear(2);
        Ok(())
    }
}

impl Drop for Pair {
    fn drop(&mut self) {
        // An end frees a mailbox the other writes to: neither may be running.
        self.signal.halt();
        for joined in self.ends.iter().filter_map(|end| end.joined.as_ref()) {
            // There is nobody to tell.
            let _ = joined.synchronize();
        }
    }
}
