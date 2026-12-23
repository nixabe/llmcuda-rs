//! What a checkpoint is kept in: host memory, or memory of the card itself.

use llmcuda_backend::{Backend, Element};

/// Where a runtime keeps its sequences' checkpoints.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Home {
    /// Ordinary host memory.
    Host,
    /// The card's own.
    Device,
}

impl Home {
    /// The home of each of a runtime's checkpoints, `device` of them on the
    /// card and `host` in host memory. The card's come last, which is the end
    /// `Residents` takes them from: host memory is for what the card has no
    /// room for.
    pub(crate) fn of_each(device: usize, host: usize) -> impl Iterator<Item = Self> {
        let host = std::iter::repeat_n(Self::Host, host);
        host.chain(std::iter::repeat_n(Self::Device, device))
    }

    /// Where those are, for a log line.
    pub(crate) fn describe(device: usize, host: usize) -> String {
        match (device, host) {
            (device, 0) => format!("{device} in device memory"),
            (0, host) => format!("{host} in host memory"),
            (device, host) => format!("{device} in device memory and {host} in host memory"),
        }
    }
}

/// `len` elements in one of the two, written over as often as a checkpoint
/// is given a new position.
pub(crate) enum Buffer<B: Backend, T: Element> {
    Host(Vec<T>),
    Device(B::Buffer<T>),
}

impl<B: Backend, T: Element + Default> Buffer<B, T> {
    pub(crate) fn new(stream: &B::Stream, len: usize, home: Home) -> Result<Self, B::Error> {
        Ok(match home {
            Home::Host => Self::Host(vec![T::default(); len]),
            Home::Device => Self::Device(B::alloc_zeros::<T>(stream, len)?),
        })
    }

    /// Copy `len` elements of `from`, from `offset` on, to `at` here. Ordered
    /// on `stream`; the host's are there when this returns.
    ///
    /// # Panics
    /// If either range runs past the end of its buffer.
    pub(crate) fn save(
        &mut self,
        stream: &B::Stream,
        at: usize,
        from: &B::Buffer<T>,
        offset: usize,
        len: usize,
    ) -> Result<(), B::Error> {
        match self {
            Self::Host(host) => B::copy_to_host(stream, from, offset, &mut host[at..at + len]),
            Self::Device(device) => B::copy(stream, from, offset, device, at, len),
        }
    }

    /// Copy `len` elements from `at` here to `into`, from `offset` on.
    ///
    /// # Panics
    /// As [`Self::save`].
    pub(crate) fn restore(
        &self,
        stream: &B::Stream,
        at: usize,
        into: &mut B::Buffer<T>,
        offset: usize,
        len: usize,
    ) -> Result<(), B::Error> {
        match self {
            Self::Host(host) => B::copy_from_host(stream, &host[at..at + len], into, offset),
            Self::Device(device) => B::copy(stream, device, at, into, offset, len),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_cards_checkpoints_are_the_first_taken() {
        let mut spare: Vec<Home> = Home::of_each(2, 3).collect();
        assert_eq!(spare.len(), 5);
        assert_eq!(spare.pop(), Some(Home::Device));
        assert_eq!(spare.pop(), Some(Home::Device));
        assert!(spare.iter().all(|&home| home == Home::Host));
        assert_eq!(
            Home::describe(2, 3),
            "2 in device memory and 3 in host memory"
        );
        assert_eq!(Home::describe(2, 0), "2 in device memory");
        assert_eq!(Home::describe(0, 3), "3 in host memory");
    }
}
