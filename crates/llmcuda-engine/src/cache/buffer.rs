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
    /// How many checkpoints a runtime keeps and where: `device` of them on
    /// the card, or where that is none `host` in host memory.
    pub(crate) fn choose(device: usize, host: usize) -> (usize, Self) {
        if device > 0 {
            (device, Self::Device)
        } else {
            (host, Self::Host)
        }
    }

    /// For a log line.
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Host => "host memory",
            Self::Device => "device memory",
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
    fn a_budget_on_the_card_takes_the_place_of_one_in_host_memory() {
        assert_eq!(Home::choose(0, 24), (24, Home::Host));
        assert_eq!(Home::choose(157, 24), (157, Home::Device));
        assert_eq!(Home::choose(0, 0), (0, Home::Host));
    }
}
