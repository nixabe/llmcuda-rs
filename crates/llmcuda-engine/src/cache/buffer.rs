//! What a checkpoint is kept in: host memory, or memory of the card itself.

use llmcuda_backend::{Backend, Element};

/// Where a runtime keeps its sequences' checkpoints.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Home {
    /// Ordinary host memory. A copy to it waits for the card to have done
    /// all it was given before.
    Host,
    /// Page-locked host memory. A copy to it is only submitted, as one on
    /// the card is: what a model on several cards needs, whose cards would
    /// take turns if the thread that gives them work waited for one.
    Locked,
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

    /// This home for a model on `cards` cards. Only CUDA has models on more
    /// than one.
    #[cfg(feature = "cuda")]
    pub(crate) fn over(self, cards: usize) -> Self {
        match self {
            Self::Host if cards > 1 => Self::Locked,
            home => home,
        }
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

/// `len` elements in one of the three, written over as often as a checkpoint
/// is given a new position.
pub(crate) enum Buffer<B: Backend, T: Element> {
    Host(Vec<T>),
    Locked(B::HostBuffer<T>),
    Device(B::Buffer<T>),
}

impl<B: Backend, T: Element + Default> Buffer<B, T> {
    pub(crate) fn new(stream: &B::Stream, len: usize, home: Home) -> Result<Self, B::Error> {
        Ok(match home {
            Home::Host => Self::Host(vec![T::default(); len]),
            Home::Locked => {
                // SAFETY: any bits are an `Element`, and all are written here.
                let mut host = unsafe { B::alloc_host(B::stream_device(stream), len.max(1)) }?;
                B::host_slice_mut(&mut host)?.fill(T::default());
                Self::Locked(host)
            }
            Home::Device => Self::Device(B::alloc_zeros::<T>(stream, len)?),
        })
    }

    /// Copy `len` elements of `from`, from `offset` on, to `at` here. Ordered
    /// on `stream`; [`Home::Host`]'s are there when this returns.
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
            Self::Locked(host) => B::copy_to_pinned(stream, from, offset, host, at, len),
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
            Self::Locked(host) => B::copy_from_pinned(stream, host, at, into, offset, len),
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

    /// On a queue of a tenth of a second and more, for a save that waits to
    /// be told from one that does not.
    #[cfg(feature = "cuda")]
    #[test]
    fn a_save_waits_for_the_card_only_where_it_must() {
        use llmcuda_cuda::Cuda;
        use std::time::Instant;
        const LEN: usize = 64 << 20;
        if !Cuda::available() || Cuda::device_count().unwrap_or(0) == 0 {
            println!("SKIPPED: no device");
            return;
        }
        let device = Cuda::open(0).unwrap();
        let stream = Cuda::new_stream(&device).unwrap();
        let mut a = Cuda::alloc_zeros::<u8>(&stream, LEN).unwrap();
        let mut b = Cuda::alloc_zeros::<u8>(&stream, LEN).unwrap();
        let bytes: Vec<u8> = (0..LEN).map(|i| (i % 251) as u8).collect();
        for (home, waits) in [
            (Home::Host, true),
            (Home::Locked, false),
            (Home::Device, false),
        ] {
            let mut saved = Buffer::<Cuda, u8>::new(&stream, LEN, home).unwrap();
            Cuda::copy_from_host(&stream, &bytes, &mut a, 0).unwrap();
            Cuda::synchronize(&stream).unwrap();
            let started = Instant::now();
            for _ in 0..400 {
                Cuda::copy(&stream, &a, 0, &mut b, 0, LEN).unwrap();
            }
            saved.save(&stream, 0, &b, 0, LEN).unwrap();
            let submitted = started.elapsed();
            // Written over behind the save, which has what was there before.
            Cuda::zero(&stream, &mut a).unwrap();
            Cuda::synchronize(&stream).unwrap();
            let done = started.elapsed();
            assert_eq!(
                submitted * 2 > done,
                waits,
                "{home:?}: {submitted:?} of {done:?}"
            );
            saved.restore(&stream, 0, &mut a, 0, LEN).unwrap();
            let mut back = vec![0u8; LEN];
            Cuda::copy_to_host(&stream, &a, 0, &mut back).unwrap();
            assert!(back == bytes, "{home:?} gives back what it was given");
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn host_memory_is_page_locked_for_several_cards_alone() {
        assert_eq!(Home::Host.over(1), Home::Host);
        assert_eq!(Home::Host.over(2), Home::Locked);
        assert_eq!(Home::Device.over(2), Home::Device);
    }
}
