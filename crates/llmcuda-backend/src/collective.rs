//! Several devices working on one model.

use crate::{Backend, Element};

/// One device's end of a group of them, its *ranks*, that run the same code
/// on different parts of a model.
///
/// Every operation is submitted to the rank's stream and ordered on it like
/// any other work; none blocks the host for another rank. What the ranks of
/// a group owe each other is to submit the same exchanges in the same order,
/// with the same lengths.
///
/// A group of one is a group: its operations do nothing, so a forward that
/// is written for several devices is the forward for one.
///
/// # Panics
/// Every operation, if a range runs past the end of its buffer.
pub trait Collective<B: Backend> {
    /// Why an operation could not be submitted. What goes wrong after that,
    /// on the device, is reported by a later one.
    type Error: core::error::Error + From<B::Error> + Send + Sync + 'static;

    /// This device's place in the group, from zero.
    fn rank(&self) -> usize;

    /// Devices in the group.
    fn size(&self) -> usize;

    /// Whether this is the first rank: of a layer split, the one with the
    /// embedding.
    fn is_first(&self) -> bool {
        self.rank() == 0
    }

    /// Whether this is the last rank: of a layer split, the one with the
    /// head.
    fn is_last(&self) -> bool {
        self.rank() + 1 == self.size()
    }

    /// Replace `buffer[offset..offset + len]` on every rank by its sum over
    /// the ranks.
    ///
    /// The terms are added in the order of the ranks on each of them, so
    /// all end with the same bits.
    fn all_reduce_sum(
        &self,
        buffer: &mut B::Buffer<f32>,
        offset: usize,
        len: usize,
    ) -> Result<(), Self::Error>;

    /// Fill `buffer[offset..]` on every rank with `len` elements from each,
    /// in the order of the ranks. A rank's own are in their place already,
    /// at `offset + rank * len`.
    ///
    /// `T` is a whole number of 32-bit words long, here and below.
    fn all_gather<T: Element>(
        &self,
        buffer: &mut B::Buffer<T>,
        offset: usize,
        len: usize,
    ) -> Result<(), Self::Error>;

    /// Replace `buffer[offset..offset + len]` on every rank by what `root`
    /// has there.
    fn broadcast<T: Element>(
        &self,
        buffer: &mut B::Buffer<T>,
        offset: usize,
        len: usize,
        root: usize,
    ) -> Result<(), Self::Error>;

    /// Pass `buffer[offset..offset + len]` to the next rank. On the last
    /// rank, nothing.
    ///
    /// The stream goes on once the values have left the buffer, whether or
    /// not the next rank has asked for them, for as many sends as the group
    /// was made to hold; then it waits for the next rank to take one.
    fn send_next<T: Element>(
        &self,
        buffer: &B::Buffer<T>,
        offset: usize,
        len: usize,
    ) -> Result<(), Self::Error>;

    /// Take what the rank before sent, its oldest first and as long as it
    /// was sent. On the first rank, nothing.
    fn recv_prev<T: Element>(
        &self,
        buffer: &mut B::Buffer<T>,
        offset: usize,
        len: usize,
    ) -> Result<(), Self::Error>;
}
