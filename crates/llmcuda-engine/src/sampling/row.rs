//! A row of logits on the host, to be sampled or masked there.

use std::fmt;

use llmcuda_backend::Backend;

/// Room for one vocabulary row of logits in page-locked memory, made once
/// and used for every row.
///
/// Into pageable memory the driver stages a copy through a buffer of its
/// own, and returns when the processor has made the second one; into this the
/// device writes the row where the sampler reads it.
pub struct HostRow<B: Backend> {
    row: B::HostBuffer<f32>,
}

/// Why there is no row to read.
#[derive(Debug)]
pub enum HostRowError<E> {
    /// The copy, or waiting for it, failed.
    Device(E),
    /// The logits end before the row does.
    NoSuchRow {
        row: usize,
        vocab: usize,
        held: usize,
    },
}

impl<E: fmt::Display> fmt::Display for HostRowError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Device(e) => write!(f, "reading a row of logits: {e}"),
            Self::NoSuchRow { row, vocab, held } => {
                write!(f, "no row {row} of {vocab} among {held} logits")
            }
        }
    }
}

impl<E: std::error::Error + 'static> std::error::Error for HostRowError<E> {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Device(e) => Some(e),
            Self::NoSuchRow { .. } => None,
        }
    }
}

/// Where row `row` of `vocab` starts among `held` logits that have all of it.
fn start_of(row: usize, vocab: usize, held: usize) -> Option<usize> {
    let end = row.checked_add(1)?.checked_mul(vocab)?;
    (end <= held).then(|| end - vocab)
}

impl<B: Backend> HostRow<B> {
    /// Room for rows of `vocab` logits, for the streams of `device`.
    pub fn new(device: &B::Device, vocab: usize) -> Result<Self, B::Error> {
        // SAFETY: any bits are a float, and `read` alone hands the row out,
        // once a copy has filled all of it.
        let row = unsafe { B::alloc_host::<f32>(device, vocab) }?;
        Ok(Self { row })
    }

    /// Logits in a row.
    pub fn vocab(&self) -> usize {
        B::host_len(&self.row)
    }

    /// Row `row` of `logits`, which are whole rows one after another, once
    /// everything given to `stream` has run.
    pub fn read(
        &mut self,
        stream: &B::Stream,
        logits: &B::Buffer<f32>,
        row: usize,
    ) -> Result<&mut [f32], HostRowError<B::Error>> {
        let (vocab, held) = (self.vocab(), B::buffer_len(logits));
        let from = start_of(row, vocab, held);
        let from = from.ok_or(HostRowError::NoSuchRow { row, vocab, held })?;
        B::copy_to_pinned(stream, logits, from, &mut self.row, 0, vocab)
            // For the stream and not for the buffer, which puts the thread
            // to sleep: a step is over before it has woken up.
            .and_then(|()| B::synchronize(stream))
            .and_then(|()| B::host_slice_mut(&mut self.row))
            .map_err(HostRowError::Device)
    }
}

#[cfg(test)]
mod tests {
    use super::start_of;

    #[test]
    fn a_row_is_one_the_logits_hold_whole() {
        const VOCAB: usize = 1000;
        assert_eq!(start_of(0, VOCAB, 6 * VOCAB), Some(0));
        assert_eq!(start_of(5, VOCAB, 6 * VOCAB), Some(5 * VOCAB));
        assert_eq!(start_of(6, VOCAB, 6 * VOCAB), None, "past the last");
        assert_eq!(start_of(5, VOCAB, 6 * VOCAB - 1), None, "cut short");
        for row in [usize::MAX, usize::MAX / VOCAB] {
            assert_eq!(start_of(row, VOCAB, 6 * VOCAB), None, "{row}");
        }
    }
}
