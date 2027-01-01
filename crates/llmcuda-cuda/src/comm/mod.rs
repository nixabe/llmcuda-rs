//! Several cards working on one model.
//!
//! A [`Team`] is a thread a card, each with its own context and stream, and
//! runs one job on all of them at a time. In a job each [`Rank`] has a
//! [`Comm`], which is [`llmcuda_backend::Collective`]'s answer on CUDA: sums
//! over the cards for a model whose every layer is spread over them, and
//! passes to the next card for one whose layers are.
//!
//! A thread that drives two cards by itself passes messages between their
//! kernels with [`Wires`], and what one card is done with to the next with a
//! [`Link`].
//!
//! ## How ranks meet
//!
//! On their cards, and not on the host. An operation is one kernel, which
//! writes to the other ranks' mailboxes and then waits, on the device, for
//! what they write to its own (`comm.cu`). So a submission never waits for
//! another rank's, and a thread may be hundreds of launches ahead of one
//! that is late. A mailbox is memory of the card that reads it, if the
//! other can write there (`cuDeviceCanAccessPeer`: over NVLink, or PCIe
//! where the host allows it), and page-locked host memory otherwise. The
//! kernels are the same.
//!
//! ## When a rank fails
//!
//! A kernel waiting for a rank that will never send would wait for ever, and
//! its rank's thread with it. So a waiting kernel also reads a word of host
//! memory, which is set as soon as any rank's job returns an error or
//! panics; and one that has waited for [`CommConfig::patience`] gives up by
//! itself, which is what ranks that submitted different operations come to.
//!
//! ## What else can hold a rank
//!
//! A wait on the device ends once the other ranks have submitted what it
//! waits for, so nothing may keep them from submitting it. Ranks on cards of
//! their own share only the driver. Ranks that share a card, as a test may
//! have them, share its context, and a copy from the device to ordinary host
//! memory was found to block every other call on its context until it is
//! done: such a rank synchronizes its stream first, which does not, and
//! copies then.
//!
//! Loading a kernel holds them too, by whichever thread it is done: until all
//! that runs in the context has ended, a module's load and its unload block
//! every call on that, a kernel's first lookup (the driver loads it no sooner)
//! holds what is launched after it, and so does a launch that wants more
//! stack than any before. Each was found to last until the waiting kernel
//! gave up. Such ranks load and look up what they run, and run it once,
//! before they meet, and nobody beside them loads anything meanwhile.
//!
//! Cards of their own are no help where another thread of the process works on
//! one of them too: a card has one context in a process, and its default stream
//! is one queue for all who ask for it. Another thread's copy to ordinary host
//! memory was found in that queue behind a kernel that waited for the other
//! card, and held the context's lock; the thread that was to launch what the
//! kernel waited for stood at that lock, to free a buffer. So a card whose
//! kernels wait for another's is one thread's, as a worker's are, and tests that
//! have such cards take turns.

mod crew;
mod kernels;
mod link;
mod mailbox;
mod pair;
mod runs;
mod team;
mod wire;

use std::rc::Rc;
use std::sync::Arc;
use std::time::Duration;

use cudarc::driver::{CudaContext, CudaSlice, CudaStream, DevicePtr, DriverError, sys};
use llmcuda_backend::{Backend, Collective, Element};

use crate::backend::Cuda;
pub use kernels::Joint;
use kernels::{Exchange, Kernels, Links, TURNS};
pub use link::Link;
pub use mailbox::{JOINT_BLOCKS, JOINT_THREADS};
use mailbox::{Relay, Shared, Signal};
pub use pair::Pair;
pub use runs::AHEAD as RUNS_AHEAD;
use runs::Runs;
pub use team::{Cause, Rank, Team, TeamError};
pub use wire::{Message, Swaps, WireIn, WireOut, Wires};

/// Cards one team may have.
pub const MAX_RANKS: usize = 8;

/// Elements up to which an exchange goes a word at a time by default. That
/// carries eight bytes for every four, and saves the fence and the count
/// that a large exchange ends with.
const WORD_LIMIT: usize = 16 * 1024;

/// How a kernel waits for a word of another card's, `words.cuh`: ahead of
/// the source of any that does.
pub(crate) const WORDS_SRC: &str = include_str!("words.cuh");

/// Which memory ranks may meet in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CommPath {
    /// The card's own, between cards that can reach each other's, and the
    /// host's between those that cannot.
    #[default]
    Auto,
    /// The host's, whatever the cards can do.
    Host,
}

/// How the ranks of a [`Team`] are joined.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CommConfig {
    pub path: CommPath,
    /// 32-bit words one [`Collective::send_next`] may leave with the next
    /// rank before that has asked for them. Zero is a team that never
    /// passes anything on, and has no memory for it.
    pub relay_words: usize,
    /// Sends the next rank may be behind by; taken up to a power of two.
    pub relay_slots: usize,
    /// Elements one run of a sum may have ([`Comm::send_run`]). Zero is a
    /// team that does not sum so, and so is one that passes anything on.
    pub run_elements: usize,
    /// How long a kernel waits for another rank before it gives up.
    pub patience: Duration,
    /// Elements up to which an exchange goes a word at a time.
    pub word_limit: usize,
}

impl Default for CommConfig {
    fn default() -> Self {
        Self::tensor()
    }
}

impl CommConfig {
    /// For a model with every layer spread over the cards.
    pub fn tensor() -> Self {
        Self {
            path: CommPath::Auto,
            relay_words: 0,
            relay_slots: 0,
            run_elements: 0,
            patience: Duration::from_secs(120),
            word_limit: WORD_LIMIT,
        }
    }

    /// For a model with its layers spread over the cards, which passes on
    /// up to `words` 32-bit words at a time. A longer pass works, and waits
    /// for the next card to take its beginning.
    ///
    /// With `slots` passes held, a card can be that many pieces of a prompt
    /// ahead of the next one.
    pub fn layer(words: usize, slots: usize) -> Self {
        Self {
            relay_words: words,
            relay_slots: slots,
            ..Self::tensor()
        }
    }

    /// With room for sums by runs of up to `elements`.
    pub fn with_runs(self, elements: usize) -> Self {
        Self {
            run_elements: elements,
            ..self
        }
    }

    /// Elements of a run its mailboxes have room for.
    fn run(&self) -> usize {
        match self.relay_words {
            0 => self.run_elements.next_multiple_of(64),
            _ => 0,
        }
    }

    fn relay(&self) -> Relay {
        Relay::new(self.relay_words, self.relay_slots)
    }

    /// Bytes rank `rank` of `size` allocates to be joined to the others: of
    /// its card, where they can write to it, else of the host.
    pub fn mailbox_bytes(&self, rank: usize, size: usize) -> u64 {
        (0..size)
            .filter(|&from| from != rank)
            .map(|from| mailbox::mailbox_bytes(from, rank, self.relay(), self.run()) as u64)
            .sum()
    }
}

/// Why a rank could not work with the others.
#[derive(Debug)]
pub enum CommError {
    Driver(DriverError),
    /// `comm.cu` did not compile.
    Compile(String),
    /// Another rank has failed. Its error is the one to report.
    Halted,
    /// A kernel of this rank gave up waiting for another.
    Late {
        rank: usize,
        waited_for: usize,
    },
    /// The team was not made for this.
    Unsupported(String),
}

impl core::fmt::Display for CommError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Driver(e) => write!(f, "CUDA driver error: {e}"),
            Self::Compile(e) => write!(f, "the collectives' kernels did not compile: {e}"),
            Self::Halted => write!(f, "another card of the team has failed"),
            Self::Late { rank, waited_for } => write!(
                f,
                "card {rank} of the team gave up waiting for card {waited_for}"
            ),
            Self::Unsupported(e) => f.write_str(e),
        }
    }
}

impl core::error::Error for CommError {
    fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
        match self {
            Self::Driver(e) => Some(e),
            _ => None,
        }
    }
}

impl From<DriverError> for CommError {
    fn from(e: DriverError) -> Self {
        Self::Driver(e)
    }
}

/// One card's end of a [`Team`]. See [`Collective`] for what it does.
///
/// Cheap to clone, and confined to its rank's thread.
#[derive(Clone)]
pub struct Comm {
    /// `None` for a card by itself.
    joined: Option<Rc<Joined>>,
}

/// What a rank of more than one has.
struct Joined {
    rank: usize,
    size: usize,
    stream: Arc<CudaStream>,
    kernels: Kernels,
    /// `None` for a team that passes nothing on.
    relay: Option<Relay>,
    /// `None` for a team that sums nothing by runs.
    runs: Option<Runs>,
    signal: Arc<Signal>,
    /// The mailboxes this rank reads. Every other rank writes to one, so
    /// they go only once all are idle, which the team sees to.
    mailboxes: Vec<Shared>,
    turns: CudaSlice<u32>,
}

impl Comm {
    /// One card by itself, for which every operation is nothing to do.
    pub fn solo() -> Self {
        Self { joined: None }
    }

    /// Whether every other card writes straight to this one's memory.
    pub fn is_direct(&self) -> bool {
        self.joined
            .as_ref()
            .is_none_or(|j| j.mailboxes.iter().all(|m| !m.on_host()))
    }

    /// Whether the team still works, as far as is known without waiting.
    pub fn check(&self) -> Result<(), CommError> {
        let Some(joined) = &self.joined else {
            return Ok(());
        };
        if let Some(waited_for) = joined.signal.late(joined.rank) {
            return Err(CommError::Late {
                rank: joined.rank,
                waited_for,
            });
        }
        if joined.signal.is_raised() {
            return Err(CommError::Halted);
        }
        Ok(())
    }

    /// The source a kernel that sums over the cards on the way is compiled
    /// behind, `joint.cuh`; none for a card by itself.
    pub fn joint_source(&self) -> Option<String> {
        let joined = self.joined.as_ref()?;
        Some(kernels::joint_source(joined.size))
    }

    /// What such a kernel is launched with, on this card's stream. Every
    /// card launches it alike, in its place among the other exchanges.
    pub fn joint(&self) -> Result<Option<Joint>, CommError> {
        self.check()?;
        Ok(self.joined.as_ref().map(|j| j.kernels.joint()))
    }

    /// As [`Collective::all_reduce_sum`], of an even number of elements that
    /// each card rounds to binary16 first, its own as well: half as much on
    /// the way, for values that have been through binary16 already. All cards
    /// have the same bits; one by itself has nothing to do, and so rounds
    /// nothing.
    pub fn all_reduce_sum_half(
        &self,
        buffer: &mut CudaSlice<f32>,
        offset: usize,
        len: usize,
    ) -> Result<(), CommError> {
        if !len.is_multiple_of(2) {
            return Err(CommError::Unsupported(format!("a half sum of {len}")));
        }
        let (x, words) = self.words(buffer, offset, len);
        if !x.is_multiple_of(8) {
            return Err(CommError::Unsupported(format!("a half sum from {offset}")));
        }
        // SAFETY: the range is the buffer's own, borrowed exclusively, and
        // a buffer frees itself in its stream's order.
        unsafe { self.exchange(Exchange::SumHalf, x, words / 2) }
    }

    /// Submit `exchange` over `words` words at `x`.
    ///
    /// # Safety
    /// As [`Kernels::exchange`].
    unsafe fn exchange(&self, exchange: Exchange, x: u64, words: usize) -> Result<(), CommError> {
        let Some(joined) = &self.joined else {
            return Ok(());
        };
        self.check()?;
        if words > 0 {
            // SAFETY: the caller's contract, and this rank's own links.
            unsafe { joined.kernels.exchange(exchange, x, words) }?;
        }
        Ok(())
    }

    /// Submit a pass of `words` words at `x`.
    ///
    /// # Safety
    /// As [`Kernels::relay`], but for the neighbour, whose absence is
    /// nothing to do.
    unsafe fn relay(&self, sends: bool, x: u64, words: usize) -> Result<(), CommError> {
        let Some(joined) = &self.joined else {
            return Ok(());
        };
        if (sends && self.is_last()) || (!sends && self.is_first()) {
            return Ok(());
        }
        self.check()?;
        let relay = joined.relay.ok_or_else(|| {
            CommError::Unsupported("this team was not made to pass anything on".to_owned())
        })?;
        if words > 0 {
            // SAFETY: the caller's contract; the neighbour is there.
            unsafe { joined.kernels.relay(relay, sends, x, words) }?;
        }
        Ok(())
    }

    /// Where `buffer[offset..]` is, with `len` elements checked to be there,
    /// and the words they are.
    #[track_caller]
    fn words<T: Element>(&self, buffer: &CudaSlice<T>, offset: usize, len: usize) -> (u64, usize) {
        assert!(
            offset
                .checked_add(len)
                .is_some_and(|end| end <= buffer.len()),
            "{len} elements at offset {offset} of a {}-element buffer",
            buffer.len()
        );
        assert!(
            size_of::<T>().is_multiple_of(size_of::<u32>()),
            "elements of {} bytes are not whole words",
            size_of::<T>()
        );
        let Some(joined) = &self.joined else {
            return (0, 0);
        };
        let (address, _record) = buffer.device_ptr(&joined.stream);
        (
            address + (offset * size_of::<T>()) as u64,
            len * (size_of::<T>() / size_of::<u32>()),
        )
    }
}

impl Collective<Cuda> for Comm {
    type Error = CommError;

    fn rank(&self) -> usize {
        self.joined.as_ref().map_or(0, |j| j.rank)
    }

    fn size(&self) -> usize {
        self.joined.as_ref().map_or(1, |j| j.size)
    }

    fn all_reduce_sum(
        &self,
        buffer: &mut CudaSlice<f32>,
        offset: usize,
        len: usize,
    ) -> Result<(), CommError> {
        let (x, words) = self.words(buffer, offset, len);
        // SAFETY: the range is the buffer's own, borrowed exclusively, and
        // a buffer frees itself in its stream's order.
        unsafe { self.exchange(Exchange::Sum, x, words) }
    }

    fn all_gather<T: Element>(
        &self,
        buffer: &mut CudaSlice<T>,
        offset: usize,
        len: usize,
    ) -> Result<(), CommError> {
        let (x, all) = self.words(buffer, offset, len * self.size());
        let words = all / self.size();
        let each = u32::try_from(words)
            .map_err(|_| CommError::Unsupported(format!("a gather of {words} words a card")))?;
        // SAFETY: as above, of every rank's part.
        unsafe { self.exchange(Exchange::Gather { each }, x, words) }
    }

    fn broadcast<T: Element>(
        &self,
        buffer: &mut CudaSlice<T>,
        offset: usize,
        len: usize,
        root: usize,
    ) -> Result<(), CommError> {
        assert!(root < self.size(), "rank {root} of {}", self.size());
        let (x, words) = self.words(buffer, offset, len);
        // SAFETY: as above.
        unsafe { self.exchange(Exchange::Root { root: root as u32 }, x, words) }
    }

    fn send_next<T: Element>(
        &self,
        buffer: &CudaSlice<T>,
        offset: usize,
        len: usize,
    ) -> Result<(), CommError> {
        let (x, words) = self.words(buffer, offset, len);
        // SAFETY: as above; a send only reads.
        unsafe { self.relay(true, x, words) }
    }

    fn recv_prev<T: Element>(
        &self,
        buffer: &mut CudaSlice<T>,
        offset: usize,
        len: usize,
    ) -> Result<(), CommError> {
        let (x, words) = self.words(buffer, offset, len);
        // SAFETY: as above.
        unsafe { self.relay(false, x, words) }
    }
}

impl Joined {
    /// Rank `rank` of `size` on `stream`: `out` and `into` are where it
    /// writes to each other rank and where it reads what they write, which is
    /// in `mailboxes`, its own.
    fn new(
        (rank, size): (usize, usize),
        stream: &Arc<CudaStream>,
        config: &CommConfig,
        (out, into): ([u64; MAX_RANKS], [u64; MAX_RANKS]),
        signal: &Arc<Signal>,
        mailboxes: Vec<Shared>,
    ) -> Result<Self, CommError> {
        let turns = Cuda::alloc_zeros::<u32>(stream, TURNS)?;
        let links = Links {
            out,
            into,
            turns: Cuda::address(&turns, stream).raw(),
            halt: signal.halt_address(),
            late: signal.late_address(rank),
            patience: clocks(stream.context(), config.patience)?,
        };
        let kernels = Kernels::new(stream, links, rank, size, config.word_limit)?;
        let runs = (config.run() > 0).then(|| Runs::new(stream, &kernels, links, config.run()));
        let joined = Self {
            rank,
            size,
            kernels,
            runs: runs.transpose()?,
            stream: Arc::clone(stream),
            relay: (config.relay_words > 0).then_some(config.relay()),
            signal: Arc::clone(signal),
            mailboxes,
            turns,
        };
        joined.clear()?;
        Ok(joined)
    }

    /// Wait until the card has done all that the rank has given it.
    fn synchronize(&self) -> Result<(), CommError> {
        self.stream.synchronize()?;
        self.runs.as_ref().map_or(Ok(()), Runs::synchronize)
    }

    /// Empty the mailboxes this rank reads, and count from zero again. No
    /// rank may be using them.
    fn clear(&self) -> Result<(), CommError> {
        for mailbox in &self.mailboxes {
            mailbox.clear(&self.stream)?;
        }
        let (turns, _record) = self.turns.device_ptr(&self.stream);
        // SAFETY: the kernels alone write to the counts otherwise, and none
        // is running.
        unsafe {
            cudarc::driver::result::memset_d8_async(
                turns,
                0,
                self.turns.num_bytes(),
                self.stream.cu_stream(),
            )
        }?;
        self.stream.synchronize()?;
        if let Some(runs) = &self.runs {
            runs.clear();
        }
        Ok(())
    }
}

/// `wait` in clocks of a card's shader modules.
fn clocks(context: &Arc<CudaContext>, wait: Duration) -> Result<u64, DriverError> {
    let rate = sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_CLOCK_RATE;
    // The rate is in kHz.
    Ok((wait.as_secs_f64() * f64::from(context.attribute(rate)?) * 1e3) as u64)
}

/// Open the card at `ordinal` for one rank.
fn open(ordinal: usize) -> Result<(Arc<CudaContext>, Arc<CudaStream>), DriverError> {
    let device = Cuda::open(ordinal)?;
    let stream = Cuda::new_stream(&device)?;
    Ok((device, stream))
}
