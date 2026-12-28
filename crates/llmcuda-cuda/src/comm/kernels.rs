//! Launching `comm.cu`.

use std::sync::Arc;

use cudarc::driver::{
    CudaFunction, CudaStream, DeviceRepr, DriverError, LaunchConfig, PushKernelArg,
};
use llmcuda_backend::Backend;

use super::mailbox::{
    COUNT_STRIDE, JOINT_AT, JOINT_BLOCKS, JOINT_SLOT, JOINT_THREADS, LANE_COUNTS_AT, LANE_SLOT,
    LANE_WORDS, LANES, LANES_AT, RELAY_AT, RELAY_COUNTS_AT, Relay, TAKEN_AT, THREADS, WORD_SLOT,
    WORDS_AT, WORDS_EACH,
};
use super::{CommError, MAX_RANKS};
use crate::backend::Cuda;

/// Counts of exchanges done, a word a block, for each kind of launch.
pub(super) const TURNS: usize = TURNS_JOINT + JOINT_BLOCKS;
const TURNS_JOINT: usize = 4 * LANES;

/// The fewest words worth a block of their own in a launch by lanes.
const LEAST_LANE: usize = 1024;

/// `comm.cu`'s `Links`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(super) struct Links {
    pub(super) out: [u64; MAX_RANKS],
    pub(super) into: [u64; MAX_RANKS],
    pub(super) turns: u64,
    pub(super) halt: u64,
    pub(super) late: u64,
    pub(super) patience: u64,
}

// SAFETY: `repr(C)`, eight-byte fields alone, as the kernels declare it.
unsafe impl DeviceRepr for Links {}

/// What an exchange makes of the ranks' elements.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Exchange {
    Sum,
    /// Of floats, two of them a word on the way.
    SumHalf,
    /// Each rank's part, one `each` words after the other.
    Gather {
        each: u32,
    },
    /// One rank's, for all.
    Root {
        root: u32,
    },
}

/// The kernels of an exchange: a word at a time, and by lanes.
struct Pair {
    words: CudaFunction,
    lanes: CudaFunction,
}

/// The kernels, and what a rank gives every launch of them.
pub(super) struct Kernels {
    stream: Arc<CudaStream>,
    links: Links,
    me: u32,
    /// Elements up to which an exchange goes a word at a time.
    word_limit: usize,
    sum: Pair,
    sum_half: CudaFunction,
    gather: Pair,
    root: Pair,
    send: CudaFunction,
    recv: CudaFunction,
    /// For [`super::runs::Runs`].
    pub(super) take_run: CudaFunction,
    pub(super) take_rows: CudaFunction,
}

/// What another kernel is given to sum on the way: `joint.cuh`'s `Joint`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Joint {
    links: Links,
    me: u32,
}

// SAFETY: `repr(C)` of fields the kernels declare alike; the bytes behind
// `me` are read by nobody.
unsafe impl DeviceRepr for Joint {}

/// `#define`s of sizes.
fn defined(sizes: &[(&str, usize)]) -> String {
    let line = |(name, value): &(&str, usize)| format!("#define {name} {value}\n");
    sizes.iter().map(line).collect()
}

/// What a kernel that sums over `ranks` ranks on the way has compiled ahead
/// of it.
pub(super) fn joint_source(ranks: usize) -> String {
    let sizes = [
        ("RANKS", ranks),
        ("MAX_RANKS", MAX_RANKS),
        ("JOINT_THREADS", JOINT_THREADS),
        ("JOINT_SLOT", JOINT_SLOT),
        ("JOINT_AT", JOINT_AT),
        ("TURNS_JOINT", TURNS_JOINT),
    ];
    let sources = [
        super::WORDS_SRC,
        include_str!("links.cuh"),
        include_str!("joint.cuh"),
    ];
    defined(&sizes) + &sources.concat()
}

/// The sizes `comm.cu` is compiled with.
fn source(ranks: usize) -> String {
    let sizes = [
        ("RANKS", ranks),
        ("MAX_RANKS", MAX_RANKS),
        ("LANES", LANES),
        ("THREADS", THREADS),
        ("WORDS_EACH", WORDS_EACH),
        ("WORD_SLOT", WORD_SLOT),
        ("LANE_WORDS", LANE_WORDS),
        ("COUNT_STRIDE", COUNT_STRIDE),
        ("WORDS_AT", WORDS_AT),
        ("LANE_COUNTS_AT", LANE_COUNTS_AT),
        ("RELAY_COUNTS_AT", RELAY_COUNTS_AT),
        ("TAKEN_AT", TAKEN_AT),
        ("LANES_AT", LANES_AT),
        ("RELAY_AT", RELAY_AT),
        ("TURNS_WORDS", 0),
        ("TURNS_LANES", LANES),
        ("TURNS_SEND", 2 * LANES),
        ("TURNS_RECV", 3 * LANES),
    ];
    defined(&sizes) + super::WORDS_SRC + include_str!("links.cuh") + include_str!("comm.cu")
}

pub(super) fn grid(blocks: usize) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (blocks as u32, 1, 1),
        block_dim: (THREADS as u32, 1, 1),
        shared_mem_bytes: 0,
    }
}

/// How many blocks share `words`, and the words of each but the last.
pub(super) fn share(words: usize, most: usize) -> (usize, u32) {
    let per = words
        .div_ceil(LANES)
        .max(LEAST_LANE)
        .next_multiple_of(32)
        .min(most);
    (words.div_ceil(per), per as u32)
}

impl Kernels {
    /// The kernels for rank `rank` of `ranks`, to launch on `stream` with
    /// the rank's own `links`.
    pub(super) fn new(
        stream: &Arc<CudaStream>,
        links: Links,
        rank: usize,
        ranks: usize,
        word_limit: usize,
    ) -> Result<Self, CommError> {
        let context = stream.context();
        let image = Cuda::compile(context, &source(ranks), "comm").map_err(CommError::Compile)?;
        let module = Cuda::load(context, &image)?;
        let entry = |name: &str| Cuda::kernel(&module, name);
        let pair = |what: &str| -> Result<Pair, DriverError> {
            Ok(Pair {
                words: entry(&format!("comm_words_{what}"))?,
                lanes: entry(&format!("comm_lanes_{what}"))?,
            })
        };
        Ok(Self {
            stream: Arc::clone(stream),
            links,
            me: rank as u32,
            word_limit: word_limit.min(WORD_SLOT),
            sum: pair("sum")?,
            sum_half: entry("comm_lanes_sum_half")?,
            gather: pair("gather")?,
            root: pair("root")?,
            send: entry("comm_send")?,
            recv: entry("comm_recv")?,
            take_run: entry("comm_take_run")?,
            take_rows: entry("comm_take_rows")?,
        })
    }

    /// What a kernel that sums on the way is launched with.
    pub(super) fn joint(&self) -> Joint {
        Joint {
            links: self.links,
            me: self.me,
        }
    }

    /// Submit an exchange of `words` words at `x`: of twice as many floats if
    /// it is [`Exchange::SumHalf`], which goes by lanes however small it is.
    ///
    /// # Safety
    /// `x` is good for what `exchange` reads and writes, on the stream's
    /// device, until the stream has run it. The links' mailboxes are live.
    pub(super) unsafe fn exchange(
        &self,
        exchange: Exchange,
        x: u64,
        words: usize,
    ) -> Result<(), DriverError> {
        let (stream, me) = (&self.stream, &self.me);
        let (by_word, by_lane, each, root) = match exchange {
            Exchange::Sum => (Some(&self.sum.words), &self.sum.lanes, 0, 0),
            Exchange::SumHalf => (None, &self.sum_half, 0, 0),
            Exchange::Gather { each } => (Some(&self.gather.words), &self.gather.lanes, each, 0),
            Exchange::Root { root } => (Some(&self.root.words), &self.root.lanes, 0, root),
        };
        if let Some(kernel) = by_word
            && words <= self.word_limit
        {
            let blocks = words.div_ceil(THREADS * WORDS_EACH);
            let n = words as u32;
            let mut launch = stream.launch_builder(kernel);
            launch.arg(&x).arg(&n).arg(&each).arg(&root).arg(me);
            // SAFETY: the arguments are `comm_words_*`'s, and the caller's
            // contract covers the pointers.
            unsafe { launch.arg(&self.links).launch(grid(blocks)) }?;
            return Ok(());
        }
        for done in (0..words).step_by(LANE_SLOT) {
            let left = (words - done).min(LANE_SLOT);
            let (blocks, per) = share(left, LANE_WORDS);
            let bytes = match exchange {
                Exchange::SumHalf => 2 * size_of::<f32>(),
                _ => size_of::<u32>(),
            };
            let (x, n) = (x + (done * bytes) as u64, left as u32);
            let mut launch = stream.launch_builder(by_lane);
            launch.arg(&x).arg(&n).arg(&each).arg(&per);
            // SAFETY: as above, of `comm_lanes_*`.
            unsafe {
                launch
                    .arg(&root)
                    .arg(me)
                    .arg(&self.links)
                    .launch(grid(blocks))
            }?;
        }
        Ok(())
    }

    /// Submit a pass of `words` words at `x` to the next rank, or from the
    /// one before.
    ///
    /// # Safety
    /// As [`Self::exchange`]; `relay` is what the mailboxes were made for,
    /// and the rank has the neighbour.
    pub(super) unsafe fn relay(
        &self,
        relay: Relay,
        sends: bool,
        x: u64,
        words: usize,
    ) -> Result<(), DriverError> {
        let (stream, me) = (&self.stream, &self.me);
        let kernel = if sends { &self.send } else { &self.recv };
        let (room, slots) = (relay.room as u32, relay.slots as u32);
        for done in (0..words).step_by(relay.capacity()) {
            let left = (words - done).min(relay.capacity());
            let (blocks, per) = share(left, relay.room);
            let (x, n) = (x + (done * size_of::<u32>()) as u64, left as u32);
            let mut launch = stream.launch_builder(kernel);
            launch.arg(&x).arg(&n).arg(&per).arg(&room);
            // SAFETY: the arguments are `comm_send`'s and `comm_recv`'s, and
            // the caller's contract covers the pointers.
            unsafe {
                launch
                    .arg(&slots)
                    .arg(me)
                    .arg(&self.links)
                    .launch(grid(blocks))
            }?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocks_share_every_word_and_never_exceed_the_lanes() {
        for most in [LANE_WORDS, 32, 224, 1024] {
            for words in [1, 31, 1024, 1025, 3072, 65_537, LANES * most] {
                let words = words.min(LANES * most);
                let (blocks, per) = share(words, most);
                assert!((1..=LANES).contains(&blocks), "{words} of {most}: {blocks}");
                assert!(per as usize <= most && per % 32 == 0);
                assert!(blocks * per as usize >= words && (blocks - 1) * (per as usize) < words);
            }
        }
    }
}
