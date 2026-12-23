//! Host-side bookkeeping for the shared prefix cache.
//!
//! Two things live here: what *names* a sequence's blocks, and which
//! snapshots are held for other requests to find. Both exist to serve
//! [`crate::Engine`]'s one structural advantage over three separate
//! `llama-server` processes, and both are places where being wrong is
//! silent rather than loud.

use std::collections::HashMap;
use std::sync::Arc;

use llmcuda_cache::radix::{BlockHash, ROOT_HASH, hash_block};

use crate::cache::snapshots::SequenceSnapshot;
use crate::image::ImagePlacement;
use crate::serving::worker::WorkerId;

/// The chained block hashes naming a sequence's complete blocks, extended as
/// the sequence generates.
///
/// # The promise this type has to keep
///
/// A snapshot filed in the shared tree under a chain at position `p` is a
/// claim: *any* sequence whose own first `p / block_size` hashes match may
/// skip prefilling its first `p` tokens and resume from this recurrent state
/// instead. If the chain and the tokens ever disagree, a request resumes from
/// a prefix it was never given and answers the wrong prompt — fluently, and
/// with nothing in the output to say so.
///
/// So a chain is only ever assembled from the sequence's own tokens, in
/// order: the prompt it was admitted with, then every token the runtime
/// reported generating, appended as it was reported. There is no other way to
/// build one, which is why this type owns the hashing rather than accepting
/// hashes from a caller.
///
/// Only *complete* blocks are hashed. A partial trailing block has no stable
/// name — the same tokens hash differently once the block fills — and
/// [`llmcuda_cache::radix::RadixTree::insert`] charges every entry a full
/// `block_size` of positions, so one partial entry would misplace every
/// block after it.
///
/// # Images
///
/// Every token of an image span is the same `<|image_pad|>` id, so two
/// prompts differing only in their image *bytes* would hash identically —
/// and one request would silently resume from the other's image, the exact
/// wrong-prompt failure described above. So blocks are named over a
/// substituted stream: an image slot contributes its
/// [`ImagePlacement::lane`] — a per-slot digest of the image's content
/// hash — instead of the token id. Same content, same name (cross-request
/// prefix sharing keeps working); different content, a different name in
/// every overlapping block.
/// Cloned, cheaply, when a step installs a snapshot: the alternative is to
/// hold the chain map's lock across `install_snapshot`, which would put all
/// three workers' bookkeeping in single file behind one prefix-tree insert.
/// The three vectors are a block hash per 256 tokens, a sub-block tail, and
/// the prompt's image spans.
#[derive(Clone)]
pub(crate) struct SequenceChain {
    block_size: usize,
    hashes: Vec<BlockHash>,
    /// Tokens of the block being filled. Always fewer than `block_size`.
    pending: Vec<u32>,
    /// Where the prompt ended and generation began.
    prompt_len: usize,
    /// The prompt's image spans, sorted and validated by the engine.
    /// Generated tokens are always past `prompt_len` and never in a span.
    images: Vec<ImagePlacement>,
    /// The retention boundary where this sequence left a prefix another
    /// request had cached — see [`Self::set_junction`].
    junction: Option<usize>,
    /// Absolute index of the next token [`Self::push`] will see.
    next_index: usize,
}

impl SequenceChain {
    /// Start a chain over a request's prompt and its image placements.
    pub(crate) fn new(block_size: u32, prompt: &[i32], images: &[ImagePlacement]) -> Self {
        let block_size = block_size.max(1) as usize;
        let mut chain = Self {
            block_size,
            hashes: Vec::with_capacity(prompt.len() / block_size + 1),
            pending: Vec::with_capacity(block_size),
            prompt_len: prompt.len(),
            images: images.to_vec(),
            junction: None,
            next_index: 0,
        };
        chain.extend(prompt.iter().copied());
        chain
    }

    /// Record where this sequence's prompt stopped following a cached
    /// prefix it could not resume from.
    ///
    /// The shared tree matched this prompt's blocks further than any
    /// recurrent state survives, so the sequence prefills through tokens
    /// another request already computed. Two requests reaching the same
    /// boundary is what a fork point looks like — a system prompt, a shared
    /// document — and the third should not pay for it again, so the state
    /// this sequence retains there is held rather than yielded.
    pub(crate) fn set_junction(&mut self, position: Option<usize>) {
        self.junction = position;
    }

    pub(crate) fn junction(&self) -> Option<usize> {
        self.junction
    }

    /// Append one token, closing a block if that filled it.
    ///
    /// Image slots contribute their content lane instead of the token id —
    /// see the type docs.
    pub(crate) fn push(&mut self, token: i32) {
        let index = self.next_index;
        self.next_index += 1;
        let value = self
            .images
            .iter()
            .find(|img| index >= img.start && index < img.end())
            .map_or(token as u32, |img| img.lane(index - img.start));
        self.pending.push(value);
        if self.pending.len() == self.block_size {
            let parent = self.hashes.last().copied().unwrap_or(ROOT_HASH);
            self.hashes.push(hash_block(parent, &self.pending));
            self.pending.clear();
        }
    }

    pub(crate) fn extend(&mut self, tokens: impl Iterator<Item = i32>) {
        for token in tokens {
            self.push(token);
        }
    }

    /// The chain over every complete block so far.
    pub(crate) fn hashes(&self) -> &[BlockHash] {
        &self.hashes
    }

    /// Tokens accounted for: hashed blocks plus the block being filled.
    pub(crate) fn position(&self) -> usize {
        self.hashes.len() * self.block_size + self.pending.len()
    }

    /// The hashes naming exactly the blocks a snapshot at `position` covers,
    /// or `None` if this chain cannot name them.
    ///
    /// It cannot when the sequence has not reached that position yet, or when
    /// `position` falls inside a block rather than on its edge — a snapshot
    /// covering half a block could not be described by any chain, so it must
    /// not be shared under one.
    pub(crate) fn hashes_for(&self, position: usize) -> Option<&[BlockHash]> {
        if position == 0 || !position.is_multiple_of(self.block_size) {
            return None;
        }
        let blocks = position / self.block_size;
        (blocks <= self.hashes.len()).then(|| &self.hashes[..blocks])
    }

    /// The token the *model* produced at `position`, for checking against a
    /// snapshot's own record of what it predicted there.
    ///
    /// `None` unless two things hold. The position must be at or past the end
    /// of the prompt: a snapshot taken mid-prompt records the model's
    /// prediction for that point, which is not the prompt's next token and
    /// has no reason to equal it — comparing them would report drift on every
    /// prefill. And the position must still be inside the block being filled,
    /// since a block's tokens are dropped once it is hashed. The one caller
    /// checks a snapshot in the step that produced it, so that second
    /// condition holds whenever the first does.
    pub(crate) fn generated_token_at(&self, position: usize) -> Option<u32> {
        if position < self.prompt_len {
            return None;
        }
        let hashed = self.hashes.len() * self.block_size;
        position
            .checked_sub(hashed)
            .and_then(|offset| self.pending.get(offset).copied())
    }
}

/// Snapshots published for other requests to resume from, keyed by the hash
/// of the block they end on.
///
/// # Why this is bounded
///
/// Every entry pins at least one of its worker's pinned snapshot slots, and
/// often several: a snapshot stores only the KV of its own retention interval
/// and holds an `Arc` to its parent for everything before, so publishing a
/// deep snapshot pins the whole chain behind it.
///
/// Those are the same slots live sequences take their own snapshots from, and
/// running out is not a soft failure: the runtime answers
/// `SnapshotArenaExhausted` by setting `retention_disabled` on the live
/// sequence, permanently, so that sequence stops retaining for the rest of
/// its life. Hoarding a snapshot against a future hit therefore costs a
/// present one, and costs it silently.
///
/// So the cache yields under pressure rather than holding: before a worker
/// publishes, its least recently *used* entries are dropped until that
/// worker's arena has room to spare again. Recency counts actual reuse, not
/// insertion, because the case this project exists to serve — one system
/// prompt shared by three workers — is exactly the entry that is old and
/// still worth keeping.
///
/// Generic over what is held so the eviction policy can be tested without a
/// device: a `SequenceSnapshot` owns a lease on pinned device-adjacent
/// memory and cannot be built host-side.
pub(crate) struct SharedSnapshots<T = Arc<SequenceSnapshot>> {
    entries: HashMap<BlockHash, Held<T>>,
    clock: u64,
}

impl<T> Default for SharedSnapshots<T> {
    fn default() -> Self {
        Self {
            entries: HashMap::new(),
            clock: 0,
        }
    }
}

struct Held<T> {
    worker: WorkerId,
    value: T,
    last_used: u64,
}

impl<T: Clone> SharedSnapshots<T> {
    /// Whether a snapshot is available under this hash. Does not count as
    /// use: routing asks this about every candidate worker, and only one of
    /// them will actually resume.
    #[cfg(test)]
    pub(crate) fn contains(&self, hash: BlockHash) -> bool {
        self.entries.contains_key(&hash)
    }

    /// Take a snapshot to resume from, marking it as used.
    pub(crate) fn take_for_reuse(&mut self, hash: BlockHash) -> Option<T> {
        self.clock += 1;
        let clock = self.clock;
        let held = self.entries.get_mut(&hash)?;
        held.last_used = clock;
        Some(held.value.clone())
    }

    pub(crate) fn publish(&mut self, hash: BlockHash, worker: WorkerId, value: T) {
        self.clock += 1;
        self.entries.insert(
            hash,
            Held {
                worker,
                value,
                last_used: self.clock,
            },
        );
    }

    /// Look at an entry without counting it as use.
    pub(crate) fn peek(&self, hash: BlockHash) -> Option<&T> {
        self.entries.get(&hash).map(|held| &held.value)
    }

    pub(crate) fn remove(&mut self, hash: BlockHash) -> Option<T> {
        self.entries.remove(&hash).map(|held| held.value)
    }

    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    /// Drop `worker`'s least recently used entries until its arena reports at
    /// least `reserve` free slots, or until this cache holds nothing more of
    /// that worker's.
    ///
    /// `available` is re-read after each drop rather than predicted: an entry
    /// whose parent chain a live sequence still holds frees only its own
    /// tail, so how much a drop actually recovers is not knowable from here.
    ///
    /// `dropped` sees each entry as it leaves, before `available` is read
    /// again. Dropping the entry is not always what frees its storage — a
    /// descendant can keep a snapshot alive for the attention rows it
    /// restores through — so the caller releases what nothing will read
    /// again.
    ///
    /// Returns whether there is now room to spare.
    pub(crate) fn reclaim_for(
        &mut self,
        worker: WorkerId,
        reserve: usize,
        mut available: impl FnMut() -> usize,
        mut dropped: impl FnMut(T),
    ) -> bool {
        while available() < reserve {
            let victim = self
                .entries
                .iter()
                .filter(|(_, held)| held.worker == worker)
                .min_by_key(|(_, held)| held.last_used)
                .map(|(&hash, _)| hash);
            let Some(hash) = victim else {
                return false;
            };
            if let Some(held) = self.entries.remove(&hash) {
                dropped(held.value);
            }
        }
        true
    }
}

#[cfg(test)]
mod tests;
