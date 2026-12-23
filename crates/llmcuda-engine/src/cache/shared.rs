//! The prefixes every card shares: the radix tree that names them, and the
//! snapshots a request resumes them from.

use std::sync::Arc;

use llmcuda_cache::pool::BlockId;
use llmcuda_cache::radix::{BlockHash, PrefixBlock, RadixTree};
use parking_lot::RwLock;

use super::{Held, PrefixCache, Prompt};
use crate::cache::prefix::SharedSnapshots;
use crate::cache::snapshots::{ResumeHold, SequenceSnapshot};
use crate::serving::worker::WorkerId;

/// The shared prefix cache.
///
/// This is the project's one structural advantage over three separate
/// `llama-server` processes: a radix tree in one address space, behind an
/// `RwLock`, with no serialization format, no filenames, and no tmpfs.
/// See `docs/ARCHITECTURE.md`.
pub(crate) struct SharedPrefixes {
    tree: Arc<RadixTree>,
    snapshots: RwLock<SharedSnapshots>,
    max_nodes: usize,
    block_size: u32,
    /// Tokens between retention boundaries, the only places a recurrent
    /// state is ever taken.
    retention_interval: u32,
}

impl SharedPrefixes {
    /// An empty cache of at most `max_nodes` blocks of `block_size` tokens,
    /// resumed at multiples of `retention_interval`.
    pub(crate) fn new(block_size: u32, retention_interval: u32, max_nodes: usize) -> Self {
        Self {
            tree: Arc::new(RadixTree::new(block_size)),
            snapshots: RwLock::new(SharedSnapshots::default()),
            max_nodes,
            block_size,
            retention_interval,
        }
    }

    pub(crate) fn tree(&self) -> &Arc<RadixTree> {
        &self.tree
    }

    /// Snapshots filed here.
    pub(crate) fn snapshot_count(&self) -> usize {
        self.snapshots.read().len()
    }

    /// The last retention boundary at or before `tokens`.
    pub(crate) fn retention_floor(&self, tokens: usize) -> usize {
        match self.retention_interval as usize {
            0 => 0,
            interval => tokens / interval * interval,
        }
    }

    /// Every place a request matching `matched_blocks` of `hashes` could
    /// resume, deepest first, as `(tokens, hash of the block ending there)`.
    ///
    /// The tree marks the snapshot each publication ended on, but a snapshot
    /// keeps its attention rows longer than its recurrent state, and the
    /// deepest marked node is often one that has given its state up. Walking
    /// the boundaries back finds the deepest that has not, rather than
    /// treating one stale marker as no match at all.
    fn resume_candidates<'a>(
        &self,
        hashes: &'a [BlockHash],
        matched_blocks: usize,
    ) -> impl Iterator<Item = (u32, BlockHash)> + 'a {
        let block = self.block_size.max(1);
        let interval = self.retention_interval;
        (1..=matched_blocks.min(hashes.len()))
            .rev()
            .map(move |blocks| (blocks as u32 * block, hashes[blocks - 1]))
            .filter(move |&(tokens, _)| interval > 0 && tokens.is_multiple_of(interval))
    }

    /// Claim the deepest snapshot this prompt can resume from, holding its
    /// recurrent state so it can be neither reassigned nor released before
    /// the restore — which happens when the worker starts the request, not
    /// when it is admitted.
    ///
    /// One at the prompt's very end (`prompt_len`) supplies the first output
    /// token through its recorded `next_token`, which is only right for a
    /// request that is `greedy`, as the sequence that recorded it was: a
    /// sampled one records none. Any other request runs its last tokens.
    pub(crate) fn claim(
        &self,
        hashes: &[BlockHash],
        prompt_len: usize,
        greedy: bool,
    ) -> Option<ResumeHold> {
        let matched = self.tree.match_prefix(hashes).blocks.len();
        let mut snapshots = self.snapshots.write();
        self.resume_candidates(hashes, matched)
            .find_map(|(_, hash)| {
                // Held before it is counted as use: a snapshot without its
                // state is not a hit, and must not look recently used.
                let snapshot = snapshots.peek(hash)?;
                if snapshot.position() >= prompt_len && !(greedy && snapshot.next_token().is_some())
                {
                    return None;
                }
                let hold = ResumeHold::new(Arc::clone(snapshot))?;
                snapshots.take_for_reuse(hash);
                Some(hold)
            })
    }

    /// Drop `worker`'s least recently used snapshots until its arena has
    /// `reserve` slots free by `available`. Whether it does.
    pub(crate) fn reclaim_for(
        &self,
        worker: WorkerId,
        reserve: usize,
        available: impl FnMut() -> usize,
    ) -> bool {
        self.snapshots.write().reclaim_for(
            worker,
            reserve,
            available,
            // An entry leaving the cache is one nothing resumes from
            // again, but a later snapshot of the same sequence may keep
            // it alive for its attention rows. Its recurrent state is
            // what the next live sequence is waiting for.
            |dropped| dropped.release_state(),
        )
    }

    /// File `snapshot`, `worker`'s, under the blocks it covers, `hashes`,
    /// and drop what no longer fits the tree.
    pub(crate) fn publish(
        &self,
        hashes: &[BlockHash],
        worker: WorkerId,
        snapshot: Arc<SequenceSnapshot>,
    ) {
        let blocks = hashes.len();
        let prefix: Vec<PrefixBlock> = hashes
            .iter()
            .enumerate()
            .map(|(index, &hash)| PrefixBlock {
                hash,
                block: BlockId(index as u32),
                gdn_snapshot: (index + 1 == blocks).then_some(BlockId(0)),
            })
            .collect();
        let leaf = prefix.last().expect("non-zero snapshot has a leaf").hash;
        self.tree.insert(&prefix);
        self.snapshots.write().publish(leaf, worker, snapshot);
        let excess = self.tree.len().saturating_sub(self.max_nodes);
        if excess > 0 {
            let evicted = self.tree.evict_unreferenced_entries(excess);
            let mut snapshots = self.snapshots.write();
            for entry in evicted {
                if let Some(dropped) = snapshots.remove(entry.hash) {
                    dropped.release_state();
                }
            }
        }
    }
}

impl PrefixCache for SharedPrefixes {
    /// By the prompt's blocks. `full` does not matter: a snapshot restores
    /// into a sequence of any length.
    fn held(&self, prompt: Prompt<'_>, _full: usize) -> Held {
        let matched = self.tree.match_prefix(prompt.blocks);
        // The resume point, and not only the match. The attention match may
        // run further, but recurrent state is only resumable where a
        // snapshot still holds one, and 30 of 40 layers hold recurrent
        // state — so prefill genuinely restarts there. Scoring the longer
        // attention match would overstate the saving and route toward a
        // worker that cannot actually deliver it. See `docs/CACHE.md`.
        let snapshots = self.snapshots.read();
        let resume = self
            .resume_candidates(prompt.blocks, matched.blocks.len())
            .find(|&(tokens, hash)| {
                // Where only the blocks are given, how long the prompt is
                // is not known.
                let whole = tokens as usize == prompt.tokens.len();
                snapshots
                    .peek(hash)
                    .is_some_and(|s| s.has_state() && (!whole || s.next_token().is_some()))
            })
            .map_or(0, |(tokens, _)| tokens as usize);
        Held {
            matched: matched.matched_tokens as usize,
            resume,
        }
    }
}
