//! Prefix radix tree over token sequences, shared across workers.
//!
//! Ported design, not code, from vLLM's block-hash-chain prefix cache
//! (`vllm/v1/core/kv_cache_utils.py`'s `hash_block_tokens` /
//! `BlockHashWithGroupId`, and `vllm/v1/core/block_pool.py`'s hash-keyed
//! block table): each cached block's hash chains in its parent's hash, so
//! two blocks only compare equal if their entire prefix, not just their own
//! tokens, matches. That makes the "tree" a flat hash map keyed by chained
//! hash rather than a literal trie — matching a hash is already sufficient
//! proof of a full-prefix match, so there is no need for an explicit
//! branching structure beyond parent/child links for eviction bookkeeping.
//!
//! The one piece that is *not* upstream vLLM: AGENTS.md rule 2. Recurrent
//! (GDN) state at position `p` summarizes `[0, p)` in full and cannot be
//! sliced the way KV blocks can — a matched prefix is only reusable for the
//! GDN group at the retained snapshot boundaries it actually stored. See
//! [`RadixTree::match_prefix`] and `PrefixMatch::gdn_matched_tokens`.

use rustc_hash::{FxHashMap, FxHashSet};
use std::hash::{Hash, Hasher};

use parking_lot::RwLock;
use rustc_hash::FxHasher;

use crate::pool::BlockId;

/// Chained content hash of a block: `hash(parent_hash, tokens)`.
///
/// Because the parent hash feeds into the child hash, identical token
/// content occurring at two different points in two different sequences
/// only produces the same `BlockHash` if their entire prefix, block for
/// block, was identical too.
pub type BlockHash = u64;

/// GDN snapshot handle. A distinct alias of [`BlockId`] because it indexes
/// into the GDN group's [`crate::pool::BlockPool`], a different id space
/// from the attention group's blocks.
pub type GdnSlot = BlockId;

/// Identity and backing block of one evicted radix leaf.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EvictedPrefix {
    pub hash: BlockHash,
    pub block: BlockId,
}

/// Sentinel parent hash for the first block of any sequence.
pub const ROOT_HASH: BlockHash = 0;

/// Compute a chained block hash. `parent` is [`ROOT_HASH`] for a sequence's
/// first block, or the previous block's hash otherwise.
pub fn hash_block(parent: BlockHash, tokens: &[u32]) -> BlockHash {
    let mut hasher = FxHasher::default();
    parent.hash(&mut hasher);
    tokens.hash(&mut hasher);
    hasher.finish()
}

/// One block of a prefix being inserted into the tree.
#[derive(Debug, Clone)]
pub struct PrefixBlock {
    /// This block's chained hash (see [`hash_block`]).
    pub hash: BlockHash,
    /// The attention-group block holding this block's KV.
    pub block: BlockId,
    /// A retained GDN snapshot, if this block's end position is a retention
    /// boundary (`token_end % R == 0`). `None` for every other block.
    pub gdn_snapshot: Option<GdnSlot>,
}

#[derive(Debug)]
struct Node {
    parent: BlockHash,
    children: FxHashSet<BlockHash>,
    block: BlockId,
    token_end: u32,
    gdn_snapshot: Option<GdnSlot>,
    ref_count: u32,
    pinned: bool,
    /// Logical clock value at last release (ref_count hit zero). Used only
    /// to order LRU eviction; irrelevant while ref_count > 0.
    last_used: u64,
}

struct Inner {
    nodes: FxHashMap<BlockHash, Node>,
    /// Hashes of nodes whose parent is the implicit root, tracked
    /// separately since [`ROOT_HASH`] itself has no `Node`.
    root_children: FxHashSet<BlockHash>,
    clock: u64,
}

/// Result of a longest-prefix-match lookup.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PrefixMatch {
    /// Hash of the last matched node, if any matched. Pass this (and every
    /// hash that matched, in order) to [`RadixTree::incr_ref_chain`] /
    /// [`RadixTree::decr_ref_chain`] to protect the whole matched chain.
    pub matched_hash: Option<BlockHash>,
    /// Tokens covered by the matched attention blocks.
    pub matched_tokens: u32,
    /// Attention blocks for the matched prefix, in order.
    pub blocks: Vec<BlockId>,
    /// Reusable GDN snapshot, if any retained snapshot falls within the
    /// matched range.
    pub gdn_snapshot: Option<GdnSlot>,
    /// Hash of the node that owns `gdn_snapshot`.
    pub gdn_snapshot_hash: Option<BlockHash>,
    /// Tokens the reused GDN snapshot actually covers.
    ///
    /// This is AGENTS.md rule 2 made concrete: it is the largest retained
    /// snapshot boundary `<= matched_tokens`, not `matched_tokens` itself.
    /// A caller that reuses `gdn_snapshot` and then treats it as valid for
    /// `matched_tokens` positions instead of `gdn_matched_tokens` positions
    /// is reintroducing the bug this field exists to prevent.
    pub gdn_matched_tokens: u32,
}

/// Prefix radix tree, held in host RAM and shared across workers.
///
/// All mutation and lookup goes through a single [`parking_lot::RwLock`], so
/// concurrent workers can share one cache without duplicating prefill work
/// for a shared system prompt.
pub struct RadixTree {
    block_size: u32,
    inner: RwLock<Inner>,
}

impl RadixTree {
    pub fn new(block_size: u32) -> Self {
        Self {
            block_size,
            inner: RwLock::new(Inner {
                nodes: FxHashMap::default(),
                root_children: FxHashSet::default(),
                clock: 0,
            }),
        }
    }

    /// Insert a prefix chain with its cached blocks.
    ///
    /// `prefix` must be in sequence order, each hash chained from the
    /// previous (see [`hash_block`]). Nodes that already exist (a shared
    /// prefix with something already cached) are left untouched rather than
    /// overwritten — their ref count and pin state must survive a re-insert
    /// of the same prefix by a different worker.
    pub fn insert(&self, prefix: &[PrefixBlock]) {
        let mut inner = self.inner.write();
        let mut parent_hash = ROOT_HASH;
        let mut token_start = 0u32;

        for pb in prefix {
            let token_end = token_start + self.block_size;

            if let std::collections::hash_map::Entry::Vacant(entry) = inner.nodes.entry(pb.hash) {
                entry.insert(Node {
                    parent: parent_hash,
                    children: FxHashSet::default(),
                    block: pb.block,
                    token_end,
                    gdn_snapshot: pb.gdn_snapshot,
                    ref_count: 0,
                    pinned: false,
                    last_used: 0,
                });
                if parent_hash == ROOT_HASH {
                    inner.root_children.insert(pb.hash);
                } else if let Some(parent_node) = inner.nodes.get_mut(&parent_hash) {
                    parent_node.children.insert(pb.hash);
                }
            }

            parent_hash = pb.hash;
            token_start = token_end;
        }
    }

    /// Longest-prefix-match lookup.
    ///
    /// `hashes` is the querying sequence's own chained hashes, in order.
    /// Matching stops at the first hash absent from the tree (equivalently,
    /// the first point the two sequences' content diverged, since the chain
    /// makes a hash match imply the whole prefix up to it matched).
    pub fn match_prefix(&self, hashes: &[BlockHash]) -> PrefixMatch {
        let inner = self.inner.read();
        let mut result = PrefixMatch::default();

        for &h in hashes {
            let Some(node) = inner.nodes.get(&h) else {
                break;
            };
            result.blocks.push(node.block);
            result.matched_tokens = node.token_end;
            result.matched_hash = Some(h);
            if let Some(slot) = node.gdn_snapshot {
                result.gdn_snapshot = Some(slot);
                result.gdn_snapshot_hash = Some(h);
                result.gdn_matched_tokens = node.token_end;
            }
        }

        result
    }

    /// Increment the reference count of every node along a matched chain.
    ///
    /// Call with the full list of hashes a request is actively using (e.g.
    /// `PrefixMatch::blocks`' corresponding hashes), not just the leaf —
    /// every block in the chain must be protected from eviction while in
    /// use, not only the deepest one.
    pub fn incr_ref_chain(&self, hashes: &[BlockHash]) {
        let mut inner = self.inner.write();
        for h in hashes {
            if let Some(n) = inner.nodes.get_mut(h) {
                n.ref_count += 1;
            }
        }
    }

    /// Decrement the reference count of every node along a chain, releasing
    /// any that reach zero for LRU eviction.
    pub fn decr_ref_chain(&self, hashes: &[BlockHash]) {
        let mut inner = self.inner.write();
        inner.clock += 1;
        let clock = inner.clock;
        for h in hashes {
            if let Some(n) = inner.nodes.get_mut(h) {
                n.ref_count = n.ref_count.saturating_sub(1);
                if n.ref_count == 0 {
                    n.last_used = clock;
                }
            }
        }
    }

    /// Mark every node in a chain as pinned: exempt from eviction regardless
    /// of reference count. Intended for the system-prompt prefix, prefilled
    /// once per worker at boot.
    pub fn pin_chain(&self, hashes: &[BlockHash]) {
        let mut inner = self.inner.write();
        for h in hashes {
            if let Some(n) = inner.nodes.get_mut(h) {
                n.pinned = true;
            }
        }
    }

    /// Remove the pinned flag from every node in a chain.
    pub fn unpin_chain(&self, hashes: &[BlockHash]) {
        let mut inner = self.inner.write();
        for h in hashes {
            if let Some(n) = inner.nodes.get_mut(h) {
                n.pinned = false;
            }
        }
    }

    pub fn ref_count(&self, hash: BlockHash) -> u32 {
        self.inner
            .read()
            .nodes
            .get(&hash)
            .map_or(0, |n| n.ref_count)
    }

    pub fn contains(&self, hash: BlockHash) -> bool {
        self.inner.read().nodes.contains_key(&hash)
    }

    pub fn len(&self) -> usize {
        self.inner.read().nodes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Evict up to `max_nodes` unreferenced, unpinned leaf nodes, LRU first.
    ///
    /// Only leaves (nodes with no cached children) are ever evicted in one
    /// pass, mirroring vLLM's tail-of-chain eviction: a node with children
    /// still cached is still useful as a prefix for those children, even if
    /// nothing currently references it directly. Evicting a leaf may turn
    /// its parent into a leaf, which becomes eligible on a subsequent call.
    ///
    /// Returns the attention blocks freed, in eviction order.
    ///
    /// This does a linear scan over all nodes per evicted block, which is
    /// adequate for a maintenance operation triggered when a pool runs low,
    /// but is not the hot path (allocation/free on the block pools is; see
    /// [`crate::pool::BlockPool`]). Not benchmarked at scale.
    pub fn evict_unreferenced(&self, max_nodes: usize) -> Vec<BlockId> {
        self.evict_unreferenced_entries(max_nodes)
            .into_iter()
            .map(|entry| entry.block)
            .collect()
    }

    /// Eviction detail for owners that must release hash-keyed side data.
    pub fn evict_unreferenced_entries(&self, max_nodes: usize) -> Vec<EvictedPrefix> {
        let mut inner = self.inner.write();
        let mut evicted = Vec::new();

        while evicted.len() < max_nodes {
            let candidate = inner
                .nodes
                .iter()
                .filter(|(_, n)| n.children.is_empty() && n.ref_count == 0 && !n.pinned)
                .min_by_key(|(_, n)| n.last_used)
                .map(|(h, _)| *h);

            let Some(hash) = candidate else {
                break;
            };

            let node = inner.nodes.remove(&hash).expect("just found it");
            evicted.push(EvictedPrefix {
                hash,
                block: node.block,
            });

            if node.parent == ROOT_HASH {
                inner.root_children.remove(&hash);
            } else if let Some(parent) = inner.nodes.get_mut(&node.parent) {
                parent.children.remove(&hash);
            }
        }

        evicted
    }
}

#[cfg(test)]
mod tests;
