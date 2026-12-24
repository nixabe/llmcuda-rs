//! A sequence's caches, on every card that has a part of the model, and
//! what is saved of them.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use cudarc::driver::{CudaSlice, CudaStream};
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_cuda::kernels::hy4::{
    self, OPEN_RING_BYTES, RowFormat, Slot, open_ring_reaches, pool_key_bytes, window_ring,
};
use llmcuda_model::{Hy4Config, KvCacheType, ModelConfig};
use parking_lot::Mutex;

use super::share::Share;
use super::{Res, err};
use crate::cache::buffer::{Buffer, Home};

/// Rows a sequence can go back without a checkpoint. A sliding layer's ring
/// keeps the window behind its last row, and this many more.
pub(super) const ROLLBACK: usize = 64;

/// Positions of a sliding layer's ring, for passes of up to `rows`.
pub(super) fn ring(rows: usize) -> usize {
    window_ring(hy4::WINDOW, rows, ROLLBACK)
}

/// Positions a sequence that never wrote past its end can go back in place,
/// where its passes are of up to `rows`: the ring's rows behind the window,
/// less those to a pool's start.
pub(super) fn rows_back(rows: usize) -> usize {
    ring(rows) - (hy4::WINDOW - 1) - (hy4::POOL - 1)
}

/// How a cache of `kv` rows is stored.
pub(super) fn row_format(kv: KvCacheType) -> Res<RowFormat> {
    match kv {
        KvCacheType::F16 => Ok(RowFormat::Half),
        KvCacheType::Q8_0 => Ok(RowFormat::Q8_0),
        #[allow(unreachable_patterns)]
        other => Err(err(format!("no cache of {other:?} rows"))),
    }
}

/// One layer's caches of one sequence on one card.
struct LayerCache {
    latent: CudaSlice<u8>,
    /// A sparse layer's pool keys, and its last positions' members.
    pools: Option<(CudaSlice<u8>, CudaSlice<u8>)>,
}

/// One card's caches of one sequence.
pub(super) struct RankCaches {
    layers: Vec<LayerCache>,
}

impl RankCaches {
    fn new(
        stream: &Arc<CudaStream>,
        hy: &Hy4Config,
        share: &Share,
        format: RowFormat,
        max_seq: usize,
        ring: usize,
    ) -> Res<Self> {
        let zeros = |bytes: usize| Cuda::alloc_zeros::<u8>(stream, bytes).map_err(err);
        let layers = share.layers.clone().map(|layer| {
            Ok(match hy.is_sliding(layer as u32) {
                true => LayerCache {
                    latent: zeros(RowFormat::Half.bytes(ring))?,
                    pools: None,
                },
                false => LayerCache {
                    latent: zeros(format.bytes(max_seq))?,
                    pools: Some((
                        zeros(pool_key_bytes(max_seq).max(16))?,
                        zeros(OPEN_RING_BYTES)?,
                    )),
                },
            })
        });
        Ok(Self {
            layers: layers.collect::<Res<_>>()?,
        })
    }

    /// Where each of the card's layers has this sequence's.
    pub fn slots<'a>(&'a self, stream: &'a Arc<CudaStream>) -> impl Iterator<Item = Slot> + 'a {
        self.layers.iter().map(|layer| {
            let latent = Cuda::address(&layer.latent, stream);
            match &layer.pools {
                None => Slot::window(latent),
                Some((pools, open)) => Slot {
                    latent,
                    pools: Cuda::address(pools, stream),
                    open: Cuda::address(open, stream),
                },
            }
        })
    }

    fn bytes(&self) -> usize {
        let of = |layer: &LayerCache| {
            let pools = layer.pools.as_ref();
            layer.latent.len() + pools.map_or(0, |(keys, open)| keys.len() + open.len())
        };
        self.layers.iter().map(of).sum()
    }
}

/// Device bytes of one sequence's caches on the card with `share`.
pub(crate) fn cache_bytes(
    config: &ModelConfig,
    hy: &Hy4Config,
    share: &Share,
    max_seq: usize,
    pass_rows: usize,
) -> Res<usize> {
    let format = row_format(config.kv_cache.k)?;
    let of = |layer: usize| match hy.is_sliding(layer as u32) {
        true => RowFormat::Half.bytes(ring(pass_rows)),
        false => format.bytes(max_seq) + pool_key_bytes(max_seq).max(16) + OPEN_RING_BYTES,
    };
    Ok(share.layers.clone().map(of).sum())
}

/// One sequence's caches and how far it has read.
///
/// The memory is the cards', each card's reached only by the thread that
/// has the card: the locks are never waited for.
pub struct HyState {
    /// Tells its caches from every other sequence's, past ones included.
    pub(super) id: u64,
    position: usize,
    /// The furthest any pass has written since the last restore.
    written: usize,
    max_seq: usize,
    ring: usize,
    pub(super) ranks: Vec<Mutex<RankCaches>>,
}

impl HyState {
    /// Caches for `max_seq` positions, on each of `cards`.
    pub(super) fn new(
        cards: &[(Arc<CudaStream>, Share)],
        config: &ModelConfig,
        hy: &Hy4Config,
        max_seq: usize,
        pass_rows: usize,
    ) -> Res<Self> {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        let format = row_format(config.kv_cache.k)?;
        let max_seq = max_seq.max(1).next_multiple_of(hy4::POOL);
        let ring = ring(pass_rows);
        let ranks = cards.iter().map(|(stream, share)| {
            RankCaches::new(stream, hy, share, format, max_seq, ring).map(Mutex::new)
        });
        Ok(Self {
            id: NEXT.fetch_add(1, Ordering::Relaxed),
            position: 0,
            written: 0,
            max_seq,
            ring,
            ranks: ranks.collect::<Res<_>>()?,
        })
    }

    /// Positions consumed.
    pub fn position(&self) -> usize {
        self.position
    }

    /// The most positions this sequence holds.
    pub fn max_seq(&self) -> usize {
        self.max_seq
    }

    /// Device bytes of the caches, over every card.
    pub fn bytes(&self) -> usize {
        self.ranks.iter().map(|rank| rank.lock().bytes()).sum()
    }

    /// `rows` positions read.
    pub(super) fn advance(&mut self, rows: usize) {
        self.position += rows;
        self.written = self.written.max(self.position);
    }

    /// Claim the first `position` tokens are cached without computing them:
    /// the caches hold whatever they held. What a pass costs at a depth
    /// hardly depends on what the caches hold, so a benchmark can measure a
    /// step half a million positions deep without reading up to it. Never
    /// for serving. `false`, and nothing changed, past [`Self::max_seq`].
    pub fn assume_position(&mut self, position: usize) -> bool {
        if position > self.max_seq {
            return false;
        }
        self.position = position;
        self.written = position;
        true
    }

    /// Go back to `position`, or to the pool boundary before it, with no
    /// checkpoint: possible while every ring still holds what a pass from
    /// there reads. `false`, and nothing changed, where it is not.
    pub fn rewind_in_place(&mut self, position: usize) -> bool {
        let whole = position / hy4::POOL * hy4::POOL;
        let window = hy4::WINDOW - 1;
        let to = match open_ring_reaches(position, self.written) {
            true => position,
            false => whole,
        };
        if position > self.position || self.written - to > self.ring - window {
            return false;
        }
        self.position = to;
        // The rings still hold the rows past it, and a later pass from here
        // writes over them: what was written stays the furthest.
        true
    }
}

/// What resuming a sequence at a position needs: each sliding layer's last
/// window of cache rows. Allocated once and written over each time it is
/// given a new position, which is a whole number of pools.
pub struct HyCheckpoint {
    position: usize,
    ranks: Vec<Mutex<Buffer<Cuda, u8>>>,
}

/// Bytes of one card's part of a checkpoint.
pub(crate) fn checkpoint_bytes(hy: &Hy4Config, share: &Share) -> usize {
    let sliding = share.layers.clone().filter(|&l| hy.is_sliding(l as u32));
    sliding.count() * RowFormat::Half.bytes(hy4::WINDOW)
}

impl HyCheckpoint {
    pub(super) fn new(cards: &[(Arc<CudaStream>, Share)], hy: &Hy4Config, home: Home) -> Res<Self> {
        let ranks = cards.iter().map(|(stream, share)| {
            Buffer::new(stream, checkpoint_bytes(hy, share), home).map(Mutex::new)
        });
        Ok(Self {
            position: 0,
            ranks: ranks.collect::<Result<_, _>>().map_err(err)?,
        })
    }

    /// The position this resumes at.
    pub fn position(&self) -> usize {
        self.position
    }
}

/// The runs of a ring that hold the window of positions before `at`:
/// `(first, count)`, one or two where they wrap.
fn window_runs(at: usize, ring: usize) -> [(usize, usize); 2] {
    let count = hy4::WINDOW.min(at);
    let first = (at - count) % ring;
    let straight = count.min(ring - first);
    [(first, straight), (0, count - straight)]
}

/// Which way a checkpoint is copied.
enum Way {
    Save,
    Restore,
}

impl HyState {
    fn copy(
        &self,
        cards: &[(Arc<CudaStream>, Share)],
        checkpoint: &HyCheckpoint,
        position: usize,
        way: &Way,
    ) -> Res<()> {
        let row = RowFormat::Half.bytes(hy4::POOL) / hy4::POOL;
        for ((stream, _), (caches, saved)) in
            cards.iter().zip(self.ranks.iter().zip(&checkpoint.ranks))
        {
            let (mut caches, mut saved) = (caches.lock(), saved.lock());
            let sliding = caches.layers.iter_mut().filter(|l| l.pools.is_none());
            for (i, layer) in sliding.enumerate() {
                let mut at = i * hy4::WINDOW * row;
                for (first, count) in window_runs(position, self.ring) {
                    let (from, bytes) = (first * row, count * row);
                    if bytes == 0 {
                        continue;
                    }
                    match way {
                        Way::Save => saved.save(stream, at, &layer.latent, from, bytes),
                        Way::Restore => saved.restore(stream, at, &mut layer.latent, from, bytes),
                    }
                    .map_err(err)?;
                    at += bytes;
                }
            }
        }
        Ok(())
    }

    /// Copy what resuming at this state's position needs into `into`.
    pub(super) fn save(
        &self,
        cards: &[(Arc<CudaStream>, Share)],
        into: &mut HyCheckpoint,
    ) -> Res<()> {
        if !self.position.is_multiple_of(hy4::POOL) {
            return Err(err("a checkpoint inside a pool"));
        }
        self.copy(cards, into, self.position, &Way::Save)?;
        into.position = self.position;
        Ok(())
    }

    /// Go back to the position `to` was saved at, from this state or one
    /// that held the same tokens up to there. The caches that grow keep
    /// every row before it; the rings get their window back.
    pub(super) fn restore(
        &mut self,
        cards: &[(Arc<CudaStream>, Share)],
        to: &HyCheckpoint,
    ) -> Res<()> {
        if to.position > self.max_seq {
            return Err(err(format!(
                "a checkpoint at {} for a sequence of {}",
                to.position, self.max_seq
            )));
        }
        self.copy(cards, to, to.position, &Way::Restore)?;
        self.position = to.position;
        self.written = to.position;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_window_in_a_ring_is_one_run_or_two() {
        let ring = ring(2048);
        assert!(ring.is_multiple_of(hy4::POOL));
        assert_eq!(window_runs(100, ring), [(0, 100), (0, 0)]);
        assert_eq!(window_runs(512, ring), [(0, 512), (0, 0)]);
        assert_eq!(window_runs(ring, ring), [(ring - 512, 512), (0, 0)]);
        assert_eq!(window_runs(ring + 100, ring), [(ring - 412, 412), (0, 100)]);
    }
}
