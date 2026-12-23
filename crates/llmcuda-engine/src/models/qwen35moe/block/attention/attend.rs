//! Step 9 of a pass over one sequence's rows: each reads the cache up to
//! itself, by the kernels that suit how many rows there are and which of the
//! cache they read.

use std::mem::ManuallyDrop;
use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream};
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_cuda::kernels::qwen4::{Indexer, Qwen4Kernels};
use llmcuda_cuda::kernels::qwen4_attn::{MIN_ROWS, MaskedAttention};
use llmcuda_cuda::kernels::qwen4_step::BATCH_SLOTS;

use super::block::{AttentionKernelSet, GatedAttentionBlock};
use super::cache::KvCache;
use super::error::AttentionBlockError;
use super::scratch::{AttnScratch, ROW_DECODE_MAX_QUERY};
use super::sparse::{BatchRead, MaskedRead, SparseRead};
use crate::device::cuda::viewslice::subslice;

/// Row `i`'s selected cache rows, for the query at position `p`, gathered
/// into `(keys, values)`. The query is the last row of that run: this gives
/// the device scalar that says where, for a read as a decode step's.
///
/// `selection` is the rows' block lists `[rows][keep]`, their places in
/// their runs `[rows]`, and `i`.
pub(super) fn gather_row(
    stream: &Arc<CudaStream>,
    kernels: &Qwen4Kernels,
    ix: Indexer,
    selection: (&CudaSlice<i32>, &CudaSlice<i32>, usize),
    cache: &KvCache,
    p: usize,
    (keys, values): (&mut CudaSlice<u16>, &mut CudaSlice<u16>),
) -> Result<ManuallyDrop<CudaSlice<i32>>, AttentionBlockError> {
    let (blocks, last_row, i) = selection;
    // SAFETY: row `i` of `[rows][keep]` and of `[rows]`, both sized by the
    // caller for its rows.
    let chosen = unsafe { subslice(stream, blocks, i * ix.keep, ix.keep) };
    let last = unsafe { subslice(stream, last_row, i, 1) };
    for (src, dst, words) in [
        (&cache.k, keys, cache.k_row),
        (&cache.v, values, cache.v_row),
    ] {
        kernels
            .gather_rows(
                stream,
                src,
                dst,
                &chosen,
                words,
                ix.blocks_read(p),
                ix.block,
                ix.tail_start(p),
                ix.rows_read(p),
            )
            .map_err(AttentionBlockError::Sparse)?;
    }
    Ok(last)
}

impl GatedAttentionBlock {
    /// Causal GQA attention of `t` rows from `pos_offset`, `query_roped` into
    /// `pregate`. The rows' own keys and values are in `cache` already, so
    /// the window each reads is complete.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn attend(
        &self,
        k: &AttentionKernelSet,
        stream: &Arc<CudaStream>,
        sc: &mut AttnScratch,
        cache: &KvCache,
        pos_offset: usize,
        positions: &CudaSlice<i32>,
        t: usize,
        sparse: Option<SparseRead<'_>>,
    ) -> Result<(), AttentionBlockError> {
        match sparse {
            Some(SparseRead {
                indexer,
                blocks,
                masked: Some(read),
                ..
            }) if t >= MIN_ROWS
                && MaskedAttention::serves(indexer)
                && !self.exact_decode_regime =>
            {
                self.attend_masked(stream, sc, cache, positions, t, indexer, blocks, read)
            }
            Some(SparseRead {
                indexer,
                blocks,
                read: Some(read),
                ..
            }) => self.attend_selected(k, stream, sc, cache, t, indexer, blocks, read),
            Some(sparse) => self.attend_gathered(k, stream, sc, cache, pos_offset, t, sparse),
            None if t > 1
                && (self.exact_decode_regime
                    || (t <= ROW_DECODE_MAX_QUERY && k.mixer.decode_split_is_available())) =>
            {
                self.attend_by_row(k, stream, sc, cache, pos_offset, positions, t)
            }
            None => {
                // `n_keys` is the filled length; the cache buffer itself is
                // longer and the kernel reads none of the tail.
                k.mixer.forward(
                    stream,
                    &mut sc.decode[0],
                    &sc.query_roped,
                    &cache.k,
                    &cache.v,
                    &mut sc.pregate,
                    t,
                    cache.max_seq,
                    pos_offset + t,
                    positions,
                )?;
                Ok(())
            }
        }
    }

    /// One launch for the pass: every row scans the window the dense
    /// kernel scans and keeps the blocks its bitmap names.
    #[allow(clippy::too_many_arguments)]
    fn attend_masked(
        &self,
        stream: &Arc<CudaStream>,
        sc: &mut AttnScratch,
        cache: &KvCache,
        positions: &CudaSlice<i32>,
        t: usize,
        indexer: Indexer,
        blocks: &CudaSlice<i32>,
        read: MaskedRead<'_>,
    ) -> Result<(), AttentionBlockError> {
        read.kernels.build_mask(
            stream, indexer, blocks, read.mask, positions, t, read.words, read.walk,
        )?;
        read.kernels.forward(
            stream,
            indexer,
            &sc.query_roped,
            &cache.k,
            &cache.v,
            &mut sc.pregate,
            read.mask,
            read.words,
            t,
            cache.max_seq,
            positions,
            read.walk,
        )?;
        Ok(())
    }

    /// A launch for as many rows as it carries, each reading this cache
    /// through its own block list, and one for their merges.
    #[allow(clippy::too_many_arguments)]
    fn attend_selected(
        &self,
        k: &AttentionKernelSet,
        stream: &Arc<CudaStream>,
        sc: &mut AttnScratch,
        cache: &KvCache,
        t: usize,
        indexer: Indexer,
        blocks: &CudaSlice<i32>,
        read: BatchRead<'_>,
    ) -> Result<(), AttentionBlockError> {
        let q_dim = self.q_heads * self.head_dim;
        let ix = indexer;
        let geometry = self
            .batch_read_geometry(ix)
            .ok_or(AttentionBlockError::BufferShape {
                what: "attention geometry for the one-launch read",
                expected: 0,
                actual: self.head_dim,
            })?;
        let (k_at, v_at) = (
            Cuda::address(&cache.k, stream).raw(),
            Cuda::address(&cache.v, stream).raw(),
        );
        for first in (0..t).step_by(BATCH_SLOTS) {
            let n = (t - first).min(BATCH_SLOTS);
            // SAFETY: rows `first..first + n` of the `[t][q_dim]` query
            // and output, of `[t][keep]` and of `[t][3]`, which the
            // scratch sizes or the kernel's own length checks cover.
            let (q_n, mut pregate_n, blocks_n, shape_n) = unsafe {
                (
                    subslice(stream, &sc.query_roped, first * q_dim, n * q_dim),
                    subslice(stream, &sc.pregate, first * q_dim, n * q_dim),
                    subslice(stream, blocks, first * ix.keep, n * ix.keep),
                    subslice(stream, read.shape, first * 3, n * 3),
                )
            };
            let (acc, m, l) = read.partials.partials_mut();
            // SAFETY: the one cache, live and binary16, a slot a row;
            // the rows its shapes and block lists name are at or below
            // the pass's own positions, appended above.
            unsafe {
                read.kernels.read_batch_raw(
                    stream,
                    ix,
                    geometry,
                    &q_n,
                    acc,
                    m,
                    l,
                    &blocks_n,
                    &shape_n,
                    &[k_at; BATCH_SLOTS][..n],
                    &[v_at; BATCH_SLOTS][..n],
                )
            }
            .map_err(AttentionBlockError::Sparse)?;
            k.mixer.decode_combine_batch(
                stream,
                read.partials,
                &mut pregate_n,
                n,
                geometry.splits,
            )?;
        }
        Ok(())
    }

    /// A row at a time over the rows its block list names, gathered into a
    /// dense run.
    #[allow(clippy::too_many_arguments)]
    fn attend_gathered(
        &self,
        k: &AttentionKernelSet,
        stream: &Arc<CudaStream>,
        sc: &mut AttnScratch,
        cache: &KvCache,
        pos_offset: usize,
        t: usize,
        sparse: SparseRead<'_>,
    ) -> Result<(), AttentionBlockError> {
        let q_dim = self.q_heads * self.head_dim;
        let ix = sparse.indexer;
        for i in 0..t {
            let p = pos_offset + i;
            let rows = ix.rows_read(p);
            let last = gather_row(
                stream,
                sparse.kernels,
                ix,
                (sparse.blocks, sparse.last_row, i),
                cache,
                p,
                (&mut *sparse.keys, &mut *sparse.values),
            )?;
            // SAFETY (both views): row `i` of the `[t][q_dim]` query and
            // output, which the scratch sizes.
            let q_i = unsafe { subslice(stream, &sc.query_roped, i * q_dim, q_dim) };
            let mut pregate_i = unsafe { subslice(stream, &sc.pregate, i * q_dim, q_dim) };
            // The query is the last row of its own run: it attends to
            // `rows` keys, as a decode step at position `rows - 1`.
            k.mixer.forward(
                stream,
                &mut sc.decode[0],
                &q_i,
                sparse.keys,
                sparse.values,
                &mut pregate_i,
                1,
                ix.max_rows_read(),
                rows,
                &last,
            )?;
        }
        Ok(())
    }

    /// A few query rows, one at a time through the flash-decode split
    /// instead of together through a prefill tile. The prefill kernels take
    /// their parallelism from the query axis: at twelve rows the GQA-shared
    /// kernel launches `kv_heads` blocks — two, on a 72-SM card — and scans
    /// the whole window with them, measuring 433 us a layer where twelve
    /// decode launches take about 13 us each. The split shape carries its own
    /// parallelism in the key axis, which is the axis a verify pass actually
    /// has.
    ///
    /// Row `i` sits at `pos_offset + i` and attends to `pos_offset + i + 1`
    /// keys, which is the same causal bound the tiled kernels apply.
    #[allow(clippy::too_many_arguments)]
    fn attend_by_row(
        &self,
        k: &AttentionKernelSet,
        stream: &Arc<CudaStream>,
        sc: &mut AttnScratch,
        cache: &KvCache,
        pos_offset: usize,
        positions: &CudaSlice<i32>,
        t: usize,
    ) -> Result<(), AttentionBlockError> {
        let q_dim = self.q_heads * self.head_dim;
        k.mixer
            .row_positions(stream, positions, &mut sc.row_positions, t)?;
        for i in 0..t {
            let q_i = unsafe { subslice(stream, &sc.query_roped, i * q_dim, q_dim) };
            let pos_i = unsafe { subslice(stream, &sc.row_positions, i, 1) };
            let mut pregate_i = unsafe { subslice(stream, &sc.pregate, i * q_dim, q_dim) };
            k.mixer.forward(
                stream,
                &mut sc.decode[0],
                &q_i,
                &cache.k,
                &cache.v,
                &mut pregate_i,
                1,
                cache.max_seq,
                pos_offset + i + 1,
                &pos_i,
            )?;
        }
        Ok(())
    }
}
