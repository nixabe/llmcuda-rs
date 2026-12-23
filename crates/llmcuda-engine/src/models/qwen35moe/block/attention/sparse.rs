//! Reads that skip part of the cache.

use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream};
use llmcuda_cuda::kernels::attention::AttnDecodeScratch;

use super::block::{GatedAttentionBlock, expect_len};
use super::cache::KvCache;
use super::error::AttentionBlockError;
use super::prefill::RopeSource;
use super::scratch::AttnScratch;

/// What a sparse attention read needs: which blocks each query row reads,
/// and somewhere to lay their cache rows out. See
/// [`GatedAttentionBlock::forward_sparse`].
pub struct SparseRead<'a> {
    pub kernels: &'a llmcuda_cuda::kernels::qwen4::Qwen4Kernels,
    pub indexer: llmcuda_cuda::kernels::qwen4::Indexer,
    /// `[rows][keep]`: each query row's selected blocks, ascending.
    pub blocks: &'a CudaSlice<i32>,
    /// `[rows]`: each query row's place in its own gathered run, which is
    /// the rows it reads less one.
    pub last_row: &'a CudaSlice<i32>,
    /// The gathered key and value rows, each
    /// [`Indexer::max_rows_read`](llmcuda_cuda::kernels::qwen4::Indexer::max_rows_read)
    /// rows in the cache's own format.
    pub keys: &'a mut CudaSlice<u16>,
    pub values: &'a mut CudaSlice<u16>,
    /// The one-launch read a pass of at least a query tile takes instead of
    /// gathering, when the caller built it.
    pub masked: Option<MaskedRead<'a>>,
    /// The narrower pass's read, its rows a launch together in place of a
    /// gather and a read each, when the caller built it.
    pub read: Option<BatchRead<'a>>,
}

/// The masked tensor-core read's kernels and its bitmap scratch,
/// `[rows][words]`. See [`llmcuda_cuda::kernels::qwen4_attn`].
pub struct MaskedRead<'a> {
    pub kernels: &'a llmcuda_cuda::kernels::qwen4_attn::MaskedAttention,
    pub mask: &'a mut CudaSlice<u32>,
    /// Bitmap words a row.
    pub words: usize,
    /// How the keys before a query tile's open block are walked.
    pub walk: llmcuda_cuda::kernels::qwen4_attn::Walk,
}

/// A batched decode step's sparse reads: which of its sequences read
/// sparsely, and what each of those reads. See
/// [`GatedAttentionBlock::forward_batch_decode_sparse`].
pub struct SparseBatch<'a> {
    pub kernels: &'a llmcuda_cuda::kernels::qwen4::Qwen4Kernels,
    pub indexer: llmcuda_cuda::kernels::qwen4::Indexer,
    /// `[sequences]`: whether that sequence's query chooses its blocks.
    pub sparse: &'a [bool],
    /// `[sequences][keep]`: a sparse sequence's selected blocks, ascending.
    pub blocks: &'a CudaSlice<i32>,
    /// `[sequences]`: a sparse sequence's place in its gathered run.
    pub last_row: &'a CudaSlice<i32>,
    /// The gathered rows, reused by one sequence after another.
    pub keys: &'a mut CudaSlice<u16>,
    pub values: &'a mut CudaSlice<u16>,
    /// Every sequence's read in one launch, in place of a gather and a read
    /// a sequence, when the caller built it.
    pub read: Option<BatchRead<'a>>,
}

/// The one-launch read of several query rows, each over the rows of a
/// cache its block list names
/// ([`Qwen4SelectKernels::read_batch_raw`](llmcuda_cuda::kernels::qwen4_step::Qwen4SelectKernels::read_batch_raw)):
/// its kernels, what each row reads, and partials for a launch of them. The
/// rows are a batched step's sequences, each with its own cache, or the
/// rows of one sequence's narrow pass. Offer it only where
/// [`GatedAttentionBlock::batch_read_geometry`] says the block takes it.
pub struct BatchRead<'a> {
    pub kernels: &'a llmcuda_cuda::kernels::qwen4_step::Qwen4SelectKernels,
    /// `[rows][3]`: the cache rows a row's block list names, the cache row
    /// the rest of its run starts at, and the rows it reads. A row that
    /// reads densely names none and starts at zero.
    pub shape: &'a CudaSlice<i32>,
    /// `[rows a launch][splits][q_heads]` partials, for as many rows as a
    /// launch carries
    /// ([`BATCH_SLOTS`](llmcuda_cuda::kernels::qwen4_step::BATCH_SLOTS)) or
    /// the pass has.
    pub partials: &'a mut AttnDecodeScratch,
}

impl GatedAttentionBlock {
    /// The geometry [`BatchRead`]'s kernel reads at, when it is the read
    /// this block otherwise makes a row at a time: a binary16 cache in the
    /// shape the split warp read takes, at every depth a row of `ix` reads
    /// — its gathered run, or all of a sequence still short of its budget.
    pub fn batch_read_geometry(
        &self,
        ix: llmcuda_cuda::kernels::qwen4::Indexer,
    ) -> Option<llmcuda_cuda::kernels::qwen4_step::ReadGeometry> {
        use llmcuda_cuda::kernels::qwen4_step::{Qwen4SelectKernels, ReadGeometry};
        let mixer = &self.kernels.mixer;
        let splits = mixer.warp_decode_splits(ix.max_rows_read())?;
        let geometry = ReadGeometry {
            q_heads: self.q_heads,
            kv_heads: self.kv_heads,
            head_dim: self.head_dim,
            scale: mixer.scale(),
            splits,
        };
        Qwen4SelectKernels::reads(ix, geometry).then_some(geometry)
    }

    /// [`Self::forward`], with each query row reading only the cache rows
    /// `sparse` names for it instead of every earlier position (`qwen4exp`
    /// past its indexer's budget).
    ///
    /// Everything but the attention read itself is [`Self::forward`]: the
    /// pass's keys and values are appended to `cache` as there. Then each
    /// row's selected rows are gathered into a dense run and the row attends
    /// over that run alone — one gather a cache half and one decode-shaped
    /// attention launch a row, so a wide pass pays a launch a row here where
    /// the dense read is one tile.
    ///
    /// `hidden_state` may hold fewer than [`Self::tokens`] rows, as
    /// [`Self::forward`]'s may.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_sparse(
        &mut self,
        stream: &Arc<CudaStream>,
        sc: &mut AttnScratch,
        hidden_state: &CudaSlice<f32>,
        cache: &mut KvCache,
        pos_offset: usize,
        positions: &CudaSlice<i32>,
        rope: RopeSource<'_>,
        out: &mut CudaSlice<f32>,
        sparse: SparseRead<'_>,
    ) -> Result<(), AttentionBlockError> {
        let t = hidden_state.len() / self.hidden;
        if t == 0 || t > self.tokens {
            expect_len("block input", hidden_state.len(), self.tokens * self.hidden)?;
        }
        if t == self.tokens || sc.tokens != self.tokens {
            return self.forward_rows(
                stream,
                sc,
                hidden_state,
                cache,
                pos_offset,
                positions,
                rope,
                out,
                t,
                Some(sparse),
            );
        }
        let mut narrowed = sc.narrowed(stream, t);
        self.forward_rows(
            stream,
            narrowed.scratch(),
            hidden_state,
            cache,
            pos_offset,
            positions,
            rope,
            out,
            t,
            Some(sparse),
        )
    }

    /// [`Self::forward_batch_decode`] on one stream, with the sequences
    /// `sparse` marks reading only the cache rows it names for them
    /// (`qwen4exp` past its indexer's budget): their rows are gathered and
    /// attended over as [`Self::forward_sparse`] does for a row of a pass,
    /// one sequence after another through the same gathered scratch.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_batch_decode_sparse(
        &mut self,
        stream: &Arc<CudaStream>,
        sc: &mut AttnScratch,
        hidden_state: &CudaSlice<f32>,
        caches: &mut [&mut KvCache],
        pos_offsets: &[usize],
        positions: &[&CudaSlice<i32>],
        rope_positions: &[&CudaSlice<i32>],
        out: &mut CudaSlice<f32>,
        sparse: SparseBatch<'_>,
    ) -> Result<(), AttentionBlockError> {
        self.batch_decode(
            stream,
            &[],
            None,
            &[],
            sc,
            hidden_state,
            caches,
            pos_offsets,
            positions,
            rope_positions,
            out,
            Some(sparse),
        )
    }
}
