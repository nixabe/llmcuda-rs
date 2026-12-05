//! `qwen4exp`'s sparse attention read for a wide pass: the tensor-core
//! prefill kernel over the whole cached window, with a bitmap saying which
//! key blocks each query row may read.
//!
//! Past its indexer's budget a Qwen4 query reads the blocks the indexer
//! chose for it and the open block it sits in. Gathering those rows and
//! attending over the gathered run is three launches **a row**; this is one
//! launch a pass, the shape llama.cpp's `qwen4exp` graph has (a dense read
//! under a selection mask). It scans every visible key, so its cost grows
//! with the depth as dense attention's does — the keys a row does not read
//! are staged and scored and then dropped by the softmax — in exchange for
//! reading each key tile once for sixteen rows and eight heads on the tensor
//! cores.
//!
//! The kernel is [`super::attention`]'s `attn_flash_causal_mma`, compiled a
//! second time with `ATTN_QMASK` defined: the same staging, the same
//! fragment softmax, and a row's `live` predicate narrowed by its bitmap. A
//! row whose bitmap names every block before its own reads exactly what the
//! dense kernel reads, in the same order.
//!
//! CUDA only: nothing here goes through `crate::dev`.

use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaFunction, CudaSlice, CudaStream};
use llmcuda_backend::{Backend, KernelLaunch, LaunchDims, PushArg};

use super::attention::{
    ATTENTION_SRC, AttentionError, MMA_HEADS_PER_BLOCK, MMA_QUERY_TILE, MMA_SHARED_CEILING,
    mma_shared_bytes,
};
use super::qwen4::Indexer;
use crate::backend::Cuda;

const MASK_SRC: &str = r#"
extern "C" __global__ void q4_block_mask(
    const int* __restrict__ blocks,
    unsigned* __restrict__ mask,
    const int* __restrict__ first_position,
    int keep, int words, int block
) {
    int row = blockIdx.x;
    unsigned* m = mask + (long long)row * words;
    for (int w = threadIdx.x; w < words; w += blockDim.x) m[w] = 0u;
    __syncthreads();
    int position = first_position[0] + row;
    int visible = (position + 1) / block;
    int n = visible < keep ? visible : keep;
    const int* b = blocks + (long long)row * keep;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        int id = b[i];
        atomicOr(m + (id >> 5), 1u << (id & 31));
    }
}

// The union of a query tile's rows' bitmaps, a row of words a tile, behind
// the rows' own: `mask[rows + tile]`. grid: (tiles,).
extern "C" __global__ void q4_block_union(
    unsigned* __restrict__ mask, int rows, int words, int tile_rows
) {
    int tile = blockIdx.x;
    unsigned* out = mask + (long long)(rows + tile) * words;
    for (int w = threadIdx.x; w < words; w += blockDim.x) {
        unsigned u = 0u;
        for (int r = tile * tile_rows; r < (tile + 1) * tile_rows && r < rows; ++r)
            u |= mask[(long long)r * words + w];
        out[w] = u;
    }
}
"#;

/// Fewest query rows the masked kernel serves: one query tile. Narrower
/// passes gather.
pub const MIN_ROWS: usize = MMA_QUERY_TILE;

/// The masked tensor-core attention read.
pub struct MaskedAttention {
    mma: CudaFunction,
    mask: CudaFunction,
    union: CudaFunction,
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
}

impl MaskedAttention {
    /// Compile for a geometry, or `None` where the tensor-core kernel does
    /// not serve it in eight-head blocks (head_dim 256 with a multiple of
    /// eight query heads a KV head is what it was built and measured at).
    pub fn new(
        ctx: &Arc<CudaContext>,
        q_heads: usize,
        kv_heads: usize,
        head_dim: usize,
    ) -> Result<Option<Self>, AttentionError> {
        let serves = kv_heads > 0
            && q_heads.is_multiple_of(kv_heads)
            && (q_heads / kv_heads).is_multiple_of(MMA_HEADS_PER_BLOCK)
            && head_dim == 256
            && Self::shared_bytes(head_dim) <= MMA_SHARED_CEILING;
        if !serves {
            return Ok(None);
        }
        let source = format!("#define ATTN_QMASK 1\n{ATTENTION_SRC}");
        let ptx =
            Cuda::compile(ctx, &source, "attention_qmask").map_err(AttentionError::Compile)?;
        let module = Cuda::load(ctx, &ptx)?;
        let mma = Cuda::kernel(&module, "attn_flash_causal_mma")?;
        Cuda::reserve_dynamic_shared_memory(&mma, MMA_SHARED_CEILING as u32)?;
        let ptx =
            Cuda::compile(ctx, MASK_SRC, "qwen4_block_mask").map_err(AttentionError::Compile)?;
        let module = Cuda::load(ctx, &ptx)?;
        Ok(Some(Self {
            mma,
            mask: Cuda::kernel(&module, "q4_block_mask")?,
            union: Cuda::kernel(&module, "q4_block_union")?,
            q_heads,
            kv_heads,
            head_dim,
        }))
    }

    /// The staged K and V tiles, and one mask word a query row of the tile.
    const fn shared_bytes(head_dim: usize) -> usize {
        mma_shared_bytes(head_dim) + MMA_QUERY_TILE * size_of::<u32>()
    }

    /// Whether the indexer's blocks are a shape the bitmap addresses: a
    /// power-of-two block no longer than a key octet.
    pub fn serves(ix: Indexer) -> bool {
        ix.block.is_power_of_two() && ix.block <= 8
    }

    /// Words of bitmap a row needs to name any block of a sequence of
    /// `positions` positions.
    pub fn mask_words(ix: Indexer, positions: usize) -> usize {
        (positions / ix.block).div_ceil(32).max(1)
    }

    /// Words of bitmap a pass of `rows` rows needs at `words` a row
    /// ([`Self::mask_words`]): a row of them a query row, then one a query
    /// tile for the union of its rows'.
    pub fn mask_len(rows: usize, words: usize) -> usize {
        (rows + rows.div_ceil(MMA_QUERY_TILE)) * words
    }

    /// Build each row's bitmap from its selection, and each query tile's
    /// union of them.
    ///
    /// `blocks` is `[rows][keep]`, row `r` the blocks
    /// [`super::qwen4::Qwen4Kernels::index_select`] chose for the query at
    /// `first_position[0] + r`; `mask` holds [`Self::mask_len`] words.
    #[allow(clippy::too_many_arguments)]
    pub fn build_mask(
        &self,
        stream: &Arc<CudaStream>,
        ix: Indexer,
        blocks: &CudaSlice<i32>,
        mask: &mut CudaSlice<u32>,
        first_position: &CudaSlice<i32>,
        rows: usize,
        words: usize,
    ) -> Result<(), AttentionError> {
        expect_at_least("mask selection", blocks.len(), rows * ix.keep)?;
        expect_at_least("mask words", mask.len(), Self::mask_len(rows, words))?;
        expect_at_least("mask position", first_position.len(), 1)?;
        if rows == 0 {
            return Ok(());
        }
        let (keep, words_i, block) = (ix.keep as i32, words as i32, ix.block as i32);
        let cfg = LaunchDims {
            grid_dim: (rows as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut builder = Cuda::launch(stream, &self.mask);
        builder
            .arg(blocks)
            .arg(&mut *mask)
            .arg(first_position)
            .arg(&keep)
            .arg(&words_i)
            .arg(&block);
        // SAFETY: one block a row, clearing that row's `words` and setting
        // one bit a selected block. A selected block precedes the row's own,
        // which the caller sized `words` to cover (`mask_words`).
        unsafe { builder.launch(cfg) }?;
        let (rows_i, tile) = (rows as i32, MMA_QUERY_TILE as i32);
        let cfg = LaunchDims {
            grid_dim: (rows.div_ceil(MMA_QUERY_TILE) as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut builder = Cuda::launch(stream, &self.union);
        builder.arg(mask).arg(&rows_i).arg(&words_i).arg(&tile);
        // SAFETY: one block a query tile, reading its rows' words and
        // writing the tile's row behind them, inside `mask_len` as checked.
        unsafe { builder.launch(cfg) }?;
        Ok(())
    }

    /// Causal attention of `n_query` rows over the cached window, each row
    /// reading the blocks its bitmap names and its own open block.
    ///
    /// `skip` steps over the key tiles no row of a query tile reads, which
    /// changes no bit of the result ([`Self::build_mask`]'s union says
    /// which); `false` scans them, for the test that says so.
    ///
    /// As [`super::attention::AttentionKernels::forward`]: `q` and `out` are
    /// `[n_query][q_heads][head_dim]`, `k` and `v` the binary16 cache of at
    /// least `max_keys` rows, `positions[0]` the first row's position, and
    /// every row's keys already appended.
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        stream: &Arc<CudaStream>,
        ix: Indexer,
        q: &CudaSlice<f32>,
        k: &CudaSlice<u16>,
        v: &CudaSlice<u16>,
        out: &mut CudaSlice<f32>,
        mask: &CudaSlice<u32>,
        words: usize,
        n_query: usize,
        max_keys: usize,
        positions: &CudaSlice<i32>,
        skip: bool,
    ) -> Result<(), AttentionError> {
        let q_elems = n_query * self.q_heads * self.head_dim;
        let row = self.kv_heads * self.head_dim;
        expect_at_least("masked query", q.len(), q_elems)?;
        expect_at_least("masked output", out.len(), q_elems)?;
        expect_at_least("masked key", k.len(), max_keys * row)?;
        expect_at_least("masked value", v.len(), max_keys * row)?;
        expect_at_least("masked bitmap", mask.len(), Self::mask_len(n_query, words))?;
        expect_at_least("masked position", positions.len(), 1)?;
        if n_query < MIN_ROWS || !Self::serves(ix) {
            return Err(AttentionError::BufferShape {
                what: "masked query rows (at least one query tile)",
                expected: MIN_ROWS,
                actual: n_query,
            });
        }
        let cfg = LaunchDims {
            grid_dim: (
                (n_query as u32).div_ceil(MMA_QUERY_TILE as u32),
                (self.q_heads / MMA_HEADS_PER_BLOCK) as u32,
                1,
            ),
            block_dim: ((32 * MMA_HEADS_PER_BLOCK) as u32, 1, 1),
            shared_mem_bytes: Self::shared_bytes(self.head_dim) as u32,
        };
        let (q_heads, kv_heads, head_dim) = (
            self.q_heads as i32,
            self.kv_heads as i32,
            self.head_dim as i32,
        );
        let n_query_i32 = n_query as i32;
        let scale = 1.0 / (self.head_dim as f32).sqrt();
        let (words_i, shift) = (words as i32, ix.block.trailing_zeros() as i32);
        let skip_i = i32::from(skip);
        let mut builder = Cuda::launch(stream, &self.mma);
        builder
            .arg(q)
            .arg(k)
            .arg(v)
            .arg(out)
            .arg(&q_heads)
            .arg(&kv_heads)
            .arg(&head_dim)
            .arg(positions)
            .arg(&scale)
            .arg(&n_query_i32)
            .arg(mask)
            .arg(&words_i)
            .arg(&shift)
            .arg(&skip_i);
        // SAFETY: the dense kernel's launch, which this is: the grid covers
        // every query tile and head group, a partial tile's missing rows are
        // masked by `n_query`, and the deepest key read is `positions[0] +
        // n_query - 1`, below `max_keys` by the caller's promise. A row's
        // bitmap word for key octet `j` is `mask[row][j / (32 * block)]`,
        // inside the `words` the caller sized for the sequence.
        unsafe { builder.launch(cfg) }?;
        Ok(())
    }
}

fn expect_at_least(
    what: &'static str,
    actual: usize,
    expected: usize,
) -> Result<(), AttentionError> {
    if actual >= expected {
        Ok(())
    } else {
        Err(AttentionError::BufferShape {
            what,
            expected,
            actual,
        })
    }
}
