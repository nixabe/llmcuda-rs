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

/// Keys a step of the tensor-core kernel reads. Mirrors `MMA_KT`.
const MMA_KEY_TILE: usize = 8;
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

// A query tile's list: the blocks before `tail` that its union names,
// ascending, behind their count. `tail` is the key tile the first row's open
// block starts in, where the kernel stops stepping and scans.
//
// grid: (tiles,). block: 256 threads, each a contiguous run of the union's
// words. shared: 256 words.
extern "C" __global__ void q4_block_list(
    unsigned* __restrict__ mask,
    const int* __restrict__ first_position,
    int rows, int words, int tile, int shift, int key_tile, int stride
) {
    extern __shared__ unsigned counts[];
    int tiles = gridDim.x;
    int t = blockIdx.x;
    const unsigned* u = mask + ((long long)rows + t) * words;
    int* out = (int*)(mask + ((long long)rows + tiles) * words + (long long)t * stride);
    long long first = (long long)first_position[0] + (long long)t * tile;
    long long tail = ((((first + 1) >> shift) << shift) / key_tile) * key_tile;
    int tail_block = (int)(tail >> shift);
    int live = (tail_block + 31) >> 5;
    int chunk = (live + (int)blockDim.x - 1) / (int)blockDim.x;
    int lo = threadIdx.x * chunk;
    int hi = lo + chunk < live ? lo + chunk : live;
    unsigned n = 0u;
    for (int w = lo; w < hi; ++w) {
        unsigned x = u[w];
        if (w == (tail_block >> 5)) x &= (1u << (tail_block & 31)) - 1u;
        n += __popc(x);
    }
    counts[threadIdx.x] = n;
    __syncthreads();
    unsigned offset = 0u;
    for (int i = 0; i < (int)threadIdx.x; ++i) offset += counts[i];
    if (threadIdx.x == blockDim.x - 1) out[0] = (int)(offset + n);
    for (int w = lo; w < hi; ++w) {
        unsigned x = u[w];
        if (w == (tail_block >> 5)) x &= (1u << (tail_block & 31)) - 1u;
        while (x) {
            out[1 + offset++] = w * 32 + __ffs((int)x) - 1;
            x &= x - 1u;
        }
    }
}

// A query tile's list for the read that gives a warp a row (`q4_attn_rows`):
// the same blocks as `q4_block_list`'s, ordered by the first row of the tile
// that reads each and then the last, and ascending among equals. That read
// takes four of them a window and a row works only the windows it reads a
// block of, so blocks the same rows chose belong together: ascending, a row
// works 54 to 58% of a deep tile's windows; in this order, 35 to 39%
// (counted at 26,624 positions on the bench's prompt).
//
// A counting sort on the 256 (first, last) pairs, made the same every run:
// a block's place is its pair's first place, plus the blocks of its pair in
// the 32nd-parts of the ascending list before its own, plus those before it
// in its own part.
//
// grid: (tiles,). block: 256 threads. shared: 768 + 4,096 words, and three
// bytes a block the list can hold (`stride - 1`, at most 65,535 blocks a
// sequence).
extern "C" __global__ void q4_block_list_rows(
    unsigned* __restrict__ mask,
    const int* __restrict__ first_position,
    int rows, int words, int tile, int shift, int stride
) {
    extern __shared__ unsigned sh[];
    unsigned* counts = sh;                                  // [256], a thread each
    unsigned* total = counts + 256;                         // [256], a pair each
    unsigned* offs = total + 256;                           // [256]
    unsigned* cnt = offs + 256;                             // [32][256] halves
    unsigned short* ids = (unsigned short*)(cnt + 4096);    // [stride - 1]
    unsigned char* keys = (unsigned char*)(ids + (stride - 1 + (stride - 1) % 2));
    int tiles = gridDim.x;
    int t = blockIdx.x;
    int tid = threadIdx.x;
    const unsigned* u = mask + ((long long)rows + t) * words;
    int* out = (int*)(mask + ((long long)rows + tiles) * words + (long long)t * stride);
    long long first = (long long)first_position[0] + (long long)t * tile;
    int tail_block = (int)((first + 1) >> shift);
    int live = (tail_block + 31) >> 5;
    int chunk = (live + 255) / 256;
    int lo = tid * chunk;
    int hi = lo + chunk < live ? lo + chunk : live;
    int nr = rows - t * tile < tile ? rows - t * tile : tile;
    for (int i = tid; i < 4096; i += 256) cnt[i] = 0u;
    unsigned n = 0u;
    for (int w = lo; w < hi; ++w) {
        unsigned x = u[w];
        if (w == (tail_block >> 5)) x &= (1u << (tail_block & 31)) - 1u;
        n += __popc(x);
    }
    counts[tid] = n;
    __syncthreads();
    unsigned offset = 0u, all = 0u;
    for (int i = 0; i < 256; ++i) {
        unsigned c = counts[i];
        if (i < tid) offset += c;
        all += c;
    }
    unsigned part = (all + 31u) / 32u;
    if (part == 0u) part = 1u;
    const unsigned* m0 = mask + (long long)t * tile * words;
    for (int w = lo; w < hi; ++w) {
        unsigned x = u[w];
        if (w == (tail_block >> 5)) x &= (1u << (tail_block & 31)) - 1u;
        if (!x) continue;
        unsigned rw[16];
        #pragma unroll
        for (int r = 0; r < 16; ++r) rw[r] = r < nr ? m0[(long long)r * words + w] : 0u;
        while (x) {
            int bit = __ffs((int)x) - 1;
            x &= x - 1u;
            unsigned from = 0u, to = 0u;
            bool seen = false;
            #pragma unroll
            for (int r = 0; r < 16; ++r) {
                if ((rw[r] >> bit) & 1u) {
                    if (!seen) { from = r; seen = true; }
                    to = r;
                }
            }
            unsigned key = from * 16u + to;
            ids[offset] = (unsigned short)(w * 32 + bit);
            keys[offset] = (unsigned char)key;
            unsigned at = (offset / part) * 256u + key;
            atomicAdd(cnt + (at >> 1), 1u << (16u * (at & 1u)));
            ++offset;
        }
    }
    __syncthreads();
    // A thread two pairs, the halves of one word: each part's count becomes
    // the count of the parts before it.
    if (tid < 128) {
        unsigned run0 = 0u, run1 = 0u;
        for (int c = 0; c < 32; ++c) {
            unsigned x = cnt[c * 128 + tid];
            cnt[c * 128 + tid] = run0 | (run1 << 16);
            run0 += x & 0xffffu;
            run1 += x >> 16;
        }
        total[2 * tid] = run0;
        total[2 * tid + 1] = run1;
    }
    __syncthreads();
    unsigned before = 0u;
    for (int i = 0; i < tid; ++i) before += total[i];
    offs[tid] = before;
    __syncthreads();
    if (tid == 0) out[0] = (int)all;
    for (unsigned a = tid; a < all; a += 256u) {
        unsigned key = keys[a];
        unsigned c = a / part;
        unsigned rank = 0u;
        for (unsigned j = c * part; j < a; ++j) rank += keys[j] == key ? 1u : 0u;
        unsigned x = cnt[c * 128u + (key >> 1)];
        unsigned base = (key & 1u) ? x >> 16 : x & 0xffffu;
        unsigned id = (unsigned)ids[a];
        unsigned from = key >> 4;
        unsigned to = key & 15u;
        unsigned rmask = (1u << from) | (1u << to);
        if (to > from + 1u) {
            unsigned w = id >> 5;
            unsigned bit = id & 31u;
            for (unsigned r = from + 1u; r < to; ++r) {
                if ((m0[(long long)r * words + w] >> bit) & 1u) rmask |= 1u << r;
            }
        }
        out[1 + offs[key] + base + rank] = (int)(id | (rmask << 16));
    }
}
"#;

/// The read that gives a warp a query row, compiled behind the tensor-core
/// kernel's source for its fragment helpers.
const ROWS_SRC: &str = include_str!("qwen4_rows.cuh");

/// Shared words of `q4_attn_rows`: two staged windows — sixteen key rows,
/// the values' 64 rows, a mask word a row, the window's four blocks and the
/// rows that read any — and a warp's probabilities. Mirrors the kernel's
/// `Q4R_*`.
const ROWS_SHARED_WORDS: usize = 2 * (16 * (256 / 2 + 4) + 64 * 33 + 16 + 4 + 4) + 16 * 8 * 12;
/// Blocks a tile's list can hold for `q4_block_list_rows`' shared memory.
const ROWS_LIST_CAP: usize = 8192;

/// How the masked read walks the keys before a query tile's open block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Walk {
    /// Every key tile.
    Scan,
    /// The key tiles some row of the query tile reads: the same bits as
    /// [`Walk::Scan`].
    Skip,
    /// The blocks some row of the query tile reads, two a step whichever
    /// key tiles they lie in: the same sums in other groups, so not the
    /// same bits. Blocks of half a key tile only ([`MaskedAttention::lists`]).
    List,
    /// A warp a query row, working only the staged blocks its row reads
    /// (`q4_attn_rows`): other sums again, so not the same bits either.
    /// [`MaskedAttention::rows`] says where.
    Rows,
}

/// Fewest query rows the masked kernel serves: one query tile. Narrower
/// passes gather.
pub const MIN_ROWS: usize = MMA_QUERY_TILE;

/// The masked tensor-core attention read.
pub struct MaskedAttention {
    mma: CudaFunction,
    rows: CudaFunction,
    mask: CudaFunction,
    union: CudaFunction,
    list: CudaFunction,
    list_rows: CudaFunction,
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
        let source = format!("#define ATTN_QMASK 1\n{ATTENTION_SRC}\n{ROWS_SRC}");
        let ptx =
            Cuda::compile(ctx, &source, "attention_qmask").map_err(AttentionError::Compile)?;
        let module = Cuda::load(ctx, &ptx)?;
        let mma = Cuda::kernel(&module, "attn_flash_causal_mma")?;
        Cuda::reserve_dynamic_shared_memory(&mma, MMA_SHARED_CEILING as u32)?;
        let rows = Cuda::kernel(&module, "q4_attn_rows")?;
        let ptx =
            Cuda::compile(ctx, MASK_SRC, "qwen4_block_mask").map_err(AttentionError::Compile)?;
        let module = Cuda::load(ctx, &ptx)?;
        Ok(Some(Self {
            mma,
            rows,
            mask: Cuda::kernel(&module, "q4_block_mask")?,
            list: Cuda::kernel(&module, "q4_block_list")?,
            list_rows: Cuda::kernel(&module, "q4_block_list_rows")?,
            // Rust (`device-kernels/src/qwen4.rs`): the union of a query
            // tile's rows' bitmaps, a row of words a tile, behind the rows'
            // own. grid: (tiles,).
            union: Cuda::kernel(&super::load_rust_kernels(ctx)?, "q4_block_union")?,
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

    /// Whether a query tile can walk a list of its blocks
    /// ([`Walk::List`]): two blocks to a key tile.
    pub fn lists(ix: Indexer) -> bool {
        Self::serves(ix) && 2 * ix.block == MMA_KEY_TILE
    }

    /// Whether a warp can take a query row ([`Walk::Rows`]): blocks of four
    /// keys, a tile's list no longer than its builder sorts, and block
    /// numbers it holds in sixteen bits.
    pub fn rows(ix: Indexer, words: usize) -> bool {
        Self::lists(ix)
            && ix.block == 4
            && Self::list_stride(ix, words) - 1 <= ROWS_LIST_CAP
            && words * 32 <= 1 << 16
    }

    /// Words of a query tile's list at `words` of bitmap a row: its count,
    /// and as many blocks as its rows can choose between them or the
    /// bitmap can name.
    pub fn list_stride(ix: Indexer, words: usize) -> usize {
        1 + (MMA_QUERY_TILE * ix.keep).min(words * 32)
    }

    /// Words a pass of `rows` rows needs at `words` of bitmap a row
    /// ([`Self::mask_words`]): a row of them a query row, then one a query
    /// tile for the union of its rows', then a list a query tile
    /// ([`Self::list_stride`]).
    pub fn mask_len(ix: Indexer, rows: usize, words: usize) -> usize {
        let tiles = rows.div_ceil(MMA_QUERY_TILE);
        (rows + tiles) * words + tiles * Self::list_stride(ix, words)
    }

    /// Build each row's bitmap from its selection, each query tile's
    /// union of them, and each query tile's list of the union's blocks, in
    /// the order `walk` reads it ([`Walk::Rows`]' own, or ascending).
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
        walk: Walk,
    ) -> Result<(), AttentionError> {
        expect_at_least("mask selection", blocks.len(), rows * ix.keep)?;
        expect_at_least("mask words", mask.len(), Self::mask_len(ix, rows, words))?;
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
        builder
            .arg(&mut *mask)
            .arg(&rows_i)
            .arg(&words_i)
            .arg(&tile);
        // SAFETY: one block a query tile, reading its rows' words and
        // writing the tile's row behind them, inside `mask_len` as checked.
        unsafe { builder.launch(cfg) }?;
        let (shift, key_tile, stride) = (
            ix.block.trailing_zeros() as i32,
            MMA_KEY_TILE as i32,
            Self::list_stride(ix, words) as i32,
        );
        if walk == Walk::Rows {
            if !Self::rows(ix, words) {
                return Err(AttentionError::BufferShape {
                    what: "a tile's list for a warp a row (blocks of four, at most 65,536)",
                    expected: ROWS_LIST_CAP,
                    actual: Self::list_stride(ix, words) - 1,
                });
            }
            let cap = Self::list_stride(ix, words) - 1;
            let cfg = LaunchDims {
                shared_mem_bytes: ((768 + 4096) * size_of::<u32>()
                    + 2 * cap.next_multiple_of(2)
                    + cap)
                    .next_multiple_of(4) as u32,
                ..cfg
            };
            let mut builder = Cuda::launch(stream, &self.list_rows);
            builder
                .arg(mask)
                .arg(first_position)
                .arg(&rows_i)
                .arg(&words_i)
                .arg(&tile)
                .arg(&shift)
                .arg(&stride);
            // SAFETY: as the ascending list below, whose blocks these are in
            // another order: a count and a block a set bit of the tile's
            // union before its first row's open block, inside `list_stride`.
            // The shared memory holds two bytes and one a block of `cap`
            // behind the counters, as the kernel lays them out.
            unsafe { builder.launch(cfg) }?;
            return Ok(());
        }
        let cfg = LaunchDims {
            shared_mem_bytes: (256 * size_of::<u32>()) as u32,
            ..cfg
        };
        let mut builder = Cuda::launch(stream, &self.list);
        builder
            .arg(mask)
            .arg(first_position)
            .arg(&rows_i)
            .arg(&words_i)
            .arg(&tile)
            .arg(&shift)
            .arg(&key_tile)
            .arg(&stride);
        // SAFETY: one block a query tile, reading the tile's union and
        // writing its list behind the unions: a count and at most a block
        // a set bit, of which the tile's rows set at most `keep` each and
        // the union holds at most `32 * words` — `list_stride`, inside
        // `mask_len` as checked.
        unsafe { builder.launch(cfg) }?;
        Ok(())
    }

    /// Causal attention of `n_query` rows over the cached window, each row
    /// reading the blocks its bitmap names and its own open block.
    ///
    /// `walk` says how the keys before a query tile's open block are
    /// walked: see [`Walk`]. [`Walk::List`] needs [`Self::lists`].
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
        walk: Walk,
    ) -> Result<(), AttentionError> {
        let q_elems = n_query * self.q_heads * self.head_dim;
        let row = self.kv_heads * self.head_dim;
        expect_at_least("masked query", q.len(), q_elems)?;
        expect_at_least("masked output", out.len(), q_elems)?;
        expect_at_least("masked key", k.len(), max_keys * row)?;
        expect_at_least("masked value", v.len(), max_keys * row)?;
        expect_at_least(
            "masked bitmap",
            mask.len(),
            Self::mask_len(ix, n_query, words),
        )?;
        expect_at_least("masked position", positions.len(), 1)?;
        if n_query < MIN_ROWS
            || !Self::serves(ix)
            || (walk == Walk::List && !Self::lists(ix))
            || (walk == Walk::Rows && !Self::rows(ix, words))
        {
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
        let stride = Self::list_stride(ix, words) as i32;
        if walk == Walk::Rows {
            let cfg = LaunchDims {
                block_dim: ((32 * MMA_QUERY_TILE) as u32, 1, 1),
                shared_mem_bytes: (ROWS_SHARED_WORDS * size_of::<u32>()) as u32,
                ..cfg
            };
            let mut builder = Cuda::launch(stream, &self.rows);
            builder
                .arg(q)
                .arg(k)
                .arg(v)
                .arg(out)
                .arg(&q_heads)
                .arg(&kv_heads)
                .arg(positions)
                .arg(&scale)
                .arg(&n_query_i32)
                .arg(mask)
                .arg(&words_i)
                .arg(&stride);
            // SAFETY: the grid covers every query tile and group of eight
            // heads, a warp a row; a row past `n_query` writes nothing. The
            // keys read are a listed block's or the tile's open blocks',
            // below `positions[0] + n_query <= max_keys` as checked in the
            // kernel against the tile's last row, and a tile's list is
            // where `build_mask` wrote it for this walk, inside `mask_len`.
            // head_dim is 256, which `new` requires and the kernel assumes.
            unsafe { builder.launch(cfg) }?;
            return Ok(());
        }
        let skip_i = match walk {
            Walk::Scan => 0i32,
            Walk::Skip => 1,
            Walk::List | Walk::Rows => 2,
        };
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
            .arg(&skip_i)
            .arg(&stride);
        // SAFETY: the dense kernel's launch, which this is: the grid covers
        // every query tile and head group, a partial tile's missing rows are
        // masked by `n_query`, and the deepest key read is `positions[0] +
        // n_query - 1`, below `max_keys` by the caller's promise. A row's
        // bitmap word for key octet `j` is `mask[row][j / (32 * block)]`,
        // inside the `words` the caller sized for the sequence, and a tile's
        // list is where `build_mask` wrote it, inside `mask_len`.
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
