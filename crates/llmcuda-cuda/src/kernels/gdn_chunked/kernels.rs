//! The kernels and the scratch they work in.

use std::sync::Arc;

use llmcuda_backend::Backend;

use super::error::GdnChunkedError;
use crate::dev::{Cuda, CudaContext, CudaFunction, CudaSlice, CudaStream};

/// Shared memory a Turing block gets without the opt-in carve-out.
///
/// Turing has 64 KiB of shared memory per SM, of which a block may claim 48
/// KiB by default; the remaining 16 KiB needs
/// `CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES`. Staying under the
/// default keeps the launch path free of a per-function attribute call, and
/// the chunked geometry fits with room to spare (10.25 KiB at
/// `chunk_len = 64`).
pub const MAX_SHARED_BYTES: usize = 48 * 1024;

/// Tokens one `gdn_chunk_inter` block carries. Mirrors the kernel's
/// `INTER_TT`: a mismatch would size the shared staging for a different tile
/// than the kernel indexes into and read past its end.
///
/// `grid.x` is `chunk_len / INTER_TT` and every block in it reads the whole
/// `head_dim x head_dim` state slice for its head, so this is also how many
/// times per launch that slice is read.
///
/// | `INTER_TT` | tok/s |
/// | --- | ---: |
/// | 8 | 1,727.74 |
/// | **16** | **1,735.42** |
/// | 32 | 1,729.09 |
pub(super) const INTER_TT: u32 = 16;

/// Value indices one solve block owns. Mirrors the kernel's `VB`.
pub(super) const SOLVE_VB: u32 = 32;

/// Token positions the solve's output section computes side by side.
///
/// Mirrors `SOLVE_TT`. The block is `SOLVE_VB * SOLVE_TT` threads: the forward
/// substitution is sequential in `t` and runs on the first row of them, and
/// the per-token output is not, so it runs on all of them.
pub(super) const SOLVE_TT: u32 = 8;

/// Warps in a scan block. Mirrors `SCAN_WARPS`.
pub(super) const SCAN_WARPS: u32 = 4;

/// Adjacent value indices one scan warp owns. Mirrors `SCAN_COLS`.
pub(super) const SCAN_COLS: u32 = 4;

/// Tokens one prelude block convolves. Mirrors `PRELUDE_TT`.
pub(super) const PRELUDE_TT: usize = 8;

/// Head dimensions one scan lane carries, at most. Mirrors `SCAN_MAXR`.
///
/// The state is a register array indexed by constants after unrolling, so the
/// bound is compile-time and head dimensions above `32 * SCAN_MAXR` are
/// rejected rather than silently spilled to local memory.
pub(super) const SCAN_MAXR: usize = 4;

/// Value indices one state-update block owns. Mirrors `STATE_VB`.
pub(super) const STATE_VB: u32 = STATE_VLANES * STATE_VT;

/// State columns one state-update block owns. Mirrors `STATE_JB`.
pub(super) const STATE_JB: u32 = STATE_JLANES * STATE_JT;

/// Value indices and state columns one state-update *thread* owns. Mirror
/// `STATE_VT` and `STATE_JT`.
///
/// The state update is a rank-`c` outer product, so a thread that owns one
/// cell spends two memory instructions per multiply-add. A 4x4 tile reads one
/// `float4` from each operand and does sixteen. See the kernel.
const STATE_VT: u32 = 4;

const STATE_JT: u32 = 4;

/// Threads spanning the block's value band and its column band. Mirror
/// `STATE_VLANES` and `STATE_JLANES`; the block is their product.
pub(super) const STATE_VLANES: u32 = 8;

pub(super) const STATE_JLANES: u32 = 32;

pub(super) const GDN_CHUNKED_SRC: &str = concat!(
    "\n",
    include_str!("prelude.cuh"),
    include_str!("scan.cuh"),
    include_str!("chunk_gram.cuh"),
    include_str!("chunk_solve.cuh"),
);

/// Buffers reused across prefill calls.
///
/// Sized at construction from the longest sequence a chunk will ever carry, so
/// that prefill itself allocates nothing — `cudaMalloc` synchronises, and a
/// synchronising call on this path would both stall the other workers and make
/// graph capture impossible.
pub struct GdnChunkedScratch {
    /// `[max_seq_len][qk_heads][head_dim]`, `q` normalized and pre-scaled.
    pub(super) q_norm: CudaSlice<f32>,
    /// `[max_seq_len][qk_heads][head_dim]`, `k` normalized.
    pub(super) k_norm: CudaSlice<f32>,
    /// `[qk_heads][chunk_len][chunk_len]`, `k_i . k_t`.
    pub(super) kk: CudaSlice<f32>,
    /// `[qk_heads][chunk_len][chunk_len]`, `k_i . q_t`.
    pub(super) kq: CudaSlice<f32>,
    /// `[value_heads][chunk_len][head_dim]`, `S_in k_t`.
    pub(super) sik: CudaSlice<f32>,
    /// `[value_heads][chunk_len][head_dim]`, `S_in q_t`.
    pub(super) oint: CudaSlice<f32>,
    /// `[value_heads][chunk_len][head_dim]`, the solved `U'` with the
    /// chunk-end decay `r_i` already folded in.
    ///
    /// The solve holds `U'` in shared memory while it needs it and publishes
    /// it here for `gdn_chunk_state_update`, which is a separate launch
    /// because the state update is parallel over one more axis than the solve
    /// is. See the kernel.
    pub(super) uprime: CudaSlice<f32>,
    /// `[value_heads]`, `exp(gcum[c-1])` for the chunk just solved.
    pub(super) lambda_last: CudaSlice<f32>,
    /// `[max_seq_len][value_heads]`, `exp(log_decay)` for the folded scan.
    pub(super) decay: CudaSlice<f32>,
    pub(super) max_seq_len: usize,
}

impl GdnChunkedScratch {
    /// The normalized, pre-scaled `q` and the normalized `k` the last scan
    /// read, `[max_seq_len][qk_heads][head_dim]` each.
    pub fn normalized(&self) -> (&CudaSlice<f32>, &CudaSlice<f32>) {
        (&self.q_norm, &self.k_norm)
    }

    /// `exp(log_decay)` as the last folded scan read it,
    /// `[max_seq_len][value_heads]`.
    pub fn decay(&self) -> &CudaSlice<f32> {
        &self.decay
    }
}

/// Compiled chunked-parallel Gated DeltaNet kernels.
pub struct GdnChunkedKernels {
    pub(super) normalize: CudaFunction,
    pub(super) gram: CudaFunction,
    pub(super) inter: CudaFunction,
    pub(super) solve: CudaFunction,
    pub(super) state_update: CudaFunction,
    pub(super) scan: CudaFunction,
    pub(super) scan_fold: CudaFunction,
    pub(super) scan_decay: CudaFunction,
    pub(super) prelude: CudaFunction,
    /// Whether [`Self::scan_batch_raw`] launches `gdn_scan_prefill_fold`.
    pub(super) fold: bool,
    pub(super) head_dim: usize,
    pub(super) value_heads: usize,
    pub(super) qk_heads: usize,
    pub(super) chunk_len: usize,
}

impl GdnChunkedKernels {
    /// Compile for a specific head geometry and chunk length.
    ///
    /// Geometry is fixed at construction, as it is in [`super::super::gdn`], because
    /// the model fixes it — validating once means the launch path has nothing
    /// left to reject.
    pub fn new(
        ctx: &Arc<CudaContext>,
        head_dim: usize,
        value_heads: usize,
        qk_heads: usize,
        chunk_len: usize,
    ) -> Result<Self, GdnChunkedError> {
        // One thread per key index inside a warp-shuffle reduction, so the head
        // dimension must be a whole number of warps and fit in one block.
        if head_dim == 0 || !head_dim.is_multiple_of(32) || head_dim > 1024 {
            return Err(GdnChunkedError::UnsupportedHeadDim { head_dim });
        }
        if qk_heads == 0 || !value_heads.is_multiple_of(qk_heads) {
            return Err(GdnChunkedError::UnevenHeadGrouping {
                value_heads,
                qk_heads,
            });
        }
        // The Gram kernel runs one thread per source token in the chunk.
        if chunk_len == 0 || chunk_len > 1024 {
            return Err(GdnChunkedError::UnsupportedChunkLen { chunk_len });
        }
        let needed = shared_bytes_for_solve(chunk_len);
        if needed > MAX_SHARED_BYTES {
            return Err(GdnChunkedError::SharedMemoryExceeded {
                needed,
                available: MAX_SHARED_BYTES,
            });
        }

        let ptx = Cuda::compile(
            ctx,
            crate::dev::source("gdn chunked", GDN_CHUNKED_SRC),
            "gdn_chunked",
        )
        .map_err(GdnChunkedError::Compile)?;
        let module = Cuda::load(ctx, &ptx)?;
        let rust = super::super::load_rust_kernels(ctx)?;
        Ok(Self {
            normalize: Cuda::kernel(&rust, "gdn_chunk_normalize_qk")?,
            gram: Cuda::kernel(&module, "gdn_chunk_gram")?,
            inter: Cuda::kernel(&module, "gdn_chunk_inter")?,
            solve: Cuda::kernel(&module, "gdn_chunk_solve_and_apply")?,
            state_update: Cuda::kernel(&module, "gdn_chunk_state_update")?,
            scan: Cuda::kernel(&module, "gdn_scan_prefill")?,
            scan_fold: Cuda::kernel(&module, "gdn_scan_prefill_fold")?,
            scan_decay: Cuda::kernel(&rust, "gdn_scan_decay")?,
            prelude: Cuda::kernel(&module, "gdn_scan_prelude")?,
            fold: true,
            head_dim,
            value_heads,
            qk_heads,
            chunk_len,
        })
    }

    /// Choose between `gdn_scan_prefill_fold` (the default) and
    /// `gdn_scan_prefill`. They produce the same bits; the second is kept as
    /// the kernel the first is measured and tested against.
    pub fn set_scan_fold(&mut self, fold: bool) {
        self.fold = fold;
    }

    /// Whether the scan launches the folded kernel.
    pub fn scan_fold(&self) -> bool {
        self.fold
    }

    /// How many value heads share each query/key head.
    ///
    /// The *count*, not the mapping: value head `h` reads query/key head
    /// `h % qk_heads`, so the heads sharing a query/key head are `hq`,
    /// `hq + qk_heads`, … and not a contiguous run.
    pub fn heads_per_kv(&self) -> usize {
        self.value_heads / self.qk_heads
    }

    /// The `1/sqrt(head_dim)` scale folded into `q`.
    pub fn output_scale(&self) -> f32 {
        1.0 / (self.head_dim as f32).sqrt()
    }

    /// Bytes of recurrent state for one sequence at this geometry.
    pub fn state_bytes(&self) -> usize {
        self.value_heads * self.head_dim * self.head_dim * size_of::<f32>()
    }

    /// Allocate scratch for sequences of up to `max_seq_len` tokens.
    pub fn scratch(
        &self,
        stream: &Arc<CudaStream>,
        max_seq_len: usize,
    ) -> Result<GdnChunkedScratch, GdnChunkedError> {
        let qk = max_seq_len * self.qk_heads * self.head_dim;
        let gram = self.qk_heads * self.chunk_len * self.chunk_len;
        let inter = self.value_heads * self.chunk_len * self.head_dim;
        Ok(GdnChunkedScratch {
            q_norm: Cuda::alloc_zeros::<f32>(stream, qk)?,
            k_norm: Cuda::alloc_zeros::<f32>(stream, qk)?,
            kk: Cuda::alloc_zeros::<f32>(stream, gram)?,
            kq: Cuda::alloc_zeros::<f32>(stream, gram)?,
            sik: Cuda::alloc_zeros::<f32>(stream, inter)?,
            oint: Cuda::alloc_zeros::<f32>(stream, inter)?,
            uprime: Cuda::alloc_zeros::<f32>(stream, inter)?,
            lambda_last: Cuda::alloc_zeros::<f32>(stream, self.value_heads)?,
            decay: Cuda::alloc_zeros::<f32>(stream, max_seq_len * self.value_heads)?,
            max_seq_len,
        })
    }
}

/// Shared memory the fused solve kernel needs for a chunk of `c` tokens.
///
/// `U'` is `c x SOLVE_VB`, the cumulative log-decay is `c` more floats, and
/// one row of decay ratios per token lane is `SOLVE_TT * c` more. Nothing else
/// is resident: the `c x c` decay mask llama.cpp builds as a tensor is rebuilt
/// here one row at a time.
pub(super) fn shared_bytes_for_solve(c: usize) -> usize {
    (c * SOLVE_VB as usize + c + SOLVE_TT as usize * c) * size_of::<f32>()
}
