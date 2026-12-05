//! Gated DeltaNet, prefill forms, on the device.
//!
//! Two entry points over one set of kernels:
//!
//! - [`GdnChunkedKernels::scan`] — a sequential token-by-token scan with the
//!   whole state row in registers, no shared memory and no `__syncthreads`.
//!   **This is what a forward pass runs.** Turing has no fp32 tensor cores, so
//!   the chunked form's extra arithmetic buys nothing here; llama.cpp reaches
//!   the same conclusion and ships only a scan.
//! - [`GdnChunkedKernels::prefill`] — the chunked-parallel form below.
//!   Retained and gated against the same references, because it is the form
//!   that pays once a matmul shape can reach tensor cores, and because it
//!   cross-checks the scan from a different direction.
//!
//! The reference is `llmcuda_kernels::gdn::chunked::chunked_forward`, whose
//! module doc carries the full derivation.
//!
//! # The chunked recurrence, and the frame it must be solved in
//!
//! Within one chunk of `C` tokens, with `S_in` the state carried in,
//! `g_t = sum_{i<=t} log_decay_i`, `lambda_t = exp(g_t)`, unit-norm keys:
//!
//! ```text
//! W[t]      = beta_t * (v_t / lambda_t  -  S_in k_t)
//! (I + A) U = W,   A[t][i] = beta_t (k_i . k_t) for i < t, 0 otherwise
//! o_t       = lambda_t * (S_in q_t + sum_{i<=t} u_i (k_i . q_t))
//! S_out     = lambda_{C-1} * (S_in + sum_i u_i k_i^T)
//! ```
//!
//! **That statement is unusable in fp32 on this model.** `1/lambda_t` is
//! unbounded: Qwen3.6's per-token log-decays reach -91.58 (block 0, head 9),
//! so `lambda_1` is already subnormal and `v_1 / lambda_1` overflows fp32 at
//! `|v| > 5.75e-2` against a measured `max|v_1|` of 6.95. Run as written,
//! block 0's chunked prefill was 38912/38912 `NaN`.
//!
//! The fix is a change of unknown, not a clamp. Substitute `u'_t = lambda_t
//! u_t` and multiply row `t` through by `lambda_t`:
//!
//! ```text
//! u'_t + beta_t sum_{i<t} (k_i . k_t) (lambda_t/lambda_i) u'_i
//!                                 = beta_t * (v_t - lambda_t * (S_in k_t))
//! o_t   = lambda_t * (S_in q_t) + sum_{i<=t} (lambda_t/lambda_i) u'_i (k_i . q_t)
//! S_out = lambda_{C-1} * S_in + sum_i (lambda_{C-1}/lambda_i) u'_i k_i^T
//! ```
//!
//! Every surviving factor is `exp` of a sum of actual per-token log-decays
//! over a sub-range of the chunk, so **no division by a decay remains
//! anywhere**. For this model every `log_decay <= 0` structurally, so every
//! factor is in `(0, 1]` and `expf` cannot overflow. The remaining failure
//! mode is underflow to `+0`, which is the correct limit. The kernel keeps
//! `g_t` in shared memory and never materialises `1/lambda_t`.
//!
//! llama.cpp's `build_delta_net_chunking` does the same and never divides. Its
//! comment quotes the PyTorch reference's `clamp(..., max=50.0)`; its own
//! graph does not emit that clamp, and it could not bind here — a clamp at +50
//! only fires on a positive exponent. None is added: one would change the
//! answer silently on exactly the inputs it fired for.
//!
//! # The triangular solve: forward substitution, not explicit inversion
//!
//! The one place this kernel deliberately does not transcribe the reference,
//! which forms `M^-1 = (I + A)^-1` and multiplies. In exact arithmetic the two
//! agree; in fp32 they do not, and two arguments point the same way.
//!
//! **Arithmetic.** Inverting costs `C^3/6` ~= 44k multiply-adds per head per
//! chunk plus a 524k-op product. Forward substitution costs
//! `C^2 head_dim / 2` = 262k and no inversion — 2.2x less work.
//!
//! **Numerics.** Substitution is backward stable for triangular systems
//! (Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd ed.,
//! Thm. 8.5). Inverting then multiplying is not, and it materialises
//! intermediates the substitution never forms: row `t` of the inverse of a
//! unit lower-triangular matrix can grow like `2^(t-1)`, ~9.2e18 at `C = 64`,
//! far past what an fp32 significand carries into the following product
//! without annihilating the small entries of `W`. Whether that growth is
//! *realised* is data-dependent — here keys are L2-normalized so
//! `|A[t][i]| <= beta_t < 1` and the observed off-diagonals are ~0.04. That is
//! the point: substitution does not depend on that staying true, and explicit
//! inversion does.
//!
//! # Shape and launches
//!
//! State `S` is `head_dim x head_dim` fp32 per value head, laid out `S[v][k]`
//! with the key index contiguous; 32 value heads share 16 query/key heads by
//! **modulo** (`qk_head = v_head % qk_heads` — see [`super::gdn`] for the
//! measurement that settles it); `head_dim` 128, `chunk_len` 64.
//!
//! Chunks are sequentially dependent through `S`, so the host loops over them
//! and each chunk runs four launches, after a whole-sequence normalization
//! pass that has no cross-token dependency:
//!
//! 1. `gdn_chunk_gram` — the Gram matrices `k_i . k_t` and `k_i . q_t`. Both
//!    depend only on the query/key head, so the two value heads sharing one
//!    read them once. `beta_t`, which is per value head, folds in later.
//! 2. `gdn_chunk_inter` — `S_in k_t` and `S_in q_t`, before the state is
//!    overwritten.
//! 3. `gdn_chunk_solve_and_apply` — substitution and per-token output fused,
//!    because both consume `U` while it is in shared memory.
//! 4. `gdn_chunk_state_update` — the chunk-end state, a separate launch
//!    because it is parallel over one more axis than the solve.

use crate::dev::{Cuda, CudaContext, CudaFunction, CudaSlice, CudaStream, DriverError};
use llmcuda_backend::{Backend, KernelLaunch, LaunchDims, PushArg};
use std::sync::Arc;

/// The epsilon inside the L2 normalization — added to the sum of squares,
/// as flash-linear-attention's `l2norm` has it.
///
/// The same `1e-6` as [`super::gdn::L2_EPS`] and as
/// `llmcuda_kernels::gdn::recurrent::recurrent_forward`. Duplicated as a
/// re-export rather than a second literal so the two forms cannot drift.
pub use super::gdn::L2_EPS;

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
const INTER_TT: u32 = 16;

/// Value indices one solve block owns. Mirrors the kernel's `VB`.
const SOLVE_VB: u32 = 32;

/// Token positions the solve's output section computes side by side.
///
/// Mirrors `SOLVE_TT`. The block is `SOLVE_VB * SOLVE_TT` threads: the forward
/// substitution is sequential in `t` and runs on the first row of them, and
/// the per-token output is not, so it runs on all of them.
const SOLVE_TT: u32 = 8;
/// Warps in a scan block. Mirrors `SCAN_WARPS`.
const SCAN_WARPS: u32 = 4;
/// Adjacent value indices one scan warp owns. Mirrors `SCAN_COLS`.
const SCAN_COLS: u32 = 4;

/// Tokens one prelude block convolves. Mirrors `PRELUDE_TT`.
const PRELUDE_TT: usize = 8;

/// Head dimensions one scan lane carries, at most. Mirrors `SCAN_MAXR`.
///
/// The state is a register array indexed by constants after unrolling, so the
/// bound is compile-time and head dimensions above `32 * SCAN_MAXR` are
/// rejected rather than silently spilled to local memory.
const SCAN_MAXR: usize = 4;

/// Value indices one state-update block owns. Mirrors `STATE_VB`.
const STATE_VB: u32 = STATE_VLANES * STATE_VT;
/// State columns one state-update block owns. Mirrors `STATE_JB`.
const STATE_JB: u32 = STATE_JLANES * STATE_JT;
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
const STATE_VLANES: u32 = 8;
const STATE_JLANES: u32 = 32;

const GDN_CHUNKED_SRC: &str = concat!(
    "\n",
    include_str!("prelude.cuh"),
    include_str!("scan.cuh"),
    include_str!("chunk_gram.cuh"),
    include_str!("chunk_solve.cuh"),
);

/// Something went wrong compiling or launching a chunked GDN kernel.
#[derive(Debug)]
pub enum GdnChunkedError {
    /// NVRTC rejected the source, or the module failed to load.
    Compile(String),
    /// The driver failed.
    Driver(DriverError),
    /// A head dimension the kernel cannot service.
    UnsupportedHeadDim { head_dim: usize },
    /// Value heads are not a whole multiple of query/key heads.
    UnevenHeadGrouping { value_heads: usize, qk_heads: usize },
    /// A chunk length the kernel cannot service.
    UnsupportedChunkLen { chunk_len: usize },
    /// `U` plus the cumulative decay do not fit in a block's shared memory.
    SharedMemoryExceeded { needed: usize, available: usize },
    /// The sequence is longer than the scratch buffers were sized for.
    SequenceTooLong { seq_len: usize, capacity: usize },
}

impl std::fmt::Display for GdnChunkedError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Compile(m) => write!(f, "kernel compilation failed: {m}"),
            Self::Driver(e) => write!(f, "CUDA driver error: {e}"),
            Self::UnsupportedHeadDim { head_dim } => write!(
                f,
                "head_dim {head_dim} must be a positive multiple of 32 and at most 1024",
            ),
            Self::UnevenHeadGrouping {
                value_heads,
                qk_heads,
            } => write!(
                f,
                "{value_heads} value heads do not divide evenly among {qk_heads} query/key heads",
            ),
            Self::UnsupportedChunkLen { chunk_len } => write!(
                f,
                "chunk_len {chunk_len} must be non-zero and at most 1024 (it is the block width \
                 of the Gram kernel)",
            ),
            Self::SharedMemoryExceeded { needed, available } => write!(
                f,
                "the chunk needs {needed} bytes of shared memory per block, {available} available",
            ),
            Self::SequenceTooLong { seq_len, capacity } => write!(
                f,
                "sequence of {seq_len} tokens exceeds the scratch capacity of {capacity}",
            ),
        }
    }
}

impl std::error::Error for GdnChunkedError {}

impl From<DriverError> for GdnChunkedError {
    fn from(e: DriverError) -> Self {
        Self::Driver(e)
    }
}

/// Buffers reused across prefill calls.
///
/// Sized at construction from the longest sequence a chunk will ever carry, so
/// that prefill itself allocates nothing — `cudaMalloc` synchronises, and a
/// synchronising call on this path would both stall the other workers and make
/// graph capture impossible.
pub struct GdnChunkedScratch {
    /// `[max_seq_len][qk_heads][head_dim]`, `q` normalized and pre-scaled.
    q_norm: CudaSlice<f32>,
    /// `[max_seq_len][qk_heads][head_dim]`, `k` normalized.
    k_norm: CudaSlice<f32>,
    /// `[qk_heads][chunk_len][chunk_len]`, `k_i . k_t`.
    kk: CudaSlice<f32>,
    /// `[qk_heads][chunk_len][chunk_len]`, `k_i . q_t`.
    kq: CudaSlice<f32>,
    /// `[value_heads][chunk_len][head_dim]`, `S_in k_t`.
    sik: CudaSlice<f32>,
    /// `[value_heads][chunk_len][head_dim]`, `S_in q_t`.
    oint: CudaSlice<f32>,
    /// `[value_heads][chunk_len][head_dim]`, the solved `U'` with the
    /// chunk-end decay `r_i` already folded in.
    ///
    /// The solve holds `U'` in shared memory while it needs it and publishes
    /// it here for `gdn_chunk_state_update`, which is a separate launch
    /// because the state update is parallel over one more axis than the solve
    /// is. See the kernel.
    uprime: CudaSlice<f32>,
    /// `[value_heads]`, `exp(gcum[c-1])` for the chunk just solved.
    lambda_last: CudaSlice<f32>,
    /// `[max_seq_len][value_heads]`, `exp(log_decay)` for the folded scan.
    decay: CudaSlice<f32>,
    max_seq_len: usize,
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
    normalize: CudaFunction,
    gram: CudaFunction,
    inter: CudaFunction,
    solve: CudaFunction,
    state_update: CudaFunction,
    scan: CudaFunction,
    scan_fold: CudaFunction,
    scan_decay: CudaFunction,
    prelude: CudaFunction,
    /// Whether [`Self::scan_batch_raw`] launches `gdn_scan_prefill_fold`.
    fold: bool,
    head_dim: usize,
    value_heads: usize,
    qk_heads: usize,
    chunk_len: usize,
}

impl GdnChunkedKernels {
    /// Compile for a specific head geometry and chunk length.
    ///
    /// Geometry is fixed at construction, as it is in [`super::gdn`], because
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
        let rust = super::load_rust_kernels(ctx)?;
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

    /// L2-normalize the whole sequence's queries and keys into the scratch.
    ///
    /// Shared by [`Self::prefill`] and [`Self::scan`]; the query is also
    /// pre-scaled by `1/sqrt(head_dim)` here, which is why neither mixer
    /// applies an output scale of its own.
    fn normalize_sequence(
        &self,
        stream: &Arc<CudaStream>,
        scratch: &mut GdnChunkedScratch,
        q: &CudaSlice<f32>,
        k: &CudaSlice<f32>,
        seq_len: usize,
    ) -> Result<(), GdnChunkedError> {
        // One float per warp, which is all `block_reduce_sum` stores.
        let reduce_shared = (self.head_dim.div_ceil(32) * size_of::<f32>()) as u32;
        let norm_cfg = LaunchDims {
            grid_dim: ((seq_len * self.qk_heads) as u32, 1, 1),
            block_dim: (self.head_dim as u32, 1, 1),
            shared_mem_bytes: reduce_shared,
        };
        let head_dim = self.head_dim as i32;
        let eps = L2_EPS;
        let scale = self.output_scale();
        let mut builder = Cuda::launch(stream, &self.normalize);
        builder
            .arg(q)
            .arg(k)
            .arg(&mut scratch.q_norm)
            .arg(&mut scratch.k_norm)
            .arg(&head_dim)
            .arg(&eps)
            .arg(&scale);
        // SAFETY: one block per (token, qk head) pair and one thread per head
        // element, over inputs and outputs of `seq_len * qk_heads * head_dim`.
        // Shared memory covers one float per warp, all the reduction writes.
        unsafe { builder.launch(norm_cfg) }?;
        Ok(())
    }

    /// Run the sequential scan over one sequence, advancing `state`.
    ///
    /// [`Self::scan_batch_raw`] at a batch of one — same kernel, so a
    /// sequence scans identically alone and in a batch.
    #[allow(clippy::too_many_arguments)]
    pub fn scan(
        &self,
        stream: &Arc<CudaStream>,
        scratch: &mut GdnChunkedScratch,
        state: &mut CudaSlice<f32>,
        q: &CudaSlice<f32>,
        k: &CudaSlice<f32>,
        v: &CudaSlice<f32>,
        log_decay: &CudaSlice<f32>,
        beta: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        seq_len: usize,
    ) -> Result<(), GdnChunkedError> {
        let ptr = Cuda::address(state, stream).raw();
        // SAFETY: `ptr` is `state`'s own base address, held mutably for the
        // duration of this call; the batch of one touches nothing else.
        unsafe {
            self.scan_batch_raw(
                stream,
                scratch,
                &[ptr],
                q,
                k,
                v,
                log_decay,
                beta,
                out,
                seq_len,
            )
        }
    }

    /// Run `states.len()` sequences' scans in one launch, one grid.z slice
    /// each, advancing every state.
    ///
    /// The scan is a whole-chunk sequential walk at 1,024 resident warps —
    /// 44% of the card — and the sequences' walks share no data, so one
    /// launch runs them concurrently. `q`/`k`/`v`, the gates and `out`
    /// are the flattened sequence-major batch buffers
    /// (`[n][seq_len][...]`); the per-sequence states ride in as
    /// `STEP_MAX_BATCH`-style scalar pointer slots.
    ///
    /// # Safety
    ///
    /// Each entry of `states` must be the base address of a live
    /// `[value_heads][head_dim][head_dim]` f32 state allocation, exclusively
    /// held by the caller for this call, all distinct.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn scan_batch_raw(
        &self,
        stream: &Arc<CudaStream>,
        scratch: &mut GdnChunkedScratch,
        states: &[u64],
        q: &CudaSlice<f32>,
        k: &CudaSlice<f32>,
        v: &CudaSlice<f32>,
        log_decay: &CudaSlice<f32>,
        beta: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        seq_len: usize,
    ) -> Result<(), GdnChunkedError> {
        const MAX_BATCH: usize = 8;
        let n = states.len();
        assert!(
            (1..=MAX_BATCH).contains(&n),
            "scan batch of {n} outside 1..={MAX_BATCH}"
        );
        let total = n * seq_len;
        if total > scratch.max_seq_len {
            return Err(GdnChunkedError::SequenceTooLong {
                seq_len: total,
                capacity: scratch.max_seq_len,
            });
        }
        if seq_len == 0 {
            return Ok(());
        }
        if self.head_dim > 32 * SCAN_MAXR {
            return Err(GdnChunkedError::UnsupportedHeadDim {
                head_dim: self.head_dim,
            });
        }

        // The flattened buffers are contiguous over `n * seq_len` tokens, so
        // one normalization pass covers every sequence.
        self.normalize_sequence(stream, scratch, q, k, total)?;
        if self.fold {
            let n = (total * self.value_heads) as i64;
            let decay_cfg = LaunchDims {
                grid_dim: (
                    (total * self.value_heads).div_ceil(256).min(4096) as u32,
                    1,
                    1,
                ),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut builder = Cuda::launch(stream, &self.scan_decay);
            builder.arg(log_decay).arg(&mut scratch.decay).arg(&n);
            // SAFETY: a grid-stride loop over `n = total * value_heads`
            // elements; `log_decay` holds that many by this function's
            // contract and `scratch.decay` holds `max_seq_len * value_heads`,
            // which `total <= max_seq_len` above bounds.
            unsafe { builder.launch(decay_cfg) }?;
        }
        // SAFETY: the caller's contract, passed through; the scratch was
        // filled for these `n * seq_len` tokens just above.
        unsafe { self.launch_scan(stream, scratch, states, v, log_decay, beta, out, seq_len) }
    }

    /// The scan launch itself, over a scratch already holding the normalized
    /// q and k (and, for the folded kernel, the decay) of these tokens.
    ///
    /// # Safety
    ///
    /// As [`Self::scan_batch_raw`]; additionally the scratch must have been
    /// filled for exactly these `states.len() * seq_len` tokens.
    #[allow(clippy::too_many_arguments)]
    unsafe fn launch_scan(
        &self,
        stream: &Arc<CudaStream>,
        scratch: &GdnChunkedScratch,
        states: &[u64],
        v: &CudaSlice<f32>,
        log_decay: &CudaSlice<f32>,
        beta: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        seq_len: usize,
    ) -> Result<(), GdnChunkedError> {
        const MAX_BATCH: usize = 8;
        let n = states.len();
        let head_dim = self.head_dim as i32;
        let value_heads = self.value_heads as i32;
        let qk_heads = self.qk_heads as i32;

        let mut slots = [states[0]; MAX_BATCH];
        slots[..n].copy_from_slice(states);
        let cfg = LaunchDims {
            grid_dim: (
                self.value_heads as u32,
                (self.head_dim as u32).div_ceil(SCAN_WARPS * SCAN_COLS),
                n as u32,
            ),
            block_dim: (32, SCAN_WARPS, 1),
            shared_mem_bytes: 0,
        };
        let seq_i32 = seq_len as i32;
        let mut builder = Cuda::launch(
            stream,
            if self.fold {
                &self.scan_fold
            } else {
                &self.scan
            },
        );
        for slot in &slots {
            builder.arg(slot);
        }
        builder.arg(&scratch.q_norm).arg(&scratch.k_norm).arg(v);
        if self.fold {
            builder.arg(&scratch.decay);
        } else {
            builder.arg(log_decay);
        }
        builder
            .arg(beta)
            .arg(&mut *out)
            .arg(&head_dim)
            .arg(&value_heads)
            .arg(&qk_heads)
            .arg(&seq_i32);
        // SAFETY: one warp per (value head, value index) per sequence, all
        // covered by the grid and the `vi >= head_dim` guard; `grid.z = n`
        // bounds the pointer slots to the caller-asserted live states, each
        // indexed inside `value_heads * head_dim * head_dim`. Every token
        // index stays below `seq_len` within a z slice whose stride the
        // kernel derives from the same `seq_len`, and `n * seq_len` was
        // checked against the scratch capacity, which bounds every flattened
        // buffer access. No shared memory is requested and none is indexed.
        unsafe { builder.launch(cfg) }?;
        Ok(())
    }

    /// The convolution, SiLU, q/k/v split, q/k normalization and decay of a
    /// batched prefill in one launch, followed by the scan.
    ///
    /// [`Self::scan_batch_raw`] with everything upstream of it folded in:
    /// `x` is the q/k/v projection's output, `[states.len()][seq_len]
    /// [conv_dim]`, and `conv_weight` the depthwise kernel, `[conv_dim]
    /// [conv_kernel]`. `conv_caches` are the sequences' carried conv windows,
    /// `[conv_dim][conv_kernel - 1]` each; they are read and **not**
    /// advanced, which stays the caller's launch. `v` receives the activated
    /// value stream, `[states.len()][seq_len][value_heads][head_dim]`.
    ///
    /// The bits are the three-launch form's followed by
    /// [`Self::scan_batch_raw`]'s. Requires the folded scan, which is the
    /// kernel that reads the decay this writes.
    ///
    /// # Safety
    ///
    /// As [`Self::scan_batch_raw`] for `states` and the flattened buffers.
    /// Each `conv_caches` pointer must be a live `[conv_dim][conv_kernel -
    /// 1]` float buffer, one per state, not written during the call.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn prelude_scan_batch_raw(
        &self,
        stream: &Arc<CudaStream>,
        scratch: &mut GdnChunkedScratch,
        states: &[u64],
        conv_caches: &[u64],
        x: &CudaSlice<f32>,
        conv_weight: &CudaSlice<f32>,
        conv_kernel: usize,
        v: &mut CudaSlice<f32>,
        log_decay: &CudaSlice<f32>,
        beta: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        seq_len: usize,
    ) -> Result<(), GdnChunkedError> {
        const MAX_BATCH: usize = 8;
        /// Mirrors `PRELUDE_MAX_CONV_KERNEL`.
        const MAX_CONV_KERNEL: usize = 8;
        let n = states.len();
        assert!(
            (1..=MAX_BATCH).contains(&n),
            "scan batch of {n} outside 1..={MAX_BATCH}"
        );
        assert_eq!(conv_caches.len(), n, "one conv cache per state");
        assert!(self.fold, "the fused prelude feeds the folded scan only");
        assert!(
            (1..=MAX_CONV_KERNEL).contains(&conv_kernel),
            "conv kernel of {conv_kernel} outside 1..={MAX_CONV_KERNEL}"
        );
        let total = n * seq_len;
        if total > scratch.max_seq_len {
            return Err(GdnChunkedError::SequenceTooLong {
                seq_len: total,
                capacity: scratch.max_seq_len,
            });
        }
        if seq_len == 0 {
            return Ok(());
        }
        if self.head_dim > 32 * SCAN_MAXR {
            return Err(GdnChunkedError::UnsupportedHeadDim {
                head_dim: self.head_dim,
            });
        }
        let conv_dim = (2 * self.qk_heads + self.value_heads) * self.head_dim;
        assert_eq!(x.len(), total * conv_dim, "prelude x");
        assert_eq!(conv_weight.len(), conv_dim * conv_kernel, "prelude weight");
        assert_eq!(
            v.len(),
            total * self.value_heads * self.head_dim,
            "prelude v"
        );
        assert_eq!(log_decay.len(), total * self.value_heads, "prelude decay");

        let mut slots = [conv_caches[0]; MAX_BATCH];
        slots[..n].copy_from_slice(conv_caches);
        let cfg = LaunchDims {
            grid_dim: (
                self.value_heads as u32,
                (n * seq_len.div_ceil(PRELUDE_TT)) as u32,
                1,
            ),
            block_dim: (self.head_dim as u32, 1, 1),
            shared_mem_bytes: (2 * PRELUDE_TT * self.head_dim.div_ceil(32) * size_of::<f32>())
                as u32,
        };
        let head_dim = self.head_dim as i32;
        let qk_heads = self.qk_heads as i32;
        let value_heads = self.value_heads as i32;
        let seq_i32 = seq_len as i32;
        let conv_kernel_i32 = conv_kernel as i32;
        let eps = L2_EPS;
        let scale = self.output_scale();
        let mut builder = Cuda::launch(stream, &self.prelude);
        builder.arg(x).arg(conv_weight);
        for slot in &slots {
            builder.arg(slot);
        }
        builder
            .arg(log_decay)
            .arg(&mut scratch.q_norm)
            .arg(&mut scratch.k_norm)
            .arg(&mut *v)
            .arg(&mut scratch.decay)
            .arg(&head_dim)
            .arg(&qk_heads)
            .arg(&value_heads)
            .arg(&seq_i32)
            .arg(&conv_kernel_i32)
            .arg(&eps)
            .arg(&scale);
        // SAFETY: one block per (value head, tile of `PRELUDE_TT` tokens of
        // one sequence) and one thread per head element. A thread reads `x`
        // at tokens `[t0 - conv_kernel + 1, t0 + PRELUDE_TT)` of its own
        // sequence's slice, clamped above by `seq_len` and below by the cache
        // it reads at `[ch * carry, ch * carry + carry)`, and the weight at
        // `[ch * conv_kernel, ...)`; all three lengths were asserted above or
        // are the caller's contract. It writes `v` and the scratch at its own
        // (token, head, element) for tokens below `seq_len` only, inside
        // `total` tokens, which the capacity check bounds. Shared memory
        // covers `2 * PRELUDE_TT` floats per warp, which is what the tile's
        // reductions store.
        unsafe { builder.launch(cfg) }?;
        // SAFETY: the caller's contract; the scratch was filled just above.
        unsafe { self.launch_scan(stream, scratch, states, v, log_decay, beta, out, seq_len) }
    }

    /// Run the chunked form over `seq_len` tokens, advancing `state`.
    ///
    /// This is the chunked-parallel reference. [`Self::scan`] is what a
    /// forward pass runs; both are held to the same differential gate against
    /// the same two host forms, because neither is a reference for the other.
    ///
    /// `q` and `k` are `[seq_len][qk_heads][head_dim]` raw — not normalized,
    /// not scaled; this does both. `v` is `[seq_len][value_heads][head_dim]`,
    /// `log_decay` and `beta` are `[seq_len][value_heads]`, and `out` is
    /// `[seq_len][value_heads][head_dim]`.
    ///
    /// `state` is `[value_heads][head_dim][head_dim]` and is updated in place,
    /// so passing a non-zero state resumes from a prefix-cache hit and passing
    /// zeros starts a fresh sequence. On return it holds the state after the
    /// final token — the same value the recurrent form would have reached.
    ///
    /// Ten plain arguments rather than a config struct, for the same reason
    /// `chunked_forward` takes eight: every one is a distinct per-call tensor,
    /// not related configuration.
    #[allow(clippy::too_many_arguments)]
    pub fn prefill(
        &self,
        stream: &Arc<CudaStream>,
        scratch: &mut GdnChunkedScratch,
        state: &mut CudaSlice<f32>,
        q: &CudaSlice<f32>,
        k: &CudaSlice<f32>,
        v: &CudaSlice<f32>,
        log_decay: &CudaSlice<f32>,
        beta: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        seq_len: usize,
    ) -> Result<(), GdnChunkedError> {
        if seq_len > scratch.max_seq_len {
            return Err(GdnChunkedError::SequenceTooLong {
                seq_len,
                capacity: scratch.max_seq_len,
            });
        }
        if seq_len == 0 {
            return Ok(());
        }

        let head_dim = self.head_dim as i32;
        let value_heads = self.value_heads as i32;
        let qk_heads = self.qk_heads as i32;

        self.normalize_sequence(stream, scratch, q, k, seq_len)?;

        // --- chunks, in order: they are dependent through the state -------
        let staged_shared = (2 * self.head_dim * size_of::<f32>()) as u32;
        // `gdn_chunk_inter` stages INTER_TT tokens' key and query vectors, not
        // one of each.
        let inter_shared = (2 * INTER_TT as usize * self.head_dim * size_of::<f32>()) as u32;
        let mut start = 0usize;
        while start < seq_len {
            let c = (start + self.chunk_len).min(seq_len) - start;
            let chunk_start = start as i32;
            let c_i32 = c as i32;

            let gram_cfg = LaunchDims {
                grid_dim: (c as u32, self.qk_heads as u32, 1),
                block_dim: (c as u32, 1, 1),
                shared_mem_bytes: staged_shared,
            };
            let mut builder = Cuda::launch(stream, &self.gram);
            builder
                .arg(&scratch.q_norm)
                .arg(&scratch.k_norm)
                .arg(&mut scratch.kk)
                .arg(&mut scratch.kq)
                .arg(&head_dim)
                .arg(&qk_heads)
                .arg(&chunk_start)
                .arg(&c_i32);
            // SAFETY: the grid is (c, qk_heads) and the block is c threads, so
            // the Gram index `(hq * c + t) * c + i` stays inside
            // `qk_heads * chunk_len * chunk_len`, and the token index
            // `chunk_start + t` stays below `seq_len` by the loop bound.
            // Shared memory holds the two staged head vectors.
            unsafe { builder.launch(gram_cfg) }?;

            let inter_cfg = LaunchDims {
                grid_dim: ((c as u32).div_ceil(INTER_TT), self.value_heads as u32, 1),
                block_dim: (self.head_dim as u32, 1, 1),
                shared_mem_bytes: inter_shared,
            };
            let mut builder = Cuda::launch(stream, &self.inter);
            builder
                .arg(&*state)
                .arg(&scratch.q_norm)
                .arg(&scratch.k_norm)
                .arg(&mut scratch.sik)
                .arg(&mut scratch.oint)
                .arg(&head_dim)
                .arg(&qk_heads)
                .arg(&chunk_start)
                .arg(&c_i32);
            // SAFETY: the grid is (ceil(c / INTER_TT), value_heads) and the
            // block is head_dim threads, so the state index `(h * head_dim + vi) * head_dim + j`
            // stays inside `value_heads * head_dim * head_dim` and the output
            // index `(h * c + t) * head_dim + vi` inside
            // `value_heads * chunk_len * head_dim`.
            unsafe { builder.launch(inter_cfg) }?;

            let solve_cfg = LaunchDims {
                grid_dim: (
                    self.value_heads as u32,
                    (self.head_dim as u32).div_ceil(SOLVE_VB),
                    1,
                ),
                block_dim: (SOLVE_VB * SOLVE_TT, 1, 1),
                shared_mem_bytes: shared_bytes_for_solve(c) as u32,
            };
            let mut builder = Cuda::launch(stream, &self.solve);
            builder
                .arg(&mut scratch.uprime)
                .arg(&mut scratch.lambda_last)
                .arg(v)
                .arg(log_decay)
                .arg(beta)
                .arg(&scratch.k_norm)
                .arg(&scratch.kk)
                .arg(&scratch.kq)
                .arg(&scratch.sik)
                .arg(&scratch.oint)
                .arg(&mut *out)
                .arg(&head_dim)
                .arg(&value_heads)
                .arg(&qk_heads)
                .arg(&chunk_start)
                .arg(&c_i32);
            // SAFETY: one block per (value head, SOLVE_VB-wide band of value
            // indices), SOLVE_VB * SOLVE_TT threads per block, and shared
            // memory sized for exactly the `c * SOLVE_VB` entries of U' this
            // band holds plus the `c` cumulative log-decays and the
            // `SOLVE_TT * c` decay ratios the kernel indexes. `uprime` is `value_heads * chunk_len * head_dim`
            // and `lambda_last` is `value_heads`. Every other global index is
            // bounded by the same reasoning as the two kernels above, and
            // `c >= 1` inside the loop so `gcum[c - 1]` is in range.
            unsafe { builder.launch(solve_cfg) }?;

            let update_cfg = LaunchDims {
                grid_dim: (
                    self.value_heads as u32,
                    (self.head_dim as u32).div_ceil(STATE_VB),
                    (self.head_dim as u32).div_ceil(STATE_JB),
                ),
                block_dim: (STATE_VLANES * STATE_JLANES, 1, 1),
                shared_mem_bytes: (c * STATE_VB as usize * size_of::<f32>()) as u32,
            };
            let mut builder = Cuda::launch(stream, &self.state_update);
            builder
                .arg(&mut *state)
                .arg(&scratch.uprime)
                .arg(&scratch.k_norm)
                .arg(&scratch.lambda_last)
                .arg(&head_dim)
                .arg(&qk_heads)
                .arg(&chunk_start)
                .arg(&c_i32);
            // SAFETY: one thread per 4x4 tile of (value index, state column)
            // pairs, so the state index `(h * head_dim + vi) * head_dim + j` covers
            // `value_heads * head_dim * head_dim` exactly once. Shared memory
            // holds the `c * STATE_VB` slice of `uprime` this block reads.
            unsafe { builder.launch(update_cfg) }?;

            start += c;
        }
        Ok(())
    }
}

/// Shared memory the fused solve kernel needs for a chunk of `c` tokens.
///
/// `U'` is `c x SOLVE_VB`, the cumulative log-decay is `c` more floats, and
/// one row of decay ratios per token lane is `SOLVE_TT * c` more. Nothing else
/// is resident: the `c x c` decay mask llama.cpp builds as a tensor is rebuilt
/// here one row at a time.
fn shared_bytes_for_solve(c: usize) -> usize {
    (c * SOLVE_VB as usize + c + SOLVE_TT as usize * c) * size_of::<f32>()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_memory_at_the_real_geometry_fits_a_turing_block() {
        // chunk_len 64 over a SOLVE_VB-wide band, plus one decay row per
        // token lane: 10.25 KiB, well inside the 48 KiB a block gets without
        // the opt-in carve-out.
        let needed = shared_bytes_for_solve(64);
        assert_eq!(
            needed,
            (64 * SOLVE_VB as usize + 64 + SOLVE_TT as usize * 64) * 4,
        );
        // The block is this wide, and the decay rows have to keep up with it.
        assert_eq!(
            SOLVE_VB * SOLVE_TT,
            256,
            "the solve block is SOLVE_VB * SOLVE_TT threads",
        );
        assert!(needed < MAX_SHARED_BYTES, "{needed} bytes");
        // A 64x64 inverse would fit beside it, so shared memory is not the
        // reason the solve substitutes; the module docs give the reasons.
        assert!(needed + 64 * 64 * 4 < MAX_SHARED_BYTES);
    }

    #[test]
    fn the_inter_tile_constant_matches_the_kernel_define() {
        // The launch sizes shared memory from the Rust constant and the kernel
        // indexes it with the `#define`. If they disagree the kernel reads
        // past the staged tile, which is a silent wrong answer rather than a
        // fault, so this is checked rather than trusted.
        let needle = format!("#define INTER_TT {INTER_TT}\n");
        assert!(
            GDN_CHUNKED_SRC.contains(&needle),
            "the kernel's INTER_TT is not {INTER_TT}; the shared staging \
             `gdn_chunked_forward` allocates would be the wrong size",
        );
    }

    #[test]
    fn the_scan_geometry_constants_match_the_kernel_defines() {
        for (name, value) in [("SCAN_WARPS", SCAN_WARPS), ("SCAN_COLS", SCAN_COLS)] {
            let needle = format!("#define {name} {value}\n");
            assert!(
                GDN_CHUNKED_SRC.contains(&needle),
                "the scan launch's {name}={value} disagrees with the kernel source",
            );
        }
    }
}
