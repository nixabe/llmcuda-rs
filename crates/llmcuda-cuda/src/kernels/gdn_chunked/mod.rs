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

mod error;
mod kernels;
mod prefill;
mod scan;
#[cfg(test)]
mod tests;

pub use error::GdnChunkedError;
#[cfg(test)]
use kernels::{
    GDN_CHUNKED_SRC, INTER_TT, SCAN_COLS, SCAN_WARPS, SOLVE_TT, SOLVE_VB, shared_bytes_for_solve,
};
pub use kernels::{GdnChunkedKernels, GdnChunkedScratch, MAX_SHARED_BYTES};

pub use super::gdn::L2_EPS;
