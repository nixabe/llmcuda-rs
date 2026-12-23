//! The Gated DeltaNet short causal depthwise convolution.
//!
//! Every one of Qwen3.6's 30 GDN layers carries an `ssm_conv1d.weight` of
//! shape `[4, 8192]` (`qwen35moe.ssm.conv_kernel = 4`) and applies it to the
//! fused q/k/v stream *before* the delta rule; see `docs/MODEL.md`. It is
//! not optional and it is not folded into the delta rule.
//!
//! # Where these semantics come from
//!
//! Derived from llama.cpp (`/home/nixabe/llama.cpp`), not from the tensor
//! shape:
//!
//! - **The op.** `ggml_compute_forward_ssm_conv_f32` in
//!   `ggml/src/ggml-cpu/ops.cpp` (line 9557). Its inner loop is
//!   `sumf += s[i0 + i1*ncs] * c[i0 + i1*nc]` over `i0 in [0, d_conv)`, where
//!   `s` has already been advanced by `i2` (the token index) elements. So
//!   output element `(token t, channel ch)` reads window positions `t .. t+3`
//!   of a buffer whose first `d_conv - 1` entries are the carried state and
//!   whose remaining entries are this batch's tokens. That is a *causal*
//!   convolution: window position `t + (d_conv - 1)` is token `t` itself, and
//!   the earlier positions are tokens `t-1 .. t-3`. There is no bias term and
//!   no cross-channel mixing — `c` is indexed by the same `i1` as `s`, which
//!   is what makes it depthwise.
//!
//! - **The window and the state.** `llm_build_delta_net_base::build_conv_state`
//!   in `src/models/delta-net-base.cpp` (line 449) forms the input by
//!   `ggml_concat(conv_states, transpose(qkv_mixed), 0)` where `conv_states`
//!   is `[d_conv - 1, channels]`, then copies the *last* `d_conv - 1` columns
//!   of that concatenation back out as the new state (`s_idx =
//!   conv_input->ne[0] - conv_states->ne[0]`). The cache therefore holds the
//!   last `conv_kernel - 1 = 3` inputs, and a batch shorter than 3 tokens
//!   correctly keeps part of the previous state.
//!
//! - **The call site.** `src/models/qwen35moe.cpp` line 413-425: the
//!   convolution runs on `qkv_mixed` straight out of the input projection,
//!   and `ggml_silu` is applied to its output as a **separate** op
//!   (`conv_output_silu`) before q/k/v are sliced apart and L2-normalized.
//!   This module implements the convolution alone, matching `ggml_ssm_conv`'s
//!   boundary; the activation is [`crate::norm::silu`] applied by the caller.
//!   Folding it in here would make the reference disagree with the op it is
//!   supposed to be an oracle for.
//!
//! - **The state size.** `llama_hparams::n_embd_r` in `src/llama-hparams.cpp`
//!   (line 204) returns `(ssm_d_conv - 1) * (ssm_d_inner + 2*ssm_n_group*
//!   ssm_d_state)` — 3 x 8192 floats = 96 KiB per layer, which is the figure
//!   `docs/MODEL.md` quotes.
//!
//! # Layouts
//!
//! Chosen to match the GGUF tensor and the engine's activation layout rather
//! than ggml's internal transposes:
//!
//! - `weight` is `[channels][conv_kernel]`, tap index contiguous. This is the
//!   file layout verbatim: ggml reports `ne = [4, 8192]` with `ne[0]`
//!   contiguous, so tap `i` of channel `ch` is at `ch * conv_kernel + i`.
//! - `x` and the output are `[seq_len][channels]`, channel contiguous —
//!   token-major, which is what every other activation in this crate uses and
//!   what lets the device kernel coalesce across channels.
//! - `state` is `[channels][conv_kernel - 1]`, **oldest first**: `state[ch]
//!   [j]` is the input at relative position `j - (conv_kernel - 1)`, so
//!   `state[ch][conv_kernel - 2]` is the immediately preceding token.
//!
//! The tap ordering is load-bearing and easy to get backwards: tap
//! `conv_kernel - 1` multiplies the *current* token, tap `0` multiplies the
//! oldest. A reversed kernel produces a finite, plausible, anti-causal model.

/// Runs the causal depthwise convolution over `seq_len` tokens and returns
/// the output together with the updated cache.
///
/// `x` is `[seq_len][channels]`, `weight` is `[channels][conv_kernel]`, and
/// `state` is `[channels][conv_kernel - 1]` holding the `conv_kernel - 1`
/// tokens that preceded `x[0]` (all zeros at the start of a sequence).
///
/// Returns `(out, new_state)` with `out` shaped like `x` and `new_state`
/// shaped like `state`. The state is returned rather than mutated in place so
/// that a caller can compare against it without having to clone first, and so
/// that the aliasing hazard the device kernel has to handle explicitly cannot
/// exist here at all.
///
/// Output at token `t` depends only on tokens `t - (conv_kernel - 1) ..= t`;
/// anything before token 0 comes from `state`.
///
/// # Panics
/// If `conv_kernel` is zero, if any slice length disagrees with the declared
/// geometry, or if `channels` is zero.
pub fn causal_depthwise_conv1d(
    x: &[f32],
    weight: &[f32],
    state: &[f32],
    seq_len: usize,
    channels: usize,
    conv_kernel: usize,
) -> (Vec<f32>, Vec<f32>) {
    assert!(
        conv_kernel > 0,
        "causal_depthwise_conv1d: conv_kernel must be non-zero"
    );
    assert!(
        channels > 0,
        "causal_depthwise_conv1d: channels must be non-zero"
    );
    assert_eq!(
        x.len(),
        seq_len * channels,
        "causal_depthwise_conv1d: x must be [seq_len][channels]"
    );
    assert_eq!(
        weight.len(),
        channels * conv_kernel,
        "causal_depthwise_conv1d: weight must be [channels][conv_kernel]"
    );
    assert_eq!(
        state.len(),
        channels * (conv_kernel - 1),
        "causal_depthwise_conv1d: state must be [channels][conv_kernel - 1]"
    );

    let carry = conv_kernel - 1;

    // The window value at signed position `u` for channel `ch`: this batch's
    // token when `u >= 0`, otherwise the carried state, whose last entry is
    // position -1.
    let window = |u: isize, ch: usize| -> f32 {
        if u >= 0 {
            x[u as usize * channels + ch]
        } else {
            state[ch * carry + (u + carry as isize) as usize]
        }
    };

    let mut out = vec![0.0f32; seq_len * channels];
    for t in 0..seq_len {
        for ch in 0..channels {
            // Ascending tap order, sequential fp32 accumulation — the same
            // order as `ggml_compute_forward_ssm_conv_f32`'s inner loop, so
            // that a disagreement with it is a formulation difference rather
            // than a reassociation artefact.
            let mut acc = 0.0f32;
            for i in 0..conv_kernel {
                let u = t as isize - carry as isize + i as isize;
                acc += window(u, ch) * weight[ch * conv_kernel + i];
            }
            out[t * channels + ch] = acc;
        }
    }

    // The new cache is the last `carry` window positions, which slides back
    // into the old state when the batch is shorter than the kernel.
    let mut new_state = vec![0.0f32; channels * carry];
    for ch in 0..channels {
        for j in 0..carry {
            let u = seq_len as isize - carry as isize + j as isize;
            new_state[ch * carry + j] = window(u, ch);
        }
    }

    (out, new_state)
}

/// Convolution channel count for the fused GDN q/k/v stream.
///
/// `2 * qk_heads * head_dim + value_heads * head_dim`, matching
/// `conv_dim = key_dim * 2 + value_dim` in `src/models/qwen35moe.cpp`
/// (line 71). At Qwen3.6's geometry that is `2*16*128 + 32*128 = 8192`, which
/// is the second dimension of `ssm_conv1d.weight`.
pub const fn gdn_conv_channels(qk_heads: usize, value_heads: usize, head_dim: usize) -> usize {
    2 * qk_heads * head_dim + value_heads * head_dim
}

#[cfg(test)]
mod tests;
