//! `qwen4exp`: the stream mixers, the sigmoid-gated Gated DeltaNet tail and
//! the n-gram hash embedding.
//!
//! The CPU reference is `llmcuda_kernels::qwen4`; the launchers are
//! `llmcuda_cuda::kernels::qwen4`.

use crate::common::{block_reduce_sum, inverse_rms, load_half_le};
use cuda_device::{device, kernel, thread};

/// RMSNorm over every stream of every position, with a gain per stream and
/// channel: row `r` of `x` is stream `r % streams`, and takes row
/// `r % streams` of `weight`.
///
/// # Safety
/// x/out cover gridDim.x * width floats, weight covers streams * width, and
/// inverse_rms's launch contract holds. Only out may exactly alias x.
#[kernel]
pub unsafe fn q4_stream_norm(
    x: *const f32,
    weight: *const f32,
    out: *mut f32,
    width: i32,
    streams: i32,
    eps: f32,
) {
    unsafe {
        let inv = inverse_rms(x, width, eps);
        let row = thread::blockIdx_x() as usize;
        let base = row * width as usize;
        let gain = (row % streams as usize) * width as usize;
        let mut j = thread::threadIdx_x() as i32;
        while j < width {
            *out.add(base + j as usize) =
                *x.add(base + j as usize) * inv * *weight.add(gain + j as usize);
            j += thread::blockDim_x() as i32;
        }
    }
}

/// The mixer's bottleneck, in place: every element is scaled by `inv`, and
/// the first `rank` of each `width`-long row then take a SiLU. The rest of a
/// row is the per-stream injection weights, which stay linear.
///
/// # Safety
/// lo covers n floats, a whole number of width-long rows; the launch is 1-D
/// and nonempty. No other stream accesses lo.
#[kernel]
pub unsafe fn q4_mix_bottleneck(lo: *mut f32, n: i64, width: i32, rank: i32, inv: f32) {
    let stride = thread::blockDim_x() as i64 * thread::gridDim_x() as i64;
    let mut i =
        thread::blockIdx_x() as i64 * thread::blockDim_x() as i64 + thread::threadIdx_x() as i64;
    unsafe {
        while i < n {
            let v = *lo.add(i as usize) * inv;
            let col = (i % width as i64) as i32;
            *lo.add(i as usize) = if col < rank {
                v / (1.0 + (-v).exp())
            } else {
                v
            };
            i += stride;
        }
    }
}

/// The mixer's output: per position and channel, the mean over streams of
/// `normalized * sigmoid(gate)`, summed in stream order and scaled once.
///
/// # Safety
/// xn/gate cover n * streams floats laid out [position][stream][hidden],
/// mixed covers n floats laid out [position][hidden]. No overlap.
#[kernel]
pub unsafe fn q4_mix_gate(
    xn: *const f32,
    gate: *const f32,
    mixed: *mut f32,
    n: i64,
    hidden: i32,
    streams: i32,
    inv: f32,
) {
    let stride = thread::blockDim_x() as i64 * thread::gridDim_x() as i64;
    let mut i =
        thread::blockIdx_x() as i64 * thread::blockDim_x() as i64 + thread::threadIdx_x() as i64;
    let hidden = hidden as i64;
    unsafe {
        while i < n {
            let t = i / hidden;
            let j = i - t * hidden;
            let mut acc = 0.0f32;
            let mut s = 0i64;
            while s < streams as i64 {
                let at = ((t * streams as i64 + s) * hidden + j) as usize;
                let (x, g) = (*xn.add(at), *gate.add(at));
                acc += x * (1.0 / (1.0 + (-g).exp()));
                s += 1;
            }
            *mixed.add(i as usize) = acc * inv;
            i += stride;
        }
    }
}

/// Add a block's output to every stream: stream `s` of a position gains
/// `output * 2 * sigmoid(w)`, with `w` at `inject[position * inject_stride +
/// inject_offset + s]` -- the tail of that position's bottleneck row.
///
/// # Safety
/// residual covers n floats laid out [position][stream][hidden], output
/// covers n / streams, inject covers the rows the stride and offset imply.
/// No other stream accesses residual.
#[kernel]
pub unsafe fn q4_combine(
    residual: *mut f32,
    output: *const f32,
    inject: *const f32,
    n: i64,
    hidden: i32,
    streams: i32,
    inject_stride: i32,
    inject_offset: i32,
) {
    let stride = thread::blockDim_x() as i64 * thread::gridDim_x() as i64;
    let mut i =
        thread::blockIdx_x() as i64 * thread::blockDim_x() as i64 + thread::threadIdx_x() as i64;
    let hidden = hidden as i64;
    let wide = hidden * streams as i64;
    unsafe {
        while i < n {
            let t = i / wide;
            let within = i - t * wide;
            let s = within / hidden;
            let j = within - s * hidden;
            let w = *inject.add((t * inject_stride as i64 + inject_offset as i64 + s) as usize);
            let w = 2.0 * (1.0 / (1.0 + (-w).exp()));
            *residual.add(i as usize) += *output.add((t * hidden + j) as usize) * w;
            i += stride;
        }
    }
}

/// RMSNorm and the sigmoid gate that consumes it, in one launch:
/// `rms_norm_swiglu_rows` with `sigmoid(gate)` where that has `silu(gate)`.
/// Qwen4's Gated DeltaNet output gate.
///
/// # Safety
/// As `rms_norm_swiglu_rows`.
#[kernel]
pub unsafe fn q4_rms_norm_sigmoid_rows(
    x: *const f32,
    weight: *const f32,
    gate: *const f32,
    normed: *mut f32,
    out: *mut f32,
    width: i32,
    eps: f32,
) {
    unsafe {
        let inv = inverse_rms(x, width, eps);
        let base = thread::blockIdx_x() as usize * width as usize;
        let mut j = thread::threadIdx_x() as i32;
        while j < width {
            let nv = *x.add(base + j as usize) * inv * *weight.add(j as usize);
            *normed.add(base + j as usize) = nv;
            let g = *gate.add(base + j as usize);
            *out.add(base + j as usize) = (1.0 / (1.0 + (-g).exp())) * nv;
            j += thread::blockDim_x() as i32;
        }
    }
}

/// One entry of `kvalues_iq4nl` (ggml-common.h), the sixteen values a 4-bit
/// IQ4 index selects, a byte each in two words.
#[device]
fn iq4nl_value(index: u32) -> f32 {
    // -127 -104 -83 -65 -49 -35 -22 -10 | 1 13 25 38 53 69 89 113
    const LO: u64 = 0xF6EA_DDCF_BFAD_9881;
    const HI: u64 = 0x7159_4535_2619_0D01;
    let word = if index & 8 != 0 { HI } else { LO };
    ((word >> (8 * (index & 7))) as u8 as i8) as f32
}

/// Gather and dequantize rows of the IQ4_NL n-gram table: block `b` writes
/// table row `rows[b]` to row `b` of `out`.
///
/// A row is `row_dim / 32` blocks of 18 bytes: the fp16 scale, then sixteen
/// bytes holding element `k` in the low nibble of byte `k` and element
/// `k + 16` in its high nibble. `d * value`, as `dequantize_row_iq4_nl`.
///
/// # Safety
/// table covers every row index in rows, each `row_dim / 32 * 18` bytes;
/// rows covers gridDim.x indices; out covers gridDim.x * row_dim floats;
/// row_dim is a multiple of 32.
#[kernel]
pub unsafe fn q4_engram_gather(table: *const u8, rows: *const i32, out: *mut f32, row_dim: i32) {
    unsafe {
        let b = thread::blockIdx_x() as usize;
        let row_bytes = (row_dim as usize / 32) * 18;
        let src = table.add(*rows.add(b) as usize * row_bytes);
        let mut j = thread::threadIdx_x() as i32;
        while j < row_dim {
            let blk = src.add((j as usize / 32) * 18);
            let l = j as usize % 32;
            let q = *blk.add(2 + l % 16) as u32;
            let index = if l >= 16 { q >> 4 } else { q & 15 };
            *out.add(b * row_dim as usize + j as usize) = load_half_le(blk) * iq4nl_value(index);
            j += thread::blockDim_x() as i32;
        }
    }
}

/// The n-gram embedding's gate, per position and stream.
///
/// Block `r` is position `r / streams`, stream `r % streams`. The stream's
/// key and its residual are each normalized with their own gains; the gate is
/// `sigmoid(sign(s) * sqrt(max(|s|, 1e-6)))` with `s` their dot product over
/// `sqrt(width)`; `gated` is the position's value times the gate, and
/// `normalized` is `gated` normalized with the convolution's gains.
///
/// # Safety
/// key/residual/gated/normalized cover gridDim.x * width floats, value
/// covers gridDim.x / streams * width, the three gains cover streams * width
/// and gate covers gridDim.x. Outputs are disjoint from everything else.
/// block_reduce_sum's launch contract holds.
#[kernel]
pub unsafe fn q4_engram_gate(
    key: *const f32,
    value: *const f32,
    residual: *const f32,
    norm_key: *const f32,
    norm_query: *const f32,
    norm_conv: *const f32,
    gate: *mut f32,
    gated: *mut f32,
    normalized: *mut f32,
    width: i32,
    streams: i32,
    eps: f32,
) {
    unsafe {
        let row = thread::blockIdx_x() as usize;
        let w = width as usize;
        let base = row * w;
        let gain = (row % streams as usize) * w;
        let val = (row / streams as usize) * w;
        let step = thread::blockDim_x() as usize;
        let first = thread::threadIdx_x() as usize;

        let (mut pk, mut pq) = (0.0f32, 0.0f32);
        let mut j = first;
        while j < w {
            let (k, q) = (*key.add(base + j), *residual.add(base + j));
            pk = k.mul_add(k, pk);
            pq = q.mul_add(q, pq);
            j += step;
        }
        let inv_k = 1.0 / (block_reduce_sum(pk) / width as f32 + eps).sqrt();
        let inv_q = 1.0 / (block_reduce_sum(pq) / width as f32 + eps).sqrt();

        let mut pd = 0.0f32;
        let mut j = first;
        while j < w {
            let k = *key.add(base + j) * inv_k * *norm_key.add(gain + j);
            let q = *residual.add(base + j) * inv_q * *norm_query.add(gain + j);
            pd += k * q;
            j += step;
        }
        let s = block_reduce_sum(pd) / (width as f32).sqrt();
        let sign = if s > 0.0 {
            1.0f32
        } else if s < 0.0 {
            -1.0f32
        } else {
            0.0f32
        };
        let g = 1.0 / (1.0 + (-(sign * s.abs().max(1e-6).sqrt())).exp());
        if first == 0 {
            *gate.add(row) = g;
        }

        let mut pg = 0.0f32;
        let mut j = first;
        while j < w {
            let v = *value.add(val + j) * g;
            *gated.add(base + j) = v;
            pg = v.mul_add(v, pg);
            j += step;
        }
        let inv_g = 1.0 / (block_reduce_sum(pg) / width as f32 + eps).sqrt();
        let mut j = first;
        while j < w {
            *normalized.add(base + j) = *gated.add(base + j) * inv_g * *norm_conv.add(gain + j);
            j += step;
        }
    }
}

/// The n-gram embedding's causal depthwise convolution and its residual add.
///
/// Element `i` is position `i / wide`, channel `i % wide`. Tap `k` reads
/// `(kernel - 1 - k) * dilation` positions back, from `normalized` within
/// this launch and from `history` before it: `history` holds the
/// `(kernel - 1) * dilation` positions that preceded position 0, oldest
/// first. The products are summed in tap order, the sum takes a SiLU, and the
/// residual gains `gated + that`.
///
/// # Safety
/// normalized/gated/residual/conv_out cover n floats, history covers
/// (kernel - 1) * dilation * wide, weight covers wide * kernel laid out
/// [channel][tap]. conv_out and residual are disjoint from the inputs.
#[kernel]
pub unsafe fn q4_engram_conv(
    normalized: *const f32,
    history: *const f32,
    weight: *const f32,
    gated: *const f32,
    residual: *mut f32,
    conv_out: *mut f32,
    n: i64,
    wide: i32,
    kernel: i32,
    dilation: i32,
) {
    let stride = thread::blockDim_x() as i64 * thread::gridDim_x() as i64;
    let mut i =
        thread::blockIdx_x() as i64 * thread::blockDim_x() as i64 + thread::threadIdx_x() as i64;
    let wide = wide as i64;
    let carried = (kernel as i64 - 1) * dilation as i64;
    unsafe {
        while i < n {
            let t = i / wide;
            let c = i - t * wide;
            let mut acc = 0.0f32;
            let mut k = 0i64;
            while k < kernel as i64 {
                let p = t - (kernel as i64 - 1 - k) * dilation as i64;
                let v = if p >= 0 {
                    *normalized.add((p * wide + c) as usize)
                } else {
                    *history.add(((carried + p) * wide + c) as usize)
                };
                acc += *weight.add((c * kernel as i64 + k) as usize) * v;
                k += 1;
            }
            let s = acc / (1.0 + (-acc).exp());
            *conv_out.add(i as usize) = s;
            *residual.add(i as usize) += *gated.add(i as usize) + s;
            i += stride;
        }
    }
}

/// Advance the convolution history by `tokens` positions: afterwards it holds
/// the last `rows` positions of the old history followed by `normalized`.
///
/// A thread owns a channel and walks the history oldest first; each slot
/// takes a position later than itself, so nothing is read after it is
/// written.
///
/// # Safety
/// history covers rows * wide floats and normalized covers tokens * wide.
/// No other stream accesses history.
#[kernel]
pub unsafe fn q4_engram_advance(
    history: *mut f32,
    normalized: *const f32,
    tokens: i32,
    wide: i32,
    rows: i32,
) {
    let stride = thread::blockDim_x() as i32 * thread::gridDim_x() as i32;
    let mut c = thread::blockIdx_x() as i32 * thread::blockDim_x() as i32
        + thread::threadIdx_x() as i32;
    unsafe {
        while c < wide {
            let mut h = 0;
            while h < rows {
                let src = h + tokens;
                *history.add((h * wide + c) as usize) = if src < rows {
                    *history.add((src * wide + c) as usize)
                } else {
                    *normalized.add(((src - rows) * wide + c) as usize)
                };
                h += 1;
            }
            c += stride;
        }
    }
}
