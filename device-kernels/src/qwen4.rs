//! `qwen4exp`: the stream mixers, the sigmoid-gated Gated DeltaNet tail, the
//! n-gram hash embedding and the sparse-attention indexer.
//!
//! The CPU reference is `llmcuda_kernels::qwen4`; the launchers are
//! `llmcuda_cuda::kernels::qwen4`.

use crate::common::{block_reduce_sum, inverse_rms, load_half_le};
use cuda_device::{SharedArray, device, kernel, thread};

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

/// [`q4_combine`] and the [`q4_stream_norm`] of what it leaves, in one
/// launch: a block adds the output to its stream's row of the residual, then
/// normalizes that row. A thread reads back only the elements it wrote, and
/// both halves are the two kernels' own arithmetic in their own order.
///
/// # Safety
/// As `q4_combine` over `gridDim.x * width` floats of residual and
/// `q4_stream_norm` from them into out; out does not alias residual.
#[kernel]
pub unsafe fn q4_combine_norm(
    residual: *mut f32,
    output: *const f32,
    inject: *const f32,
    weight: *const f32,
    out: *mut f32,
    width: i32,
    streams: i32,
    inject_stride: i32,
    inject_offset: i32,
    eps: f32,
) {
    unsafe {
        let row = thread::blockIdx_x() as usize;
        let t = row / streams as usize;
        let s = row % streams as usize;
        let base = row * width as usize;
        let from = t * width as usize;
        let w = *inject.add(t * inject_stride as usize + inject_offset as usize + s);
        let w = 2.0 * (1.0 / (1.0 + (-w).exp()));
        let mut j = thread::threadIdx_x() as i32;
        while j < width {
            *residual.add(base + j as usize) += *output.add(from + j as usize) * w;
            j += thread::blockDim_x() as i32;
        }
        let inv = inverse_rms(residual, width, eps);
        let gain = s * width as usize;
        let mut j = thread::threadIdx_x() as i32;
        while j < width {
            *out.add(base + j as usize) =
                *residual.add(base + j as usize) * inv * *weight.add(gain + j as usize);
            j += thread::blockDim_x() as i32;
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

/// One rotary pair of the indexer: NEOX pairing (`j` with `j + half`), the
/// frequency from the global pair index, as `attn_rope_partial_neox`.
///
/// # Safety
/// v covers `2 * half` floats owned by the caller.
#[device]
unsafe fn index_rotate(v: *mut f32, half: i32, position: f64, theta: f32) {
    let mut j = 0;
    while j < half {
        let freq = (theta as f64).powf(-2.0 * j as f64 / (2 * half) as f64);
        let angle = position * freq;
        let (sin_a, cos_a) = (angle.sin() as f32, angle.cos() as f32);
        unsafe {
            let x0 = *v.add(j as usize);
            let x1 = *v.add((j + half) as usize);
            *v.add(j as usize) = x0 * cos_a - x1 * sin_a;
            *v.add((j + half) as usize) = x0 * sin_a + x1 * cos_a;
        }
        j += 1;
    }
}

/// `x * w / sqrt(mean(x^2) + eps)` over one `d`-wide row, in place, summed
/// in index order as the reference sums it.
///
/// # Safety
/// v and weight cover d floats; v is owned by the caller.
#[device]
unsafe fn index_normalize(v: *mut f32, weight: *const f32, d: i32, eps: f32) {
    unsafe {
        let mut sum = 0.0f32;
        let mut j = 0;
        while j < d {
            let x = *v.add(j as usize);
            sum += x * x;
            j += 1;
        }
        let scale = 1.0 / (sum / d as f32 + eps).sqrt();
        let mut j = 0;
        while j < d {
            *v.add(j as usize) = *v.add(j as usize) * scale * *weight.add(j as usize);
            j += 1;
        }
    }
}

/// The indexer's block keys for the blocks a pass completes, and the carry
/// for the one it leaves open.
///
/// A block is `block` consecutive positions; its key is the mean of its
/// members' raw indexer keys, RMS-normalized, then rotated to its first
/// member's position. The pass holds positions `[p0, p0 + t)`; `partial` is
/// the sum of the raw keys of the open block's members before `p0`, and
/// leaves as that sum for the block open after the pass.
///
/// Thread `i` owns block `p0 / block + i`: the threads below the number of
/// blocks completed write a pooled key each, the next one the carry.
///
/// grid: 1. block: at least `(p0 + t) / block - p0 / block + 1` threads.
///
/// # Safety
/// raw covers t * d floats; partial and weight cover d; pooled covers
/// `((p0 + t) / block) * d`; first_position covers one i32; `rotated` is even
/// and at most d.
#[kernel]
pub unsafe fn q4_index_pool(
    raw: *const f32,
    partial: *mut f32,
    pooled: *mut f32,
    weight: *const f32,
    first_position: *const i32,
    t: i32,
    d: i32,
    block: i32,
    eps: f32,
    rotated: i32,
    theta: f32,
) {
    unsafe {
        let p0 = *first_position;
        let first_block = p0 / block;
        let complete = (p0 + t) / block - first_block;
        let i = thread::threadIdx_x() as i32;
        if i < complete {
            let b = first_block + i;
            let key = pooled.add(b as usize * d as usize);
            let mut j = 0;
            while j < d {
                // Members before the pass are in the carry, and only the
                // first block has any.
                let mut sum = if i == 0 { *partial.add(j as usize) } else { 0.0 };
                let mut m = 0;
                while m < block {
                    let row = b * block + m - p0;
                    if row >= 0 {
                        sum += *raw.add(row as usize * d as usize + j as usize);
                    }
                    m += 1;
                }
                *key.add(j as usize) = sum / block as f32;
                j += 1;
            }
            index_normalize(key, weight, d, eps);
            index_rotate(key, rotated / 2, (b * block) as f64, theta);
        }
        thread::sync_threads();
        if i == complete {
            let open = (first_block + complete) * block;
            let mut j = 0;
            while j < d {
                let mut sum = if complete == 0 { *partial.add(j as usize) } else { 0.0 };
                let mut row = if open > p0 { open - p0 } else { 0 };
                while row < t {
                    sum += *raw.add(row as usize * d as usize + j as usize);
                    row += 1;
                }
                *partial.add(j as usize) = sum;
                j += 1;
            }
        }
    }
}

/// The indexer's queries: each head's row RMS-normalized and rotated to its
/// position, in place. Row `r` of the grid is position `p0 + r`.
///
/// grid: (positions, heads). block: 1.
///
/// # Safety
/// q covers gridDim.x * gridDim.y * d floats; weight covers d;
/// first_position covers one i32; `rotated` is even and at most d.
#[kernel]
pub unsafe fn q4_index_query(
    q: *mut f32,
    weight: *const f32,
    first_position: *const i32,
    d: i32,
    eps: f32,
    rotated: i32,
    theta: f32,
) {
    unsafe {
        let row = thread::blockIdx_x() as usize;
        let head = thread::blockIdx_y() as usize;
        let v = q.add((row * thread::gridDim_y() as usize + head) * d as usize);
        index_normalize(v, weight, d, eps);
        index_rotate(v, rotated / 2, (*first_position + row as i32) as f64, theta);
    }
}

/// The blocks one query reads: the `keep` best-scoring complete blocks
/// visible to it, ascending. `build_qsa_sel` in llama.cpp's
/// `src/models/qwen4exp.cpp`, as `llmcuda_kernels::qwen4::sparse_selection`.
///
/// Grid row `r` is the query at position `p0 + r`, which sees the
/// `(p0 + r + 1) / block` complete blocks before it. A block scores
/// `sum over heads of max(q_h . key, 0) / sqrt(d)`; ties go to the earlier
/// block. With no more visible blocks than `keep` the row is every visible
/// block and nothing is scored.
///
/// The threshold is found by bisecting the score's bit pattern, which orders
/// as the score does because no score is negative: 32 counting passes over
/// the row's scores rather than a sort.
///
/// grid: (queries,). block: at most 256 threads.
///
/// # Safety
/// queries covers gridDim.x * heads * d floats; pooled covers every visible
/// block's d floats; scores covers gridDim.x * stride floats, with stride at
/// least the most blocks any row sees; out covers gridDim.x * keep i32;
/// first_position covers one i32.
#[kernel]
pub unsafe fn q4_index_select(
    queries: *const f32,
    pooled: *const f32,
    scores: *mut f32,
    out: *mut i32,
    first_position: *const i32,
    heads: i32,
    d: i32,
    block: i32,
    keep: i32,
    stride: i32,
) {
    static mut COUNT_A: SharedArray<u32, 256> = SharedArray::UNINIT;
    static mut COUNT_B: SharedArray<u32, 256> = SharedArray::UNINIT;
    static mut TOTAL: SharedArray<u32, 2> = SharedArray::UNINIT;
    unsafe {
        let count_a = SharedArray::as_raw_mut_ptr(&raw mut COUNT_A);
        let count_b = SharedArray::as_raw_mut_ptr(&raw mut COUNT_B);
        let total = SharedArray::as_raw_mut_ptr(&raw mut TOTAL);
        let row = thread::blockIdx_x() as usize;
        let tid = thread::threadIdx_x() as i32;
        let threads = thread::blockDim_x() as i32;
        let visible = (*first_position + row as i32 + 1) / block;
        let out = out.add(row * keep as usize);
        if visible <= keep {
            let mut b = tid;
            while b < visible {
                *out.add(b as usize) = b;
                b += threads;
            }
            return;
        }
        // Contiguous chunks, so that each thread's selected blocks are a
        // run of the ascending output.
        let chunk = (visible + threads - 1) / threads;
        let lo = tid * chunk;
        let hi = if lo + chunk < visible { lo + chunk } else { visible };
        let scores = scores.add(row * stride as usize);
        let keys = scores as *const u32;
        let q = queries.add(row * heads as usize * d as usize);
        let scale = 1.0 / (d as f32).sqrt();
        let mut b = lo;
        while b < hi {
            let key = pooled.add(b as usize * d as usize);
            let mut score = 0.0f32;
            let mut h = 0;
            while h < heads {
                let qh = q.add(h as usize * d as usize);
                let mut dot = 0.0f32;
                let mut j = 0;
                while j < d {
                    dot += *qh.add(j as usize) * *key.add(j as usize);
                    j += 1;
                }
                if dot > 0.0 {
                    score += dot * scale;
                }
                h += 1;
            }
            *scores.add(b as usize) = score;
            b += 1;
        }
        // The largest threshold at least `keep` scores reach.
        let mut threshold = 0u32;
        let mut bit = 32;
        while bit > 0 {
            bit -= 1;
            let candidate = threshold | (1u32 << bit);
            let mut n = 0u32;
            let mut b = lo;
            while b < hi {
                if *keys.add(b as usize) >= candidate {
                    n += 1;
                }
                b += 1;
            }
            *count_a.add(tid as usize) = n;
            thread::sync_threads();
            if tid == 0 {
                let mut sum = 0u32;
                let mut c = 0;
                while c < threads {
                    sum += *count_a.add(c as usize);
                    c += 1;
                }
                *total = sum;
            }
            thread::sync_threads();
            if *total >= keep as u32 {
                threshold = candidate;
            }
        }
        // Everything above the threshold is kept, and the earliest of those
        // at it until `keep` are.
        let (mut above, mut at) = (0u32, 0u32);
        let mut b = lo;
        while b < hi {
            let key = *keys.add(b as usize);
            if key > threshold {
                above += 1;
            } else if key == threshold {
                at += 1;
            }
            b += 1;
        }
        *count_a.add(tid as usize) = above;
        *count_b.add(tid as usize) = at;
        thread::sync_threads();
        if tid == 0 {
            let mut all_above = 0u32;
            let mut c = 0;
            while c < threads {
                all_above += *count_a.add(c as usize);
                c += 1;
            }
            let ties = keep as u32 - all_above;
            let (mut offset, mut before) = (0u32, 0u32);
            let mut c = 0;
            while c < threads {
                let (above, at) = (*count_a.add(c as usize), *count_b.add(c as usize));
                let after = before + at;
                let taken = (if after < ties { after } else { ties })
                    - (if before < ties { before } else { ties });
                *count_a.add(c as usize) = offset;
                *count_b.add(c as usize) = before;
                offset += above + taken;
                before = after;
                c += 1;
            }
            *total.add(1) = ties;
        }
        thread::sync_threads();
        let ties = *total.add(1);
        let mut offset = *count_a.add(tid as usize);
        let mut before = *count_b.add(tid as usize);
        let mut b = lo;
        while b < hi {
            let key = *keys.add(b as usize);
            if key > threshold || (key == threshold && before < ties) {
                *out.add(offset as usize) = b;
                offset += 1;
            }
            if key == threshold {
                before += 1;
            }
            b += 1;
        }
    }
}

/// Copy the cache rows one query reads into a dense run: the members of
/// `n_blocks` selected blocks, ascending, then the positions from
/// `tail_start` on. Grid row `r` writes row `r` of `dst`.
///
/// grid: (rows read,). block: any.
///
/// # Safety
/// blocks covers n_blocks i32, each a block whose `block` rows lie inside
/// src; src covers every row named, `row_words` words each, and
/// `tail_start + gridDim.x - n_blocks * block` rows; dst covers gridDim.x
/// rows and does not overlap src.
#[kernel]
pub unsafe fn q4_gather_rows(
    src: *const u16,
    dst: *mut u16,
    blocks: *const i32,
    row_words: i32,
    n_blocks: i32,
    block: i32,
    tail_start: i32,
) {
    unsafe {
        let r = thread::blockIdx_x() as i32;
        let from = if r < n_blocks * block {
            *blocks.add((r / block) as usize) * block + r % block
        } else {
            tail_start + r - n_blocks * block
        };
        let src = src.add(from as usize * row_words as usize);
        let dst = dst.add(r as usize * row_words as usize);
        let mut w = thread::threadIdx_x() as i32;
        while w < row_words {
            *dst.add(w as usize) = *src.add(w as usize);
            w += thread::blockDim_x() as i32;
        }
    }
}

/// The union of a query tile's rows' bitmaps, a row of words a tile, behind
/// the rows' own: `mask[rows + tile]`.
///
/// grid: (tiles,).
///
/// # Safety
/// mask covers (rows + gridDim.x) * words u32, and gridDim.x is
/// `ceil(rows / tile_rows)`.
#[kernel]
pub unsafe fn q4_block_union(mask: *mut u32, rows: i32, words: i32, tile_rows: i32) {
    unsafe {
        let tile = thread::blockIdx_x() as i32;
        let out = mask.add((rows + tile) as usize * words as usize);
        let from = tile * tile_rows;
        let to = if from + tile_rows < rows { from + tile_rows } else { rows };
        let first = mask.add(from as usize * words as usize);
        let mut w = thread::threadIdx_x() as i32;
        while w < words {
            // Walk a pointer down the column: an index product here is a
            // 64-bit multiply a row.
            let mut u = 0u32;
            let mut p = first.add(w as usize) as *const u32;
            let mut r = from;
            while r < to {
                u |= *p;
                p = p.add(words as usize);
                r += 1;
            }
            *out.add(w as usize) = u;
            w += thread::blockDim_x() as i32;
        }
    }
}
