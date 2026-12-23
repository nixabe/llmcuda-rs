//! Inkling 2 Mini's decode attention alone, CUDA-event timed over random
//! caches: one layer's launch for `rows` sequences each `depth` positions
//! deep, a sliding layer (window 1,024) and a full-attention one, on the
//! scalar kernel and the tensor-core one. Prints microseconds a launch and
//! the cache bytes streamed per second, under a calibration row: what a
//! bare coalesced read of the same caches streams.
//!
//! `bench_inkling_attn <depth> <rows>`. With `LLMCUDA_BENCH_WINDOW` set the
//! rows are instead one sequence's consecutive positions, as a verify
//! window's are, and the tensor-core kernel is timed a second time with
//! them packed (`packed`), where the backend has that kernel.

use super::on::{Buffer, Context, Device, Stream};
use llmcuda_backend::{Backend, EventKind, KernelLaunch, LaunchDims, PushArg};
use std::sync::Arc;

use super::on::kernels::inkling::{
    DEC_ATTN_PARTS, DEC_ROW_POINTERS, DecodeAttention, InklingDecodeKernels, ProjOffsets,
};
use tracing::{error, info};

/// A coalesced read of a cache and nothing else, as `bench_dense_ffn`'s:
/// what the card streams, which 672 GB/s (the pin rate) is not.
const CALIBRATE_SRC: &str = r#"
extern "C" __global__ void stream_read_u4(
    const uint4* __restrict__ src,
    long long n_vec,
    float* __restrict__ sink
) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    unsigned int acc = 0u;
    for (; i < n_vec; i += stride) {
        uint4 v = src[i];
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    // Never true, and ptxas cannot prove it.
    if (acc == 0xdeadbeefu && blockIdx.x == 0xffffffu) sink[0] = (float)acc;
}
"#;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn time(
    ctx: &Arc<Context>,
    stream: &Arc<Stream>,
    reps: usize,
    mut f: impl FnMut() -> Result<()>,
) -> Result<f64> {
    for _ in 0..3 {
        f()?;
    }
    Device::synchronize(stream)?;
    let start = Device::new_event(ctx, EventKind::Timing)?;
    let end = Device::new_event(ctx, EventKind::Timing)?;
    Device::record_event(&start, stream)?;
    for _ in 0..reps {
        f()?;
    }
    Device::record_event(&end, stream)?;
    Device::synchronize_event(&end)?;
    Ok(f64::from(Device::elapsed_ms(&start, &end)?) * 1e3 / reps as f64)
}

fn run(args: &[String]) -> Result<()> {
    let depth: usize = args.first().map_or(Ok(126_976), |s| s.parse())?;
    let rows: usize = args.get(1).map_or(Ok(3), |s| s.parse())?;
    let ctx = Device::open(0)?;
    let stream = Device::default_stream(&ctx);
    let kernels = InklingDecodeKernels::new(&ctx)?;
    let (heads, kv_heads, dim, n_rel) = (24usize, 8usize, 128usize, 16usize);
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut unit = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 40) as f32 / (1u64 << 24) as f32
    };
    let o = ProjOffsets {
        ldo: (2 * heads * dim + heads * n_rel + heads) as i32,
        q: 0,
        rel: (heads * dim) as i32,
        sink: (heads * dim + heads * n_rel) as i32,
        gate: (heads * dim + heads * n_rel + heads) as i32,
        k: 0,
        v: 0,
        k_taps: -1,
        v_taps: -1,
    };
    let proj: Vec<f32> = (0..rows * o.ldo as usize)
        .map(|_| unit() * 2.0 - 1.0)
        .collect();
    let q_clip = vec![1.0f32; heads * dim];
    let rel_clip = vec![1.0f32; heads * n_rel];
    let rel_bias: Vec<f32> = (0..1024 * n_rel).map(|_| unit() * 0.2 - 0.1).collect();
    // Keys and values of magnitude one in binary16, signs and low bits
    // random: one host plane, uploaded once a cache.
    let plane: Vec<u16> = (0..depth * kv_heads * dim)
        .map(|_| {
            let u = unit();
            0x3800 | (((u * 65536.0) as u16) & 0x83FF)
        })
        .collect();
    let window_rows = std::env::var_os("LLMCUDA_BENCH_WINDOW").is_some();
    let mut caches: Vec<Buffer<u16>> = Vec::new();
    let mut ptrs = vec![0u64; rows * DEC_ROW_POINTERS];
    for t in 0..rows {
        for which in 0..2 {
            if window_rows && t > 0 {
                ptrs[t * DEC_ROW_POINTERS + which] = ptrs[which];
                continue;
            }
            let cache = Device::upload(&stream, &plane)?;
            ptrs[t * DEC_ROW_POINTERS + which] = Device::address(&cache, &stream).raw();
            caches.push(cache);
        }
    }
    let (d_proj, d_ptrs) = (
        Device::upload(&stream, &proj)?,
        Device::upload(&stream, &ptrs)?,
    );
    let positions: Vec<i32> = (0..rows)
        .map(|t| if window_rows { depth - rows + t } else { depth - 1 } as i32)
        .collect();
    let d_pos = Device::upload(&stream, &positions)?;
    // The step's packs, as `InklingDecode` cuts a window.
    let cap = kernels.rows_a_pack(heads, kv_heads, dim, n_rel);
    let mut packs: Vec<i32> = Vec::new();
    let mut at = 0;
    while window_rows && cap > 1 && at < rows {
        let keys = InklingDecodeKernels::full_span_keys(positions[at] as usize);
        let mut count = 1;
        while at + count < rows
            && count < cap
            && InklingDecodeKernels::full_span_keys(positions[at + count] as usize) == keys
        {
            count += 1;
        }
        packs.extend([at as i32, count as i32]);
        at += count;
    }
    // One pack of nothing stands in where there are none to upload.
    let d_packs = Device::upload(
        &stream,
        if packs.is_empty() {
            &[0, 0][..]
        } else {
            &packs
        },
    )?;
    let (d_q_clip, d_rel_clip, d_rel_bias) = (
        Device::upload(&stream, &q_clip)?,
        Device::upload(&stream, &rel_clip)?,
        Device::upload(&stream, &rel_bias)?,
    );
    let mut out = Device::alloc_zeros::<u16>(&stream, rows * heads * dim)?;
    let mut part = Device::alloc_zeros::<f32>(&stream, rows * heads * DEC_ATTN_PARTS * (dim + 2))?;
    {
        let module = Device::load(
            &ctx,
            &Device::compile(&ctx, CALIBRATE_SRC, "inkling attention calibrate")?,
        )?;
        let f = Device::kernel(&module, "stream_read_u4")?;
        let n = (plane.len() / 8) as i64;
        let mut sink = Device::alloc_zeros::<f32>(&stream, 1)?;
        let cfg = LaunchDims {
            grid_dim: (72 * 8, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let us = time(&ctx, &stream, 20, || {
            for cache in &caches {
                let mut b = Device::launch(&stream, &f);
                b.arg(cache).arg(&n).arg(&mut sink);
                // SAFETY: a grid-stride loop bounded by `n` 16-byte vectors
                // of a cache that long; `sink` is never written.
                unsafe { b.launch(cfg) }?;
            }
            Ok(())
        })?;
        info!(
            "calibration: a coalesced read of the {} caches streams {:.1} GB/s",
            caches.len(),
            (caches.len() * plane.len() * 2) as f64 / us / 1e3
        );
    }
    for round in 0..3 {
        for (name, mode, packed) in [
            ("scalar", DecodeAttention::Scalar, false),
            ("mma", DecodeAttention::Mma, false),
            ("packed", DecodeAttention::Mma, true),
        ] {
            if packed && packs.is_empty() {
                continue;
            }
            kernels.use_decode_attention(mode);
            for (layer, window, log) in [
                ("sliding", 1024usize, None),
                ("full", 0usize, Some((0.1f32, 8192.0f32))),
            ] {
                let reps = if window > 0 { 200 } else { 20 };
                let us = time(&ctx, &stream, reps, || {
                    kernels.attn(
                        &stream,
                        &d_proj,
                        &d_ptrs,
                        &d_pos,
                        &d_q_clip,
                        &d_rel_clip,
                        &d_rel_bias,
                        &mut part,
                        &mut out,
                        o,
                        heads,
                        kv_heads,
                        dim,
                        n_rel,
                        window,
                        1024,
                        22.627,
                        8.0,
                        log,
                        None,
                        rows,
                        false,
                        packed.then_some((&d_packs, packs.len() / 2)),
                    )?;
                    Ok(())
                })?;
                let keys = if window > 0 { window.min(depth) } else { depth };
                let bytes = (rows * keys * kv_heads * dim * 4) as f64;
                info!(
                    "round {round} {name:6} {layer:7} depth {depth} rows {rows}: {us:9.1} us, {:6.1} GB/s of cache",
                    bytes / us / 1e3
                );
            }
        }
    }
    drop(caches);
    Ok(())
}

pub fn main() {
    let args = llmcuda_log::init_from_args();
    if let Err(e) = run(&args) {
        error!("{e}");
        std::process::exit(1);
    }
}
