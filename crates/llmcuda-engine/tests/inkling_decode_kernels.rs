//! The fused `inkling2_loop` decode kernels, each against a host oracle on
//! synthetic operands, at the shapes the model's own short capture never
//! reaches: positions past the sliding window, caches longer than one scan
//! chunk, the logarithmic position scale switched on, several rows with
//! different positions in one launch.
//!
//! `inkling_forward.rs` runs these kernels inside the model, twelve positions
//! deep. This is where their branches are taken on purpose.
//!
//! SKIPS — reporting that it skipped — without a driver or a device.

use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaSlice};
use llmcuda_cuda::device::driver_available;
use llmcuda_cuda::kernels::inkling::{
    ControlWeights, DEC_ATTN_PARTS, DEC_ROW_POINTERS, DecodeAttention, InklingDecodeKernels,
    ProjOffsets,
};
use llmcuda_kernels::inkling as reference;
use llmcuda_kernels::rng::Xorshift64Star;

fn device() -> Option<Arc<CudaContext>> {
    if !driver_available() {
        println!("SKIPPED: no CUDA driver present");
        return None;
    }
    match Cuda::open(0) {
        Ok(c) => Some(c),
        Err(e) => {
            println!("SKIPPED: could not create a context on device 0: {e}");
            None
        }
    }
}

fn to_half(x: &[f32]) -> Vec<u16> {
    x.iter()
        .map(|v| half::f16::from_f32(*v).to_bits())
        .collect()
}

fn from_half(x: &[u16]) -> Vec<f32> {
    x.iter()
        .map(|h| half::f16::from_bits(*h).to_f32())
        .collect()
}

/// Largest absolute difference and `1 - cosine`.
/// Binary16 cache rows (`[rows][kv_heads * 128]`) as q8_0 cache rows —
/// every head's 128 codes, then its four block scales — quantized by the
/// CPU reference, and the binary16 values a reader converts them to.
fn q8_rows(cache: &[u16], kv_heads: usize) -> (Vec<u8>, Vec<u16>) {
    use llmcuda_kernels::quant::quantize_q8_0;
    let width = kv_heads * 128;
    let mut bytes = Vec::with_capacity(cache.len() / width * kv_heads * 136);
    let mut staged = Vec::with_capacity(cache.len());
    for row in cache.chunks_exact(width) {
        let mut scales = Vec::with_capacity(kv_heads * 8);
        for block in row.as_chunks::<32>().0 {
            let x: [f32; 32] = core::array::from_fn(|i| half::f16::from_bits(block[i]).to_f32());
            let q = quantize_q8_0(&x);
            bytes.extend(q.qs.iter().map(|v| *v as u8));
            scales.extend_from_slice(&q.d.to_bits().to_le_bytes());
            let d = q.d.to_f32();
            staged.extend(
                q.qs.iter()
                    .map(|v| half::f16::from_f32(f32::from(*v) * d).to_bits()),
            );
        }
        bytes.extend_from_slice(&scales);
    }
    (bytes, staged)
}

fn distance(got: &[f32], want: &[f64]) -> (f64, f64) {
    let (mut worst, mut dot, mut gg, mut ww) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for (g, w) in got.iter().zip(want) {
        let g = f64::from(*g);
        worst = worst.max((g - w).abs());
        dot += g * w;
        gg += g * g;
        ww += w * w;
    }
    (worst, 1.0 - dot / (gg.sqrt() * ww.sqrt()))
}

/// Row positions, window, extent, the logarithmic position scale, and the
/// caches' ring rows.
type AttentionCase = (
    &'static [usize],
    usize,
    usize,
    Option<(f32, f32)>,
    Option<usize>,
);

/// `ink_dec_attn`: clips, the position scale, the bias per distance, the
/// sink, the window, the scan in 256-key chunks and the output gate, for
/// rows at different depths of their own caches.
#[test]
fn decode_attention_matches_an_f64_oracle_past_the_window_and_the_chunk() {
    let Some(ctx) = device() else { return };
    let stream = Cuda::default_stream(&ctx);
    let kernels = InklingDecodeKernels::new(&ctx).expect("kernels load");
    let (heads, kv_heads, dim, n_rel) = (6usize, 2usize, 128usize, 16usize);
    let (qk_clip, rel_bound) = (22.627f32, 8.0f32);
    for mode in [DecodeAttention::Scalar, DecodeAttention::Mma] {
        kernels.use_decode_attention(mode);
        let mut rng = Xorshift64Star::new(0xdeca77);

        let cases: [AttentionCase; 9] = [
            // Sliding: one row before the window fills, one a chunk deep, one
            // past the window with four chunks to scan.
            (&[5, 300, 1500], 1024, 1024, None, None),
            // A window shorter than a chunk, cut mid-chunk.
            (&[0, 255, 256, 700], 100, 100, None, None),
            // Full attention with the position scale on (a floor small enough
            // that tau > 1 here) and a bias table shorter than the reach.
            (&[3, 64, 900], 0, 64, Some((0.1, 8.0)), None),
            // One row, exactly one full chunk.
            (&[255], 0, 1024, Some((0.1, 8192.0)), None),
            // Full attention deeper than one chunk a block: 2,049, 2,304 and
            // 5,000 positions are 9, 9 and 20 chunks over eight blocks, the
            // first two with a one-position and a whole last chunk.
            (&[2048, 2303, 4999], 0, 1024, Some((0.1, 512.0)), None),
            // Ring caches: one row not yet round the ring, two that are, one of
            // them with its window straddling the ring's end.
            (&[700, 3000, 5000], 1024, 1024, None, Some(2048)),
            (&[127, 128, 300], 100, 100, None, Some(128)),
            // Deep enough that the tensor-core path's spans are longer than
            // their floor: 40,000 positions over 128 spans, beside a row with
            // one key and a row a span and one key deep.
            (&[39999, 0, 256], 0, 1024, Some((0.1, 8192.0)), None),
            // A window that does not start on a multiple of eight keys.
            (&[1027, 1030, 9], 1024, 1024, None, Some(4096)),
        ];
        for (positions, window, extent, log, ring) in cases {
            let rows = positions.len();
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
            let ldo = o.ldo as usize;
            let proj = rng.vec_f32(rows * ldo, -3.0, 3.0);
            let q_clip = rng.vec_f32(heads * dim, 0.5, 1.5);
            let rel_clip = rng.vec_f32(heads * n_rel, 0.5, 4.0);
            let rel_bias = rng.vec_f32(extent * n_rel, -0.4, 0.4);

            // Each row its own caches, as long as its position needs.
            let mut caches: Vec<(Vec<u16>, Vec<u16>)> = Vec::new();
            let mut device_caches: Vec<(CudaSlice<u16>, CudaSlice<u16>)> = Vec::new();
            let mut ptrs = vec![0u64; rows * DEC_ROW_POINTERS];
            for (t, &p) in positions.iter().enumerate() {
                let len = (p + 1) * kv_heads * dim;
                let k = to_half(&rng.vec_f32(len, -2.0, 2.0));
                let v = to_half(&rng.vec_f32(len, -1.0, 1.0));
                // The device sees position j at row j % ring, the last `ring`
                // positions only; the oracle keeps the plain layout.
                let on_device = |cache: &[u16]| -> Vec<u16> {
                    let Some(ring) = ring else {
                        return cache.to_vec();
                    };
                    let row = kv_heads * dim;
                    let mut out = vec![0u16; ring * row];
                    for j in (p + 1).saturating_sub(ring)..=p {
                        out[(j % ring) * row..][..row].copy_from_slice(&cache[j * row..][..row]);
                    }
                    out
                };
                let (dk, dv) = (
                    Cuda::upload(&stream, &on_device(&k)).unwrap(),
                    Cuda::upload(&stream, &on_device(&v)).unwrap(),
                );
                ptrs[t * DEC_ROW_POINTERS] = Cuda::address(&dk, &stream).raw();
                ptrs[t * DEC_ROW_POINTERS + 1] = Cuda::address(&dv, &stream).raw();
                caches.push((k, v));
                device_caches.push((dk, dv));
            }

            let f = |h: u16| f64::from(half::f16::from_bits(h).to_f32());
            let scale = 1.0 / (dim as f64).sqrt();
            let mut want = vec![0.0f64; rows * heads * dim];
            for (t, &p) in positions.iter().enumerate() {
                let row = &proj[t * ldo..][..ldo];
                let tau = match log {
                    Some((alpha, floor)) => {
                        1.0 + f64::from(alpha) * ((p + 1) as f64 / f64::from(floor)).max(1.0).ln()
                    }
                    None => 1.0,
                };
                let lo = if window > 0 && p + 1 > window {
                    p + 1 - window
                } else {
                    0
                };
                let (k, v) = &caches[t];
                for h in 0..heads {
                    let kvh = h / (heads / kv_heads);
                    let clipped = |x: &[f32], scales: &[f32], bound: f32| -> Vec<f64> {
                        let v: Vec<f64> = x
                            .iter()
                            .zip(scales)
                            .map(|(a, b)| f64::from(*a) * f64::from(*b))
                            .collect();
                        let norm = v.iter().map(|a| a * a).sum::<f64>().sqrt();
                        let factor = (f64::from(bound) / (norm + 1e-6)).min(1.0) * tau;
                        v.iter().map(|a| a * factor).collect()
                    };
                    let q = clipped(
                        &row[o.q as usize + h * dim..][..dim],
                        &q_clip[h * dim..][..dim],
                        qk_clip,
                    );
                    let r = clipped(
                        &row[o.rel as usize + h * n_rel..][..n_rel],
                        &rel_clip[h * n_rel..][..n_rel],
                        rel_bound,
                    );
                    let sink = f64::from(row[o.sink as usize + h]);
                    let scores: Vec<f64> = (lo..=p)
                        .map(|j| {
                            let kr = &k[(j * kv_heads + kvh) * dim..][..dim];
                            let dot: f64 = q.iter().zip(kr).map(|(a, b)| a * f(*b)).sum();
                            let dist = p - j;
                            let bias: f64 = if dist < extent {
                                rel_bias[dist * n_rel..][..n_rel]
                                    .iter()
                                    .zip(&r)
                                    .map(|(b, x)| f64::from(*b) * x)
                                    .sum()
                            } else {
                                0.0
                            };
                            dot * scale + bias - sink
                        })
                        .collect();
                    let top = scores.iter().copied().fold(0.0f64, f64::max);
                    let denom = (-top).exp() + scores.iter().map(|s| (s - top).exp()).sum::<f64>();
                    let out = &mut want[(t * heads + h) * dim..][..dim];
                    for (j, s) in (lo..=p).zip(&scores) {
                        let w = (s - top).exp() / denom;
                        let vr = &v[(j * kv_heads + kvh) * dim..][..dim];
                        for (acc, x) in out.iter_mut().zip(vr) {
                            *acc += w * f(*x);
                        }
                    }
                    for (i, acc) in out.iter_mut().enumerate() {
                        let g = f64::from(row[o.gate as usize + h * dim + i]);
                        *acc /= 1.0 + (-g).exp();
                    }
                }
            }

            let d_proj = Cuda::upload(&stream, &proj).unwrap();
            let d_ptrs = Cuda::upload(&stream, &ptrs).unwrap();
            let pos: Vec<i32> = positions.iter().map(|p| *p as i32).collect();
            let d_pos = Cuda::upload(&stream, &pos).unwrap();
            let (d_q_clip, d_rel_clip, d_rel_bias) = (
                Cuda::upload(&stream, &q_clip).unwrap(),
                Cuda::upload(&stream, &rel_clip).unwrap(),
                Cuda::upload(&stream, &rel_bias).unwrap(),
            );
            let mut out = Cuda::alloc_zeros::<u16>(&stream, rows * heads * dim).unwrap();
            let mut part =
                Cuda::alloc_zeros::<f32>(&stream, rows * heads * DEC_ATTN_PARTS * (dim + 2))
                    .unwrap();
            kernels
                .attn(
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
                    extent,
                    qk_clip,
                    rel_bound,
                    log,
                    ring,
                    rows,
                    false,
                    None,
                )
                .unwrap();
            let got = from_half(&Cuda::download(&stream, &out).unwrap());
            drop(device_caches);
            // q8_0 caches: the tensor-core kernel over quantized rows gives
            // the bits it gives over binary16 rows holding f16(q * d), which
            // is what it converts each code to. Rings stay binary16 in the
            // engine, so the plain layout only.
            if mode == DecodeAttention::Mma && ring.is_none() {
                let mut run = |q8: bool| -> Vec<u16> {
                    let mut held = Vec::new();
                    let mut ptrs = vec![0u64; rows * DEC_ROW_POINTERS];
                    for (t, (k, v)) in caches.iter().enumerate() {
                        for (which, cache) in [k, v].into_iter().enumerate() {
                            let (bytes, staged) = q8_rows(cache, kv_heads);
                            let dev = if q8 {
                                Cuda::upload(&stream, &bytes).unwrap()
                            } else {
                                let raw: Vec<u8> =
                                    staged.iter().flat_map(|h| h.to_le_bytes()).collect();
                                Cuda::upload(&stream, &raw).unwrap()
                            };
                            ptrs[t * DEC_ROW_POINTERS + which] = Cuda::address(&dev, &stream).raw();
                            held.push(dev);
                        }
                    }
                    let d_ptrs = Cuda::upload(&stream, &ptrs).unwrap();
                    let mut out = Cuda::alloc_zeros::<u16>(&stream, rows * heads * dim).unwrap();
                    kernels
                        .attn(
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
                            extent,
                            qk_clip,
                            rel_bound,
                            log,
                            ring,
                            rows,
                            q8,
                            None,
                        )
                        .unwrap();
                    let bits = Cuda::download(&stream, &out).unwrap();
                    drop(held);
                    bits
                };
                let (quantized, dequantized) = (run(true), run(false));
                assert!(
                    quantized == dequantized,
                    "q8_0 caches at {positions:?} differ from binary16 caches of the same values"
                );
                assert!(quantized.iter().any(|h| *h != 0));
            }
            let (worst, one_minus_cos) = distance(&got, &want);
            println!(
                "decode attention {mode:?} positions {positions:?} window {window} extent {extent} log {log:?} ring {ring:?}: max_abs {worst:.3e} 1-cos {one_minus_cos:.3e}"
            );
            // The result is binary16 of a value within +-1: half an ulp is at
            // most 2.4e-4, and the fp32 sums behind it add ~1e-5.
            assert!(worst < 4e-4, "max-abs {worst}");
            assert!(one_minus_cos < 2e-7, "1 - cosine {one_minus_cos}");
        }
    }
}

/// `ink_dec_kv`: a sequence fed a row at a time through the carried
/// convolution, the key clip and the value norm, lands in the cache as the
/// reference's whole-sequence convolution does — static taps and
/// input-dependent ones, two rows with their own carries in one launch.
#[test]
fn decode_keys_and_values_match_the_reference_convolution_step_by_step() {
    let Some(ctx) = device() else { return };
    let stream = Cuda::default_stream(&ctx);
    let kernels = InklingDecodeKernels::new(&ctx).expect("kernels load");
    let (kv_heads, dim, taps, steps, rows) = (4usize, 64usize, 4usize, 9usize, 2usize);
    let channels = kv_heads * dim;
    let (clip, eps) = (6.0f32, 1e-6f32);
    let mut rng = Xorshift64Star::new(0xc0de);

    // A ring shorter than the sequence: the last step lands on row 0.
    for (dynamic, ring) in [(false, None), (true, None), (true, Some(8usize))] {
        let k_conv = rng.vec_f32(channels * taps, -0.5, 0.5);
        let v_conv = rng.vec_f32(channels * taps, -0.5, 0.5);
        let o = ProjOffsets {
            ldo: (2 * channels + 2 * kv_heads * taps) as i32,
            q: 0,
            rel: 0,
            sink: 0,
            gate: 0,
            k: 0,
            v: channels as i32,
            k_taps: if dynamic { 2 * channels as i32 } else { -1 },
            v_taps: if dynamic {
                (2 * channels + kv_heads * taps) as i32
            } else {
                -1
            },
        };
        let ldo = o.ldo as usize;
        // [row][step][ldo]: each row its own sequence of projections.
        let proj: Vec<Vec<f32>> = (0..rows)
            .map(|_| rng.vec_f32(steps * ldo, -1.0, 1.0))
            .collect();

        let mut ptrs = vec![0u64; rows * DEC_ROW_POINTERS];
        let mut state = Vec::new();
        for t in 0..rows {
            let k = Cuda::alloc_zeros::<u16>(&stream, steps * channels).unwrap();
            let v = Cuda::alloc_zeros::<u16>(&stream, steps * channels).unwrap();
            let kc = Cuda::alloc_zeros::<f32>(&stream, channels * (taps - 1)).unwrap();
            let vc = Cuda::alloc_zeros::<f32>(&stream, channels * (taps - 1)).unwrap();
            let at = t * DEC_ROW_POINTERS;
            ptrs[at] = Cuda::address(&k, &stream).raw();
            ptrs[at + 1] = Cuda::address(&v, &stream).raw();
            ptrs[at + 2] = Cuda::address(&kc, &stream).raw();
            ptrs[at + 3] = Cuda::address(&vc, &stream).raw();
            state.push((k, v, kc, vc));
        }
        let d_ptrs = Cuda::upload(&stream, &ptrs).unwrap();
        let (d_k_conv, d_v_conv) = (
            Cuda::upload(&stream, &k_conv).unwrap(),
            Cuda::upload(&stream, &v_conv).unwrap(),
        );
        for step in 0..steps {
            let mut this = Vec::with_capacity(rows * ldo);
            for row in &proj {
                this.extend_from_slice(&row[step * ldo..][..ldo]);
            }
            let d_proj = Cuda::upload(&stream, &this).unwrap();
            let d_pos = Cuda::upload(&stream, &vec![step as i32; rows]).unwrap();
            kernels
                .kv(
                    &stream, &d_proj, &d_ptrs, &d_pos, &d_k_conv, &d_v_conv, o, kv_heads, dim,
                    taps, clip, eps, ring, None, rows,
                )
                .unwrap();
        }

        for (t, row) in proj.iter().enumerate() {
            let column = |offset: usize, width: usize| -> Vec<f32> {
                (0..steps)
                    .flat_map(|s| row[s * ldo + offset..][..width].to_vec())
                    .collect()
            };
            let (k_raw, v_raw) = (column(0, channels), column(channels, channels));
            let k_taps = column(2 * channels, kv_heads * taps);
            let v_taps = column(2 * channels + kv_heads * taps, kv_heads * taps);
            let mut k_want = reference::convolve(
                &k_raw,
                channels,
                &k_conv,
                taps,
                dynamic.then_some((&k_taps[..], kv_heads)),
            );
            reference::clip(&mut k_want, dim, None, kv_heads, clip);
            let mut v_want = reference::convolve(
                &v_raw,
                channels,
                &v_conv,
                taps,
                dynamic.then_some((&v_taps[..], kv_heads)),
            );
            for group in v_want.chunks_mut(dim) {
                let mean = group.iter().map(|x| x * x).sum::<f32>() / dim as f32;
                let inv = 1.0 / (mean + eps).sqrt();
                for x in group.iter_mut() {
                    *x *= inv;
                }
            }
            for (name, cache, want) in [
                ("keys", &state[t].0, &k_want),
                ("values", &state[t].1, &v_want),
            ] {
                let got = from_half(&Cuda::download(&stream, cache).unwrap());
                // In a ring, row r holds the newest step that maps to it.
                let rows_kept = ring.unwrap_or(steps);
                let mut want64 = vec![0.0f64; rows_kept * channels];
                for step in 0..steps {
                    let at = step % rows_kept;
                    for (o, x) in want64[at * channels..][..channels]
                        .iter_mut()
                        .zip(&want[step * channels..][..channels])
                    {
                        *o = f64::from(*x);
                    }
                }
                let got = &got[..rows_kept * channels];
                let want = want64;
                let (worst, one_minus_cos) = distance(got, &want);
                println!(
                    "decode {name} row {t} dynamic {dynamic} ring {ring:?}: max_abs {worst:.3e} 1-cos {one_minus_cos:.3e}"
                );
                // binary16 of values a few units wide: half an ulp at 4 is
                // 9.8e-4.
                assert!(worst < 1.5e-3, "{name}: max-abs {worst}");
                assert!(one_minus_cos < 2e-7, "{name}: 1 - cosine {one_minus_cos}");
            }
        }
    }
}

fn rms_weighted(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let mean = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let inv = 1.0 / (mean + eps).sqrt();
    x.iter().zip(w).map(|(v, w)| v * inv * w).collect()
}

/// Three controllers' weights, each tensor the three concatenated as the
/// kernels take them, and the reference's view of each.
struct Controllers {
    down: Vec<f32>,
    gain: Vec<f32>,
    forget: Vec<f32>,
    each: Vec<reference::Controller>,
}

fn controllers(rng: &mut Xorshift64Star, count: usize, n: usize, rank: usize) -> Controllers {
    let mut c = Controllers {
        down: Vec::new(),
        gain: Vec::new(),
        forget: Vec::new(),
        each: Vec::new(),
    };
    for _ in 0..count {
        let down = rng.vec_f32(rank * 2 * n, -0.05, 0.05);
        let gain = rng.vec_f32(n * rank, -0.3, 0.3);
        let forget = rng.vec_f32(n * rank, -0.3, 0.3);
        c.down.extend_from_slice(&down);
        c.gain.extend_from_slice(&gain);
        c.forget.extend_from_slice(&forget);
        c.each.push(reference::Controller {
            down: Arc::new(down),
            gain: Arc::new(gain),
            forget: Arc::new(forget),
        });
    }
    c
}

/// `ink_dec_inputs` with `ink_dec_gate`, `ink_dec_ctrl` and `ink_dec_norm`:
/// a layer's attention inputs in each of the shapes a layer has — no mixing
/// query, one (sliding) or three (full), with and without loop messages —
/// against the reference's mix, control and norm.
#[test]
fn decode_attention_inputs_match_the_reference_mix_control_and_norm() {
    let Some(ctx) = device() else { return };
    let stream = Cuda::default_stream(&ctx);
    let kernels = InklingDecodeKernels::new(&ctx).expect("kernels load");
    let (n, rank, states, rows, eps) = (320usize, 16usize, 3usize, 2usize, 1e-6f32);
    let mut rng = Xorshift64Star::new(0x1217);

    // (mixing queries, norm weights, loop messages)
    for (n_queries, n_norms, looped) in [
        (0usize, 1usize, false),
        (1, 1, false),
        (3, 3, false),
        (1, 1, true),
        (3, 3, true),
    ] {
        let cur = rng.vec_f32(rows * n, -2.0, 2.0);
        let stack = rng.vec_f32(states * rows * n, -2.0, 2.0);
        let queries = rng.vec_f32(n_queries.max(1) * n, -1.0, 1.0);
        let msgs = rng.vec_f32(3 * rows * n, -2.0, 2.0);
        let norms = rng.vec_f32(n_norms * n, 0.5, 1.5);
        let ctrl = controllers(&mut rng, 3, n, rank);

        // What the reference makes of each row.
        let planes = if looped { 3 } else { n_queries.max(1) };
        let mut want = vec![0.0f64; planes * rows * n];
        for t in 0..rows {
            let row = &cur[t * n..][..n];
            let blocks: Vec<&[f32]> = (0..states)
                .map(|s| &stack[(s * rows + t) * n..][..n])
                .collect();
            let mixed: Vec<Vec<f32>> = if n_queries == 0 {
                vec![row.to_vec()]
            } else {
                reference::mix(&blocks, row, &queries[..n_queries * n])
            };
            for j in 0..planes {
                let source = &mixed[j.min(mixed.len() - 1)];
                let x = if looped {
                    reference::control(source, &msgs[(j * rows + t) * n..][..n], &ctrl.each[j])
                } else {
                    source.clone()
                };
                let weight = &norms[j.min(n_norms - 1) * n..][..n];
                for (o, v) in want[(j * rows + t) * n..][..n]
                    .iter_mut()
                    .zip(rms_weighted(&x, weight, eps))
                {
                    *o = f64::from(v);
                }
            }
        }

        let (d_cur, d_stack, d_queries, d_msgs, d_norms) = (
            Cuda::upload(&stream, &cur).unwrap(),
            Cuda::upload(&stream, &stack).unwrap(),
            Cuda::upload(&stream, &queries).unwrap(),
            Cuda::upload(&stream, &msgs).unwrap(),
            Cuda::upload(&stream, &norms).unwrap(),
        );
        let (d_down, d_gain, d_forget) = (
            Cuda::upload(&stream, &ctrl.down).unwrap(),
            Cuda::upload(&stream, &ctrl.gain).unwrap(),
            Cuda::upload(&stream, &ctrl.forget).unwrap(),
        );
        let mut work = Cuda::alloc_zeros::<f32>(&stream, 3 * rows * n).unwrap();
        let mut out = Cuda::alloc_zeros::<u16>(&stream, 3 * rows * n).unwrap();
        let mut inv = Cuda::alloc_zeros::<f32>(&stream, rows * 6).unwrap();
        let mut gate = Cuda::alloc_zeros::<f32>(&stream, rows * 3 * rank).unwrap();
        let distinct = kernels
            .inputs(
                &stream,
                &d_cur,
                &d_stack,
                (n_queries > 0).then_some((&d_queries, n_queries)),
                looped.then_some(&d_msgs),
                &d_norms,
                &mut work,
                &mut out,
                &mut inv,
                n,
                states,
                eps,
                rows,
            )
            .unwrap();
        assert_eq!(distinct, planes);
        if looped {
            kernels
                .control(
                    &stream,
                    &mut work,
                    &d_msgs,
                    ControlWeights {
                        down: &d_down,
                        gain: &d_gain,
                        forget: &d_forget,
                        rank,
                    },
                    &d_norms,
                    &mut out,
                    &inv,
                    &mut gate,
                    n,
                    3,
                    eps,
                    false,
                    rows,
                )
                .unwrap();
        }
        let got = from_half(&Cuda::download(&stream, &out).unwrap()[..planes * rows * n]);
        let (worst, one_minus_cos) = distance(&got, &want);
        println!(
            "decode inputs queries {n_queries} norms {n_norms} looped {looped}: max_abs {worst:.3e} 1-cos {one_minus_cos:.3e}"
        );
        // binary16 of normalized values times a weight up to 1.5, which
        // reach past 4: half an ulp in [4, 8) is 1.95e-3, and the fp32
        // behind it adds a few 1e-6.
        assert!(worst < 2.2e-3, "max-abs {worst}");
        assert!(one_minus_cos < 2e-7, "1 - cosine {one_minus_cos}");
    }
}

/// `ink_dec_ffn_in`, the feed-forward controller, `ink_dec_router`,
/// `ink_dec_route` and `ink_dec_ffn_out` over three steps of two rows: the
/// carried output convolutions, the residual with and without a new
/// residual block, the mix, the norm in both layouts, the routing, and the
/// layer tail, against the reference.
#[test]
fn decode_feed_forward_glue_matches_the_reference_step_by_step() {
    let Some(ctx) = device() else { return };
    let stream = Cuda::default_stream(&ctx);
    let kernels = InklingDecodeKernels::new(&ctx).expect("kernels load");
    let (n, rank, states, rows, taps, steps) = (320usize, 16usize, 2usize, 2usize, 4usize, 3usize);
    let (experts, topk, eps, weight_scale) = (64usize, 8usize, 1e-6f32, 8.0f32);
    let mut rng = Xorshift64Star::new(0xffe1);

    // (opens a residual block, loop message, byte-order output)
    for (opens, looped, byte_order) in [
        (false, false, false),
        (true, false, true),
        (false, true, true),
        (true, true, false),
    ] {
        let attn_conv = rng.vec_f32(n * taps, -0.5, 0.5);
        let ffn_conv = rng.vec_f32(n * taps, -0.5, 0.5);
        let query = rng.vec_f32(n, -1.0, 1.0);
        let norm_w = rng.vec_f32(n, 0.5, 1.5);
        let router = rng.vec_f32(experts * n, -0.2, 0.2);
        let bias = rng.vec_f32(experts, -0.05, 0.05);
        let ctrl = controllers(&mut rng, 1, n, rank);
        // The residual blocks so far; an opening layer appends its input.
        let mut stack = rng.vec_f32((states + 1) * rows * n, -2.0, 2.0);
        // Per step: the attention output, the layer input, the message, and
        // the weighted expert outputs.
        let o_raw: Vec<Vec<f32>> = (0..steps)
            .map(|_| rng.vec_f32(rows * n, -2.0, 2.0))
            .collect();
        let input: Vec<Vec<f32>> = (0..steps)
            .map(|_| rng.vec_f32(rows * n, -2.0, 2.0))
            .collect();
        let msg: Vec<Vec<f32>> = (0..steps)
            .map(|_| rng.vec_f32(rows * n, -2.0, 2.0))
            .collect();
        let partial: Vec<Vec<f32>> = (0..steps)
            .map(|_| rng.vec_f32(rows * topk * n, -0.5, 0.5))
            .collect();

        let mut ptrs = vec![0u64; rows * DEC_ROW_POINTERS];
        let mut carries = Vec::new();
        for t in 0..rows {
            let a = Cuda::alloc_zeros::<f32>(&stream, n * (taps - 1)).unwrap();
            let f = Cuda::alloc_zeros::<f32>(&stream, n * (taps - 1)).unwrap();
            ptrs[t * DEC_ROW_POINTERS + 4] = Cuda::address(&a, &stream).raw();
            ptrs[t * DEC_ROW_POINTERS + 5] = Cuda::address(&f, &stream).raw();
            carries.push((a, f));
        }
        let d_ptrs = Cuda::upload(&stream, &ptrs).unwrap();
        let (d_attn_conv, d_ffn_conv, d_query, d_norm, d_router, d_bias) = (
            Cuda::upload(&stream, &attn_conv).unwrap(),
            Cuda::upload(&stream, &ffn_conv).unwrap(),
            Cuda::upload(&stream, &query).unwrap(),
            Cuda::upload(&stream, &norm_w).unwrap(),
            Cuda::upload(&stream, &router).unwrap(),
            Cuda::upload(&stream, &bias).unwrap(),
        );
        let (d_down, d_gain, d_forget) = (
            Cuda::upload(&stream, &ctrl.down).unwrap(),
            Cuda::upload(&stream, &ctrl.gain).unwrap(),
            Cuda::upload(&stream, &ctrl.forget).unwrap(),
        );
        let mut d_stack = Cuda::upload(&stream, &stack).unwrap();
        let mut ffn_inp = Cuda::alloc_zeros::<f32>(&stream, rows * n).unwrap();
        let mut work = Cuda::alloc_zeros::<f32>(&stream, rows * n).unwrap();
        let mut out = Cuda::alloc_zeros::<u16>(&stream, rows * n).unwrap();
        let mut inv = Cuda::alloc_zeros::<f32>(&stream, rows * 2).unwrap();
        let mut gate = Cuda::alloc_zeros::<f32>(&stream, rows * rank).unwrap();
        let mut logits = Cuda::alloc_zeros::<f32>(&stream, rows * experts).unwrap();
        let mut ids = Cuda::alloc_zeros::<i32>(&stream, rows * topk).unwrap();
        let mut weights = Cuda::alloc_zeros::<f32>(&stream, rows * topk).unwrap();
        let mut h = Cuda::alloc_zeros::<f32>(&stream, rows * n).unwrap();

        // The reference convolves each row's whole sequence at once.
        let sequence = |per_step: &[Vec<f32>], t: usize, width: usize| -> Vec<f32> {
            per_step
                .iter()
                .flat_map(|s| s[t * width..][..width].to_vec())
                .collect()
        };
        let attn_out: Vec<Vec<f32>> = (0..rows)
            .map(|t| reference::convolve(&sequence(&o_raw, t, n), n, &attn_conv, taps, None))
            .collect();
        let summed: Vec<Vec<f32>> = partial
            .iter()
            .map(|p| {
                let mut sum = vec![0.0f32; rows * n];
                for t in 0..rows {
                    for j in 0..topk {
                        for i in 0..n {
                            sum[t * n + i] += p[(t * topk + j) * n + i];
                        }
                    }
                }
                sum
            })
            .collect();
        let ffn_out: Vec<Vec<f32>> = (0..rows)
            .map(|t| reference::convolve(&sequence(&summed, t, n), n, &ffn_conv, taps, None))
            .collect();

        let mut worst = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for step in 0..steps {
            let (d_o_raw, d_input, d_msg, d_partial) = (
                Cuda::upload(&stream, &o_raw[step]).unwrap(),
                Cuda::upload(&stream, &input[step]).unwrap(),
                Cuda::upload(&stream, &msg[step]).unwrap(),
                Cuda::upload(&stream, &partial[step]).unwrap(),
            );
            kernels
                .ffn_in(
                    &stream,
                    &d_o_raw,
                    &d_input,
                    &d_attn_conv,
                    &d_ptrs,
                    &mut d_stack,
                    &d_query,
                    looped.then_some(&d_msg),
                    &d_norm,
                    &mut ffn_inp,
                    &mut work,
                    &mut out,
                    &mut inv,
                    n,
                    states,
                    opens,
                    taps,
                    byte_order,
                    eps,
                    None,
                    rows,
                )
                .unwrap();
            if looped {
                kernels
                    .control(
                        &stream,
                        &mut work,
                        &d_msg,
                        ControlWeights {
                            down: &d_down,
                            gain: &d_gain,
                            forget: &d_forget,
                            rank,
                        },
                        &d_norm,
                        &mut out,
                        &inv,
                        &mut gate,
                        n,
                        1,
                        eps,
                        byte_order,
                        rows,
                    )
                    .unwrap();
            }
            kernels
                .route(
                    &stream,
                    &work,
                    &d_router,
                    &d_bias,
                    &mut logits,
                    &mut ids,
                    &mut weights,
                    n,
                    experts,
                    topk,
                    weight_scale,
                    rows,
                )
                .unwrap();
            kernels
                .ffn_out(
                    &stream,
                    &d_partial,
                    &ffn_inp,
                    &d_ffn_conv,
                    &d_ptrs,
                    &mut h,
                    n,
                    topk,
                    taps,
                    None,
                    rows,
                )
                .unwrap();

            let got_inp = Cuda::download(&stream, &ffn_inp).unwrap();
            let got_x = Cuda::download(&stream, &work).unwrap();
            let got_half = from_half(&Cuda::download(&stream, &out).unwrap());
            let got_ids = Cuda::download(&stream, &ids).unwrap();
            let got_weights = Cuda::download(&stream, &weights).unwrap();
            let got_h = Cuda::download(&stream, &h).unwrap();
            for t in 0..rows {
                let a = &attn_out[t][step * n..][..n];
                let inp = &input[step][t * n..][..n];
                if opens {
                    stack[(states * rows + t) * n..][..n].copy_from_slice(inp);
                }
                let want_inp: Vec<f32> = if opens {
                    a.to_vec()
                } else {
                    inp.iter().zip(a).map(|(x, y)| x + y).collect()
                };
                let live = states + usize::from(opens);
                let blocks: Vec<&[f32]> = (0..live)
                    .map(|s| &stack[(s * rows + t) * n..][..n])
                    .collect();
                let mixed = reference::mix(&blocks, &want_inp, &query).remove(0);
                let x = if looped {
                    reference::control(&mixed, &msg[step][t * n..][..n], &ctrl.each[0])
                } else {
                    mixed
                };
                let x = rms_weighted(&x, &norm_w, eps);
                let as_f64 = |v: &[f32]| v.iter().map(|x| f64::from(*x)).collect::<Vec<f64>>();
                worst.0 = worst
                    .0
                    .max(distance(&got_inp[t * n..][..n], &as_f64(&want_inp)).0);
                worst.1 = worst.1.max(distance(&got_x[t * n..][..n], &as_f64(&x)).0);
                // The binary16 copy, in byte order when asked: element i of a
                // 16-element group at pair i & 7, half i >> 3.
                for (i, v) in x.iter().enumerate() {
                    let at = if byte_order {
                        (i & !15) + ((i & 7) << 1) + ((i & 15) >> 3)
                    } else {
                        i
                    };
                    let err = (f64::from(got_half[t * n + at]) - f64::from(*v)).abs();
                    worst.2 = worst.2.max(err);
                }

                // Routing from the device's own fp32 row, so a near-tie in
                // the oracle's slightly different row cannot flip it.
                let row = &got_x[t * n..][..n];
                let probs: Vec<f32> = (0..experts)
                    .map(|e| {
                        let logit: f32 = router[e * n..][..n]
                            .iter()
                            .zip(row)
                            .map(|(w, v)| w * v)
                            .sum();
                        1.0 / (1.0 + (-logit).exp())
                    })
                    .collect();
                let mut order: Vec<usize> = (0..experts).collect();
                order.sort_by(|a, b| {
                    (probs[*b] + bias[*b])
                        .total_cmp(&(probs[*a] + bias[*a]))
                        .then(a.cmp(b))
                });
                order.truncate(topk);
                let sum: f32 = order.iter().map(|e| probs[*e]).sum::<f32>() + 1e-20;
                let got: Vec<usize> = got_ids[t * topk..][..topk]
                    .iter()
                    .map(|e| *e as usize)
                    .collect();
                assert_eq!(got, order, "step {step} row {t}: routed experts");
                for (j, e) in order.iter().enumerate() {
                    let want = probs[*e] / sum * weight_scale;
                    assert!(
                        (got_weights[t * topk + j] - want).abs() < 1e-4,
                        "step {step} row {t}: weight {j}"
                    );
                }

                let want_h: Vec<f64> = want_inp
                    .iter()
                    .zip(&ffn_out[t][step * n..][..n])
                    .map(|(x, y)| f64::from(*x) + f64::from(*y))
                    .collect();
                worst.3 = worst.3.max(distance(&got_h[t * n..][..n], &want_h).0);
            }
        }
        println!(
            "decode ffn opens {opens} looped {looped} byte-order {byte_order}: ffn input {:.3e}, normed {:.3e}, its binary16 {:.3e}, layer output {:.3e} (max-abs)",
            worst.0, worst.1, worst.2, worst.3
        );
        assert!(worst.0 < 2e-5, "ffn input {}", worst.0);
        assert!(worst.1 < 2e-4, "normed row {}", worst.1);
        // Half an ulp of binary16 in [4, 8), as above.
        assert!(worst.2 < 2.2e-3, "binary16 row {}", worst.2);
        assert!(worst.3 < 2e-5, "layer output {}", worst.3);
    }
}

/// The q8_0 cache writers against the CPU port of llama.cpp's
/// `quantize_row_q8_0_ref`, byte for byte — the prefill one over a run of
/// rows, the decode one a row a sequence at its own position, in a cache of
/// every position and in a ring — and the prefill attention over q8_0
/// caches against itself over binary16 caches holding `f16(q * d)`, and
/// over a q8_0 ring, bit for bit.
#[test]
fn q8_caches_hold_the_reference_bytes_and_read_as_their_binary16_values() {
    use llmcuda_cuda::kernels::inkling::{InklingKernels, kv_q8_row_bytes};
    let Some(ctx) = device() else { return };
    let stream = Cuda::default_stream(&ctx);
    let prefill = InklingKernels::new(&ctx).expect("kernels load");
    let decode = InklingDecodeKernels::new(&ctx).expect("kernels load");
    let (heads, kv_heads, dim) = (6usize, 2usize, 128usize);
    let (width, row_bytes) = (kv_heads * dim, kv_q8_row_bytes(kv_heads));
    let mut rng = Xorshift64Star::new(0x9a8);

    // Rows with a zero block, a block of one large value and ordinary ones.
    let rows = 37usize;
    let mut plain = rng.vec_f32(rows * width, -3.0, 3.0);
    plain[width..width + 32].fill(0.0);
    plain[2 * width + 40] = 900.0;
    let cache = to_half(&plain);
    let (want_bytes, staged) = q8_rows(&cache, kv_heads);
    let src = Cuda::upload(&stream, &cache).unwrap();
    let as_bytes =
        |units: &[u16]| -> Vec<u8> { units.iter().flat_map(|h| h.to_le_bytes()).collect() };

    // Prefill: rows 5.. of the source into rows 3.. of a longer cache.
    let mut dst = Cuda::alloc_zeros::<u16>(&stream, (rows + 3) * row_bytes / 2).unwrap();
    prefill
        .kv_q8_rows(&stream, &src, 5, &mut dst, 3, rows - 5, kv_heads)
        .unwrap();
    let got = as_bytes(&Cuda::download(&stream, &dst).unwrap());
    assert!(got[..3 * row_bytes].iter().all(|b| *b == 0));
    assert!(
        got[3 * row_bytes..(rows - 2) * row_bytes] == want_bytes[5 * row_bytes..],
        "the prefill q8_0 writer differs from quantize_row_q8_0_ref"
    );
    assert!(got[(rows - 2) * row_bytes..].iter().all(|b| *b == 0));

    // Decode: three source rows, each to its own cache at its own position,
    // and into rings of eight rows at the position's row there.
    let positions = [4i32, 0, 9];
    for ring in [None, Some(8usize)] {
        let targets: Vec<CudaSlice<u16>> = (0..3)
            .map(|_| Cuda::alloc_zeros::<u16>(&stream, 10 * row_bytes / 2).unwrap())
            .collect();
        for which in 0..2 {
            let mut ptrs = vec![0u64; 3 * DEC_ROW_POINTERS];
            for (t, target) in targets.iter().enumerate() {
                ptrs[t * DEC_ROW_POINTERS + which] = Cuda::address(target, &stream).raw();
            }
            let d_ptrs = Cuda::upload(&stream, &ptrs).unwrap();
            let d_pos = Cuda::upload(&stream, &positions).unwrap();
            let first = 7 + which;
            let three = Cuda::upload(&stream, &cache[first * width..(first + 3) * width]).unwrap();
            decode
                .kv_q8(&stream, &three, &d_ptrs, &d_pos, which, kv_heads, ring, 3)
                .unwrap();
            for (t, target) in targets.iter().enumerate() {
                let got = as_bytes(&Cuda::download(&stream, target).unwrap());
                let position = positions[t] as usize;
                let at = ring.map_or(position, |ring| position % ring) * row_bytes;
                assert!(
                    got[at..at + row_bytes] == want_bytes[(first + t) * row_bytes..][..row_bytes],
                    "the decode q8_0 writer (ring {ring:?}) differs from quantize_row_q8_0_ref"
                );
            }
        }
    }

    // Prefill attention, full and sliding, 21 rows from position 16.
    let (tokens, first, extent) = (21usize, 16usize, 24usize);
    assert!(first + tokens <= rows);
    let q = Cuda::upload(&stream, &rng.vec_f32(tokens * heads * dim, -1.0, 1.0)).unwrap();
    let r = Cuda::upload(&stream, &rng.vec_f32(tokens * heads * 16, -1.0, 1.0)).unwrap();
    let sink = Cuda::upload(&stream, &rng.vec_f32(tokens * heads, -0.5, 0.5)).unwrap();
    let rel_bias = Cuda::upload(&stream, &rng.vec_f32(extent * 16, -0.4, 0.4)).unwrap();
    let pos = Cuda::upload(&stream, &[first as i32]).unwrap();
    let (v_bytes, v_staged) = q8_rows(&to_half(&rng.vec_f32(rows * width, -1.0, 1.0)), kv_heads);
    let units = |bytes: &[u8]| -> Vec<u16> {
        bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| u16::from_le_bytes(*b))
            .collect()
    };
    for window in [0usize, 10] {
        let run = |q8: bool, ring: Option<usize>| -> Vec<u32> {
            let (k, v) = if q8 {
                (units(&want_bytes), units(&v_bytes))
            } else {
                (staged.clone(), v_staged.clone())
            };
            // A ring holds position j at row j % ring: the last `ring`
            // positions, moved to their rows.
            let place = |all: Vec<u16>| match ring {
                None => all,
                Some(ring) => {
                    let row = all.len() / rows;
                    let mut held = vec![0u16; ring * row];
                    for j in rows - ring..rows {
                        held[(j % ring) * row..][..row].copy_from_slice(&all[j * row..][..row]);
                    }
                    held
                }
            };
            let (k, v) = (place(k), place(v));
            let (k, v) = (
                Cuda::upload(&stream, &k).unwrap(),
                Cuda::upload(&stream, &v).unwrap(),
            );
            let mut out = Cuda::alloc_zeros::<f32>(&stream, tokens * heads * dim).unwrap();
            prefill
                .attn_fused(
                    &stream, &q, &k, &v, &r, &sink, &rel_bias, &mut out, &pos, window, extent,
                    heads, kv_heads, tokens, ring, q8,
                )
                .unwrap();
            Cuda::download(&stream, &out)
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect()
        };
        let (quantized, dequantized) = (run(true, None), run(false, None));
        assert!(
            quantized == dequantized,
            "window {window}: q8_0 caches differ from binary16 caches of the same values"
        );
        assert!(quantized.iter().any(|b| *b != 0));
        // A sliding window reaches back from position 16 to 7, inside a
        // ring of 32 rows holding positions 5..37.
        if window > 0 {
            assert!(
                run(true, Some(32)) == quantized,
                "window {window}: a q8_0 ring reads otherwise than a cache of every position"
            );
        }
    }
}

/// A verify window's rows packed into one walk of their cache are each
/// row's own walk to the bit: binary16 and q8_0 caches, one span and many,
/// a row a span starts past, and a window across a change in the span
/// length, where the packs must break.
#[test]
fn packed_window_rows_are_each_rows_own_bits() {
    let Some(ctx) = device() else { return };
    let stream = Cuda::default_stream(&ctx);
    let kernels = InklingDecodeKernels::new(&ctx).unwrap();
    let (heads, kv_heads, dim, n_rel) = (24usize, 8usize, 128usize, 16usize);
    let cap = kernels.rows_a_pack(heads, kv_heads, dim, n_rel);
    if cap == 1 {
        println!("SKIPPED: this backend has no packed decode attention");
        return;
    }
    let mut rng = Xorshift64Star::new(0x5eed_0f9a_c6d1);
    let mut unit = move || rng.next_f32();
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
    let q_clip = vec![1.0f32; heads * dim];
    let rel_clip = vec![1.0f32; heads * n_rel];
    let rel_bias: Vec<f32> = (0..1024 * n_rel).map(|_| unit() * 0.2 - 0.1).collect();
    let (d_q_clip, d_rel_clip, d_rel_bias) = (
        Cuda::upload(&stream, &q_clip).unwrap(),
        Cuda::upload(&stream, &rel_clip).unwrap(),
        Cuda::upload(&stream, &rel_bias).unwrap(),
    );
    // First positions of eight-row windows: one span; several, with the
    // last row opening a span the others start before; and across 16,384,
    // where a span grows from 128 keys to 136.
    for first in [3usize, 5117, 16380] {
        let rows = 8;
        let depth = first + rows;
        let cache: Vec<f32> = (0..depth * kv_heads * dim)
            .map(|_| unit() * 2.0 - 1.0)
            .collect();
        let values: Vec<f32> = (0..depth * kv_heads * dim)
            .map(|_| unit() * 2.0 - 1.0)
            .collect();
        let (k16, v16) = (to_half(&cache), to_half(&values));
        let proj: Vec<f32> = (0..rows * o.ldo as usize)
            .map(|_| unit() * 2.0 - 1.0)
            .collect();
        let d_proj = Cuda::upload(&stream, &proj).unwrap();
        let positions: Vec<i32> = (0..rows).map(|t| (first + t) as i32).collect();
        let d_pos = Cuda::upload(&stream, &positions).unwrap();
        let mut packs: Vec<i32> = Vec::new();
        let mut at = 0;
        while at < rows {
            let keys = InklingDecodeKernels::full_span_keys(first + at);
            let mut count = 1;
            while at + count < rows
                && count < cap
                && InklingDecodeKernels::full_span_keys(first + at + count) == keys
            {
                count += 1;
            }
            packs.extend([at as i32, count as i32]);
            at += count;
        }
        let d_packs = Cuda::upload(&stream, &packs).unwrap();
        for q8 in [false, true] {
            let (k_bytes, v_bytes): (Vec<u8>, Vec<u8>) = if q8 {
                (q8_rows(&k16, kv_heads).0, q8_rows(&v16, kv_heads).0)
            } else {
                (
                    k16.iter().flat_map(|h| h.to_le_bytes()).collect(),
                    v16.iter().flat_map(|h| h.to_le_bytes()).collect(),
                )
            };
            let (dk, dv) = (
                Cuda::upload(&stream, &k_bytes).unwrap(),
                Cuda::upload(&stream, &v_bytes).unwrap(),
            );
            let mut ptrs = vec![0u64; rows * DEC_ROW_POINTERS];
            for t in 0..rows {
                ptrs[t * DEC_ROW_POINTERS] = Cuda::address(&dk, &stream).raw();
                ptrs[t * DEC_ROW_POINTERS + 1] = Cuda::address(&dv, &stream).raw();
            }
            let d_ptrs = Cuda::upload(&stream, &ptrs).unwrap();
            let mut part =
                Cuda::alloc_zeros::<f32>(&stream, rows * heads * DEC_ATTN_PARTS * (dim + 2))
                    .unwrap();
            let mut run = |packed: bool| -> (Vec<u16>, Vec<f32>) {
                Cuda::zero(&stream, &mut part).unwrap();
                let mut out = Cuda::alloc_zeros::<u16>(&stream, rows * heads * dim).unwrap();
                kernels
                    .attn(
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
                        0,
                        1024,
                        22.627,
                        8.0,
                        Some((0.1, 8192.0)),
                        None,
                        rows,
                        q8,
                        packed.then_some((&d_packs, packs.len() / 2)),
                    )
                    .unwrap();
                let o = Cuda::download(&stream, &out).unwrap();
                let pt = Cuda::download(&stream, &part).unwrap();
                (o, pt)
            };
            let (alone, pa) = run(false);
            let (packed, pb) = run(true);
            // Every partial the merge reads, and the ones it does not,
            // which both leave zero.
            let partials = pa
                .iter()
                .zip(&pb)
                .filter(|(x, y)| x.to_bits() != y.to_bits())
                .count();
            assert_eq!(
                partials, 0,
                "rows from {first}, q8 {q8}: {partials} partials differ"
            );
            let differ = alone.iter().zip(&packed).filter(|(a, b)| a != b).count();
            assert_eq!(
                differ,
                0,
                "rows from {first}, q8 {q8}, packs {packs:?}: {differ} of {} outputs differ",
                alone.len()
            );
            println!("rows {first}..{depth} q8 {q8} packs {packs:?}: bit-identical");
        }
    }
}
