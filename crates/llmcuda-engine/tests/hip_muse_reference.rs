//! `muse-glimmer` on the HIP backend against the CPU reference, on the real
//! weights.
//!
//! The forward (`llmcuda-engine/src/models/muse_glimmer/hip`) runs a prompt as one prefill
//! piece and then single-position decode steps, tapping the residual stream
//! after every layer; the reference — `llmcuda_kernels::muse`'s operators
//! over the file's matrices dequantized to fp32, one matrix at a time —
//! runs the same tokens from position zero, free-running. Every layer's
//! stream and every position's logits are compared, so the prefill
//! products (the wave matrix multiply), the decode products (the vector
//! dots over q8_1 activations), the rotation, the caches and both kinds of
//! layer are on the path. A wrong operator shows as a step at its layer.
//!
//! Also held: a sequence's tokens and logits decoding beside another's
//! against decoding alone, and a q8_0 full-layer cache against binary16.
//!
//! Needs the model (`LLMCUDA_MUSE_MODEL`) and a HIP device; skips without
//! either. The reference is about four minutes of the host's threads.
//!
//! ## What agreement means here
//!
//! The device contracts activations rounded to binary16 (prefill) or to
//! q8_1 (decode), as llama.cpp does, and keeps its caches and queries in
//! binary16; the reference keeps everything fp32. The floors below are
//! those that separation leaves on UD-IQ3_M, with room.

use std::sync::Arc;

use llmcuda_backend::Backend;
use llmcuda_engine::models::muse_glimmer::hip::{MuseModel, MusePass, MuseState};
use llmcuda_gguf::{GgmlType, GgufFile};
use llmcuda_hip::Hip;
use llmcuda_kernels::compare::compare;
use llmcuda_kernels::{muse, norm, quant};
use llmcuda_model::config::{KvCacheType, KvCacheTypes};
use llmcuda_model::{ModelConfig, MuseConfig};

/// One test at a time on the device: each loads the 12 GiB model.
static DEVICE: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Floor on the residual stream after every layer, free-running: 0.99997
/// at worst measured (layer 50).
const STREAM_COSINE: f32 = 0.9995;
/// Floor on a position's logits: 0.99949 at worst measured, over the
/// prefill's last position and four steps.
const LOGIT_COSINE: f32 = 0.995;

/// Past the 25 rows from which a pass contracts on the wave matrix
/// multiply.
const PROMPT: usize = 32;
const STEPS: usize = 4;

fn model_file() -> Option<Arc<GgufFile>> {
    let Some(path) = std::env::var_os("LLMCUDA_MUSE_MODEL") else {
        println!("SKIPPED: LLMCUDA_MUSE_MODEL is not set");
        return None;
    };
    Some(Arc::new(GgufFile::open(&path).expect("the model opens")))
}

fn tokens() -> Vec<u32> {
    // A short English sentence's ids would do; any fixed ids are a test of
    // the arithmetic. Spread over the vocabulary, away from the specials.
    (0..(PROMPT + STEPS) as u64)
        .map(|i| (1000 + (i * 2_654_435_761) % 150_000) as u32)
        .collect()
}

/// A tensor's values, dequantized: rows spread over the host's threads.
fn dequantize(file: &GgufFile, name: &str) -> (Vec<f32>, usize, usize) {
    let info = file
        .tensor(name)
        .unwrap_or_else(|| panic!("{name} missing"));
    let bytes = file.tensor_bytes(name).expect("data");
    let cols = info.dims[0] as usize;
    let rows = info.dims[1..].iter().product::<u64>().max(1) as usize;
    let ty = info.ggml_type;
    if matches!(ty, GgmlType::F32) || rows == 1 {
        return (quant::dequantize_tensor(ty, bytes).unwrap(), rows, cols);
    }
    let row_bytes = cols / ty.block_size() as usize * ty.type_size() as usize;
    let threads = std::thread::available_parallelism().map_or(8, |n| n.get());
    let per = rows.div_ceil(threads);
    let mut out = vec![0f32; rows * cols];
    std::thread::scope(|s| {
        for (part, chunk) in out.chunks_mut(per * cols).enumerate() {
            let src = &bytes[part * per * row_bytes..][..chunk.len() / cols * row_bytes];
            s.spawn(move || {
                chunk.copy_from_slice(&quant::dequantize_tensor(ty, src).unwrap());
            });
        }
    });
    (out, rows, cols)
}

/// `out[t][r] = sum_k x[t][k] w[r][k]`, the rows of `w` over the threads.
fn matmul(x: &[f32], w: &[f32], t: usize, rows: usize, k: usize) -> Vec<f32> {
    let threads = std::thread::available_parallelism().map_or(8, |n| n.get());
    let per = rows.div_ceil(threads);
    let mut by_row = vec![0f32; rows * t];
    std::thread::scope(|s| {
        for (part, chunk) in by_row.chunks_mut(per * t).enumerate() {
            s.spawn(move || {
                for (i, out) in chunk.chunks_mut(t).enumerate() {
                    let r = part * per + i;
                    let wr = &w[r * k..][..k];
                    for (tt, o) in out.iter_mut().enumerate() {
                        let xr = &x[tt * k..][..k];
                        *o = wr.iter().zip(xr).map(|(a, b)| a * b).sum();
                    }
                }
            });
        }
    });
    let mut out = vec![0f32; t * rows];
    for r in 0..rows {
        for tt in 0..t {
            out[tt * rows + r] = by_row[r * t + tt];
        }
    }
    out
}

fn project(file: &GgufFile, name: &str, x: &[f32], t: usize) -> Vec<f32> {
    let (w, rows, cols) = dequantize(file, name);
    matmul(x, &w, t, rows, cols)
}

fn floats(file: &GgufFile, name: &str) -> Vec<f32> {
    dequantize(file, name).0
}

/// The reference forward over `tokens` from position zero: the residual
/// stream after each layer, `[layers][t][hidden]`, and the logits, `[t]
/// [vocab]`, scaled and capped.
fn reference(file: &GgufFile, config: &ModelConfig, tokens: &[u32]) -> (Vec<Vec<f32>>, Vec<f32>) {
    let m: MuseConfig = config
        .get::<llmcuda_model::MuseConfig>()
        .copied()
        .expect("muse-glimmer");
    let hd = config.hidden_size as usize;
    let (qh, kvh) = (
        config.attention.q_heads as usize,
        config.attention.kv_heads as usize,
    );
    let d = config.attention.head_dim as usize;
    let eps = m.rms_eps();
    let t = tokens.len();
    let (q_rows, kv_rows) = (qh * d, kvh * d);
    // The embedding rows.
    let embed = file.tensor("token_embd.weight").unwrap();
    let table = file.tensor_bytes("token_embd.weight").unwrap();
    let ty = embed.ggml_type;
    let row_bytes = hd / ty.block_size() as usize * ty.type_size() as usize;
    let mut h: Vec<f32> = Vec::with_capacity(t * hd);
    for &tok in tokens {
        let row =
            quant::dequantize_tensor(ty, &table[tok as usize * row_bytes..][..row_bytes]).unwrap();
        h.extend(muse::rms_norm_plain(&row, eps));
    }
    let rows_norm = |x: &[f32], w: &[f32], eps: f32| -> Vec<f32> {
        x.chunks(hd)
            .flat_map(|r| norm::rms_norm(r, w, eps))
            .collect()
    };
    let mut taps = Vec::new();
    for l in 0..config.num_layers as usize {
        let n = |s: &str| format!("blk.{l}.{s}.weight");
        let x = rows_norm(&h, &floats(file, &n("attn_norm")), eps);
        let mut q = project(file, &n("attn_q"), &x, t);
        let g = project(file, &n("attn_gate"), &x, t);
        let mut k = project(file, &n("attn_k"), &x, t);
        let v = project(file, &n("attn_v"), &x, t);
        muse::head_norm(&mut q, &floats(file, &n("attn_q_norm")), eps);
        muse::head_norm(&mut k, &floats(file, &n("attn_k_norm")), eps);
        let sliding = m.is_sliding(l as u32);
        if sliding {
            for p in 0..t {
                for head in q[p * q_rows..][..q_rows].chunks_mut(d) {
                    muse::rope_norm(head, p, m.rope_base());
                }
                for head in k[p * kv_rows..][..kv_rows].chunks_mut(d) {
                    muse::rope_norm(head, p, m.rope_base());
                }
            }
        }
        let a = muse::attention(
            &q,
            &k,
            &v,
            0,
            t,
            qh,
            kvh,
            d,
            sliding.then_some(m.sliding_window as usize),
            1.0 / (d as f32).sqrt(),
        );
        let a = muse::output_gate(&a, &g);
        let o = project(file, &n("attn_output"), &a, t);
        let post = floats(file, &n("post_attention_norm"));
        h = h
            .chunks(hd)
            .zip(o.chunks(hd))
            .flat_map(|(hr, or)| muse::post_norm_residual(hr, or, &post, MuseConfig::POST_NORM_EPS))
            .collect();
        let x = rows_norm(&h, &floats(file, &n("ffn_norm")), eps);
        let gate = project(file, &n("ffn_gate"), &x, t);
        let up = project(file, &n("ffn_up"), &x, t);
        let act: Vec<f32> = gate
            .iter()
            .zip(&up)
            .map(|(&g, &u)| norm::silu(g) * u)
            .collect();
        let f = project(file, &n("ffn_down"), &act, t);
        let post = floats(file, &n("post_ffw_norm"));
        h = h
            .chunks(hd)
            .zip(f.chunks(hd))
            .flat_map(|(hr, fr)| muse::post_norm_residual(hr, fr, &post, MuseConfig::POST_NORM_EPS))
            .collect();
        taps.push(h.clone());
    }
    let x = rows_norm(&h, &floats(file, "output_norm.weight"), eps);
    let mut logits = project(file, "output.weight", &x, t);
    muse::cap_logits(&mut logits, m.logit_scale(), m.softcap());
    (taps, logits)
}

fn argmax(x: &[f32]) -> usize {
    x.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i)
        .expect("non-empty")
}

/// The forward over `tokens`: a prefill piece of [`PROMPT`], then a step a
/// token; the stream after each layer, `[layers][t][hidden]`, and every
/// position's logits but the prompt's first `PROMPT - 1`.
fn device(
    model: &MuseModel,
    ctx_stream: &Arc<cudarc_stream::Stream>,
    tokens: &[u32],
) -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
    let stream = ctx_stream;
    let hd = model.config().hidden_size as usize;
    let layers = model.config().num_layers as usize;
    let vocab = model.vocab();
    let mut pass = MusePass::new(stream, model, 64, tokens.len() + 1).unwrap();
    let mut state = MuseState::new(stream, model, tokens.len() + 1).unwrap();
    let mut taps = vec![Vec::new(); layers];
    let mut logits = Vec::new();
    {
        let mut tap = |l: usize, h: &cudarc_stream::Buffer| {
            let host = Hip::download(stream, h).unwrap();
            taps[l].extend_from_slice(&host[..PROMPT * hd]);
            Ok(())
        };
        pass.prefill(
            stream,
            model,
            &mut state,
            &tokens[..PROMPT],
            true,
            Some(&mut tap),
        )
        .unwrap();
    }
    logits.push(Hip::download(stream, pass.logits()).unwrap()[..vocab].to_vec());
    for &token in &tokens[PROMPT..] {
        let mut tap = |l: usize, h: &cudarc_stream::Buffer| {
            let host = Hip::download(stream, h).unwrap();
            taps[l].extend_from_slice(&host[..hd]);
            Ok(())
        };
        pass.decode_tapped(stream, model, &mut [&mut state], &[token], Some(&mut tap))
            .unwrap();
        logits.push(Hip::download(stream, pass.logits()).unwrap()[..vocab].to_vec());
    }
    (taps, logits)
}

/// The device's stream and buffer types, by the names the engine uses.
mod cudarc_stream {
    pub type Stream = llmcuda_hip::HipStream;
    pub type Buffer = llmcuda_hip::HipBuffer<f32>;
}

#[test]
fn prefill_then_steps_track_the_reference() {
    let _device = DEVICE.lock().unwrap_or_else(|p| p.into_inner());
    let Some(file) = model_file() else { return };
    let Ok(ctx) = Hip::open(0) else {
        println!("SKIPPED: no HIP device");
        return;
    };
    let stream = Hip::default_stream(&ctx);
    let config = ModelConfig::from_gguf(&file).unwrap();
    let tokens = tokens();
    let started = std::time::Instant::now();
    let (want_taps, want_logits) = reference(&file, &config, &tokens);
    println!("reference: {:.0} s", started.elapsed().as_secs_f64());
    let vocab = config.vocab_size as usize;

    let model = MuseModel::load(&ctx, &stream, &file).unwrap();
    let (taps, logits) = device(&model, &stream, &tokens);
    let mut worst = (1.0f32, 0usize);
    for (l, (got, want)) in taps.iter().zip(&want_taps).enumerate() {
        let c = compare(got, want);
        if l % 8 == 0 || l + 1 == taps.len() || c.cosine_similarity < STREAM_COSINE {
            println!(
                "layer {l:2}: stream cosine {:.5}, max-abs {:.3e}",
                c.cosine_similarity, c.max_abs_error
            );
        }
        if c.cosine_similarity < worst.0 {
            worst = (c.cosine_similarity, l);
        }
    }
    println!("worst stream cosine {:.5} at layer {}", worst.0, worst.1);
    assert!(
        worst.0 >= STREAM_COSINE,
        "the stream after layer {} is at cosine {}",
        worst.1,
        worst.0
    );
    let mut same = 0;
    for (i, got) in logits.iter().enumerate() {
        let p = PROMPT - 1 + i;
        let want = &want_logits[p * vocab..][..vocab];
        let c = compare(got, want);
        let (a, b) = (argmax(got), argmax(want));
        same += usize::from(a == b);
        println!(
            "position {p:2}: logits cosine {:.5}, max-abs {:.3}, argmax {a} / {b}",
            c.cosine_similarity, c.max_abs_error
        );
        assert!(
            c.cosine_similarity >= LOGIT_COSINE,
            "position {p}: logits cosine {}",
            c.cosine_similarity
        );
    }
    println!("{same} of {} argmaxes agree", logits.len());
    assert!(
        same + 1 >= logits.len(),
        "argmaxes differ at more than one position"
    );
}

/// A sequence decoded beside another, against alone; and a q8_0 full-layer
/// cache against binary16.
#[test]
fn batched_and_q8_decode_track_alone() {
    let _device = DEVICE.lock().unwrap_or_else(|p| p.into_inner());
    let Some(file) = model_file() else { return };
    let Ok(ctx) = Hip::open(0) else {
        println!("SKIPPED: no HIP device");
        return;
    };
    let stream = Hip::default_stream(&ctx);
    let mut model = MuseModel::load(&ctx, &stream, &file).unwrap();
    let vocab = model.vocab();
    let a: Vec<u32> = (0..40u32).map(|i| 2000 + 37 * i).collect();
    let b: Vec<u32> = (0..23u32).map(|i| 9000 + 101 * i).collect();
    let steps = 12;
    let mut pass = MusePass::new(&stream, &model, 64, 128).unwrap();

    // Greedy continuation of a prompt, alone: its tokens and last logits.
    // Greedy continuation of a prompt, alone: its tokens and each step's
    // logits.
    let alone = |model: &MuseModel, pass: &mut MusePass, prompt: &[u32]| {
        let mut s = MuseState::new(&stream, model, 128).unwrap();
        pass.prefill(&stream, model, &mut s, prompt, true, None)
            .unwrap();
        let mut out = vec![pass.greedy(&stream, model, 1).unwrap()[0] as u32];
        let mut logits = Vec::new();
        for _ in 1..steps {
            let t = *out.last().unwrap();
            pass.decode(&stream, model, &mut [&mut s], &[t]).unwrap();
            out.push(pass.greedy(&stream, model, 1).unwrap()[0] as u32);
            logits.push(Hip::download(&stream, pass.logits()).unwrap()[..vocab].to_vec());
        }
        (out, logits)
    };
    let (alone_a, steps_a) = alone(&model, &mut pass, &a);
    let (alone_b, steps_b) = alone(&model, &mut pass, &b);

    // The two together, a row each.
    let mut sa = MuseState::new(&stream, &model, 128).unwrap();
    let mut sb = MuseState::new(&stream, &model, 128).unwrap();
    pass.prefill(&stream, &model, &mut sa, &a, true, None)
        .unwrap();
    let mut ta = vec![pass.greedy(&stream, &model, 1).unwrap()[0] as u32];
    pass.prefill(&stream, &model, &mut sb, &b, true, None)
        .unwrap();
    let mut tb = vec![pass.greedy(&stream, &model, 1).unwrap()[0] as u32];
    // Each step's logits beside the other's, while both sequences' tokens
    // are still those they chose alone: past a step whose choice differs
    // the contexts differ, and so do the logits.
    let mut worst = 1.0f32;
    for step in 1..steps {
        let fed = [*ta.last().unwrap(), *tb.last().unwrap()];
        pass.decode(&stream, &model, &mut [&mut sa, &mut sb], &fed)
            .unwrap();
        let ids = pass.greedy(&stream, &model, 2).unwrap().to_vec();
        ta.push(ids[0] as u32);
        tb.push(ids[1] as u32);
        let both = Hip::download(&stream, pass.logits()).unwrap();
        for (row, (alone_steps, alone_tokens, together)) in
            [(&steps_a, &alone_a, &ta), (&steps_b, &alone_b, &tb)]
                .into_iter()
                .enumerate()
        {
            if together[..step] != alone_tokens[..step] {
                continue;
            }
            let c = compare(&both[row * vocab..][..vocab], &alone_steps[step - 1]);
            println!(
                "step {step} row {row}: logits beside another against alone, cosine {:.7}, max-abs {:.3e}",
                c.cosine_similarity, c.max_abs_error
            );
            worst = worst.min(c.cosine_similarity);
        }
    }
    println!(
        "beside another: tokens {} / {}",
        if ta == alone_a { "same" } else { "differ" },
        if tb == alone_b { "same" } else { "differ" },
    );
    assert!(worst > 0.999, "batched logits cosine {worst}");

    // A q8_0 full-layer cache.
    model
        .set_kv_cache(KvCacheTypes {
            k: KvCacheType::Q8_0,
            v: KvCacheType::Q8_0,
        })
        .unwrap();
    let (q8_a, q8_steps) = alone(&model, &mut pass, &a);
    let c = compare(&q8_steps[0], &steps_a[0]);
    println!(
        "q8_0 full layers: tokens {}, first step's logits cosine {:.6}, max-abs {:.3e}",
        if q8_a == alone_a { "same" } else { "differ" },
        c.cosine_similarity,
        c.max_abs_error
    );
    assert!(
        c.cosine_similarity > 0.99,
        "q8_0 logits cosine {}",
        c.cosine_similarity
    );
}
