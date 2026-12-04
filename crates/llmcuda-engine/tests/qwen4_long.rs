//! `qwen4exp` past its indexer's budget, against llama.cpp.
//!
//! `qwen4_forward.rs` holds the device's sparse read to the CPU reference
//! with the budget narrowed; nothing there says the reference's reading of
//! the indexer is llama.cpp's. This does, at the file's own budget: a prompt
//! longer than 2,051 positions, where every later query reads the 512
//! blocks its indexer scores highest, run on the device in serving-shaped
//! pieces and compared with llama.cpp's logits for the last position.
//!
//! The comparison is the logits' cosine and argmax and the hidden states'
//! cosine, loosely: llama.cpp quantizes activations to int8 in its quantized
//! matmuls, this path does so only in some projections of a wide pass, and
//! three thousand positions through forty routed layers is long enough for
//! either to tip an expert choice. A selection that differed in kind — wrong
//! blocks, wrong rotation, wrong pooling — moves the last rows far more
//! than that, as a real defect here did (see the assertions).
//!
//! Needs a GPU, the model (`LLMCUDA_QWEN4_MODEL`) and a long capture
//! (`LLMCUDA_QWEN4_LONG_GOLDEN`, default
//! `.golden/qwen4-q4km-long-golden.bin`); SKIPS without them.
#[allow(dead_code)]
mod qwen4_common;

use std::path::PathBuf;
use std::sync::Arc;

use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_cuda::device::driver_available;
use llmcuda_engine::qwen4::{EngramPlacement, Qwen4Model, Qwen4Pass};
use llmcuda_kernels::compare::compare;
use llmcuda_kernels::qwen4::Weights as _;
use qwen4_common::golden::Golden;

const DEFAULT_GOLDEN: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../.golden/qwen4-q4km-long-golden.bin"
);

fn top(x: &[f32], n: usize) -> Vec<usize> {
    let mut order: Vec<usize> = (0..x.len()).collect();
    order.sort_by(|&a, &b| x[b].total_cmp(&x[a]));
    order.truncate(n);
    order
}

#[test]
fn a_prompt_past_the_budget_matches_llama_cpp() {
    let Some(path) = std::env::var_os("LLMCUDA_QWEN4_MODEL").map(PathBuf::from) else {
        println!("SKIPPED: set LLMCUDA_QWEN4_MODEL to the first shard of a qwen4exp GGUF");
        return;
    };
    let golden = std::env::var_os("LLMCUDA_QWEN4_LONG_GOLDEN")
        .map_or_else(|| PathBuf::from(DEFAULT_GOLDEN), PathBuf::from);
    if !golden.exists() {
        println!("SKIPPED: no long qwen4exp capture at {}", golden.display());
        return;
    }
    if !driver_available() {
        println!("SKIPPED: no CUDA driver present");
        return;
    }
    let golden = Golden::load(golden).expect("the capture loads");
    let tokens: Vec<u32> = golden.tokens().iter().map(|&t| t as u32).collect();
    let t = tokens.len();

    let ctx = Cuda::open(0).expect("device 0");
    let stream = ctx.default_stream();
    let file = Arc::new(llmcuda_gguf::GgufFile::open(&path).expect("the model parses"));
    let model =
        Qwen4Model::load(&ctx, &stream, &file, EngramPlacement::Mapped).expect("the model loads");
    let ix = model.indexer();
    let n = model.config().hidden_size as usize;
    let sparse = (0..t).filter(|&p| !ix.is_dense(p)).count();
    println!(
        "{t} positions; the indexer keeps {} blocks of {}, so {sparse} of them choose",
        ix.keep, ix.block
    );
    assert!(sparse > 0, "the capture is too short to read sparsely");
    // llama.cpp's hidden state for every position, where the capture kept
    // it (`h_nextn`, what the head reads).
    let hidden = golden
        .get("h_nextn")
        .map(|r| r.f32_data.as_slice())
        .filter(|h| h.len() == t * n);

    let mut passes: Vec<(usize, Qwen4Pass)> = [512usize, 256, 128, 64, 32, 16, 8, 4, 2, 1]
        .into_iter()
        .map(|w| {
            let mut pass = Qwen4Pass::new(&ctx, &stream, &model, w).expect("a pass");
            pass.reserve(&stream, &model, t).expect("score scratch");
            (w, pass)
        })
        .collect();

    // Twice, cut differently. Serving's shapes: the widest pass that fits,
    // which ends this prompt in passes of 16 and 2. Then the same after a
    // first pass of two rows, which moves every later boundary and ends in
    // a pass of 16. The two differ from each other by what a wide pass's
    // int8 projections and an expert routed on a near-tie make of it, which
    // is not small at single positions; each is held to llama.cpp.
    for first_pass in [512usize, 2] {
        let mut state = passes[0].1.new_state(&stream, &model, t).expect("a state");
        let started = std::time::Instant::now();
        let (mut at, mut last) = (0, 0);
        let mut cosines: Vec<f32> = Vec::with_capacity(t);
        while at < t {
            let cap = if at == 0 { first_pass } else { usize::MAX };
            let (i, w) = passes
                .iter()
                .enumerate()
                .find_map(|(i, (w, _))| (*w <= (t - at).min(cap)).then_some((i, *w)))
                .expect("the one-row pass");
            passes[i]
                .1
                .run(&stream, &model, &mut state, &tokens[at..at + w])
                .expect("the pass runs");
            if let Some(want) = hidden {
                let got = Cuda::download(&stream, passes[i].1.final_hidden()).expect("read back");
                for (row, got) in got.chunks(n).enumerate() {
                    cosines.push(compare(got, &want[(at + row) * n..][..n]).cosine_similarity);
                }
            }
            at += w;
            last = i;
        }
        Cuda::synchronize(&stream).expect("the stream drains");
        let seconds = started.elapsed().as_secs_f64();
        let logits = Cuda::download(&stream, passes[last].1.logits()).expect("read back");
        let r = compare(&logits, golden.logits());
        let (ours, theirs) = (top(&logits, 5), top(golden.logits(), 5));
        println!(
            "first pass {first_pass}: {seconds:.2} s with the hidden-state readbacks; logits \
             against llama.cpp max_abs {:.3e} cos {:.6}; top five {ours:?} against {theirs:?}",
            r.max_abs_error, r.cosine_similarity
        );
        if !cosines.is_empty() {
            let mean = |c: &[f32]| c.iter().sum::<f32>() / c.len() as f32;
            let dense = ix.max_rows_read();
            let worst = cosines.iter().copied().fold(1.0f32, f32::min);
            println!(
                "  hidden states against llama.cpp: mean cosine {:.5} over the dense positions, \
                 {:.5} over the sparse ones, worst {worst:.5}, last {:.5}",
                mean(&cosines[..dense]),
                mean(&cosines[dense..]),
                cosines[t - 1]
            );
            // Measured 0.987 and 0.986 with 0.985 at the last row; a
            // selection of the wrong blocks left the last row at 0.31.
            assert!(mean(&cosines[dense..]) >= 0.975);
            assert!(cosines[t - 1] >= 0.95, "{}", cosines[t - 1]);
        }
        assert_eq!(ours[0], theirs[0], "the argmax differs");
        assert!(r.cosine_similarity >= 0.98, "{}", r.cosine_similarity);
    }
}

/// The CPU reference over the long prompt, which is what the device is held
/// to tightly, and the only thing here that computes in fp32 throughout.
///
/// Three comparisons at every position, of the hidden state the head reads:
/// the device with its int8 projections off against the reference, the
/// device as it serves against the reference, and the reference against
/// llama.cpp. The first is the gate, and it is not a tolerance on every
/// position. An expert chosen on a near-tie is a discrete difference, and
/// the recurrent state carries it to every later position: on this prompt
/// the two agree to five nines for 34 positions, then at layer 16 of
/// position 42 the router's eighth and ninth logits are 8e-6 apart under an
/// input that agrees to 3e-4 (`where_the_device_first_leaves_the_reference`
/// prints it), and from there the agreement sits near 0.998 to the end.
/// So the gate is three things that a defect would break and a tie does
/// not: the positions before the first tie agree tightly; the positions
/// that read sparsely agree as well as the dense ones, with no step where
/// the indexer starts choosing; and the logits agree.
///
/// Measured: median cosine 0.99794 (0.9980 over the dense positions, 0.9974
/// over the sparse), logits cosine 0.99948 with the same top five tokens in
/// the same order. As served, with int8 projections in the wide passes:
/// median 0.9948, logits 0.9964. The reference against llama.cpp: median
/// 0.9908, logits 0.9900 — so of the distance between the device and
/// llama.cpp at this depth, most is llama.cpp's.
///
/// The reference takes the better part of an hour of CPU, so its hidden
/// states are kept beside the capture (`<capture>.reference`, raw f32) and
/// read back while that file is newer than the capture. Ignored by default
/// for that hour.
#[test]
#[ignore = "an hour of CPU for the reference the first time"]
fn the_device_matches_the_reference_past_the_budget() {
    let Some(path) = std::env::var_os("LLMCUDA_QWEN4_MODEL").map(PathBuf::from) else {
        println!("SKIPPED: set LLMCUDA_QWEN4_MODEL to the first shard of a qwen4exp GGUF");
        return;
    };
    let golden_path = std::env::var_os("LLMCUDA_QWEN4_LONG_GOLDEN")
        .map_or_else(|| PathBuf::from(DEFAULT_GOLDEN), PathBuf::from);
    if !golden_path.exists() || !driver_available() {
        println!("SKIPPED: needs a long capture and a CUDA driver");
        return;
    }
    let golden = Golden::load(&golden_path).expect("the capture loads");
    let tokens: Vec<u32> = golden.tokens().iter().map(|&t| t as u32).collect();
    let t = tokens.len();
    let file = Arc::new(llmcuda_gguf::GgufFile::open(&path).expect("the model parses"));
    let h = qwen4_common::hparams(&file);
    let n = h.config.hidden_size as usize;

    // --- the reference, computed once --------------------------------------
    let mut cached = golden_path.clone().into_os_string();
    cached.push(".reference");
    let cached = PathBuf::from(cached);
    let fresh = std::fs::metadata(&cached)
        .and_then(|c| Ok(c.modified()? >= std::fs::metadata(&golden_path)?.modified()?))
        .unwrap_or(false);
    let reference: Vec<f32> = if fresh {
        let bytes = std::fs::read(&cached).expect("the kept reference reads");
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes)
            .collect()
    } else {
        let started = std::time::Instant::now();
        let weights = qwen4_common::FileWeights::new(&file);
        let hidden =
            llmcuda_kernels::qwen4::hidden_states(&h, &weights, &tokens, &mut |_, _, _| {});
        println!(
            "the reference ran {t} positions in {:.0} s",
            started.elapsed().as_secs_f64()
        );
        let bytes: Vec<u8> = hidden.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(&cached, bytes).expect("the reference is kept");
        hidden
    };
    assert_eq!(reference.len(), t * n);
    let ref_logits = {
        let weights = qwen4_common::FileWeights::new(&file);
        llmcuda_kernels::qwen4::logits(&h, &weights, &reference[(t - 1) * n..])
    };

    // --- the device, in serving's cut, with and without int8 projections ----
    let ctx = Cuda::open(0).expect("device 0");
    let stream = ctx.default_stream();
    let model =
        Qwen4Model::load(&ctx, &stream, &file, EngramPlacement::Mapped).expect("the model loads");
    let ix = model.indexer();
    let summarize = |what: &str, got: &[f32], want: &[f32]| -> Agreement {
        let mut cos: Vec<f32> = (0..t)
            .map(|p| compare(&got[p * n..][..n], &want[p * n..][..n]).cosine_similarity)
            .collect();
        let unsorted = cos.clone();
        let last = cos[t - 1];
        let mean = cos.iter().sum::<f32>() / t as f32;
        // Along the prompt: a drift that accumulates decays from 1, and a
        // defect at some depth or width is a step.
        let profile: Vec<String> = cos
            .chunks(128)
            .map(|c| {
                let mut c = c.to_vec();
                c.sort_by(f32::total_cmp);
                format!("{:.4}", c[c.len() / 2])
            })
            .collect();
        println!("{what}, median by 128 positions: {}", profile.join(" "));
        println!(
            "{what}, first 24: {:.5?}; first under 0.9999 at {:?}, under 0.999 at {:?}",
            &cos[..24],
            cos.iter().position(|c| *c < 0.9999),
            cos.iter().position(|c| *c < 0.999)
        );
        cos.sort_by(f32::total_cmp);
        let close = cos.iter().filter(|c| **c >= 0.9999).count() as f32 / t as f32;
        println!(
            "{what}: median cosine {:.6}, mean {mean:.6}, 1st percentile {:.5}, worst {:.5}, \
             last row {last:.6}; {:.1}% of positions at 0.9999 or better",
            cos[t / 2],
            cos[t / 100],
            cos[0],
            100.0 * close
        );
        let median = |c: &[f32]| {
            let mut c = c.to_vec();
            c.sort_by(f32::total_cmp);
            c[c.len() / 2]
        };
        let dense = ix.max_rows_read();
        Agreement {
            head: unsorted[..32].iter().copied().fold(1.0f32, f32::min),
            dense: median(&unsorted[..dense]),
            sparse: median(&unsorted[dense..]),
        }
    };
    let mut gate = None;
    for fp32 in [true, false] {
        let mut passes: Vec<(usize, Qwen4Pass)> = [512usize, 256, 128, 64, 32, 16, 8, 4, 2, 1]
            .into_iter()
            .map(|w| {
                let mut pass = Qwen4Pass::new(&ctx, &stream, &model, w).expect("a pass");
                pass.reserve(&stream, &model, t).expect("score scratch");
                if fp32 {
                    pass.disable_tensor_cores();
                }
                (w, pass)
            })
            .collect();
        let mut state = passes[0].1.new_state(&stream, &model, t).expect("a state");
        let (mut at, mut last) = (0, 0);
        let mut hidden: Vec<f32> = Vec::with_capacity(t * n);
        while at < t {
            let (i, w) = passes
                .iter()
                .enumerate()
                .find_map(|(i, (w, _))| (*w <= t - at).then_some((i, *w)))
                .expect("the one-row pass");
            passes[i]
                .1
                .run(&stream, &model, &mut state, &tokens[at..at + w])
                .expect("the pass runs");
            hidden.extend(Cuda::download(&stream, passes[i].1.final_hidden()).expect("read back"));
            at += w;
            last = i;
        }
        let logits = Cuda::download(&stream, passes[last].1.logits()).expect("read back");
        let r = compare(&logits, &ref_logits);
        let what = if fp32 {
            "device, fp32 projections, against the reference"
        } else {
            "device as served against the reference"
        };
        let agreement = summarize(what, &hidden, &reference);
        println!(
            "  logits max_abs {:.3e} cos {:.6}; top five {:?} against {:?}",
            r.max_abs_error,
            r.cosine_similarity,
            top(&logits, 5),
            top(&ref_logits, 5)
        );
        if fp32 {
            gate = Some((agreement, r.cosine_similarity, top(&logits, 1)));
        }
    }
    if let Some(llama) = golden
        .get("h_nextn")
        .map(|r| r.f32_data.as_slice())
        .filter(|x| x.len() == t * n)
    {
        summarize("the reference against llama.cpp", &reference, llama);
        let r = compare(&ref_logits, golden.logits());
        println!(
            "  logits max_abs {:.3e} cos {:.6}; top five {:?} against {:?}",
            r.max_abs_error,
            r.cosine_similarity,
            top(&ref_logits, 5),
            top(golden.logits(), 5)
        );
    }
    let (agreement, logit_cos, argmax) = gate.expect("the fp32 run");
    println!("gated on: {agreement:?}, logits cosine {logit_cos:.6}");
    assert_eq!(argmax, top(&ref_logits, 1), "the argmax differs");
    assert!(
        agreement.head >= 0.9999,
        "before the first tie: {agreement:?}"
    );
    assert!(agreement.dense >= 0.995, "{agreement:?}");
    assert!(agreement.sparse >= agreement.dense - 0.003, "{agreement:?}");
    assert!(logit_cos >= 0.998, "logits {logit_cos}");
}

/// How one run agrees with another, by the cosine of each position's hidden
/// state.
#[derive(Debug, Clone, Copy)]
struct Agreement {
    /// The worst of the first 32 positions.
    head: f32,
    /// The median over the positions that read every earlier one.
    dense: f32,
    /// The median over the positions whose indexer chooses.
    sparse: f32,
}

/// A diagnostic, not a gate: one prefix of the capture's prompt run in two
/// cuts (`CUT_A`, `CUT_B`, comma-separated pass widths summing to
/// `CUT_TOTAL`) and compared tap by tap (`CUT_TAPS`), in layer order. With
/// `CUT_FP32` set the int8 projections are off, and what is left differing
/// is discrete: it found a batch of two to four rows reading a stale MoE
/// dispatch table, and shows an expert routed on a near-tie as one position
/// of one `ffn_out` departing while its input agrees.
#[test]
#[ignore = "diagnostic; prints, asserts nothing"]
fn two_cuts_of_one_prefix_agree_layer_by_layer() {
    use std::collections::HashMap;
    let path = PathBuf::from(std::env::var_os("LLMCUDA_QWEN4_MODEL").expect("model"));
    let golden = Golden::load(
        std::env::var_os("LLMCUDA_QWEN4_LONG_GOLDEN")
            .map_or_else(|| PathBuf::from(DEFAULT_GOLDEN), PathBuf::from),
    )
    .expect("capture");
    let total: usize = std::env::var("CUT_TOTAL").map_or(80, |v| v.parse().unwrap());
    let tokens: Vec<u32> = golden.tokens()[..total].iter().map(|&t| t as u32).collect();
    let parse = |name: &str, default: &str| -> Vec<usize> {
        std::env::var(name)
            .unwrap_or_else(|_| default.to_owned())
            .split(',')
            .map(|v| v.parse().unwrap())
            .collect()
    };
    let cuts = [parse("CUT_A", "64,16"), parse("CUT_B", "2,64,8,4,2")];
    let ctx = Cuda::open(0).expect("device 0");
    let stream = ctx.default_stream();
    let file = Arc::new(llmcuda_gguf::GgufFile::open(&path).expect("the model parses"));
    let model =
        Qwen4Model::load(&ctx, &stream, &file, EngramPlacement::Mapped).expect("the model loads");
    let wanted: Vec<String> = parse_names();
    let mut runs: Vec<HashMap<String, Vec<Vec<f32>>>> = Vec::new();
    for cut in &cuts {
        assert_eq!(cut.iter().sum::<usize>(), total);
        let mut taps: HashMap<String, Vec<Vec<f32>>> = HashMap::new();
        let mut state = None;
        let mut at = 0;
        for &w in cut {
            let mut pass = Qwen4Pass::new(&ctx, &stream, &model, w).expect("a pass");
            pass.reserve(&stream, &model, total).expect("score scratch");
            if std::env::var_os("CUT_FP32").is_some() {
                pass.disable_tensor_cores();
            }
            let state = state
                .get_or_insert_with(|| pass.new_state(&stream, &model, total).expect("a state"));
            let mut seen: HashMap<String, usize> = HashMap::new();
            let mut on = |name: &str, layer: usize, got: &cudarc::driver::CudaSlice<f32>| {
                if !wanted.iter().any(|w| w == name) {
                    return;
                }
                let nth = seen.entry(format!("{name}-{layer}")).or_default();
                let key = format!("{name}-{layer}#{nth}");
                *nth += 1;
                let data = Cuda::download(&stream, got).expect("read back");
                let width = data.len() / w;
                let rows = taps.entry(key).or_default();
                for row in data.chunks(width).take(w) {
                    rows.push(row.to_vec());
                }
            };
            pass.run_with_waypoints(&stream, &model, state, &tokens[at..at + w], &mut on)
                .expect("the pass runs");
            at += w;
        }
        runs.push(taps);
    }
    let mut keys: Vec<&String> = runs[0].keys().collect();
    keys.sort_by_key(|k| {
        let (name, rest) = k.rsplit_once('-').unwrap();
        let (layer, nth) = rest.split_once('#').unwrap();
        (
            layer.parse::<usize>().unwrap_or(usize::MAX),
            wanted.iter().position(|w| w == name),
            nth.parse::<usize>().unwrap(),
        )
    });
    for key in keys {
        let (a, b) = (&runs[0][key], &runs[1][key]);
        let cos: Vec<f32> = a
            .iter()
            .zip(b)
            .map(|(a, b)| compare(a, b).cosine_similarity)
            .collect();
        let (worst_at, worst) = cos
            .iter()
            .enumerate()
            .min_by(|a, b| a.1.total_cmp(b.1))
            .unwrap();
        let first_bad = cos.iter().position(|c| *c < 0.9999);
        println!(
            "{key:>24}: worst cosine {worst:.6} at {worst_at}, first under 0.9999: {first_bad:?}"
        );
    }
}

fn parse_names() -> Vec<String> {
    std::env::var("CUT_TAPS")
        .unwrap_or_else(|_| "l_last".to_owned())
        .split(',')
        .map(str::to_owned)
        .collect()
}

/// A diagnostic for where the device first leaves the reference on a short
/// prefix of the capture's prompt (`CUT_TOTAL` tokens, default 48), with the
/// int8 projections off. It prints, for the first `ffn_out` row that departs
/// while the row it was computed from agrees, how far apart the reference's
/// eighth and ninth router logits are there: a margin at rounding scale is
/// an expert chosen on a near-tie, a discrete difference that every later
/// position then inherits through the recurrent state.
#[test]
#[ignore = "diagnostic; prints, asserts nothing"]
fn where_the_device_first_leaves_the_reference() {
    use std::collections::HashMap;
    let path = PathBuf::from(std::env::var_os("LLMCUDA_QWEN4_MODEL").expect("model"));
    let golden = Golden::load(
        std::env::var_os("LLMCUDA_QWEN4_LONG_GOLDEN")
            .map_or_else(|| PathBuf::from(DEFAULT_GOLDEN), PathBuf::from),
    )
    .expect("capture");
    let total: usize = std::env::var("CUT_TOTAL").map_or(48, |v| v.parse().unwrap());
    let tokens: Vec<u32> = golden.tokens()[..total].iter().map(|&t| t as u32).collect();
    let file = Arc::new(llmcuda_gguf::GgufFile::open(&path).expect("the model parses"));
    let h = qwen4_common::hparams(&file);
    let n = h.config.hidden_size as usize;
    let wanted = ["hc_mixed", "ffn_out"];

    let weights = qwen4_common::FileWeights::new(&file);
    let mut reference: HashMap<String, Vec<Vec<f32>>> = HashMap::new();
    llmcuda_kernels::qwen4::hidden_states(&h, &weights, &tokens, &mut |name, layer, got| {
        if wanted.contains(&name) && layer != usize::MAX {
            reference
                .entry(format!("{name}-{layer}"))
                .or_default()
                .push(got.to_vec());
        }
    });

    let ctx = Cuda::open(0).expect("device 0");
    let stream = ctx.default_stream();
    let model =
        Qwen4Model::load(&ctx, &stream, &file, EngramPlacement::Mapped).expect("the model loads");
    let mut pass = Qwen4Pass::new(&ctx, &stream, &model, total).expect("a pass");
    pass.disable_tensor_cores();
    let mut state = pass.new_state(&stream, &model, total).expect("a state");
    let mut device: HashMap<String, Vec<Vec<f32>>> = HashMap::new();
    pass.run_with_waypoints(
        &stream,
        &model,
        &mut state,
        &tokens,
        &mut |name, layer, got| {
            if wanted.contains(&name) && layer != usize::MAX {
                device
                    .entry(format!("{name}-{layer}"))
                    .or_default()
                    .push(Cuda::download(&stream, got).expect("read back"));
            }
        },
    )
    .expect("the pass runs");

    let m = h.config.moe().expect("routed");
    let (experts, used) = (m.num_experts as usize, m.experts_per_token as usize);
    for layer in 0..h.config.num_layers as usize {
        // The second mix of a layer is the feed-forward's input.
        let (input_ref, input_dev) = (
            &reference[&format!("hc_mixed-{layer}")][1],
            &device[&format!("hc_mixed-{layer}")][1],
        );
        let (out_ref, out_dev) = (
            &reference[&format!("ffn_out-{layer}")][0],
            &device[&format!("ffn_out-{layer}")][0],
        );
        for p in 0..total {
            let row = |x: &[f32]| x[p * n..][..n].to_vec();
            let input = compare(&row(input_dev), &row(input_ref));
            let out = compare(&row(out_dev), &row(out_ref)).cosine_similarity;
            if out >= 0.9999 {
                continue;
            }
            let logits = llmcuda_kernels::qwen4::project(
                &weights
                    .tensor(&format!("blk.{layer}.ffn_gate_inp.weight"))
                    .expect("router"),
                n,
                &row(input_ref),
            );
            assert_eq!(logits.len(), experts);
            let mut sorted = logits.clone();
            sorted.sort_by(|a, b| b.total_cmp(a));
            println!(
                "layer {layer} position {p}: ffn_out cosine {out:.6} from an input at cosine \
                 {:.8} (max_abs {:.2e}); the reference's router logits {used} and {} are \
                 {:.6} and {:.6}, {:.2e} apart",
                input.cosine_similarity,
                input.max_abs_error,
                used + 1,
                sorted[used - 1],
                sorted[used],
                sorted[used - 1] - sorted[used]
            );
            return;
        }
    }
    println!("no feed-forward row departs in {total} positions");
}
