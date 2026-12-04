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
