//! The reference of Hy4.1-flash's drafter against an independent
//! computation of the same pass.
//!
//! `tools/oracle/dfly.py` runs the publisher's safetensors over a synthetic
//! target in fp64, with a key and a value a head as vLLM and SGLang compute
//! them. These tests give `llmcuda_kernels::hy4::dfly` the same inputs and
//! the weights of the drafter's GGUF, and so hold the converter to the file
//! as well as the arithmetic to its definition. Six cases: ten positions,
//! where the sinks have a tenth of the weight, every position short of the
//! 2,048 a layer reads, and past it a block beginning at each place of a
//! pool.
//!
//! What this does not say is that the target hands the drafter what it was
//! trained on: which of its hidden states, and whose picks. Drafts being
//! accepted by the real model say that.
//!
//! Goldens are never committed (AGENTS.md). The test reads
//! `LLMCUDA_DFLY_GOLDEN_DIR` and `LLMCUDA_HY4_DRAFTER`, and SKIPS without
//! them. A skipped test is not a passing test. To make them:
//!
//! ```sh
//! uv run --with numpy python -I tools/convert/hy4_dfly.py --type bf16 \
//!   --weights model-00132-of-00132.safetensors --config config.json \
//!   --out $LLMCUDA_HY4_DRAFTER
//! uv run --with numpy python -I tools/oracle/dfly.py \
//!   --weights model-00132-of-00132.safetensors --out $LLMCUDA_DFLY_GOLDEN_DIR
//! ```
//!
//! # Thresholds
//!
//! The worst over the six cases: the largest difference as a part of the
//! tensor's largest value, and `1 - cosine`. The gates are some four times
//! these. A token counts until its block's first difference.
//!
//! | weights | fused | layers | output | bottleneck | logits | tokens |
//! | --- | --- | --- | --- | --- | --- | --- |
//! | bf16 | 9.9e-7 | 1.5e-6 | 1.6e-6 | 4.0e-6 | 3.1e-6 | 42 of 42 |
//! | Q8_0 | 6.8e-3 | 1.9e-2 | 2.1e-2 | 5.0e-2 | 3.7e-2 | 35 of 42 |
//!
//! `1 - cosine` is zero in fp32 with the first and at most 6.2e-4 with the
//! second. The control, a history short of the consumed token's own row, is
//! 400 times the first row's gate on a layer's output, or more.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use llmcuda_gguf::{GgmlType, GgufFile};
use llmcuda_kernels::compare::compare;
use llmcuda_kernels::hy4::KEY;
use llmcuda_kernels::hy4::dfly::{Weights, draft, fuse, history};
use llmcuda_kernels::mrope::MropePos;
use llmcuda_kernels::norm::rms_norm;
use llmcuda_model::DflyConfig;

const CASES: [&str; 6] = ["short", "budget", "deep0", "deep1", "deep2", "deep3"];

struct Golden(HashMap<String, (Vec<usize>, Vec<f32>)>);

impl Golden {
    fn read(path: &Path) -> Self {
        let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let mut at = 0;
        let mut take = |n: usize| {
            at += n;
            &bytes[at - n..at]
        };
        let word = |b: &[u8]| u32::from_le_bytes(b.try_into().unwrap()) as usize;
        let mut tensors = HashMap::new();
        let mut read = 0;
        while read < bytes.len() {
            let length = word(take(4));
            let name = String::from_utf8(take(length).to_vec()).unwrap();
            let rank = word(take(4));
            let shape: Vec<usize> = (0..rank).map(|_| word(take(4))).collect();
            let count = shape.iter().product::<usize>();
            let values = take(4 * count).as_chunks::<4>().0.iter();
            let values = values.map(|&b| f32::from_le_bytes(b)).collect();
            read += 8 + length + 4 * rank + 4 * count;
            tensors.insert(name, (shape, values));
        }
        Self(tensors)
    }

    fn get(&self, name: &str) -> &[f32] {
        &self.0[name].1
    }

    fn whole(&self, name: &str) -> Vec<u32> {
        self.get(name).iter().map(|&v| v as u32).collect()
    }
}

/// The two paths, or why there is nothing to check.
fn fixtures() -> Option<(PathBuf, PathBuf)> {
    let path = |name: &str| std::env::var_os(name).map(PathBuf::from);
    let found = path("LLMCUDA_DFLY_GOLDEN_DIR").zip(path("LLMCUDA_HY4_DRAFTER"));
    if found.is_none() {
        tracing::warn!("SKIPPED: LLMCUDA_DFLY_GOLDEN_DIR and LLMCUDA_HY4_DRAFTER are not both set");
    }
    found
}

/// What a comparison may be off by.
#[derive(Clone, Copy)]
struct Gate {
    peak: f32,
    cosine: f32,
}

/// Compare, and keep the worst seen under `what`.
fn hold(
    worst: &mut HashMap<&'static str, (f32, f32)>,
    case: &str,
    what: &'static str,
    got: &[f32],
    golden: &[f32],
    gate: Gate,
) {
    let result = compare(got, golden);
    let peak = golden.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let (off, turned) = (result.max_abs_error / peak, 1.0 - result.cosine_similarity);
    let seen = worst.entry(what).or_insert((0.0, 0.0));
    *seen = (seen.0.max(off), seen.1.max(turned));
    assert!(
        off <= gate.peak && turned <= gate.cosine && result.non_finite_count == 0,
        "{case}, {what}: {off:.2e} of the peak, 1 - cosine {turned:.2e}: {result}"
    );
}

#[test]
fn a_draft_pass_is_the_publishers() {
    llmcuda_log::init(llmcuda_log::LogLevel::Info, false);
    let Some((goldens, drafter)) = fixtures() else {
        return;
    };
    let file = GgufFile::open(&drafter).expect("the drafter's GGUF");
    let config = DflyConfig::read(&file).expect("its metadata");
    let exact = file.tensor("blk.0.attn_q_a.weight").unwrap().ggml_type == GgmlType::Bf16;
    // The file as it was trained, or rounded to eight bits a weight.
    let (stage, output, gate) = match exact {
        true => (
            Gate {
                peak: 6e-6,
                cosine: 1e-6,
            },
            Gate {
                peak: 1.6e-5,
                cosine: 1e-6,
            },
            1e-4,
        ),
        false => (
            Gate {
                peak: 0.03,
                cosine: 1e-4,
            },
            Gate {
                peak: 0.2,
                cosine: 2.5e-3,
            },
            0.1,
        ),
    };
    let weights = Weights::read(&file, &config).expect("its tensors");
    let n = config.hidden_size as usize;
    let eps = config.rms_eps;
    let mut worst = HashMap::new();
    let (mut agreed, mut proposed) = (0, 0);
    for case in CASES {
        let golden = Golden::read(&goldens.join(format!("dfly-{case}.bin")));
        let embedding = golden.get("embedding");
        let vocab = embedding.len() / n;
        let source = golden.whole("source")[0] as usize;
        let last = golden.whole("last")[0];
        let rows = golden.whole("tokens").len();
        assert_eq!(rows, config.max_draft_tokens() as usize);
        let embed = |t: u32| embedding[t as usize * n..][..n].to_vec();

        let mut x = fuse(
            &embed(last),
            golden.get("mask"),
            golden.get("hidden"),
            rows,
            &weights.fusion(),
            eps,
        );
        hold(&mut worst, case, "fused", &x, golden.get("fused"), stage);

        let positions: Vec<_> = (1..=rows)
            .map(|i| MropePos::text((source + i) as u32))
            .collect();
        let caches = golden.get("caches");
        let picks = golden.whole("picks");
        for i in 0..config.num_layers as usize {
            let cache = &caches[i * (source + 1) * KEY..][..(source + 1) * KEY];
            let layer = weights.layer(i);
            let read = history(cache, source, &picks);
            let after = &golden.get("layers")[i * rows * n..][..rows * n];
            if exact && i == 0 {
                let mut short = x.clone();
                layer.forward(&mut short, &read[..read.len() - KEY], &positions, eps);
                let off = compare(&short, after).max_abs_error;
                let peak = after.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                tracing::info!("{case}: the control is {:.2e} of the peak off", off / peak);
                assert!(off / peak > 4.0 * output.peak, "{case}: the control passes");
            }
            layer.forward(&mut x, &read, &positions, eps);
            hold(&mut worst, case, "layers", &x, after, output);
        }
        let normed: Vec<f32> = x
            .chunks_exact(n)
            .flat_map(|row| rms_norm(row, weights.output_norm(), eps))
            .collect();
        hold(
            &mut worst,
            case,
            "output",
            &normed,
            golden.get("output"),
            output,
        );

        let mut correction = weights.correction();
        correction.out = &correction.out[..vocab * config.correction_rank as usize];
        let head = |row: &[f32]| {
            let head = golden.get("head").chunks_exact(n);
            head.map(|w| w.iter().zip(row).map(|(w, x)| w * x).sum())
                .collect()
        };
        let drafted = draft(
            &normed,
            last,
            &correction,
            &weights.confidence(),
            eps,
            &embed,
            &head,
        );
        let tokens: Vec<u32> = drafted.iter().map(|p| p.token).collect();
        let golden_tokens = golden.whole("tokens");
        // A choice moved is a different token before every later row.
        let same = tokens
            .iter()
            .zip(&golden_tokens)
            .take_while(|(a, b)| a == b);
        let same = same.count();
        (agreed, proposed) = (agreed + same, proposed + rows);
        assert!(
            !exact || same == rows,
            "{case}: {tokens:?}, not {golden_tokens:?}"
        );
        let rank = config.correction_rank as usize;
        for (slot, p) in drafted.iter().enumerate().take((same + 1).min(rows)) {
            let low = &golden.get("lows")[slot * rank..][..rank];
            hold(&mut worst, case, "lows", &p.low, low, output);
            let logits = &golden.get("logits")[slot * vocab..][..vocab];
            hold(&mut worst, case, "logits", &p.logits, logits, output);
            let (sure, golden_sure) = (p.confidence, golden.get("confidence")[slot]);
            assert!(
                (sure - golden_sure).abs() <= gate,
                "{case}, slot {slot}: confidence {sure}, not {golden_sure}"
            );
        }
    }
    for (what, (peak, cosine)) in worst {
        tracing::info!("{what}: worst {peak:.2e} of the peak, 1 - cosine {cosine:.2e}");
    }
    tracing::info!("{agreed} of {proposed} tokens before a first difference");
}
