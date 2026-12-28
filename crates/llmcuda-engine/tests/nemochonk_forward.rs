//! The `nemochonk` device forward against llama.cpp's captures, and
//! against itself at other pass widths.
//!
//! llama.cpp rounds activations to int8 before it contracts them with a
//! quantized weight, and this forward does not, so the two separate a
//! little at every projection. Each layer is therefore also run from
//! llama.cpp's own input to it, which is where a wrong layer shows; the
//! CPU reference is held to the same captures by `nemochonk_reference`.
//!
//! A model that one card does not hold runs over as many as do, split by
//! layer, or with `LLMCUDA_NEMOCHONK_SPLIT=tensor` over two with half of every
//! layer each. Needs the devices, the model and its captures (`docs/ORACLE.md`);
//! skips without, and says so.
#[allow(dead_code)]
mod nemochonk_common;

use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_engine::models::nemochonk::cuda::{NemoCards, NemoSequence};
use llmcuda_gguf::GgufFile;
use llmcuda_kernels::compare::compare;
use llmcuda_model::KvCacheType;
use nemochonk_common::golden::Golden;
use nemochonk_common::planar;

/// Rows of the pass the tests make.
const WIDTH: usize = 2048;
/// Floor on one layer's streams from llama.cpp's own input to it.
const LAYER_COSINE: f32 = 0.999;

struct Rig {
    cards: NemoCards,
    sequence: NemoSequence,
}

impl Rig {
    fn new(file: &GgufFile, capacity: usize) -> Option<Self> {
        let cards = nemochonk_common::cards(file)?;
        let open = |&ordinal| Cuda::default_stream(&Cuda::open(ordinal).expect("the device opens"));
        let streams: Vec<_> = cards.iter().map(open).collect();
        let cards = if nemochonk_common::halves() {
            let streams = streams
                .try_into()
                .expect("a tensor split is over two cards");
            println!("half of every layer on each of {cards:?}");
            NemoCards::load_halves(&streams, file, WIDTH, capacity, false)
        } else {
            let layers = file.get_u32("nemochonk.block_count").expect("its layers") as usize;
            let from = |card| layers * card / cards.len();
            let ranges: Vec<_> = cards.iter().map(|&c| from(c)..from(c + 1)).collect();
            println!("layers {ranges:?} on cards {cards:?}");
            NemoCards::load(&streams, file, &ranges, WIDTH, capacity, false)
        };
        let cards = cards.expect("it loads");
        let sequence = (cards.sequence(capacity, KvCacheType::F16, false)).expect("a sequence");
        Some(Self { cards, sequence })
    }

    /// `tokens` from the start in passes of `piece`; the logits of the last.
    fn run(&mut self, tokens: &[u32], piece: usize) -> Vec<f32> {
        self.sequence.reset(&self.cards).unwrap();
        for t in tokens.chunks(piece) {
            self.cards.run(&mut self.sequence, t, 1, None).unwrap();
        }
        self.logits(0)
    }

    /// Row `row` of the last pass's.
    fn logits(&self, row: usize) -> Vec<f32> {
        let mut logits = vec![0.0; self.cards.vocab()];
        self.cards.logits(row, &mut logits).unwrap();
        logits
    }

    /// A pass that leaves the logits of four rows, against the head on one
    /// at a time.
    fn four_rows_of_logits_are_each_rows_own(&mut self, tokens: &[u32]) {
        let (first, last) = tokens.split_at(tokens.len() - 4);
        self.sequence.reset(&self.cards).unwrap();
        for (t, logits) in [(first, 0), (last, 4)] {
            self.cards.run(&mut self.sequence, t, logits, None).unwrap();
        }
        let all: Vec<_> = (0..4).map(|row| self.logits(row)).collect();
        let hidden = self.cards.hidden_rows().unwrap();
        let width = self.cards.config().hidden_size as usize;
        for (row, h) in all.iter().zip(hidden.chunks(width)) {
            assert!(self.cards.head_of(h).unwrap() == *row);
        }
    }

    /// Layer `l` alone over `streams`, from the start.
    fn layer(&mut self, l: usize, streams: &[f32]) -> Vec<f32> {
        self.sequence.reset(&self.cards).unwrap();
        self.layer_at(l, streams, 0)
    }

    /// The same at position `first`, after the passes before it.
    fn layer_at(&mut self, l: usize, streams: &[f32], first: usize) -> Vec<f32> {
        let sequence = &mut self.sequence;
        self.cards
            .layer_from(sequence, l, streams, first, None)
            .unwrap()
    }
}

fn tokens(golden: &Golden) -> Vec<u32> {
    golden.tokens().iter().map(|&t| t as u32).collect()
}

fn argmax(x: &[f32]) -> usize {
    llmcuda_kernels::gemv::argmax(x)
}

fn streams(golden: &Golden, layer: usize) -> Vec<f32> {
    planar(golden.f32(&format!("l_out-{layer}")), 3072, 3)
}

#[test]
fn a_short_prompt_matches_llama_cpp_layer_by_layer_and_in_its_logits() {
    let (Some(file), Some(golden)) = (nemochonk_common::model(), nemochonk_common::short()) else {
        return;
    };
    let Some(mut rig) = Rig::new(&file, 256) else {
        return;
    };
    let mut failures = Vec::new();
    for l in 1..rig.cards.config().num_layers as usize {
        let got = rig.layer(l, &streams(&golden, l - 1));
        let r = compare(&got, &streams(&golden, l));
        println!(
            "layer {l:>2} from llama.cpp's input: max_abs {:.3e} cos {:.7}",
            r.max_abs_error, r.cosine_similarity
        );
        if r.cosine_similarity < LAYER_COSINE {
            failures.push(l);
        }
    }
    let prompt = tokens(&golden);
    // The prompt in one pass, in passes a token wide, and in threes.
    for piece in [prompt.len(), 1, 3] {
        let logits = rig.run(&prompt, piece);
        let r = compare(&logits, golden.logits());
        println!(
            "logits, passes of {piece}: max_abs {:.3e} cos {:.7} argmax {} against {}",
            r.max_abs_error,
            r.cosine_similarity,
            argmax(&logits),
            argmax(golden.logits())
        );
        assert_eq!(argmax(&logits), argmax(golden.logits()));
        assert!(r.cosine_similarity > 0.99);
    }
    rig.four_rows_of_logits_are_each_rows_own(&prompt);
    assert!(failures.is_empty(), "{failures:?}");
}

#[test]
fn a_prompt_past_the_attention_budget_matches_llama_cpp() {
    let (Some(file), Some(golden)) = (nemochonk_common::model(), nemochonk_common::long()) else {
        return;
    };
    let prompt = tokens(&golden);
    let Some(mut rig) = Rig::new(&file, prompt.len()) else {
        return;
    };
    let hidden = rig.cards.config().hidden_size as usize;
    let budget = 2048;
    // Three attention layers from llama.cpp's own input, and what they
    // read. The rows go through in passes, so the later ones attend to
    // keys an earlier pass wrote.
    let mut failures = Vec::new();
    for l in [3, 17, 36] {
        let input = streams(&golden, l - 1);
        rig.sequence.reset(&rig.cards).unwrap();
        let mut got = Vec::new();
        let (mut same, mut listed) = (0, 0);
        let picks = &golden.expect(&format!("indexer_top_k-{l}")).f32_data;
        for (i, piece) in input.chunks(WIDTH * 3 * hidden).enumerate() {
            let first = i * WIDTH;
            got.extend(rig.layer_at(l, piece, first));
            let rows = piece.len() / (3 * hidden);
            let selected = rig.cards.selected(l, rows).unwrap();
            for r in (first..first + rows).filter(|r| *r >= budget) {
                let mut theirs = vec![false; prompt.len()];
                for &p in &picks[r * budget..][..budget] {
                    theirs[p as usize] = true;
                }
                let ours = &selected[(r - first) * budget..][..budget];
                same += ours.iter().filter(|p| theirs[**p as usize]).count();
                listed += budget;
            }
        }
        let r = compare(&got, &streams(&golden, l));
        println!(
            "layer {l:>2} from llama.cpp's input: max_abs {:.3e} cos {:.7}, {same} of {listed} \
             positions the same",
            r.max_abs_error, r.cosine_similarity
        );
        if r.cosine_similarity < LAYER_COSINE || same * 100 < listed * 98 {
            failures.push(l);
        }
    }

    assert!(failures.is_empty(), "{failures:?}");
    reads_as_llama_cpp(&mut rig, &golden);
}

/// The same prompt with its keys and values held in q8_0.
#[test]
fn a_q8_0_cache_reads_a_long_prompt_as_llama_cpps_binary16_one() {
    let (Some(file), Some(golden)) = (nemochonk_common::model(), nemochonk_common::long()) else {
        return;
    };
    let capacity = golden.tokens().len();
    let Some(mut rig) = Rig::new(&file, capacity) else {
        return;
    };
    let f16 = rig.sequence.bytes();
    let narrow = rig.cards.sequence(capacity, KvCacheType::Q8_0, false);
    rig.sequence = narrow.unwrap();
    // 8 KiB a position of keys and values come to 17/32 of that, on each card
    // that has them.
    let copies = if nemochonk_common::halves() { 2 } else { 1 };
    let less = copies * capacity * 8192 / 32 * 15;
    assert_eq!(f16 - rig.sequence.bytes(), less);
    reads_as_llama_cpp(&mut rig, &golden);
}

/// Every position's logits, the prompt read in passes: what each next token
/// costs, and the likeliest one, against llama.cpp's.
fn reads_as_llama_cpp(rig: &mut Rig, golden: &Golden) {
    let prompt = tokens(golden);
    let hidden = rig.cards.config().hidden_size as usize;
    let mut nll = Vec::new();
    let mut agree = 0;
    // The `IQ3_S` captures are older than `tools/oracle`'s name for it.
    let best = golden.get("api.best");
    let best = &best.unwrap_or_else(|| golden.expect("api.top1")).i32_data;
    rig.sequence.reset(&rig.cards).unwrap();
    for piece in prompt.chunks(1100) {
        let first = rig.sequence.position();
        (rig.cards.run(&mut rig.sequence, piece, 0, None)).unwrap();
        let rows = rig.cards.hidden_rows().unwrap();
        for (i, h) in rows.chunks(hidden).take(piece.len()).enumerate() {
            let logits = rig.cards.head_of(h).unwrap();
            let p = first + i;
            agree += usize::from(argmax(&logits) as i32 == best[p]);
            if let Some(&next) = prompt.get(p + 1) {
                nll.push(cost(&logits, next));
            }
        }
    }
    let mean = |x: &[f32]| x.iter().sum::<f32>() / x.len() as f32;
    let theirs = golden.f32("api.nll");
    let (ours, theirs) = (mean(&nll), mean(&theirs[..nll.len()]));
    println!(
        "{} positions: nll {ours:.5} against {theirs:.5}, the same likeliest token at {agree}",
        prompt.len()
    );
    assert!((ours - theirs).abs() < 0.02);
    assert!(agree * 100 >= prompt.len() * 95);
}

/// What `next` costs under a row of logits.
fn cost(logits: &[f32], next: u32) -> f32 {
    let top = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum: f64 = logits.iter().map(|&l| f64::from(l - top).exp()).sum();
    (sum.ln() + f64::from(top - logits[next as usize])) as f32
}
