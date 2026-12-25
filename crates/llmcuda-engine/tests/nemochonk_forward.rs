//! The `nemochonk` device forward against llama.cpp's captures, and
//! against itself at other pass widths.
//!
//! llama.cpp rounds activations to int8 before it contracts them with a
//! quantized weight, and this forward does not, so the two separate a
//! little at every projection. Each layer is therefore also run from
//! llama.cpp's own input to it, which is where a wrong layer shows; the
//! CPU reference is held to the same captures by `nemochonk_reference`.
//!
//! Needs a device, the model and the captures (`docs/ORACLE.md`); skips
//! without, and says so.
#[allow(dead_code)]
mod nemochonk_common;

use std::sync::Arc;

use cudarc::driver::CudaStream;
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_cuda::device::driver_available;
use llmcuda_engine::models::nemochonk::cuda::{NemoModel, NemoPass, NemoState};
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
    stream: Arc<CudaStream>,
    model: NemoModel,
    pass: NemoPass,
    state: NemoState,
}

impl Rig {
    fn new(file: &GgufFile, capacity: usize) -> Option<Self> {
        if !driver_available() {
            println!("SKIPPED: no CUDA driver on this host");
            return None;
        }
        let ctx = Cuda::open(0).expect("device 0 opens");
        let stream = Cuda::default_stream(&ctx);
        let model = NemoModel::load(&ctx, &stream, file).expect("the model loads");
        let pass = NemoPass::new(&stream, &model, WIDTH, capacity).expect("scratch");
        let state =
            NemoState::new(&stream, &model, capacity, KvCacheType::F16).expect("a sequence");
        Some(Self {
            stream,
            model,
            pass,
            state,
        })
    }

    /// `tokens` from the start in passes of `piece`; the logits of the last.
    fn run(&mut self, tokens: &[u32], piece: usize) -> Vec<f32> {
        self.state.reset(&self.stream).unwrap();
        for t in tokens.chunks(piece) {
            self.pass
                .run(&self.stream, &self.model, &mut self.state, t, 1, None)
                .unwrap();
        }
        let all = Cuda::download(&self.stream, &self.pass.logits(&self.stream)).unwrap();
        all[..self.model.vocab()].to_vec()
    }

    /// A pass that leaves the logits of four rows, against the head on one
    /// at a time.
    fn four_rows_of_logits_are_each_rows_own(&mut self, tokens: &[u32]) {
        let (stream, model) = (self.stream.clone(), &self.model);
        let (first, last) = tokens.split_at(tokens.len() - 4);
        self.state.reset(&stream).unwrap();
        for (t, logits) in [(first, 0), (last, 4)] {
            self.pass
                .run(&stream, model, &mut self.state, t, logits, None)
                .unwrap();
        }
        let all = Cuda::download(&stream, &self.pass.logits(&stream)).unwrap();
        let hidden = Cuda::download(&stream, &self.pass.hidden(&stream)).unwrap();
        let width = model.config().hidden_size as usize;
        for (row, h) in all
            .chunks(model.vocab())
            .zip(hidden.chunks(width))
            .take(last.len())
        {
            assert!(self.pass.head_of(&stream, model, h).unwrap() == row);
        }
    }

    /// Layer `l` alone over `streams`, from the start.
    fn layer(&mut self, l: usize, streams: &[f32]) -> Vec<f32> {
        self.state.reset(&self.stream).unwrap();
        self.layer_at(l, streams, 0)
    }

    /// The same at position `first`, after the passes before it.
    fn layer_at(&mut self, l: usize, streams: &[f32], first: usize) -> Vec<f32> {
        let state = &mut self.state;
        self.pass
            .layer_from(&self.stream, &self.model, state, l, streams, first, None)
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
    for l in 1..rig.model.config().num_layers as usize {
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
    let hidden = rig.model.config().hidden_size as usize;
    let budget = 2048;
    // Three attention layers from llama.cpp's own input, and what they
    // read. The rows go through in passes, so the later ones attend to
    // keys an earlier pass wrote.
    let mut failures = Vec::new();
    for l in [3, 17, 36] {
        let input = streams(&golden, l - 1);
        rig.state.reset(&rig.stream).unwrap();
        let mut got = Vec::new();
        let (mut same, mut listed) = (0, 0);
        let picks = &golden.expect(&format!("indexer_top_k-{l}")).f32_data;
        for (i, piece) in input.chunks(WIDTH * 3 * hidden).enumerate() {
            let first = i * WIDTH;
            got.extend(rig.layer_at(l, piece, first));
            let selected = Cuda::download(&rig.stream, rig.pass.selected()).unwrap();
            for r in (first..first + piece.len() / (3 * hidden)).filter(|r| *r >= budget) {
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
    let f16 = rig.state.bytes();
    rig.state = NemoState::new(&rig.stream, &rig.model, capacity, KvCacheType::Q8_0).unwrap();
    // 8 KiB a position of keys and values come to 17/32 of that.
    assert_eq!(f16 - rig.state.bytes(), capacity * 8192 / 32 * 15);
    reads_as_llama_cpp(&mut rig, &golden);
}

/// Every position's logits, the prompt read in passes: what each next token
/// costs, and the likeliest one, against llama.cpp's.
fn reads_as_llama_cpp(rig: &mut Rig, golden: &Golden) {
    let prompt = tokens(golden);
    let hidden = rig.model.config().hidden_size as usize;
    let mut nll = Vec::new();
    let mut agree = 0;
    let best = &golden.expect("api.best").i32_data;
    rig.state.reset(&rig.stream).unwrap();
    for piece in prompt.chunks(1100) {
        let first = rig.state.position();
        rig.pass
            .run(&rig.stream, &rig.model, &mut rig.state, piece, 0, None)
            .unwrap();
        let rows = Cuda::download(&rig.stream, &rig.pass.hidden(&rig.stream)).unwrap();
        for (i, h) in rows.chunks(hidden).take(piece.len()).enumerate() {
            let logits = rig.pass.head_of(&rig.stream, &rig.model, h).unwrap();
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
