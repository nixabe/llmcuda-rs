//! The `hy_v4_flash` device forward against llama.cpp captures, and against
//! itself across the ways a prompt can be cut into passes.
//!
//! Needs two devices, for the model is larger than one, the model
//! (`LLMCUDA_HY4_MODEL`, its first shard) and its captures
//! (`docs/ORACLE.md`); skips without them. `LLMCUDA_HY4_SPLIT=tensor` runs
//! everything under a tensor split instead of a layer split: one process
//! has one model, which every test here shares. `LLMCUDA_HY4_LAYERS=4` loads
//! the first four layers alone, whose values are compared and nothing after.
#![cfg(feature = "cuda")]

#[path = "golden.rs"]
mod golden;

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_engine::cache::buffer::Home;
use llmcuda_engine::models::hy_v4_flash::cuda::{HyModel, HyState, Limits, Seen};
use llmcuda_engine::models::hy_v4_flash::layer_ranges;
use llmcuda_gguf::GgufFile;
use llmcuda_kernels::compare::compare;
use llmcuda_model::{EngramStore, Hy4Config, ModelConfig, SplitMode};

const DEFAULT_MODEL: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../models/Hy4.1-flash-GGUF/Hy4.1-flash-IQ3_S-00001-of-00002.gguf"
);
/// A prompt of a few tokens, every position of every tensor; and one longer
/// than a sparse layer's budget, the last positions of each.
const SHORT: &str = "hy4-short.bin";
const LONG: &str = "hy4-long.bin";

const PASS_ROWS: usize = 2048;

/// Rows of the passes a prompt is compared in: eight or fewer take the
/// narrow path.
fn compared_rows() -> usize {
    let set = std::env::var("LLMCUDA_HY4_PASS").ok();
    set.map_or(PASS_ROWS, |rows| rows.parse().expect("a number of rows"))
}

const POSITIONS: usize = 16_384;

struct Setup {
    model: HyModel,
    mode: SplitMode,
    /// Whether the model has all its layers, and so says something.
    whole: bool,
}

fn open() -> Option<Setup> {
    let path = std::env::var_os("LLMCUDA_HY4_MODEL").map_or(DEFAULT_MODEL.into(), PathBuf::from);
    if !path.exists() {
        println!("SKIPPED: no model at {}", path.display());
        return None;
    }
    if !Cuda::available() || Cuda::device_count().unwrap_or(0) < 2 {
        println!("SKIPPED: the model needs two devices");
        return None;
    }
    let mode = match std::env::var("LLMCUDA_HY4_SPLIT").as_deref() {
        Ok("tensor") => SplitMode::Tensor,
        _ => SplitMode::Layer,
    };
    let file = Arc::new(GgufFile::open(&path).expect("the model opens"));
    let mut config = ModelConfig::from_gguf(&file).expect("its configuration reads");
    let hy: &mut Hy4Config = config.get_mut().expect("it is hy_v4_flash");
    hy.engram_store = EngramStore::Mapped(Default::default());
    let layers = std::env::var("LLMCUDA_HY4_LAYERS").ok();
    let layers = layers.map(|n| n.parse().expect("a number of layers"));
    let whole = layers.is_none_or(|n| n >= config.num_layers);
    config.num_layers = layers.unwrap_or(config.num_layers);
    let ranges = layer_ranges(&file, &config, POSITIONS as u64, &[48 << 30; 2]);
    println!("split by {mode}, layers {ranges:?}");
    let limits = Limits {
        pass_rows: PASS_ROWS,
        positions: POSITIONS,
    };
    let model = HyModel::load(&[0, 1], mode, &ranges, &file, config, limits);
    Some(Setup {
        model: model.unwrap_or_else(|e| panic!("{e}")),
        mode,
        whole,
    })
}

/// The model, where it has every layer.
fn setup_whole() -> Option<MutexGuard<'static, Setup>> {
    let setup = setup()?;
    if !setup.whole {
        println!("SKIPPED: a model of its first layers says nothing");
        return None;
    }
    Some(setup)
}

fn setup() -> Option<MutexGuard<'static, Setup>> {
    static SETUP: OnceLock<Option<Mutex<Setup>>> = OnceLock::new();
    let setup = SETUP.get_or_init(|| open().map(Mutex::new)).as_ref()?;
    Some(setup.lock().unwrap_or_else(|e| e.into_inner()))
}

fn capture(name: &str) -> Option<golden::Golden> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../.golden")
        .join(name);
    if !path.exists() {
        println!("SKIPPED: no capture at {}", path.display());
        return None;
    }
    Some(golden::Golden::load(path).expect("the capture reads"))
}

/// Read `tokens` up to `to`, in passes of at most `width`.
fn read(model: &mut HyModel, state: &mut HyState, tokens: &[i32], to: usize, width: usize) {
    while state.position() < to {
        let end = (state.position() + width).min(to);
        model
            .forward(&mut [(&tokens[..end], state)], 1)
            .unwrap_or_else(|e| panic!("{e}"));
    }
}

fn logits(model: &mut HyModel, row: usize) -> Vec<f32> {
    let mut out = vec![0.0; model.config().vocab_size as usize];
    model.logits(row, &mut out).unwrap();
    out
}

fn argmax(row: &[f32]) -> usize {
    let mut best = 0;
    for (i, v) in row.iter().enumerate() {
        if *v > row[best] {
            best = i;
        }
    }
    best
}

/// Values a row of what the tap shows.
fn width_of(seen: &Seen<'_>, hidden: usize) -> usize {
    match seen.name {
        "result_norm" => hidden,
        _ => 4 * hidden,
    }
}

/// Compare a pass over the capture's prompt with it, value by value.
/// The least cosine of each kind of value, and its layer.
fn against(
    setup: &mut Setup,
    golden: &golden::Golden,
    verbose: bool,
) -> HashMap<String, (f32, usize)> {
    let tokens = golden.expect("api.tokens").i32_data.clone();
    let worst: Mutex<HashMap<String, (f32, usize)>> = Mutex::default();
    let (parted, whole) = (setup.mode == SplitMode::Tensor, setup.whole);
    let hidden = setup.model.config().hidden_size as usize;
    let mut state = setup.model.new_state(tokens.len()).unwrap();
    let tap = |seen: Seen<'_>| {
        // The final norm of a model cut short is of other streams.
        if seen.name == "result_norm" && !whole {
            return;
        }
        // Under a tensor split the first card's stand for both, but for the
        // heads' outputs, of which a card has its own.
        if parted && (seen.rank > 0 || seen.name == "attn_kqv") {
            return;
        }
        let key = match seen.name {
            "hc_init" | "result_norm" => seen.name.to_owned(),
            name => format!("{name}-{}", seen.layer),
        };
        let key = if key == "result_norm" {
            "h_nextn".to_owned()
        } else {
            key
        };
        let Some(want) = golden.get(&key) else {
            return;
        };
        let want = &want.f32_data;
        let mut got = vec![0.0f32; seen.elements];
        Cuda::copy_to_host(seen.stream, seen.buffer, 0, &mut got).unwrap();
        // A capture of a long prompt has its last positions, and so has a
        // last pass narrower than the prompt.
        let both = got.len().min(want.len());
        let (got, want) = (&got[got.len() - both..], &want[want.len() - both..]);
        let r = compare(got, want);
        if verbose {
            println!(
                "{key:>18} cos {:.7} max_abs {:.3e}",
                r.cosine_similarity, r.max_abs_error
            );
        }
        if verbose && ["l_out", "result_norm"].contains(&seen.name) {
            let rows = got.len() / width_of(&seen, hidden);
            let width = got.len() / rows;
            let each = got.chunks(width).zip(want.chunks(width));
            let each: Vec<String> = each
                .map(|(a, b)| format!("{:.4}", compare(a, b).cosine_similarity))
                .collect();
            println!("{key:>18} a row: {}", each.join(" "));
        }
        let mut worst = worst.lock().unwrap();
        let near = seen.name == "l_out" && seen.layer < NEAR_LAYERS;
        for name in [seen.name, "near"].into_iter().take(1 + usize::from(near)) {
            let entry = worst.entry(name.to_owned()).or_insert((1.0, 0));
            if r.cosine_similarity < entry.0 {
                *entry = (r.cosine_similarity, seen.layer);
            }
        }
    };
    let mut from = 0;
    while from < tokens.len() {
        let end = (from + compared_rows()).min(tokens.len());
        // Only the last pass holds the captured positions.
        let tap = (end == tokens.len())
            .then_some(&tap as &llmcuda_engine::models::hy_v4_flash::cuda::Tap<'_>);
        setup
            .model
            .forward_tapped(&mut [(&tokens[..end], &mut state)], 1, tap)
            .unwrap_or_else(|e| panic!("{e}"));
        from = end;
    }
    worst.into_inner().unwrap()
}

/// Least cosine of a layer's output with llama.cpp's over the first layers,
/// where the two differ by what each rounds and little more: measured
/// 0.99992 on the short prompt and 0.99988 on the long one, at the fifth.
const NEAR: f32 = 0.9998;
const NEAR_LAYERS: usize = 5;

/// The same at any depth, and of the logits.
///
/// llama.cpp rounds what a Q8_0 or an expert product reads to eight bits a
/// block of 32; the narrow path here keeps it, the wide one rounds it to
/// binary16. Rounded as llama.cpp's, the first layer's attention came
/// fourteen times nearer to it and the layer five times (1 less the cosine:
/// 4.3e-6 to 3e-7, 6.9e-5 to 1.4e-5), and the logits no nearer: 0.9957 to
/// 0.9960 before, 0.9966 after. What is left at the end is a small
/// difference grown by the routing, whose experts change on near ties. The
/// two paths here end as far from each other (0.9976), and one path's cuts
/// of a prompt too (0.9964). One build put the short prompt's last logits
/// between 0.9947 and 0.9983 of llama.cpp's by whether it was read in
/// passes of 1 to 19 rows, so this says that nothing came apart, and
/// [`NEAR`] that the kernels are right.
const FAR: f32 = 0.99;

/// The last row's logits and winner against the capture's.
/// How far apart two rows may put two tokens that each prefers one of: one's
/// margin and the other's, added. The logits of a single row differ by up to
/// 1.6 between the engines, which is llama.cpp's rounding of activations to
/// eight bits and what the layers behind make of it, and by as much between
/// two cuts of a prompt.
const APART: f32 = 1.0;

/// The likeliest token of both rows, or how nearly each has the other's.
fn check_winner(row: &[f32], want: &[f32]) {
    let (own, theirs) = (argmax(row), argmax(want));
    let apart = (row[own] - row[theirs]) + (want[theirs] - want[own]);
    if own != theirs {
        println!("winner {own} and not {theirs}, apart by {apart:.3}");
    }
    assert!(apart < APART, "{own} and not {theirs}, apart by {apart}");
}

fn check_logits(setup: &mut Setup, golden: &golden::Golden) {
    if !setup.whole {
        println!("no logits: these are the model's first layers alone");
        return;
    }
    let got = logits(&mut setup.model, 0);
    let want = &golden.expect("api.logits").f32_data;
    let r = compare(&got, want);
    println!(
        "logits cos {:.7} max_abs {:.3} argmax {} against {}",
        r.cosine_similarity,
        r.max_abs_error,
        argmax(&got),
        argmax(want)
    );
    check_winner(&got, want);
    assert!(r.cosine_similarity > FAR);
}

fn report(worst: &HashMap<String, (f32, usize)>) {
    let mut names: Vec<_> = worst.iter().collect();
    names.sort_by(|a, b| a.1.0.total_cmp(&b.1.0));
    for (name, (cosine, layer)) in names {
        println!("{name:>14}: worst {cosine:.7}, layer {layer}");
    }
}

#[test]
fn a_short_prompt_matches_llama_cpp_layer_by_layer() {
    let (Some(golden), Some(mut setup)) = (capture(SHORT), setup()) else {
        return;
    };
    let worst = against(&mut setup, &golden, true);
    report(&worst);
    assert!(worst.contains_key("l_out"), "no layer was compared");
    assert!(worst["l_out"].0 > FAR, "{:?}", worst["l_out"]);
    assert!(worst["near"].0 > NEAR, "{:?}", worst["near"]);
    check_logits(&mut setup, &golden);
}

#[test]
fn a_long_prompt_matches_llama_cpp_past_the_sparse_budget() {
    let (Some(golden), Some(mut setup)) = (capture(LONG), setup()) else {
        return;
    };
    let worst = against(&mut setup, &golden, false);
    report(&worst);
    assert!(worst["l_out"].0 > FAR, "{:?}", worst["l_out"]);
    assert!(worst["near"].0 > NEAR, "{:?}", worst["near"]);
    check_logits(&mut setup, &golden);
}

/// The same prompt through the wide path's binary16 products and through the
/// narrow path's: how far apart rounding alone puts this model's logits,
/// which is what its distance to llama.cpp is read against ([`FAR`]).
#[test]
fn the_two_paths_agree_as_far_as_rounding_lets_them() {
    let Some(mut setup) = setup_whole() else {
        return;
    };
    for name in [SHORT, LONG] {
        let Some(golden) = capture(name) else {
            continue;
        };
        let tokens = golden.expect("api.tokens").i32_data.clone();
        let want = &golden.expect("api.logits").f32_data;
        let model = &mut setup.model;
        let mut rows: Vec<Vec<f32>> = vec![];
        for width in [PASS_ROWS, 9, 8, 1] {
            // Of the long one the last positions alone, after the same prompt.
            let from = tokens.len().saturating_sub(64) / 4 * 4;
            let mut state = model.new_state(tokens.len()).unwrap();
            read(model, &mut state, &tokens, from, PASS_ROWS);
            read(model, &mut state, &tokens, tokens.len(), width);
            let row = logits(model, 0);
            println!(
                "{name} in passes of {width}: cos {:.5} to llama.cpp, {} to the others, winner {}",
                compare(&row, want).cosine_similarity,
                rows.iter()
                    .map(|r| format!("{:.5}", compare(&row, r).cosine_similarity))
                    .collect::<Vec<_>>()
                    .join(" "),
                argmax(&row),
            );
            check_winner(&row, want);
            assert!(
                rows.iter()
                    .all(|r| compare(&row, r).cosine_similarity > FAR)
            );
            rows.push(row);
        }
    }
}

/// Every position's winner, on the decode path, but where the two are nearly
/// tied.
#[test]
fn every_position_has_llama_cpps_winner() {
    let Some(mut setup) = setup_whole() else {
        return;
    };
    for name in [SHORT, LONG] {
        let Some(golden) = capture(name) else {
            continue;
        };
        let tokens = golden.expect("api.tokens").i32_data.clone();
        let top = &golden.expect("api.top1").i32_data;
        let margin = &golden.expect("api.margin").f32_data;
        let model = &mut setup.model;
        let mut state = model.new_state(tokens.len()).unwrap();
        // The long one's last positions alone: the rest as a prompt.
        let from = tokens.len().saturating_sub(256) / 8 * 8;
        read(model, &mut state, &tokens, from, PASS_ROWS);
        let (mut same, mut apart) = (0, vec![]);
        while state.position() < tokens.len() {
            let at = state.position();
            let rows = 8.min(tokens.len() - at);
            model
                .forward(&mut [(&tokens[..at + rows], &mut state)], rows)
                .unwrap();
            let mut got = vec![0; rows];
            model.greedy(&mut got).unwrap();
            for (i, got) in got.into_iter().enumerate() {
                let want = top[at + i];
                if got == want {
                    same += 1;
                    continue;
                }
                let row = logits(model, i);
                let own = row[got as usize] - row[want as usize];
                apart.push((own + margin[at + i], at + i, got, want));
            }
        }
        apart.sort_by(|a, b| b.0.total_cmp(&a.0));
        println!(
            "{name}: {same} alike, {} not, apart by: {apart:.2?}",
            apart.len()
        );
        let wrong: Vec<_> = apart.iter().filter(|a| a.0 >= APART).collect();
        assert!(wrong.is_empty(), "{wrong:?}");
    }
}

/// Text the model has to have read the prompt to continue, and what a cut
/// of the same prompt into other passes gives.
#[test]
fn a_prompt_reads_the_same_however_it_is_cut() {
    let (Some(golden), Some(mut setup)) = (capture(LONG), setup_whole()) else {
        return;
    };
    let tokens = golden.expect("api.tokens").i32_data.clone();
    let model = &mut setup.model;
    let mut whole: Option<Vec<f32>> = None;
    // The last three cross the sparse budget on pieces of every kind.
    for width in [PASS_ROWS, 1000, 333] {
        let mut state = model.new_state(tokens.len()).unwrap();
        read(model, &mut state, &tokens, tokens.len(), width);
        let row = logits(model, 0);
        let Some(whole) = &whole else {
            whole = Some(row);
            continue;
        };
        let r = compare(&row, whole);
        println!(
            "cut at {width}: cos {:.7} max_abs {:.3}",
            r.cosine_similarity, r.max_abs_error
        );
        check_winner(&row, whole);
        assert!(r.cosine_similarity > FAR);
    }
}

/// Decoding from a prompt: each step alone, two sequences together, and
/// from a checkpoint or taken back in place, the same bits.
#[test]
fn a_decoded_row_is_the_same_bits_alone_together_and_again() {
    let (Some(golden), Some(mut setup)) = (capture(LONG), setup_whole()) else {
        return;
    };
    let mut tokens = golden.expect("api.tokens").i32_data.clone();
    tokens.truncate(2560);
    let prompt = tokens.len();
    let model = &mut setup.model;
    let mut state = model.new_state(prompt + 64).unwrap();
    read(model, &mut state, &tokens, prompt, 1024);
    let mut saved = model.new_checkpoint(Home::Host).unwrap();
    model.save(&state, &mut saved).unwrap();
    let mut rows = vec![];
    let mut next = argmax(&logits(model, 0)) as i32;
    for _ in 0..24 {
        tokens.push(next);
        model.forward(&mut [(&tokens, &mut state)], 1).unwrap();
        let row = logits(model, 0);
        let mut greedy = [0];
        model.greedy(&mut greedy).unwrap();
        next = argmax(&row) as i32;
        assert_eq!(greedy[0], next);
        rows.push(row);
    }
    println!("decoded {:?}", &tokens[prompt..]);

    // Again from the checkpoint.
    model.restore(&mut state, &saved).unwrap();
    assert_eq!(state.position(), prompt);
    for (i, want) in rows.iter().enumerate() {
        let end = prompt + i + 1;
        model
            .forward(&mut [(&tokens[..end], &mut state)], 1)
            .unwrap();
        assert!(logits(model, 0) == *want, "step {i} from a checkpoint");
    }
    // Taken back in place, to a pool's middle and to its start.
    for back in [prompt + 17, prompt + 8] {
        assert!(state.rewind_in_place(back));
        assert_eq!(state.position(), back);
        for (i, want) in rows.iter().enumerate().skip(back - prompt) {
            let end = prompt + i + 1;
            model
                .forward(&mut [(&tokens[..end], &mut state)], 1)
                .unwrap();
            assert!(
                logits(model, 0) == *want,
                "step {i} after going back to {back}"
            );
        }
    }

    // Beside another sequence, at another depth.
    let mut other = model.new_state(prompt).unwrap();
    read(model, &mut other, &tokens, 700, 512);
    model.restore(&mut state, &saved).unwrap();
    for (i, want) in rows.iter().enumerate() {
        let (at, end) = (other.position() + 1, prompt + i + 1);
        let mut both = [(&tokens[..at], &mut other), (&tokens[..end], &mut state)];
        model.forward(&mut both, 2).unwrap();
        assert!(logits(model, 1) == *want, "step {i} beside another");
    }
}

/// A pass that checks drafted tokens: what its rows give is what they give
/// alone, whatever comes behind them in the pass, right or wrong, and the
/// sequence goes on from any of them as if the rest had never been.
#[test]
fn a_row_is_the_same_bits_whatever_is_drafted_behind_it() {
    let (Some(golden), Some(mut setup)) = (capture(LONG), setup_whole()) else {
        return;
    };
    let tokens = golden.expect("api.tokens").i32_data.clone();
    let model = &mut setup.model;
    let from = 2560;
    let mut state = model.new_state(from + 256).unwrap();
    read(model, &mut state, &tokens, from, 1024);
    let mut saved = model.new_checkpoint(Home::Host).unwrap();
    model.save(&state, &mut saved).unwrap();
    let mut alone = vec![];
    for i in 0..48 {
        let end = from + i + 1;
        let pass = &mut [(&tokens[..end], &mut state)];
        model.forward(pass, 1).unwrap();
        alone.push(logits(model, 0));
    }
    model.restore(&mut state, &saved).unwrap();
    // Every width at every place in a pool, with one to all of its drafts
    // wrong.
    let mut wrong = vec![];
    for (i, want) in alone.iter().enumerate() {
        let (at, rows) = (from + i, 2 + i % 7);
        let right = 1 + i / 7 % rows;
        let mut drafted = tokens[..at + rows].to_vec();
        for t in &mut drafted[at + right..] {
            *t = (*t + 1000) % 100_000;
        }
        model.forward(&mut [(&drafted, &mut state)], rows).unwrap();
        for r in 0..right.min(alone.len() - i) {
            if logits(model, r) != alone[i + r] {
                wrong.push((i, rows, right, r));
            }
        }
        assert!(state.rewind_in_place(at));
        let pass = &mut [(&tokens[..at + 1], &mut state)];
        model.forward(pass, 1).unwrap();
        if logits(model, 0) != *want {
            wrong.push((i, rows, right, 100));
        }
    }
    assert!(wrong.is_empty(), "step, rows, right ones, row: {wrong:?}");
}

/// A prompt whose passes are given out before the last ones are done, with
/// checkpoints saved behind them in each kind of memory, ends in the bits it
/// has with every pass waited for, and so does one resumed at a checkpoint
/// whose window the caches have since written over. Says as much on the
/// model's first layers as on all.
#[test]
fn passes_given_ahead_and_checkpoints_behind_them_change_no_bit() {
    let Some(mut setup) = setup() else {
        return;
    };
    const PASSES: usize = 5;
    let model = &mut setup.model;
    // Few n-grams, whose rows are read from the file.
    let tokens: Vec<i32> = (0..PASSES * PASS_ROWS + 1)
        .map(|i| 1000 + (i % 7 * 311) as i32)
        .collect();
    let end = |model: &mut HyModel, state: &mut HyState| {
        let mut rows = logits(model, 0);
        model.forward(&mut [(&tokens, state)], 1).unwrap();
        rows.extend(logits(model, 0));
        rows
    };

    let mut state = model.new_state(tokens.len()).unwrap();
    while state.position() < PASSES * PASS_ROWS {
        let to = state.position() + PASS_ROWS;
        model
            .forward(&mut [(&tokens[..to], &mut state)], 1)
            .unwrap();
        model.synchronize().unwrap();
    }
    let want = end(model, &mut state);
    drop(state);

    for home in [Home::Host, Home::Locked, Home::Device] {
        let mut saved: Vec<_> = (1..PASSES)
            .map(|_| model.new_checkpoint(home).unwrap())
            .collect();
        let mut state = model.new_state(tokens.len()).unwrap();
        for pass in 1..=PASSES {
            let to = pass * PASS_ROWS;
            model
                .forward(&mut [(&tokens[..to], &mut state)], 1)
                .unwrap();
            if let Some(saved) = saved.get_mut(pass - 1) {
                model.save(&state, saved).unwrap();
            }
        }
        assert!(end(model, &mut state) == want, "{home:?}: given ahead");
        for saved in saved.iter().rev() {
            model.restore(&mut state, saved).unwrap();
            let from = state.position();
            read(model, &mut state, &tokens, PASSES * PASS_ROWS, PASS_ROWS);
            assert!(end(model, &mut state) == want, "{home:?}: from {from}");
        }
        println!("{home:?}: the same bits ahead and from 4 checkpoints");
    }
}

/// Under a tensor split the cards compute the streams each for itself, from
/// sums they share: any difference would grow from there.
#[test]
fn the_cards_of_a_tensor_split_hold_the_same_streams() {
    let (Some(golden), Some(mut setup)) = (capture(SHORT), setup()) else {
        return;
    };
    if setup.mode != SplitMode::Tensor {
        println!("SKIPPED: not a tensor split");
        return;
    }
    let tokens = golden.expect("api.tokens").i32_data.clone();
    type Values = HashMap<(usize, String, usize), Vec<f32>>;
    let values: Mutex<Values> = Mutex::default();
    let tap = |seen: Seen<'_>| {
        if ["l_out", "hc_attn_out", "result_norm"].contains(&seen.name) {
            let mut got = vec![0.0f32; seen.elements];
            Cuda::copy_to_host(seen.stream, seen.buffer, 0, &mut got).unwrap();
            let key = (seen.rank, seen.name.to_owned(), seen.layer);
            values.lock().unwrap().insert(key, got);
        }
    };
    let mut state = setup.model.new_state(tokens.len()).unwrap();
    setup
        .model
        .forward_tapped(&mut [(&tokens, &mut state)], 1, Some(&tap))
        .unwrap();
    let values = values.into_inner().unwrap();
    let mut compared = 0;
    for ((rank, name, layer), value) in &values {
        if *rank == 0 {
            let other = &values[&(1, name.clone(), *layer)];
            assert!(value == other, "{name}-{layer} differs between the cards");
            compared += 1;
        }
    }
    println!("{compared} values the same bits on both cards");
    assert!(compared > 0);
}

/// Two cards that divide a wide pass's streams between them, each with those
/// of its own rows, end a prompt and decode behind it in the bits of cards
/// that both have all: with the halves meeting between two runs of the
/// products, and within one.
#[test]
fn streams_divided_between_two_cards_change_no_bit() {
    let Some(mut setup) = setup() else {
        return;
    };
    if setup.mode != SplitMode::Tensor {
        println!("SKIPPED: not a tensor split");
        return;
    }
    let model = &mut setup.model;
    let tokens: Vec<i32> = (0..3 * PASS_ROWS + 4)
        .map(|i| 1000 + (i % 11 * 311 + i % 5) as i32)
        .collect();
    let prompt = tokens.len() - 3;
    let mut ends = |divide: bool, width: usize| {
        model.divide_streams(divide).unwrap();
        let mut state = model.new_state(tokens.len()).unwrap();
        read(model, &mut state, &tokens, prompt, width);
        let mut rows = logits(model, 0);
        // What the caches hold of the prompt's rows.
        for to in prompt + 1..=tokens.len() {
            read(model, &mut state, &tokens, to, 1);
            rows.extend(logits(model, 0));
        }
        rows
    };
    for width in [PASS_ROWS, 1100, 1025] {
        let whole = ends(false, width);
        assert!(whole.iter().all(|v| v.is_finite()));
        assert!(ends(true, width) == whole, "passes of {width}");
        println!("the same bits in passes of {width}");
    }
    assert!(ends(true, PASS_ROWS) != ends(true, 1025), "says nothing");
}
