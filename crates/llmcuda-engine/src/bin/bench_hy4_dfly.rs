//! What Hy4.1-flash's drafter is worth: the price of a verify pass by its
//! rows, how often each draft is kept, and tokens a second with drafts and
//! without, the texts compared token for token.
//!
//! `bench_hy4_dfly <prompt.ids>...`, the model from `LLMCUDA_MODEL`, the
//! drafter from `LLMCUDA_HY4_DRAFTER`. A prompt is a file of token ids
//! between spaces, the chat's markup included.
//!
//! * `LLMCUDA_BENCH_SPLIT` is `tensor` (default) or `layer`, over two cards.
//! * `LLMCUDA_BENCH_TOKENS` (default 256) are decoded after each prompt, or
//!   fewer where the text ends.
//! * `LLMCUDA_BENCH_ROUNDS` (default 3) times each, plain and drafted in
//!   turn and the first of a round changing about.
//! * `LLMCUDA_BENCH_WAYS`: ways to draft, by commas (default `3`). `n` drafts
//!   as the server does with `n` tokens at most: its rule, `Lengths`, says
//!   how many, and how many of them a pass verifies. `n:p` drafts `n` and
//!   verifies all before the first under a confidence of `p`, so `n:0` the
//!   whole draft.
//! * `LLMCUDA_BENCH_TRACE` is a file to write in place of all timing: a line
//!   a token of each plain text, with the text's name, how many of the seven
//!   tokens drafted there are the text's, and the confidence of each. What
//!   any way of choosing a draft's length would have done can be read off
//!   it, for a shorter draft is the beginning of a longer one. The text is
//!   what the model says greedily, or what a prompt's file has behind a `|`:
//!   one that was drawn, say.
//! * `LLMCUDA_CACHE_TYPE_K` and `LLMCUDA_CACHE_TYPE_V` set the cache format.
//!
//! One load runs everything, for the load is the long part. Wall clock.

use std::sync::Arc;
use std::time::Instant;

use llmcuda_cuda::kernels::hy4::POOL;
use llmcuda_cuda::kernels::hy4_dfly::Drafted;
use llmcuda_engine::drafting::length::{Costs, Lengths, Step};
use llmcuda_engine::models::hy_v4_flash::cuda::{HyModel, HyState, Limits};
use llmcuda_engine::models::hy_v4_flash::{DRAFTS, layer_ranges};
use llmcuda_gguf::GgufFile;
use llmcuda_model::config::KvCacheTypes;
use llmcuda_model::{EngramStore, Hy4Config, ModelConfig, SplitMode};
use tracing::{error, info};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// A prompt's name, the prompt, and the text to trace behind it, if given.
type Text = (String, Vec<i32>, Vec<i32>);

/// Rows of the widest verify pass.
const ROWS: usize = 8;

fn number(name: &str, default: usize) -> Result<usize> {
    Ok(std::env::var(name).map_or(Ok(default), |v| v.parse())?)
}

/// How a run drafts.
#[derive(Clone, Copy)]
struct Way {
    most: usize,
    /// Verified from this confidence on, or as the server decides.
    floor: Option<f32>,
}

impl Way {
    fn read(text: &str) -> Result<Self> {
        let (most, floor) = match text.split_once(':') {
            Some((most, floor)) => (most, Some(floor.parse()?)),
            None => (text, None),
        };
        let most: usize = most.parse()?;
        if !(1..ROWS).contains(&most) {
            return Err(format!("1 to {} drafts, not {most}", ROWS - 1).into());
        }
        Ok(Self { most, floor })
    }
}

impl Way {
    fn told(self) -> String {
        match self.floor {
            None => format!("{} drafts", self.most),
            Some(floor) => format!("{} drafts from {floor}", self.most),
        }
    }
}

/// What a run did.
#[derive(Default)]
struct Run {
    text: Vec<i32>,
    seconds: f64,
    passes: usize,
    /// By a draft's place: how many were verified, and how many of them the
    /// model chose too, given it chose those before.
    tried: [usize; ROWS],
    kept: [usize; ROWS],
    drafting: f64,
}

fn main() {
    let args = llmcuda_log::init_from_args();
    if let Err(e) = run(&args) {
        error!("{e}");
        std::process::exit(1);
    }
}

fn run(prompts: &[String]) -> Result<()> {
    let tokens = number("LLMCUDA_BENCH_TOKENS", 256)?;
    let rounds = number("LLMCUDA_BENCH_ROUNDS", 3)?;
    let ways = std::env::var("LLMCUDA_BENCH_WAYS").unwrap_or("3".into());
    let ways: Vec<Way> = ways.split(',').map(Way::read).collect::<Result<_>>()?;
    let mode = match std::env::var("LLMCUDA_BENCH_SPLIT").as_deref() {
        Ok("layer") => SplitMode::Layer,
        _ => SplitMode::Tensor,
    };
    let read = |ids: &str| -> Result<Vec<i32>> {
        let ids = ids.split_whitespace().map(str::parse);
        Ok(ids.collect::<std::result::Result<_, _>>()?)
    };
    let texts = prompts.iter().map(|path| -> Result<Text> {
        let ids = std::fs::read_to_string(path)?;
        let (prompt, given) = ids.split_once('|').unwrap_or((&ids, ""));
        let name = path.rsplit('/').next().unwrap_or(path);
        Ok((name.to_owned(), read(prompt)?, read(given)?))
    });
    let texts: Vec<Text> = texts.collect::<Result<_>>()?;
    let longest = texts.iter().map(|(_, ids, _)| ids.len()).max();
    let longest = longest.ok_or("no prompt")?;

    let path = std::env::var("LLMCUDA_MODEL")?;
    let file = Arc::new(GgufFile::open(&path)?);
    let mut config = ModelConfig::from_gguf(&file)?;
    config.kv_cache = KvCacheTypes::from_env()?;
    let hy: &mut Hy4Config = config.get_mut().ok_or("not hy_v4_flash")?;
    hy.engram_store = EngramStore::Mapped(Default::default());
    let ends: Vec<i32> = ["tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id"]
        .iter()
        .filter_map(|key| file.get_u32(key))
        .map(|id| id as i32)
        .collect();
    let limits = Limits {
        pass_rows: 2048,
        positions: (longest + tokens + 2 * ROWS).next_multiple_of(4),
    };
    let ranges = layer_ranges(&file, &config, limits.positions as u64, &[48 << 30; 2]);
    // Never dropped: the process ends with the measurements, and need not
    // give 70 GiB back a tensor at a time.
    let model = HyModel::load(&[0, 1], mode, &ranges, &file, config, limits)?;
    let model: &mut HyModel = Box::leak(Box::new(model));
    let drafter = GgufFile::open(std::env::var("LLMCUDA_HY4_DRAFTER")?)?;
    model.add_drafter(&drafter, &file)?;
    info!(
        "split by {mode}, the drafter {:?} MiB a card",
        model
            .drafter_bytes()?
            .iter()
            .map(|b| b >> 20)
            .collect::<Vec<_>>()
    );

    let mut state = model.new_state(limits.positions)?;
    if let Some(path) = std::env::var_os("LLMCUDA_BENCH_TRACE") {
        let mut lines = String::new();
        for text in &texts {
            let (kept, of) = trace(model, &mut state, text, tokens, &ends, &mut lines)?;
            let name = &text.0;
            info!(
                "{name}: {:.2} of 7 kept over {of} positions",
                kept as f64 / of as f64
            );
        }
        std::fs::write(path, lines)?;
        return Ok(());
    }
    prices(model, &mut state, &texts[0].1)?;
    let mut all = vec![(0usize, 0f64); ways.len() + 1];
    // As a server's, from one text to the next.
    let mut costs = vec![Costs::new(DRAFTS); ways.len()];
    for (name, prompt, _) in &texts {
        enter(model, &mut state, prompt)?;
        let mut runs: Vec<Vec<Run>> = (0..=ways.len()).map(|_| Vec::new()).collect();
        for round in 0..rounds {
            for turn in 0..=ways.len() {
                let i = (turn + round) % (ways.len() + 1);
                let way = i.checked_sub(1).map(|i| (ways[i], &mut costs[i]));
                let run = decode(model, &mut state, prompt, tokens, way, &ends)?;
                runs[i].push(run);
            }
        }
        let plain = &runs[0][0].text;
        for (i, of) in runs.iter().enumerate() {
            for run in of {
                if &run.text != plain {
                    let at = run.text.iter().zip(plain).take_while(|(a, b)| a == b);
                    return Err(format!("{name}: another text from token {}", at.count()).into());
                }
                all[i].0 += run.text.len();
                all[i].1 += run.seconds;
            }
            report(name, i.checked_sub(1).map(|i| ways[i]), of);
        }
    }
    let rate = |i: usize| all[i].0 as f64 / all[i].1;
    for (i, way) in ways.iter().enumerate() {
        info!(
            "every prompt, {}: {:.1} tok/s, {:.3} of plain's {:.1}",
            way.told(),
            rate(i + 1),
            rate(i + 1) / rate(0),
            rate(0),
        );
    }
    Ok(())
}

/// Read `prompt` but for its last token, which a step is made with.
fn enter(model: &mut HyModel, state: &mut HyState, prompt: &[i32]) -> Result<()> {
    state.rewind_in_place(0);
    if state.position() != 0 {
        *state = model.new_state(state.max_seq())?;
    }
    read(model, state, &prompt[..tail(prompt)])?;
    read(model, state, &prompt[..prompt.len() - 1])
}

/// Where [`again`] goes back to: a few rows before the last token, for the
/// drafter reads what the last pass left, and a whole number of pools, where
/// a sequence always can.
fn tail(prompt: &[i32]) -> usize {
    (prompt.len() - 1).saturating_sub(ROWS) / POOL * POOL
}

/// Go back to before the last token of `prompt`, which `state` began with.
/// By the same passes as [`enter`]: rows read in passes of other widths have
/// other bits, and what follows may be another text.
fn again(model: &mut HyModel, state: &mut HyState, prompt: &[i32]) -> Result<()> {
    let to = tail(prompt);
    if !(state.rewind_in_place(to) && state.position() == to) {
        return enter(model, state, prompt);
    }
    read(model, state, &prompt[..prompt.len() - 1])
}

fn read(model: &mut HyModel, state: &mut HyState, tokens: &[i32]) -> Result<()> {
    while state.position() < tokens.len() {
        let end = (state.position() + model.pass_rows()).min(tokens.len());
        model.forward(&mut [(&tokens[..end], state)], 0)?;
    }
    model.synchronize()?;
    Ok(())
}

/// Milliseconds of a pass by its rows, each row's choice on the host, and of
/// a draft by its tokens: medians, the widths taking turns.
fn prices(model: &mut HyModel, state: &mut HyState, prompt: &[i32]) -> Result<()> {
    const TIMES: usize = 25;
    enter(model, state, &prompt[..prompt.len() - ROWS])?;
    let at = state.position();
    let mut passes = [const { Vec::new() }; ROWS];
    let mut drafts = [const { Vec::new() }; ROWS];
    for _ in 0..TIMES {
        for rows in 1..=ROWS {
            let started = Instant::now();
            model.forward(&mut [(&prompt[..at + rows], &mut *state)], rows)?;
            let mut chosen = [0; ROWS];
            model.greedy(&mut chosen[..rows])?;
            passes[rows - 1].push(started.elapsed().as_secs_f64() * 1e3);
            if rows < ROWS {
                let mut drafted = vec![Drafted::from_raw([0, 0]); rows];
                let started = Instant::now();
                assert!(model.draft(state, prompt[at + rows], &mut drafted)?);
                drafts[rows - 1].push(started.elapsed().as_secs_f64() * 1e3);
            }
            assert!(state.rewind_in_place(at) && state.position() == at);
        }
    }
    let median = |times: &mut Vec<f64>| {
        times.sort_by(f64::total_cmp);
        format!("{:.2}", times[times.len() / 2])
    };
    let passes: Vec<String> = passes.iter_mut().map(median).collect();
    let drafts: Vec<String> = drafts[..ROWS - 1].iter_mut().map(median).collect();
    info!("at {at}: a pass of 1 to 8 rows {} ms", passes.join(" "));
    info!("at {at}: a draft of 1 to 7 tokens {} ms", drafts.join(" "));
    Ok(())
}

/// Decode up to `tokens` greedily after `prompt`, which `state` holds.
fn decode(
    model: &mut HyModel,
    state: &mut HyState,
    prompt: &[i32],
    tokens: usize,
    mut way: Option<(Way, &mut Costs)>,
    ends: &[i32],
) -> Result<Run> {
    again(model, state, prompt)?;
    let mut text = prompt.to_vec();
    let mut run = Run::default();
    let mut lengths = match &way {
        Some((_, costs)) => Lengths::new(costs),
        None => Lengths::new(&Costs::new(DRAFTS)),
    };
    let started = Instant::now();
    'text: while text.len() < prompt.len() + tokens {
        let at = state.position();
        let last = text[at];
        let mut drafted = [Drafted::from_raw([0, 0]); ROWS];
        let most = match &way {
            Some((Way { most, floor: None }, _)) => lengths.drafted().min(*most),
            Some((Way { most, .. }, _)) => *most,
            None => 0,
        };
        let wanted = most.min(prompt.len() + tokens - text.len() - 1);
        let began = Instant::now();
        let (mut made, mut sure) = (0, 0);
        if wanted > 0 && model.draft(state, last, &mut drafted[..wanted])? {
            made = wanted;
            let said = drafted[..wanted].iter().map(|d| d.confidence);
            sure = match &way {
                Some((Way { floor: None, .. }, costs)) => lengths.verified(costs, said),
                Some((Way { floor, .. }, _)) => {
                    said.take_while(|said| Some(*said) >= *floor).count()
                }
                None => 0,
            };
        }
        let drafting = began.elapsed().as_secs_f64();
        run.drafting += drafting;
        text.extend(drafted[..sure].iter().map(|d| d.token as i32));
        let rows = 1 + sure;
        let began = Instant::now();
        model.forward(&mut [(&text[..], &mut *state)], rows)?;
        let mut chosen = [0; ROWS];
        model.greedy(&mut chosen[..rows])?;
        let passing = began.elapsed().as_secs_f32() * 1e3;
        run.passes += 1;
        let window = &text[at + 1..];
        let right = window.iter().zip(&chosen).take_while(|(a, b)| a == b);
        let kept = right.count();
        if let Some((_, costs)) = &mut way {
            let first = drafted[..made].first();
            let step = Step {
                drafted: made,
                drafting: drafting as f32 * 1e3,
                rows,
                passing,
                tokens: 1 + kept,
                first: first.map(|d| (d.confidence, d.token as i32 == chosen[0])),
            };
            lengths.observe(costs, step);
        }
        for place in 0..sure.min(kept + 1) {
            run.tried[place] += 1;
            run.kept[place] += usize::from(place < kept);
        }
        text.truncate(at + 1);
        for &token in &chosen[..=kept] {
            text.push(token);
            if ends.contains(&token) {
                break 'text;
            }
        }
        let end = at + 1 + kept;
        if end < state.position() {
            assert!(state.rewind_in_place(end) && state.position() == end);
        }
    }
    run.seconds = started.elapsed().as_secs_f64();
    run.text = text.split_off(prompt.len());
    Ok(run)
}

/// A line of `lines` for each of up to `tokens` positions of the text after
/// a prompt, the plain one if none is given. Returns how many drafted tokens were the text's, and the
/// positions.
fn trace(
    model: &mut HyModel,
    state: &mut HyState,
    (name, prompt, given): &Text,
    tokens: usize,
    ends: &[i32],
    lines: &mut String,
) -> Result<(usize, usize)> {
    const MOST: usize = ROWS - 1;
    enter(model, state, prompt)?;
    let tokens = match given.len() {
        0 => tokens,
        given => tokens.min(given),
    };
    let mut text = prompt.clone();
    let mut drafts = Vec::new();
    while text.len() < prompt.len() + tokens && !ends.contains(&text[text.len() - 1]) {
        let mut drafted = [Drafted::from_raw([0, 0]); MOST];
        assert!(model.draft(state, text[text.len() - 1], &mut drafted)?);
        drafts.push(drafted);
        let mut next = [0];
        model.forward(&mut [(&text[..], &mut *state)], 1)?;
        model.greedy(&mut next)?;
        text.push(*given.get(text.len() - prompt.len()).unwrap_or(&next[0]));
    }
    let text = &text[prompt.len()..];
    // The last few drafts reach past what the text is known to be.
    let known = text.len().saturating_sub(MOST - 1);
    let mut all = 0;
    for (at, drafted) in drafts[..known].iter().enumerate() {
        let right = drafted.iter().zip(&text[at..]);
        let right = right.take_while(|(d, t)| d.token as i32 == **t).count();
        all += right;
        let sure: Vec<String> = drafted
            .iter()
            .map(|d| format!("{:.4}", d.confidence))
            .collect();
        lines.push_str(&format!("{name} {right} {}\n", sure.join(" ")));
    }
    Ok((all, known))
}

fn report(name: &str, way: Option<Way>, runs: &[Run]) {
    let rates = runs.iter().map(|r| r.text.len() as f64 / r.seconds);
    let rates: Vec<String> = rates.map(|r| format!("{r:.1}")).collect();
    let run = &runs[0];
    let how = match way {
        None => "plain".to_owned(),
        Some(way) => way.told(),
    };
    let kept = run.tried.iter().zip(&run.kept);
    let kept: Vec<String> = kept
        .filter(|(tried, _)| **tried > 0)
        .map(|(tried, kept)| format!("{:.2}", *kept as f64 / *tried as f64))
        .collect();
    info!(
        "{name}, {how}: {} tokens, {} tok/s, {:.2} a pass, kept {}, drafting {:.2} ms a pass",
        run.text.len(),
        rates.join(" "),
        run.text.len() as f64 / run.passes as f64,
        kept.join(" "),
        run.drafting / run.passes as f64 * 1e3,
    );
}
