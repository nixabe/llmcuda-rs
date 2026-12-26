//! What NemoChonk's MTP block is worth: the price of a verify pass by its
//! rows and of a draft by its tokens, how often each draft is kept, and
//! tokens a second with drafts and without, the texts compared token for
//! token.
//!
//! `bench_nemo_mtp <prompt.ids>...`, the model from `LLMCUDA_MODEL`, the
//! block from `LLMCUDA_NEMO_MTP`. A prompt is a file of token ids between
//! spaces, the chat's markup included.
//!
//! * `LLMCUDA_BENCH_TOKENS` (default 256) are decoded after each prompt, or
//!   fewer where the text ends.
//! * `LLMCUDA_BENCH_ROUNDS` (default 3) times each, plain and drafted in
//!   turn and the first of a round changing about.
//! * `LLMCUDA_BENCH_WAYS`: ways to draft, by commas (default `3`). `n` drafts
//!   as the server does with `n` tokens at most: its rule, `Lengths`, says
//!   how many. `n:p` drafts until a token's confidence is under `p`, or `n`,
//!   and verifies all before that one, so `n:0` always `n`.
//! * `LLMCUDA_BENCH_TRACE` is a file to write in place of all timing: a line
//!   a token of each plain text, with the text's name, how many of the three
//!   tokens drafted there are the text's, and the confidence of each. The
//!   text is what the model says greedily, or what a prompt's file has behind
//!   a `|`: one that was drawn, say.
//! * `LLMCUDA_CACHE_TYPE_K`, which the values' type has to match, sets the
//!   cache format.
//!
//! One load runs everything, for the load is the long part. Wall clock.

use std::sync::Arc;
use std::time::Instant;

use cudarc::driver::CudaStream;
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_engine::cache::buffer::Home;
use llmcuda_engine::drafting::length::{Costs, Lengths, Step};
use llmcuda_engine::models::nemochonk::cuda::serve::DRAFTS;
use llmcuda_engine::models::nemochonk::cuda::{
    NemoCheckpoint, NemoModel, NemoMtp, NemoPass, NemoState,
};
use llmcuda_gguf::GgufFile;
use llmcuda_model::config::KvCacheTypes;
use tracing::{error, info};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// A prompt's name, the prompt, and the text to trace behind it, if given.
type Text = (String, Vec<u32>, Vec<u32>);

/// Rows of the widest verify pass, and tokens of the longest draft.
const ROWS: usize = 4;
const MOST: usize = ROWS - 1;
/// Rows of a prompt's pass.
const WIDTH: usize = 2048;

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
            return Err(format!("1 to {MOST} drafts, not {most}").into());
        }
        Ok(Self { most, floor })
    }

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
    text: Vec<u32>,
    seconds: f64,
    passes: usize,
    /// By a draft's place: how many were verified, and how many of them the
    /// model chose too, given it chose those before.
    tried: [usize; MOST],
    kept: [usize; MOST],
    drafting: f64,
}

/// The model, its drafter, and one sequence.
struct Rig {
    stream: Arc<CudaStream>,
    model: NemoModel,
    mtp: NemoMtp,
    pass: NemoPass,
    state: NemoState,
    /// Where the prompt ends, and the token the model says there.
    entered: NemoCheckpoint,
    first: u32,
    ends: Vec<u32>,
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
    let read = |ids: &str| -> Result<Vec<u32>> {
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
    let mut rig = Rig::load(longest + tokens + 2 * ROWS)?;

    if let Some(path) = std::env::var_os("LLMCUDA_BENCH_TRACE") {
        let mut lines = String::new();
        for text in &texts {
            let (kept, of) = rig.trace(text, tokens, &mut lines)?;
            let name = &text.0;
            info!(
                "{name}: {:.2} of {MOST} kept over {of} positions",
                kept as f64 / of as f64
            );
        }
        std::fs::write(path, lines)?;
        return Ok(());
    }
    rig.prices(&texts[0].1)?;
    let mut all = vec![(0usize, 0f64); ways.len() + 1];
    // As a server's, from one text to the next.
    let mut costs = vec![Costs::new(DRAFTS); ways.len()];
    for (name, prompt, _) in &texts {
        rig.enter(prompt)?;
        let mut runs: Vec<Vec<Run>> = (0..=ways.len()).map(|_| Vec::new()).collect();
        for round in 0..rounds {
            for turn in 0..=ways.len() {
                let i = (turn + round) % (ways.len() + 1);
                let way = i.checked_sub(1).map(|i| (ways[i], &mut costs[i]));
                runs[i].push(rig.decode(prompt, tokens, way)?);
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

impl Rig {
    fn load(capacity: usize) -> Result<Self> {
        let file = GgufFile::open(std::env::var("LLMCUDA_MODEL")?)?;
        let block = GgufFile::open(std::env::var("LLMCUDA_NEMO_MTP")?)?;
        let ends = ["tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id"];
        let ends = ends.iter().filter_map(|key| file.get_u32(key)).collect();
        let ctx = Cuda::open(0)?;
        let stream = Cuda::default_stream(&ctx);
        let model = NemoModel::load(&ctx, &stream, &file)?;
        let mtp = NemoMtp::load(&ctx, &stream, &block, &model)?;
        let pass = NemoPass::new(&stream, &model, WIDTH, capacity)?.with_drafts(&stream, &model)?;
        let cache = KvCacheTypes::from_env()?.k;
        let state = NemoState::new(&stream, &model, capacity, cache)?.drafted(&stream, &model)?;
        let entered = NemoCheckpoint::new(&stream, &model, Home::Device, true)?;
        Ok(Self {
            stream,
            model,
            mtp,
            pass,
            state,
            entered,
            first: 0,
            ends,
        })
    }

    /// Read `prompt`, and note where that leaves the sequence.
    fn enter(&mut self, prompt: &[u32]) -> Result<()> {
        let (stream, model, state) = (&self.stream, &self.model, &mut self.state);
        state.reset(stream)?;
        for piece in prompt.chunks(WIDTH) {
            let ends = state.position() + piece.len() == prompt.len();
            let logits = usize::from(ends);
            self.pass.run(stream, model, state, piece, logits, None)?;
            if ends {
                self.first = self.pass.greedy(stream, model, 1)?[0] as u32;
            }
            self.pass
                .follow(stream, model, &self.mtp, state, piece.len())?;
        }
        state.save(stream, &mut self.entered)?;
        Ok(Cuda::synchronize(stream)?)
    }

    /// The choices after `tokens`, the first `kept` of which stand.
    fn choose(&mut self, rows: usize) -> Result<Vec<u32>> {
        let chosen = self.pass.greedy(&self.stream, &self.model, rows)?;
        Ok(chosen.iter().map(|&t| t as u32).collect())
    }

    /// Decode up to `tokens` greedily after `prompt`, which was entered.
    fn decode(
        &mut self,
        prompt: &[u32],
        tokens: usize,
        mut way: Option<(Way, &mut Costs)>,
    ) -> Result<Run> {
        self.state.restore(&self.stream, &self.entered)?;
        let mut text = prompt.to_vec();
        text.push(self.first);
        let mut run = Run::default();
        let mut lengths = match &way {
            Some((_, costs)) => Lengths::new(costs),
            None => Lengths::new(&Costs::new(DRAFTS)),
        };
        let mut drafted = Vec::with_capacity(MOST);
        let started = Instant::now();
        'text: while text.len() < prompt.len() + tokens {
            let at = self.state.position();
            let most = match &way {
                Some((Way { most, floor: None }, _)) => lengths.drafted().min(*most),
                Some((Way { most, .. }, _)) => *most,
                None => 0,
            };
            let most = most.min(prompt.len() + tokens - text.len() - 1);
            let began = Instant::now();
            drafted.clear();
            if most > 0 {
                let unread = at - self.state.unread() + 1;
                let more = |so_far: &[(u32, f32)]| {
                    so_far.len() < most
                        && match &way {
                            Some((Way { floor: None, .. }, costs)) => {
                                lengths.goes_on(costs, so_far.iter().map(|d| d.1))
                            }
                            Some((Way { floor, .. }, _)) => {
                                so_far.iter().all(|d| Some(d.1) >= *floor)
                            }
                            None => false,
                        }
                };
                self.pass.draft(
                    &self.stream,
                    &self.model,
                    &self.mtp,
                    &mut self.state,
                    &text[unread..],
                    more,
                    &mut drafted,
                )?;
            }
            let said = drafted.iter().map(|d| d.1);
            let sure = match &way {
                Some((Way { floor: None, .. }, costs)) => lengths.verified(costs, said),
                Some((Way { floor, .. }, _)) => {
                    said.take_while(|said| Some(*said) >= *floor).count()
                }
                None => 0,
            };
            let drafting = began.elapsed().as_secs_f64();
            run.drafting += drafting;
            text.extend(drafted[..sure].iter().map(|d| d.0));
            let rows = 1 + sure;
            let began = Instant::now();
            let (stream, model) = (&self.stream, &self.model);
            if way.is_none() {
                let state = &mut self.state;
                self.pass.run(stream, model, state, &text[at..], 1, None)?;
            } else {
                if self.state.unread() > NemoPass::UNREAD {
                    let unread = &text[at - self.state.unread() + 1..=at];
                    self.pass
                        .catch_up(stream, model, &self.mtp, &mut self.state, unread)?;
                }
                self.pass
                    .verify(stream, model, &mut self.state, &text[at..])?;
            }
            let chosen = self.choose(rows)?;
            let passing = began.elapsed().as_secs_f32() * 1e3;
            run.passes += 1;
            let right = text[at + 1..].iter().zip(&chosen);
            let kept = right.take_while(|(a, b)| a == b).count();
            if let Some((_, costs)) = &mut way {
                self.pass.note(&self.stream, &mut self.state, 0, 1 + kept)?;
                self.pass
                    .stand(&self.stream, &mut self.state, 0, rows, 1 + kept)?;
                let step = Step {
                    drafted: drafted.len(),
                    drafting: drafting as f32 * 1e3,
                    rows,
                    passing,
                    tokens: 1 + kept,
                    first: drafted.first().map(|d| (d.1, d.0 == chosen[0])),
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
                if self.ends.contains(&token) {
                    break 'text;
                }
            }
        }
        run.seconds = started.elapsed().as_secs_f64();
        run.text = text.split_off(prompt.len());
        Ok(run)
    }

    /// A line of `lines` for each of up to `tokens` positions of the text
    /// after a prompt, the plain one if none is given. Returns how many
    /// drafted tokens were the text's, and the positions.
    fn trace(
        &mut self,
        (name, prompt, given): &Text,
        tokens: usize,
        lines: &mut String,
    ) -> Result<(usize, usize)> {
        self.enter(prompt)?;
        let tokens = match given.len() {
            0 => tokens,
            given => tokens.min(given),
        };
        let mut text = prompt.clone();
        text.push(*given.first().unwrap_or(&self.first));
        let mut drafts = Vec::new();
        while text.len() < prompt.len() + tokens && !self.ends.contains(&text[text.len() - 1]) {
            let (stream, model, state) = (&self.stream, &self.model, &mut self.state);
            let mut drafted = Vec::with_capacity(MOST);
            let unread = &text[state.position() - state.unread() + 1..];
            let more = |so_far: &[(u32, f32)]| so_far.len() < MOST;
            self.pass
                .draft(stream, model, &self.mtp, state, unread, more, &mut drafted)?;
            drafts.push(drafted);
            let last = &text[text.len() - 1..];
            self.pass.run(stream, model, state, last, 1, None)?;
            let next = self.pass.greedy(stream, model, 1)?[0] as u32;
            self.pass.note(stream, state, 0, 1)?;
            text.push(*given.get(text.len() - prompt.len()).unwrap_or(&next));
        }
        // The first token of the text is the prompt's last pass's, and the
        // last few drafts reach past what the text is known to be.
        let text = &text[prompt.len() + 1..];
        let known = text.len().saturating_sub(MOST - 1);
        let mut all = 0;
        for (at, drafted) in drafts[..known].iter().enumerate() {
            let right = drafted.iter().zip(&text[at..]);
            let right = right.take_while(|(d, t)| d.0 == **t).count();
            all += right;
            let sure: Vec<String> = drafted.iter().map(|d| format!("{:.4}", d.1)).collect();
            lines.push_str(&format!("{name} {right} {}\n", sure.join(" ")));
        }
        Ok((all, known))
    }

    /// Milliseconds of a pass by its rows, each row's choice on the host, and
    /// of a draft by its tokens: medians, the widths taking turns.
    fn prices(&mut self, prompt: &[u32]) -> Result<()> {
        const TIMES: usize = 25;
        self.enter(&prompt[..prompt.len() - ROWS])?;
        let at = self.state.position();
        let mut passes = [const { Vec::new() }; ROWS];
        let mut drafts = [const { Vec::new() }; MOST];
        for _ in 0..TIMES {
            for rows in 1..=ROWS {
                self.state.restore(&self.stream, &self.entered)?;
                Cuda::synchronize(&self.stream)?;
                let (stream, model, state) = (&self.stream, &self.model, &mut self.state);
                let mut time = |of: &mut dyn FnMut(&mut NemoPass, &mut NemoState) -> Result<()>| {
                    let started = Instant::now();
                    of(&mut self.pass, state)?;
                    Ok::<_, Box<dyn std::error::Error>>(started.elapsed().as_secs_f64() * 1e3)
                };
                if rows < ROWS {
                    let mut drafted = Vec::with_capacity(rows);
                    let next = &prompt[at..=at];
                    drafts[rows - 1].push(time(&mut |pass, state| {
                        let more = |so_far: &[(u32, f32)]| so_far.len() < rows;
                        pass.draft(stream, model, &self.mtp, state, next, more, &mut drafted)?;
                        Ok(())
                    })?);
                }
                passes[rows - 1].push(time(&mut |pass, state| {
                    pass.verify(stream, model, state, &prompt[at..at + rows])?;
                    pass.greedy(stream, model, rows)?;
                    Ok(())
                })?);
            }
        }
        let median = |times: &mut Vec<f64>| {
            times.sort_by(f64::total_cmp);
            format!("{:.2}", times[times.len() / 2])
        };
        let passes: Vec<String> = passes.iter_mut().map(median).collect();
        let drafts: Vec<String> = drafts.iter_mut().map(median).collect();
        info!(
            "at {at}: a pass of 1 to {ROWS} rows {} ms",
            passes.join(" ")
        );
        info!(
            "at {at}: a draft of 1 to {MOST} tokens {} ms",
            drafts.join(" ")
        );
        Ok(())
    }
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
