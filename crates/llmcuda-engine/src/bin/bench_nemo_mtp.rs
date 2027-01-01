//! What NemoChonk's MTP block is worth: the price of a verify pass by its
//! rows and of a draft by its tokens, how often each draft is kept, and
//! tokens a second with drafts and without, the texts compared token for
//! token.
//!
//! `bench_nemo_mtp <prompt.ids>...`, the model from `LLMCUDA_MODEL`, the
//! block from `LLMCUDA_NEMO_MTP`. A prompt is a file of token ids between
//! spaces, the chat's markup included.
//!
//! * `LLMCUDA_BENCH_CARDS` (default 1) is how many cards have the model, as
//!   many of its layers on each.
//! * `LLMCUDA_BENCH_SPLIT` is how two cards divide it: `layer`, or `tensor`
//!   for half of every layer on each.
//! * `LLMCUDA_BENCH_SHARED` (default 1) is whether two cards share narrow
//!   passes.
//! * `LLMCUDA_BENCH_KEPT` (default 0) is whether the cards keep their dense
//!   matrices in binary16 too, as the server does with memory to spare.
//! * `LLMCUDA_BENCH_WIDTH` (default 2048) is how many rows of a prompt a pass
//!   takes.
//! * `LLMCUDA_BENCH_TOKENS` (default 256) are decoded after each prompt, or
//!   fewer where the text ends.
//! * `LLMCUDA_BENCH_ROUNDS` (default 3) times each, plain and drafted in
//!   turn and the first of a round changing about.
//! * `LLMCUDA_BENCH_WAYS`: ways to draft, by commas (default `3`). `n` drafts
//!   as the server does with `n` tokens at most: its rule, `Lengths`, says
//!   how many. `n:p` drafts until a token's confidence is under `p`, or `n`,
//!   and verifies all before that one, so `n:0` always `n`.
//! * `LLMCUDA_BENCH_DEPTHS`: prompt lengths, by commas. In place of the texts'
//!   timing it reads the first prompt over and over up to each length, and
//!   tells how fast, and what passes and drafts take there.
//! * `LLMCUDA_BENCH_DIVIDED`: for each of those lengths, over and over, `1`
//!   or `0`: whether two cards of a tensor split divide the prompt's rows as
//!   they do (`1`, the default), or both do what knows no halves whole.
//! * `LLMCUDA_BENCH_TRACE` is a file to write in place of all timing: a line
//!   a token of each plain text, with the text's name, how many of the three
//!   tokens drafted there are the text's, and the confidence of each. The
//!   text is what the model says greedily, or what a prompt's file has behind
//!   a `|`: one that was drawn, say.
//! * `LLMCUDA_PROFILE_ROWS` is a number of rows to run passes of, one
//!   after another at the end of the first prompt, in place of all timing:
//!   between the CUDA profiler's start and stop, for `nsys profile -t cuda
//!   -c cudaProfilerApi`.
//! * `LLMCUDA_CACHE_TYPE_K`, which the values' type has to match, sets the
//!   cache format.
//!
//! One load runs everything, for the load is the long part. Wall clock.

use std::time::Instant;

use cudarc::driver::Profiler;
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_cuda::kernels::nemo::GEMV_MAX_ROWS;
use llmcuda_engine::cache::buffer::Home;
use llmcuda_engine::drafting::length::{Costs, Lengths, Step};
use llmcuda_engine::drafting::together::Pace;
use llmcuda_engine::models::nemochonk::cuda::serve::DRAFTS;
use llmcuda_engine::models::nemochonk::cuda::{
    NemoCards, NemoMtp, NemoPass, NemoSave, NemoSequence,
};
use llmcuda_gguf::GgufFile;
use llmcuda_model::ModelConfig;
use llmcuda_model::config::KvCacheTypes;
use tracing::{error, info};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// A prompt's name, the prompt, and the text to trace behind it, if given.
type Text = (String, Vec<u32>, Vec<u32>);

/// Tokens of the longest draft, and rows of the widest pass that verifies one.
const MOST: usize = NemoPass::DRAFTED;
const ROWS: usize = MOST + 1;
/// Rows of a prompt's pass, unless `LLMCUDA_BENCH_WIDTH` says otherwise.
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
    cards: NemoCards,
    mtp: NemoMtp,
    state: NemoSequence,
    /// Where the prompt ends, and the token the model says there.
    entered: NemoSave,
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
    let depths = std::env::var("LLMCUDA_BENCH_DEPTHS").unwrap_or_default();
    let depths = depths.split(',').filter(|depth| !depth.is_empty());
    let depths: Vec<usize> = depths
        .map(str::parse)
        .collect::<std::result::Result<_, _>>()?;
    let longest = depths.iter().fold(longest, |most, &depth| most.max(depth));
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
    if let rows @ 1.. = number("LLMCUDA_PROFILE_ROWS", 0)? {
        return rig.profile(&texts[0].1, rows);
    }
    if !depths.is_empty() {
        let divided = std::env::var("LLMCUDA_BENCH_DIVIDED").unwrap_or("1".to_owned());
        let divided = divided.split(',').map(|on| on != "0").cycle();
        for (depth, divided) in depths.into_iter().zip(divided) {
            rig.cards.divide_rows(divided);
            info!("a prompt's rows divided between two cards: {divided}");
            let prompt = texts[0].1.iter().copied().cycle();
            rig.prices(&prompt.take(depth).collect::<Vec<_>>())?;
        }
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
        let count = number("LLMCUDA_BENCH_CARDS", 1)?;
        let open = |i| -> Result<_> { Ok(Cuda::default_stream(&Cuda::open(i)?)) };
        let streams = (0..count).map(open).collect::<Result<Vec<_>>>()?;
        let width = number("LLMCUDA_BENCH_WIDTH", WIDTH)?;
        let tensor = std::env::var("LLMCUDA_BENCH_SPLIT").is_ok_and(|split| split == "tensor");
        let mut cards = if tensor {
            let streams = streams
                .try_into()
                .map_err(|_| "a tensor split is over two cards")?;
            NemoCards::load_halves(&streams, &file, width, capacity, true)?
        } else {
            let layers = ModelConfig::from_gguf(&file)?.num_layers as usize;
            let from = |card: usize| card * layers / count;
            let ranges: Vec<_> = (0..count).map(|c| from(c)..from(c + 1)).collect();
            NemoCards::load(&streams, &file, &ranges, width, capacity, true)?
        };
        if number("LLMCUDA_BENCH_SHARED", 1)? > 0 && cards.share(&file)? {
            info!("two cards share narrow passes");
        }
        if number("LLMCUDA_BENCH_KEPT", 0)? > 0 {
            let taken = cards.keep_halves(&vec![usize::MAX; count])?;
            info!("dense matrices in binary16 too: {taken:?} bytes");
        }
        let mtp = cards.load_mtp(&block)?;
        let state = cards.sequence(capacity, KvCacheTypes::from_env()?.k, true)?;
        let entered = NemoSave::new(&cards, Home::Device, true)?;
        Ok(Self {
            cards,
            mtp,
            state,
            entered,
            first: 0,
            ends,
        })
    }

    /// Read `prompt`, and note where that leaves the sequence.
    fn enter(&mut self, prompt: &[u32]) -> Result<()> {
        let state = &mut self.state;
        state.reset(&self.cards)?;
        for piece in prompt.chunks(self.cards.width()) {
            let ends = state.position() + piece.len() == prompt.len();
            let logits = usize::from(ends);
            self.cards.run(state, piece, logits, None)?;
            if ends {
                self.first = self.cards.greedy(1)?[0] as u32;
            }
            self.cards.follow(&self.mtp, state, piece.len())?;
        }
        state.save(&self.cards, &mut self.entered)?;
        Ok(self.cards.synchronize()?)
    }

    /// The choices after `tokens`, the first `kept` of which stand.
    fn choose(&mut self, rows: usize) -> Result<Vec<u32>> {
        let chosen = self.cards.greedy(rows)?;
        Ok(chosen.iter().map(|&t| t as u32).collect())
    }

    /// Decode up to `tokens` greedily after `prompt`, which was entered.
    fn decode(
        &mut self,
        prompt: &[u32],
        tokens: usize,
        mut way: Option<(Way, &mut Costs)>,
    ) -> Result<Run> {
        self.state.restore(&self.cards, &self.entered)?;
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
                let unread = &text[unread..];
                self.cards
                    .draft(&self.mtp, &mut self.state, unread, more, &mut drafted)?;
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
            if way.is_none() {
                self.cards.run(&mut self.state, &text[at..], 1, None)?;
            } else {
                if self.state.unread() > NemoPass::UNREAD {
                    let unread = &text[at - self.state.unread() + 1..=at];
                    self.cards.catch_up(&self.mtp, &mut self.state, unread)?;
                }
                self.cards
                    .verify(&mut [&mut self.state], &[rows], &text[at..])?;
            }
            let chosen = self.choose(rows)?;
            let passing = began.elapsed().as_secs_f32() * 1e3;
            run.passes += 1;
            let right = text[at + 1..].iter().zip(&chosen);
            let kept = right.take_while(|(a, b)| a == b).count();
            if let Some((_, costs)) = &mut way {
                self.cards.note(&mut self.state, 0, 1 + kept)?;
                self.cards.stand(&mut self.state, 0, rows, 1 + kept)?;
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
            let state = &mut self.state;
            let mut drafted = Vec::with_capacity(MOST);
            let unread = &text[state.position() - state.unread() + 1..];
            let more = |so_far: &[(u32, f32)]| so_far.len() < MOST;
            self.cards
                .draft(&self.mtp, state, unread, more, &mut drafted)?;
            drafts.push(drafted);
            let last = &text[text.len() - 1..];
            self.cards.run(state, last, 1, None)?;
            let next = self.cards.greedy(1)?[0] as u32;
            self.cards.note(state, 0, 1)?;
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

    /// Passes of `rows` rows up to the end of `prompt`, for a profiler: as a
    /// draft's rows are verified, or, of more than those, as a prompt's are
    /// read.
    fn profile(&mut self, prompt: &[u32], rows: usize) -> Result<()> {
        const WARM: usize = 4;
        let wide = rows > GEMV_MAX_ROWS;
        let passes = if wide { 8 } else { 32 };
        let timed = rows * (passes + WARM);
        let from = prompt.len().checked_sub(timed).ok_or("a longer prompt")?;
        self.enter(&prompt[..from])?;
        let mut profiler = None;
        let mut started = Instant::now();
        for (i, tokens) in prompt[from..].chunks(rows).enumerate() {
            if i == WARM {
                self.cards.synchronize()?;
                profiler = Some(Profiler::new()?);
                started = Instant::now();
            }
            if wide {
                self.cards.run(&mut self.state, tokens, 0, None)?;
                self.cards.follow(&self.mtp, &mut self.state, rows)?;
                continue;
            }
            self.cards.verify(&mut [&mut self.state], &[rows], tokens)?;
            self.cards.greedy(rows)?;
        }
        self.cards.synchronize()?;
        let each = started.elapsed().as_secs_f64() * 1e3 / passes as f64;
        drop(profiler);
        info!("{passes} passes of {rows} rows, {each:.2} ms each");
        Ok(())
    }

    /// Milliseconds of a pass by its rows, each row's choice on the host, of a
    /// draft by its tokens, and of a token each for a few sequences in one
    /// pass of the block: medians, the widths taking turns. The rows are one
    /// sequence's as far as it may have so many, and then a few sequences'.
    fn prices(&mut self, prompt: &[u32]) -> Result<()> {
        const TIMES: usize = 25;
        const TOGETHER: usize = Pace::MOST;
        let started = Instant::now();
        self.enter(&prompt[..prompt.len() - ROWS])?;
        let seconds = started.elapsed().as_secs_f64();
        let at = self.state.position();
        info!("at {at}: read at {:.0} tok/s", at as f64 / seconds);
        let mut passes = [const { Vec::new() }; GEMV_MAX_ROWS];
        let mut drafts = [const { Vec::new() }; MOST];
        // What their caches hold makes no difference to the time.
        let mut others = Vec::new();
        for _ in 0..TOGETHER {
            let (capacity, cache) = (self.state.capacity(), KvCacheTypes::from_env()?.k);
            others.push(self.cards.sequence(capacity, cache, true)?);
        }
        let mut together = [const { Vec::new() }; TOGETHER];
        for _ in 0..TIMES {
            for count in 1..=TOGETHER {
                let mut states: Vec<&mut NemoSequence> = others.iter_mut().take(count).collect();
                for state in &mut states {
                    state.restore(&self.cards, &self.entered)?;
                }
                self.cards.synchronize()?;
                let next = vec![&prompt[at..=at]; count];
                let started = Instant::now();
                (self.cards).draft_together(&self.mtp, &mut states, &next)?;
                together[count - 1].push(started.elapsed().as_secs_f64() * 1e3);
            }
            for rows in ROWS + 1..=GEMV_MAX_ROWS {
                let mut states: Vec<&mut NemoSequence> = others.iter_mut().collect();
                for state in &mut states {
                    state.restore(&self.cards, &self.entered)?;
                }
                self.cards.synchronize()?;
                // As even as they go.
                let each: Vec<usize> = (0..TOGETHER).map(|i| (rows + i) / TOGETHER).collect();
                // Other tokens each, which are for other experts.
                let of = |(i, &rows): (usize, &usize)| &prompt[at - 64 * i..][..rows];
                let tokens = each.iter().enumerate().flat_map(of).copied();
                let tokens: Vec<u32> = tokens.collect();
                let started = Instant::now();
                self.cards.verify(&mut states, &each, &tokens)?;
                self.cards.greedy(rows)?;
                passes[rows - 1].push(started.elapsed().as_secs_f64() * 1e3);
            }
            for rows in 1..=ROWS {
                self.state.restore(&self.cards, &self.entered)?;
                self.cards.synchronize()?;
                let state = &mut self.state;
                let mut time =
                    |of: &mut dyn FnMut(&mut NemoCards, &mut NemoSequence) -> Result<()>| {
                        let started = Instant::now();
                        of(&mut self.cards, state)?;
                        Ok::<_, Box<dyn std::error::Error>>(started.elapsed().as_secs_f64() * 1e3)
                    };
                if rows < ROWS {
                    let mut drafted = Vec::with_capacity(rows);
                    let next = &prompt[at..=at];
                    drafts[rows - 1].push(time(&mut |cards, state| {
                        let more = |so_far: &[(u32, f32)]| so_far.len() < rows;
                        cards.draft(&self.mtp, state, next, more, &mut drafted)?;
                        Ok(())
                    })?);
                }
                passes[rows - 1].push(time(&mut |cards, state| {
                    cards.verify(&mut [state], &[rows], &prompt[at..at + rows])?;
                    cards.greedy(rows)?;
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
        let together: Vec<String> = together.iter_mut().map(median).collect();
        info!(
            "at {at}: a pass of 1 to {GEMV_MAX_ROWS} rows {} ms",
            passes.join(" ")
        );
        info!(
            "at {at}: a draft of 1 to {MOST} tokens {} ms",
            drafts.join(" ")
        );
        info!(
            "at {at}: a token each for 1 to {TOGETHER} sequences {} ms",
            together.join(" ")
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
