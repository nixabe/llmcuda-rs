//! How fast NemoChonk reads a prompt that nobody drafts from, its pieces for
//! their caches alone or whole, and what a step costs whose token is picked on
//! the host, as a sampled or constrained one is.
//!
//! `bench_nemo_read <prompt.ids>`, the model from `LLMCUDA_MODEL`. The prompt
//! is a file of token ids between spaces, read over and over up to a length.
//!
//! * `LLMCUDA_BENCH_CARDS` (default 1), `LLMCUDA_BENCH_SPLIT`,
//!   `LLMCUDA_BENCH_KEPT`, `LLMCUDA_BENCH_WIDTH` (default 2048) and
//!   `LLMCUDA_CACHE_TYPE_K` are `bench_nemo_mtp`'s.
//! * `LLMCUDA_BENCH_DEPTHS` (default 16384): prompt lengths, by commas.
//! * `LLMCUDA_BENCH_ROUNDS` (default 3) reads each length both ways in turn,
//!   the first of a round changing about.
//! * `LLMCUDA_BENCH_TOKENS` (default 250) are decoded after the last round of a
//!   length, the ways to pick one in turns, there and back: the medians of
//!   each. A step is timed from its launch to its token, on the host with the
//!   copy of the row and the serving runtime's own [`TokenPicker::pick`] over
//!   all of it. The sampler has a top-p of 0.95 and no top-k, which goes over
//!   the row several times; the grammar is within the text of a tool call's
//!   argument, and the likeliest token it allows is taken. Whatever is picked,
//!   the next step reads the likeliest token of the row, so every way has the
//!   same text.
//!
//! The logits after a prompt are the same bits both ways, all of them numbers,
//! or it fails. Wall clock.

use std::sync::Arc;
use std::time::Instant;

use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_engine::models::nemochonk::cuda::{NemoCards, NemoSequence};
use llmcuda_engine::sampling::{SamplingParams, TokenPicker};
use llmcuda_gguf::GgufFile;
use llmcuda_grammar::{
    CallSyntax, JsonSpec, ParamSpec, ToolConstraint, ToolGrammar, ToolSpec, ValueSpec, Vocab,
};
use llmcuda_model::ModelConfig;
use llmcuda_model::config::KvCacheTypes;
use tracing::{error, info};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn number(name: &str, default: usize) -> Result<usize> {
    Ok(std::env::var(name).map_or(Ok(default), |v| v.parse())?)
}

fn main() {
    let args = llmcuda_log::init_from_args();
    if let Err(e) = run(&args) {
        error!("{e}");
        std::process::exit(1);
    }
}

fn run(args: &[String]) -> Result<()> {
    let ids = std::fs::read_to_string(args.first().ok_or("no prompt")?)?;
    let ids = ids.split_whitespace().map(str::parse);
    let prompt: Vec<u32> = ids.collect::<std::result::Result<_, _>>()?;
    let depths = std::env::var("LLMCUDA_BENCH_DEPTHS").unwrap_or("16384".into());
    let depths = depths.split(',').map(str::parse);
    let depths: Vec<usize> = depths.collect::<std::result::Result<_, _>>()?;
    let rounds = number("LLMCUDA_BENCH_ROUNDS", 3)?;
    let tokens = number("LLMCUDA_BENCH_TOKENS", 250)?;
    let longest = depths.iter().max().ok_or("no length")?;
    let file = GgufFile::open(std::env::var("LLMCUDA_MODEL")?)?;
    let call = Call::new(&file)?;
    let mut cards = load(&file, longest + tokens + 1)?;
    let cache = KvCacheTypes::from_env()?.k;
    let mut sequence = cards.sequence(longest + tokens + 1, cache, false)?;
    for depth in depths {
        let prompt: Vec<u32> = prompt.iter().copied().cycle().take(depth).collect();
        let mut rates = [const { Vec::new() }; 2];
        let mut after: Option<Vec<f32>> = None;
        for round in 0..rounds {
            for turn in 0..2 {
                let whole = (round + turn) % 2 == 0;
                let (rate, logits) = read(&mut cards, &mut sequence, &prompt, whole)?;
                rates[usize::from(whole)].push(format!("{rate:.0}"));
                if !same(&logits, after.get_or_insert_with(|| logits.clone())) {
                    return Err(format!("other logits after {depth} tokens").into());
                }
            }
        }
        let [caches, whole] = rates.map(|r| r.join(" "));
        info!("{depth} tokens: whole {whole} tok/s, for the caches {caches}");
        steps(&mut cards, &mut sequence, &call, tokens)?;
    }
    Ok(())
}

/// Whether two rows of logits are the same bits, all of them numbers.
fn same(a: &[f32], b: &[f32]) -> bool {
    let bits = |(a, b): (&f32, &f32)| a.is_finite() && a.to_bits() == b.to_bits();
    a.len() == b.len() && a.iter().zip(b).all(bits)
}

fn load(file: &GgufFile, capacity: usize) -> Result<NemoCards> {
    let count = number("LLMCUDA_BENCH_CARDS", 1)?;
    let open = |i| -> Result<_> { Ok(Cuda::default_stream(&Cuda::open(i)?)) };
    let streams = (0..count).map(open).collect::<Result<Vec<_>>>()?;
    let width = number("LLMCUDA_BENCH_WIDTH", 2048)?;
    let tensor = std::env::var("LLMCUDA_BENCH_SPLIT").is_ok_and(|split| split == "tensor");
    let mut cards = if tensor {
        let streams = streams
            .try_into()
            .map_err(|_| "a tensor split is over two cards")?;
        NemoCards::load_halves(&streams, file, width, capacity, false)?
    } else {
        let layers = ModelConfig::from_gguf(file)?.num_layers as usize;
        let from = |card: usize| card * layers / count;
        let ranges: Vec<_> = (0..count).map(|c| from(c)..from(c + 1)).collect();
        NemoCards::load(&streams, file, &ranges, width, capacity, false)?
    };
    if cards.share(file)? {
        info!("two cards share narrow passes");
    }
    if number("LLMCUDA_BENCH_KEPT", 0)? > 0 {
        let taken = cards.keep_halves(&vec![usize::MAX; count])?;
        info!("dense matrices in binary16 too: {taken:?} bytes");
    }
    Ok(cards)
}

/// Read `prompt` from the start, all of its pieces but the last `whole` or
/// for their caches: tokens a second until its first token is chosen, and the
/// logits it is chosen from.
fn read(
    cards: &mut NemoCards,
    sequence: &mut NemoSequence,
    prompt: &[u32],
    whole: bool,
) -> Result<(f64, Vec<f32>)> {
    sequence.reset(cards)?;
    cards.synchronize()?;
    let started = Instant::now();
    let mut pieces = prompt.chunks(cards.width()).peekable();
    while let Some(piece) = pieces.next() {
        match pieces.peek() {
            None => cards.run(sequence, piece, 1, None)?,
            Some(_) if whole => cards.run(sequence, piece, 0, None)?,
            Some(_) => cards.read(sequence, piece)?,
        }
    }
    cards.greedy(1)?;
    let seconds = started.elapsed().as_secs_f64();
    let mut logits = vec![0.0; cards.vocab()];
    cards.logits(0, &mut logits)?;
    Ok((prompt.len() as f64 / seconds, logits))
}

/// A tool call under way: its grammar, and the tokens that spell its start.
struct Call {
    grammar: Arc<ToolGrammar>,
    start: Vec<i32>,
}

impl Call {
    /// Of a tool with one argument that is text.
    fn new(file: &GgufFile) -> Result<Self> {
        let pieces = file.get_string_array("tokenizer.ggml.tokens");
        let pieces: Vec<_> = pieces
            .ok_or("no tokens")?
            .iter()
            .map(|piece| spelled(piece))
            .collect();
        let eos = file.get_u32("tokenizer.ggml.eos_token_id");
        let of = |byte: u8| -> Result<i32> {
            let token = pieces.iter().position(|piece| piece[..] == [byte]);
            Ok(token.ok_or("a byte that is no token")? as i32)
        };
        let start = b"<tool_call>\n<function=read>\n<parameter=path>\n";
        let start = start.iter().map(|&byte| of(byte)).collect::<Result<_>>()?;
        let tool = ToolSpec {
            name: "read".into(),
            params: vec![ParamSpec {
                name: "path".into(),
                required: true,
                value: ValueSpec::Text,
                json: JsonSpec::Any,
            }],
        };
        let vocab = Arc::new(Vocab::new(&pieces, eos.as_slice()));
        let grammar = ToolGrammar::new(&CallSyntax::Xml, &[tool], false, vocab);
        Ok(Self {
            grammar: Arc::new(grammar.ok_or("no grammar")?),
            start,
        })
    }

    /// What picks the argument's next token.
    fn picker(&self) -> Result<TokenPicker> {
        let mut constraint = ToolConstraint::new(Arc::clone(&self.grammar));
        self.start
            .iter()
            .for_each(|&token| constraint.observe(token));
        if !constraint.is_masking() {
            return Err("the grammar is not in a call".into());
        }
        let constraint = Some(Box::new(constraint));
        Ok(TokenPicker::new(SamplingParams::GREEDY, constraint))
    }
}

/// The bytes of a token in GPT-2's spelling: a byte that prints stands for
/// itself, and the rest in order for the characters from 256 on.
fn spelled(token: &str) -> Vec<u8> {
    let prints = |c: u32| matches!(c, 33..=126 | 161..=172 | 174..=255);
    let hidden = |at: u32| (0..=255).filter(|&c| !prints(c)).nth(at as usize);
    let byte = |c: char| match u32::from(c) {
        c if prints(c) => Some(c as u8),
        c => hidden(c.checked_sub(256)?).map(|c| c as u8),
    };
    // A special token is no such spelling, and is text here.
    let bytes: Option<Vec<u8>> = token.chars().map(byte).collect();
    bytes.unwrap_or_else(|| token.into())
}

/// Where a step's token is picked, and from what memory.
const WAYS: [&str; 5] = [
    "on the card",
    "sampled from ordinary memory",
    "sampled from page-locked",
    "constrained from ordinary",
    "constrained from page-locked",
];

/// Milliseconds of a step of one row until its token is there, picked each of
/// the [`WAYS`].
fn steps(
    cards: &mut NemoCards,
    sequence: &mut NemoSequence,
    call: &Call,
    tokens: usize,
) -> Result<()> {
    let sampling = SamplingParams {
        temperature: 1.0,
        top_p: 0.95,
        seed: 7,
        ..SamplingParams::GREEDY
    };
    let mut sampled = TokenPicker::new(sampling, None);
    let mut times = [const { Vec::new() }; WAYS.len()];
    let mut locked = cards.host_row()?;
    let mut ordinary = vec![0.0; cards.vocab()];
    let mut scratch = Vec::with_capacity(cards.vocab());
    let mut token = cards.greedy(1)?[0] as u32;
    for i in 0..tokens {
        // There and back, so that no way always follows the same one.
        let (round, turn) = (i / WAYS.len(), i % WAYS.len());
        let way = match round % 2 {
            0 => turn,
            _ => WAYS.len() - 1 - turn,
        };
        let mut constrained = call.picker()?;
        cards.synchronize()?;
        let started = Instant::now();
        cards.run(sequence, &[token], 1, None)?;
        if way == 0 {
            token = cards.greedy(1)?[0] as u32;
        } else {
            let logits = match way % 2 {
                0 => cards.logits_on_host(0, &mut locked)?,
                _ => {
                    cards.logits(0, &mut ordinary)?;
                    &mut ordinary[..]
                }
            };
            let picker = if way < 3 {
                &mut sampled
            } else {
                &mut constrained
            };
            std::hint::black_box(picker.pick(logits, &mut scratch));
        }
        times[way].push(started.elapsed().as_secs_f64() * 1e3);
        if way != 0 {
            token = cards.greedy(1)?[0] as u32;
        }
    }
    for (way, mut times) in WAYS.iter().zip(times) {
        times.sort_by(f64::total_cmp);
        let median = times.get(times.len() / 2).copied().unwrap_or(f64::NAN);
        info!("a step {median:.3} ms, its token {way}");
    }
    Ok(())
}
