//! `hy_v4_flash` through the serving path with its drafter, DFly2.1, and its
//! projector: **drafting changes no token**, of a text or of one with
//! images; and what is resumed is a prompt's own images and no other's.
//!
//! A sequence drafts only while it decodes alone, so one engine has both
//! texts of a request: the drafted one, served alone, and the plain one,
//! served beside another that is as long. They are the same tokens, chosen
//! greedily or drawn; on from a checkpoint, over the position where the next
//! is made, and after a resume; and the drafted one takes fewer steps.
//!
//! Passes of more than eight rows round otherwise than narrower ones, and a
//! text may turn on that where two tokens are near a tie. So both are to read
//! the prompt in the same passes: a first request, whose text is not looked
//! at, leaves the sequence that both go on from.
//!
//! Needs two devices, for the model is larger than one, the model
//! (`LLMCUDA_HY4_MODEL`, its first shard), the drafter
//! (`LLMCUDA_HY4_DRAFTER`) and the projector (`LLMCUDA_HY4_MMPROJ`); SKIPS
//! without them. `LLMCUDA_HY4_SPLIT=layer`
//! serves a layer split instead of a tensor split. One test, for the load is
//! the long part.
#![cfg(feature = "cuda")]

use std::collections::BTreeMap;
use std::path::PathBuf;

use llmcuda_backend::Backend;
use llmcuda_cache::CacheConfig;
use llmcuda_cuda::Cuda;
use llmcuda_engine::image::{ImagePlacement, SequenceImage};
use llmcuda_engine::{Devices, Engine, SamplingParams, ServingConfig, Speculation, WorkerPlan};
use llmcuda_gguf::GgufFile;
use llmcuda_kernels::hy4_vision::preprocess;
use llmcuda_model::{
    DeviceBackend, EngramStore, Hy4Config, Hy4VisionConfig, ModelConfig, SplitMode,
};
use llmcuda_sched::SchedulerConfig;
use llmcuda_sched::request::{NewRequest, RequestId};

const MODELS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../models/Hy4.1-flash-GGUF");

/// The template's turns without reasoning, around what the user says.
const BEFORE: &[i32] = &[
    120000, 13251, 120001, 120039, 59785, 287, 62, 4138, 506, 25, 3202, 32980, 1121, 120025,
    120000, 3717, 120001,
];
const AFTER: &[i32] = &[120025, 120000, 611, 10372, 120001, 120029, 120030];
/// "Write a Python module with an LRU cache class with get, put and delete,
/// a time-to-live for each entry, thread safety, and unit tests with pytest."
const CODE: &[i32] = &[
    15434, 259, 8010, 6337, 430, 292, 496, 36622, 11641, 1194, 430, 1144, 11, 3617, 303, 10691, 11,
    259, 1118, 5437, 2879, 540, 373, 1630, 8511, 11, 7072, 7860, 11, 303, 4585, 7061, 430, 86607,
    13,
];
/// "Write a short story, about 400 words, about a lighthouse keeper who
/// receives a letter addressed to the previous keeper."
const STORY: &[i32] = &[
    15434, 259, 4153, 6809, 11, 1201, 220, 4674, 5305, 11, 1201, 259, 321, 94715, 110200, 1491,
    20399, 259, 10684, 20384, 302, 269, 4456, 110200, 13,
];
/// What stands before, for and after an image's rows.
const IMAGE: [i32; 3] = [120_118, 120_120, 120_119];
/// A long and full answer to either goes on past this.
const OUTPUT: u32 = 120;
/// Where checkpoints are made, by default.
const RETENTION: usize = 2048;

fn found(name: &str, default: &str) -> Option<PathBuf> {
    let path = std::env::var_os(name).map_or(PathBuf::from(MODELS).join(default), PathBuf::from);
    if !path.exists() {
        println!("SKIPPED: no {}", path.display());
        return None;
    }
    Some(path)
}

fn engine() -> Option<Engine> {
    if !Cuda::available() || Cuda::device_count().unwrap_or(0) < 2 {
        println!("SKIPPED: not two CUDA devices");
        return None;
    }
    let path = found("LLMCUDA_HY4_MODEL", "Hy4.1-flash-IQ3_S-00001-of-00002.gguf")?;
    let drafter = found("LLMCUDA_HY4_DRAFTER", "Hy4.1-flash-DFly2.1-Q8_0.gguf")?;
    let projector = found("LLMCUDA_HY4_MMPROJ", "mmproj-Hy4.1-flash-Q8_0.gguf")?;
    let file = GgufFile::open(&path).expect("the model parses");
    let mut model = ModelConfig::from_gguf(&file).expect("the configuration reads");
    let hy: &mut Hy4Config = model.get_mut().expect("hy_v4_flash");
    hy.engram_store = EngramStore::Mapped(Default::default());
    let split = match std::env::var("LLMCUDA_HY4_SPLIT").as_deref() {
        Ok("layer") => SplitMode::Layer,
        _ => SplitMode::Tensor,
    };

    let cache = CacheConfig::with_defaults(model.clone()).expect("cache configuration");
    let block = cache.attention_block_size();
    let slots = 2;
    let drafts = 7;
    let sched = SchedulerConfig::new(4096, block, slots, 0.01, drafts)
        .expect("scheduler configuration")
        .with_prefill_slice(cache.gdn_retention_interval());
    let engine = Engine::with_workers(vec![WorkerPlan {
        devices: Devices::sharing(DeviceBackend::Cuda, [0, 1], split),
        card: String::new(),
        cache,
        sched,
        attention_blocks: 16_384 / block,
        gdn_slots: slots,
    }]);
    let serving = ServingConfig {
        speculation: Speculation::DFlash,
        dflash_gguf: Some(drafter),
        mmproj: Some(projector),
        ..ServingConfig::new(RETENTION)
    };
    engine
        .bind_devices(&path, model, serving)
        .unwrap_or_else(|(worker, failure)| panic!("{worker} failed to bind: {failure}"));
    Some(engine)
}

/// A prompt, with its images.
#[derive(Clone, Default)]
struct Prompt {
    tokens: Vec<i32>,
    images: Vec<SequenceImage>,
}

impl Prompt {
    fn text(parts: &[&[i32]]) -> Self {
        Self::default().and(parts)
    }

    /// With `parts` after it.
    fn and(mut self, parts: &[&[i32]]) -> Self {
        self.tokens.extend(parts.iter().copied().flatten());
        self
    }

    /// With a picture of `w` by `h` pixels after it: bands of colour that
    /// lean by `slope`.
    fn picture(mut self, w: u32, h: u32, slope: u32) -> Self {
        let cfg = Hy4VisionConfig::hy4_1_flash();
        let pixels = (0..h).flat_map(|y| (0..w).map(move |x| (x + y * slope) / 40 % 3));
        let rgb: Vec<u8> = pixels
            .flat_map(|band| [[210, 40, 30], [240, 240, 230], [20, 60, 190]][band as usize])
            .collect();
        let image = preprocess(&cfg, &rgb, w, h, 1024).expect("served");
        let (grid_h, grid_w) = cfg.token_grid(image.grid_h, image.grid_w);
        self.tokens.push(IMAGE[0]);
        let placement = ImagePlacement {
            start: self.tokens.len(),
            grid_h,
            grid_w,
            content_hash: u64::from(w) << 40 | u64::from(h) << 20 | u64::from(slope),
        };
        let rows = std::iter::repeat_n(IMAGE[1], placement.tokens());
        self.tokens.extend(rows);
        self.tokens.push(IMAGE[2]);
        self.images.push(SequenceImage {
            placement,
            image,
            video: false,
        });
        self
    }
}

/// What became of a request.
#[derive(Default)]
struct Told {
    text: Vec<i32>,
    /// Steps that gave it a token, and the first of them, from one.
    steps: usize,
    first: usize,
    /// Tokens of its prompt that were there.
    resumed: u32,
}

/// Serve `asked` at once and to the end.
fn served(engine: &mut Engine, next: &mut u64, asked: &[(&Prompt, SamplingParams)]) -> Vec<Told> {
    let mut told: BTreeMap<u64, Told> = BTreeMap::new();
    for (prompt, sampling) in asked {
        *next += 1;
        let request = NewRequest {
            id: RequestId(*next),
            prompt_tokens: prompt.tokens.len() as u32,
            max_output_tokens: OUTPUT,
        };
        let placed = engine
            .place_tokens(
                request,
                prompt.tokens.clone(),
                prompt.images.clone(),
                *sampling,
                None,
            )
            .unwrap_or_else(|failure| panic!("not placed: {failure}"));
        let resumed = placed.reusable_prefix_tokens;
        told.insert(
            *next,
            Told {
                resumed,
                ..Told::default()
            },
        );
    }
    let mut left = asked.len();
    for at in 1..1000 {
        for (_, step) in engine.step_devices().expect("the step runs") {
            let mut seen = Vec::new();
            for (id, token) in step.generated {
                let told = told.get_mut(&id.0).expect("a known request");
                if told.text.is_empty() {
                    told.first = at;
                }
                told.text.push(token);
                told.steps += usize::from(!seen.contains(&id));
                seen.push(id);
            }
            left -= step.completed.len();
        }
        if left == 0 {
            return told.into_values().collect();
        }
    }
    panic!("the requests did not complete");
}

/// How a prompt was read: on from which of its tokens, and in which step the
/// last of them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Read {
    from: usize,
    steps: usize,
}

/// The text of `prompt`, the same drafted and plain, and how the request
/// before those two read it.
fn the_same(
    engine: &mut Engine,
    next: &mut u64,
    name: &str,
    prompt: &Prompt,
    sampling: SamplingParams,
) -> (Vec<i32>, Read) {
    let read = served(engine, next, &[(prompt, sampling)]).remove(0);
    let read = Read {
        from: read.resumed as usize,
        steps: read.first,
    };
    let drafted = served(engine, next, &[(prompt, sampling)]).remove(0);
    let other = Prompt::text(&[BEFORE, CODE, STORY, AFTER]);
    let beside = [(prompt, sampling), (&other, SamplingParams::GREEDY)];
    let plain = served(engine, next, &beside).remove(0);
    let tokens = drafted.text.len();
    println!(
        "{name}: {tokens} tokens in {} steps drafted, {} plain, on from {} of {}; {read:?}",
        drafted.steps,
        plain.steps,
        drafted.resumed,
        prompt.tokens.len()
    );
    assert_eq!(drafted.resumed, plain.resumed, "{name}: not read alike");
    assert_eq!(drafted.first, plain.first, "{name}: not read alike");
    assert_eq!(drafted.text, plain.text, "{name}: drafts changed the text");
    // Whichever of the two is through its prompt first is alone for a few
    // steps.
    assert!(plain.steps + 20 > tokens, "{name}: not plain");
    assert!(drafted.steps * 10 < tokens * 9, "{name}: hardly drafted");
    (drafted.text, read)
}

#[test]
fn drafts_change_no_token() {
    let Some(mut engine) = engine() else { return };
    let (engine, next) = (&mut engine, &mut 0);
    texts(engine, next);
    images(engine, next);
}

fn drawn(seed: u64) -> SamplingParams {
    SamplingParams {
        temperature: 0.9,
        top_p: 0.95,
        seed,
        ..SamplingParams::GREEDY
    }
}

/// The turn after an answer, up to what is asked.
fn turn() -> [&'static [i32]; 2] {
    [&[120025], &BEFORE[14..]]
}

fn images(engine: &mut Engine, next: &mut u64) {
    let greedy = SamplingParams::GREEDY;
    let before = Prompt::text(&[BEFORE]);
    // 10 by 7 cells, so 7 rows of 11 tokens.
    let start = BEFORE.len() + 1;
    let asked = before.clone().picture(320, 224, 0).and(&[STORY, AFTER]);
    assert_eq!(asked.images[0].placement.end(), start + 77);
    let (said, _) = the_same(engine, next, "a picture", &asked, greedy);
    the_same(engine, next, "a picture, drawn", &asked, drawn(9));

    // A second turn has the first picture still, and one of its own. At once,
    // for the engine keeps two sequences that ended.
    let [end, user] = turn();
    let second = asked.clone().and(&[&said, end, user]);
    let second = second.picture(96, 480, 2).and(&[CODE, AFTER]);
    let (_, read) = the_same(engine, next, "a second turn's picture", &second, greedy);
    assert!(read.from > start + 77, "{read:?}: the first was read again");

    // The same tokens, and another picture under them: none of its rows are
    // the first's.
    let other = before.clone().picture(320, 224, 1).and(&[STORY, AFTER]);
    assert_eq!(other.tokens, asked.tokens);
    let (another, read) = the_same(engine, next, "another picture", &other, greedy);
    assert!(read.from <= start, "{read:?} is past the picture's start");
    assert_ne!(another, said, "the picture was read");

    // One that a checkpoint is made inside of: 16 rows of 33 tokens over
    // it. Then far past it, and back to the prompt that ends with it, on
    // from the checkpoint: the picture's last rows are read again.
    let filler: Vec<i32> = CODE
        .iter()
        .chain(STORY)
        .copied()
        .cycle()
        .take(3 * RETENTION)
        .collect();
    let over = Prompt::text(&[BEFORE, &filler[..RETENTION - 200]]).picture(1024, 512, 0);
    let place = over.images[0].placement;
    assert!(place.start < RETENTION && RETENTION + 200 < place.end());
    let far = over.clone().and(&[&filler[..2 * RETENTION], CODE, AFTER]);
    the_same(engine, next, "far past a picture", &far, greedy);
    let back = over.and(&[STORY, AFTER]);
    let (_, read) = the_same(engine, next, "on from inside a picture", &back, greedy);
    assert_eq!(read.from, RETENTION, "not on from the checkpoint");
}

fn texts(engine: &mut Engine, next: &mut u64) {
    let code = Prompt::text(&[BEFORE, CODE, AFTER]);
    let story = Prompt::text(&[BEFORE, STORY, AFTER]);
    let greedy = SamplingParams::GREEDY;

    let (said, _) = the_same(engine, next, "code", &code, greedy);
    let (first, _) = the_same(engine, next, "a story, drawn", &story, drawn(7));
    let (second, _) = the_same(engine, next, "another draw", &story, drawn(8));
    assert_ne!(first, second, "the draws are used");

    // On from what was said.
    let [end, user] = turn();
    let second = code.clone().and(&[&said, end, user, STORY, AFTER]);
    the_same(engine, next, "a second turn", &second, greedy);
    // And back to the middle of it.
    let part = code.clone().and(&[&said[..said.len() / 2], AFTER]);
    the_same(engine, next, "a part of it", &part, greedy);

    // Over the position a checkpoint is made at.
    let filler = CODE.iter().chain(STORY).copied().cycle();
    let filler: Vec<i32> = filler.take(3 * RETENTION).collect();
    let short = &filler[..RETENTION - 40 - code.tokens.len()];
    let long = Prompt::text(&[BEFORE, short, CODE, AFTER]);
    assert_eq!(long.tokens.len(), RETENTION - 40);
    the_same(engine, next, "over a checkpoint", &long, greedy);

    // Far past one, and then back to just behind it: further than the rings
    // go back, so on from the checkpoint. A prompt this long takes two steps
    // to read, and what is behind the checkpoint one.
    let far = Prompt::text(&[BEFORE, &filler, CODE, AFTER]);
    the_same(engine, next, "far past a checkpoint", &far, greedy);
    let back = Prompt::text(&[&far.tokens[..RETENTION + 200], CODE, AFTER]);
    let (_, read) = the_same(engine, next, "on from a checkpoint", &back, greedy);
    assert_eq!(read.steps, 1, "it was read from the start");
}
