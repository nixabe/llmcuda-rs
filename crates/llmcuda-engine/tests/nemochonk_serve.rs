//! `nemochonk` through the serving path: the engine, its scheduler and
//! pager, and the architecture's own device runtime behind the worker.
//!
//! The forward is held to llama.cpp elsewhere (`nemochonk_forward.rs`). This
//! is the layer above it: requests prefill in pieces, decode beside each
//! other in one pass and end; what one generates does not depend on its
//! company, whoever joins or leaves and whichever steps it drafts in; and a
//! request that begins as an ended sequence did resumes it, at a checkpoint
//! or where it stands. With the image projector's file there too, a resumed
//! prompt's images are its own and no other's. With the MTP block's, all of
//! it again with drafts, and the texts are those written without.
//!
//! One test, because it loads the model, over several cards where one does not
//! hold it. Needs the devices and the model; SKIPS without them, the images without the projector and the drafts
//! without the block.
#[allow(dead_code)]
mod nemochonk_common;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use llmcuda_cache::CacheConfig;
use llmcuda_engine::image::{ImagePlacement, SequenceImage};
use llmcuda_engine::{
    Devices, Engine, SamplingParams, ServingConfig, SnapshotArenaSize, Speculation, WorkerPlan,
};
use llmcuda_kernels::pixtral_vision::preprocess;
use llmcuda_model::{DeviceBackend, KvCacheType, ModelConfig, PixtralConfig, SplitMode};
use llmcuda_sched::SchedulerConfig;
use llmcuda_sched::config::DEFAULT_WATERMARK_FRACTION;
use llmcuda_sched::request::{NewRequest, RequestId};

/// More than one pass takes together.
const SLOTS: u32 = 5;
/// Positions of all of them.
const POSITIONS: u32 = SLOTS * 8192;

/// A prompt and its images.
type Asked<'a> = (&'a [i32], &'a [SequenceImage]);

/// A request that comes after some steps of the others'.
struct Guest<'a> {
    asked: Asked<'a>,
    output: u32,
    sampling: SamplingParams,
    after: usize,
}

/// An engine and the ids it has given out.
struct Served {
    engine: Engine,
    next: u64,
    /// How the requests from here on are sampled.
    sampling: SamplingParams,
    /// The steps the engine has taken.
    steps: usize,
    /// How much of its prompt the last request to begin had computed.
    resumed: u32,
}

impl Served {
    /// The model at `path`, with the projector and the MTP block given.
    fn load(
        path: &Path,
        model: &ModelConfig,
        cards: &[usize],
        mmproj: Option<PathBuf>,
        block: Option<PathBuf>,
    ) -> Self {
        const DRAFTS: u32 = 3;
        let cache = CacheConfig::with_defaults(model.clone()).expect("cache configuration");
        let page = cache.attention_block_size();
        let drafts = if block.is_some() { DRAFTS } else { 0 };
        let watermark = DEFAULT_WATERMARK_FRACTION;
        let sched = SchedulerConfig::new(4096, page, SLOTS, watermark, drafts)
            .expect("scheduler configuration")
            .with_prefill_slice(cache.gdn_retention_interval());
        let split = match cards.len() {
            1 => SplitMode::None,
            _ if nemochonk_common::halves() => SplitMode::Tensor,
            _ => SplitMode::Layer,
        };
        let devices = Devices::sharing(DeviceBackend::Cuda, cards.iter().copied(), split);
        let engine = Engine::with_workers(vec![WorkerPlan {
            devices,
            card: String::new(),
            cache,
            sched,
            attention_blocks: POSITIONS / page,
            gdn_slots: SLOTS,
        }]);
        let serving = ServingConfig {
            // Three a slot, with the one on the card.
            snapshot_slots: SnapshotArenaSize::dense(3 * SLOTS as usize - 1),
            vram_checkpoints: 1,
            speculation: match block {
                Some(_) => Speculation::Mtp,
                None => Speculation::None,
            },
            dflash_gguf: block,
            mmproj,
            vision_cards: cards.len(),
            ..ServingConfig::new(2048)
        };
        engine
            .bind_devices(path, model.clone(), serving)
            .unwrap_or_else(|(worker, failure)| panic!("{worker} failed to bind: {failure}"));
        Self {
            engine,
            next: 0,
            sampling: SamplingParams::GREEDY,
            steps: 0,
            resumed: 0,
        }
    }

    fn place(&mut self, (prompt, images): Asked<'_>, output: u32) -> u64 {
        self.next += 1;
        let request = NewRequest {
            id: RequestId(self.next),
            prompt_tokens: prompt.len() as u32,
            max_output_tokens: output,
        };
        let placed = self.engine.place_tokens(
            request,
            prompt.to_vec(),
            images.to_vec(),
            self.sampling,
            None,
        );
        placed.unwrap_or_else(|failure| panic!("not placed: {failure}"));
        self.next
    }

    /// Serve `prompts` together: the tokens of each, and the steps until the
    /// first of them.
    fn serve(&mut self, prompts: &[&[i32]], output: u32) -> (Vec<Vec<i32>>, usize) {
        let asked: Vec<Asked<'_>> = prompts.iter().map(|p| (*p, &[][..])).collect();
        self.serve_asked(&asked, output)
    }

    fn serve_asked(&mut self, asked: &[Asked<'_>], output: u32) -> (Vec<Vec<i32>>, usize) {
        let guest = |&asked| Guest {
            asked,
            output,
            sampling: self.sampling,
            after: 0,
        };
        let guests: Vec<Guest<'_>> = asked.iter().map(guest).collect();
        self.serve_guests(&guests)
    }

    fn serve_guests(&mut self, guests: &[Guest<'_>]) -> (Vec<Vec<i32>>, usize) {
        let mut ids = vec![0; guests.len()];
        let mut tokens: BTreeMap<u64, Vec<i32>> = BTreeMap::new();
        let (mut steps, mut first, mut done) = (0, 0, 0);
        while done < ids.len() {
            for (id, guest) in ids.iter_mut().zip(guests) {
                if guest.after == steps {
                    self.sampling = guest.sampling;
                    *id = self.place(guest.asked, guest.output);
                }
            }
            steps += 1;
            assert!(steps < 300, "the requests did not complete");
            for (_, step) in self.engine.step_devices().expect("the step runs") {
                for (id, token) in step.generated {
                    if first == 0 {
                        first = steps;
                    }
                    tokens.entry(id.0).or_default().push(token);
                }
                done += step.completed.len();
                if let Some(&(_, resumed)) = step.begun.last() {
                    self.resumed = resumed;
                }
            }
        }
        self.steps += steps;
        (ids.iter().map(|id| tokens[id].clone()).collect(), first)
    }

    /// Fill every slot with short strangers, which leaves no kept sequence.
    fn forget(&mut self) {
        let strangers: Vec<Vec<i32>> = (0..SLOTS as usize).map(|s| prompt(90 + s, 40)).collect();
        let strangers: Vec<&[i32]> = strangers.iter().map(Vec::as_slice).collect();
        self.serve(&strangers, 2);
    }
}

fn prompt(seed: usize, len: usize) -> Vec<i32> {
    (0..len)
        .map(|i| 1000 + ((seed * 104_729 + i * 7919) % 100_000) as i32)
        .collect()
}

/// Red, blue, green and yellow.
const COLOURS: [[u8; 3]; 4] = [[220, 20, 20], [20, 40, 220], [20, 170, 40], [240, 220, 20]];

/// Put a picture of `w × h` pixels, all of one of [`COLOURS`], at the end of
/// `prompt`: a row of `[IMG]` for each of its cells' rows, which `[IMG_BREAK]`
/// ends, and the last `[IMG_END]`.
fn picture(prompt: &mut Vec<i32>, images: &mut Vec<SequenceImage>, colour: usize, w: u32, h: u32) {
    let rgb = COLOURS[colour].repeat((w * h) as usize);
    let image = preprocess(&PixtralConfig::nemochonk(), &rgb, w, h, 1024).expect("a picture");
    let placement = ImagePlacement {
        start: prompt.len(),
        grid_h: image.grid_h / 2,
        grid_w: image.grid_w / 2 + 1,
        content_hash: colour as u64,
    };
    for _ in 0..placement.grid_h {
        prompt.extend((1..placement.grid_w).map(|_| 10));
        prompt.push(12);
    }
    *prompt.last_mut().expect("rows") = 13;
    images.push(SequenceImage::new(placement, image));
}

/// The settings of a low effort and `[INST]`.
const OPENS: [i32; 14] = [
    1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 2358, 23665, 37, 3,
];
const SENTENCE: [i32; 23] = [
    1879, 62880, 52917, 1722, 44327, 1413, 133124, 1722, 14331, 1044, 1413, 1517, 115488, 2992,
    3223, 1460, 1263, 88722, 13766, 1398, 1327, 38240, 1046,
];
const ASKS: [i32; 14] = [
    14603, 43949, 1460, 4091, 1398, 1327, 4195, 38930, 1063, 4, 2599, 3682, 24193, 1460,
];

/// What asks for the colours of picture `first`, before the checkpoint at
/// 2,048, and picture `second`, after it: [`OPENS`], a sentence over and over
/// between the two, and "What colour is each of the two pictures?[/INST]The
/// first picture is".
fn pictures(first: usize, second: usize) -> (Vec<i32>, Vec<SequenceImage>) {
    let (mut tokens, mut images) = (OPENS.to_vec(), Vec::new());
    picture(&mut tokens, &mut images, first, 300, 200);
    let between = SENTENCE.iter().cycle().take(2100 - tokens.len());
    tokens.extend(between);
    picture(&mut tokens, &mut images, second, 200, 340);
    tokens.extend(ASKS);
    (tokens, images)
}

/// A prompt with images resumes only as far as its images are the kept
/// sequence's, and says what it says cold.
fn images(s: &mut Served) {
    let cold = |s: &mut Served, (first, second)| {
        s.forget();
        let (tokens, images) = pictures(first, second);
        let (said, steps) = s.serve_asked(&[(&tokens, &images)], 12);
        assert!(steps > 1, "{} tokens prefilled in one step", tokens.len());
        said
    };
    let asks = [(0, 1), (0, 2), (3, 1)];
    let said = asks.map(|ask| cold(s, ask));
    assert!(said[0] != said[1] && said[0] != said[2], "{said:?}");
    for (ask, (want, resumes)) in asks.iter().zip(said.iter().zip([true, true, false])) {
        s.forget();
        let (tokens, images) = pictures(0, 1);
        s.serve_asked(&[(&tokens, &images)], 4);
        let (tokens, images) = pictures(ask.0, ask.1);
        let (again, steps) = s.serve_asked(&[(&tokens, &images)], 12);
        assert_eq!(s.resumed > 0, resumes, "pictures {ask:?} after (0, 1)");
        // The picture behind the checkpoint is not encoded again: one step for
        // the other, and one for the rest of the prompt.
        assert_eq!(steps == 2, resumes, "pictures {ask:?} after (0, 1)");
        assert_eq!(&again, want, "pictures {ask:?} after (0, 1)");
    }
    // Beside a text, which says what it says alone.
    let (text, (tokens, images)) = (prompt(6, 500), pictures(0, 2));
    s.forget();
    let (alone, _) = s.serve(&[&text], 12);
    s.forget();
    let (both, _) = s.serve_asked(&[(&text, &[]), (&tokens, &images)], 12);
    assert_eq!(both, [alone[0].clone(), said[1][0].clone()]);
    println!("{said:?}");
    println!("pictures alone, resumed, exchanged and beside a text: the same tokens");
}

/// What is said of texts that a drafter can guess at, greedily and drawn,
/// alone and together, of a random prompt, and of two pictures; and the steps
/// it took.
fn texts(s: &mut Served, pictured: bool) -> (Vec<Vec<i32>>, usize) {
    const TOKENS: u32 = 64;
    let asked = |sentences: usize| {
        let told = SENTENCE.iter().cycle().take(23 * sentences);
        // As far as the question and `[/INST]`.
        let asked = OPENS.iter().chain(told).chain(&ASKS[..10]);
        asked.copied().collect::<Vec<i32>>()
    };
    let (short, long, random) = (asked(2), asked(95), prompt(7, 60));
    let (other, third) = (asked(5), asked(9));
    let before = s.steps;
    let mut said = Vec::new();
    let drawn = SamplingParams {
        temperature: 1.0,
        min_p: 0.005,
        seed: 11,
        ..SamplingParams::GREEDY
    };
    for sampling in [SamplingParams::GREEDY, drawn] {
        s.sampling = sampling;
        s.forget();
        said.extend(s.serve(&[&short, &random], TOKENS).0);
        // Two that are both drafted for in one pass, and three.
        s.forget();
        said.extend(s.serve(&[&short, &other], TOKENS).0);
        s.forget();
        said.extend(s.serve(&[&other, &third, &short], TOKENS).0);
        s.forget();
        said.extend(s.serve(&[&long], TOKENS).0);
        if pictured {
            s.forget();
            let (tokens, images) = pictures(0, 1);
            said.extend(s.serve_asked(&[(&tokens, &images)], TOKENS).0);
        }
    }
    s.sampling = SamplingParams::GREEDY;
    (said, s.steps - before)
}

/// Requests of every kind beside each other: one that reads all of its
/// positions, one that comes to the budget and a retention boundary as it
/// decodes, one past them, one of two pictures; one ends early and two come
/// late, one of them to a fifth place. The first drafts, if anything does,
/// before the others are there and after they have gone. Each says what it
/// says alone, which is returned.
fn guests(s: &mut Served, pictured: bool) -> Vec<Vec<i32>> {
    let told = |sentences: usize| {
        let told = SENTENCE.iter().cycle().take(23 * sentences);
        let asked = OPENS.iter().chain(told).chain(&ASKS[..10]);
        asked.copied().collect::<Vec<i32>>()
    };
    let (short, long, edge, late) = (told(2), told(95), prompt(8, 2030), told(5));
    let (tokens, images) = pictures(0, 1);
    let drawn = |seed| SamplingParams {
        temperature: 1.0,
        min_p: 0.005,
        seed,
        ..SamplingParams::GREEDY
    };
    let guest = |asked, output, sampling, after| Guest {
        asked,
        output,
        sampling,
        after,
    };
    let greedy = SamplingParams::GREEDY;
    let mut guests = vec![
        guest((&short[..], &[][..]), 100, greedy, 0),
        guest((&edge, &[]), 45, greedy, 4),
        guest((&long, &[]), 9, drawn(3), 4),
        guest((&late, &[]), 30, drawn(5), 16),
        guest((&short, &[]), 25, drawn(7), 18),
    ];
    if pictured {
        guests[4] = guest((&tokens, &images), 25, greedy, 18);
    }
    let alone: Vec<Vec<i32>> = guests
        .iter()
        .map(|g| {
            s.forget();
            let by_itself = guest(g.asked, g.output, g.sampling, 0);
            let (said, _) = s.serve_guests(&[by_itself]);
            said[0].clone()
        })
        .collect();
    s.forget();
    let (together, _) = s.serve_guests(&guests);
    for (index, (together, alone)) in together.iter().zip(&alone).enumerate() {
        assert_eq!(together, alone, "guest {index} among others");
    }
    s.sampling = greedy;
    println!("five that come and go: the tokens each says alone");
    alone
}

#[test]
fn company_resuming_and_drafts_change_no_token() {
    let Some((path, file)) = nemochonk_common::model_at() else {
        return;
    };
    let mut model = ModelConfig::from_gguf(&file).expect("the configuration reads");
    let Some(cards) = nemochonk_common::cards(&file) else {
        return;
    };
    drop(file);
    let projector = nemochonk_common::projector();
    let mut plain = Served::load(&path, &model, &cards, projector.clone(), None);
    company_and_resuming(&mut plain, projector.is_some());
    let by_itself = guests(&mut plain, projector.is_some());
    let Some(block) = nemochonk_common::mtp() else {
        return;
    };
    let (want, steps) = texts(&mut plain, projector.is_some());
    drop(plain);

    let mut drafting = Served::load(
        &path,
        &model,
        &cards,
        projector.clone(),
        Some(block.clone()),
    );
    company_and_resuming(&mut drafting, projector.is_some());
    let drafted = guests(&mut drafting, projector.is_some());
    assert_eq!(drafted, by_itself, "drafts changed a guest's text");
    let (got, fewer) = texts(&mut drafting, projector.is_some());
    for (index, (got, want)) in got.iter().zip(&want).enumerate() {
        assert_eq!(got, want, "drafts changed text {index}");
    }
    println!(
        "{} texts with drafts: the same tokens, {fewer} steps for {steps}",
        want.len()
    );
    assert!(fewer < steps, "no draft was kept");
    drop(drafting);

    (model.kv_cache.k, model.kv_cache.v) = (KvCacheType::Q8_0, KvCacheType::Q8_0);
    let mut narrow = Served::load(&path, &model, &cards, projector.clone(), Some(block));
    guests(&mut narrow, projector.is_some());
}

/// What a sequence says depends neither on its company nor on where it
/// resumed.
fn company_and_resuming(s: &mut Served, pictured: bool) {
    // Two prompts together, then each alone after nothing it could resume.
    let (a, b) = (prompt(1, 300), prompt(2, 77));
    let (together, _) = s.serve(&[&a, &b], 8);
    assert!(together.iter().all(|t| t.len() == 8), "{together:?}");
    for (prompt, want) in [&a, &b].into_iter().zip(&together) {
        s.forget();
        let (alone, _) = s.serve(&[prompt], 8);
        assert_eq!(&alone[0], want, "company changed a sequence's tokens");
    }

    // A prompt that shares 2,100 tokens with a longer one resumes at the
    // checkpoint that one left at 2,048. Cold or resumed, the rows are cut
    // into the same passes, so the tokens are the same.
    let long = prompt(3, 4400);
    let mut sibling = long[..2100].to_vec();
    sibling.extend(prompt(4, 150));
    s.forget();
    let (cold, steps) = s.serve(&[&sibling], 12);
    assert!(steps > 1, "2,250 tokens prefilled in one step");
    s.forget();
    s.serve(&[&long], 4);
    let (resumed, steps) = s.serve(&[&sibling], 12);
    assert_eq!(steps, 1, "the sibling did not resume at the checkpoint");
    assert_eq!(resumed, cold, "resuming at a checkpoint changed the tokens");

    // A conversation's next turn resumes where the sequence stands and goes
    // on as it did.
    s.forget();
    let short = prompt(5, 2040);
    let (said, _) = s.serve(&[&short], 12);
    let mut continued = short.clone();
    continued.extend(&said[0][..10]);
    let (on, steps) = s.serve(&[&continued], 4);
    assert_eq!(steps, 1, "the next turn did not resume in place");
    assert_eq!(on[0][0], said[0][10], "it went on another way");
    println!("alone, together, at a checkpoint and in place: the same tokens");
    if pictured {
        images(s);
    }
}
