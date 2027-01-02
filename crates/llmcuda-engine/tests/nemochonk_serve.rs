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
//! Then what a server has of the cards' memory: its dense weights in binary16
//! are in what is left over, and make way for a request that takes more of the
//! context than its share, for one that resumes such a sequence, and for
//! whatever else has taken what the slots were planned for.
//!
//! The tests take turns, because each loads the model, over several cards where
//! one does not hold it. Needs the devices and the model; SKIPS without them,
//! the images without the projector and the drafts without the block.
mod crowded;
#[allow(dead_code)]
mod nemochonk_common;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream};
use llmcuda_backend::Backend;
use llmcuda_cache::CacheConfig;
use llmcuda_cuda::Cuda;
use llmcuda_engine::image::{ImagePlacement, SequenceImage};
use llmcuda_engine::models::nemochonk::{self, Takes};
use llmcuda_engine::serving::runtime::RuntimeError;
use llmcuda_engine::{
    Devices, Engine, SamplingParams, ServingConfig, SnapshotArenaSize, Speculation, WorkerPlan,
};
use llmcuda_gguf::GgufFile;
use llmcuda_kernels::pixtral_vision::preprocess;
use llmcuda_model::{
    DeviceBackend, KvCacheType, ModelConfig, NemoConfig, PixtralConfig, SplitMode,
};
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
        let split = match cards.len() {
            1 => SplitMode::None,
            _ if nemochonk_common::halves() => SplitMode::Tensor,
            _ => SplitMode::Layer,
        };
        Self::over(
            path,
            model,
            (cards, split),
            (SLOTS, POSITIONS),
            mmproj,
            block,
        )
    }

    /// [`Self::load`] with as many slots, of so many positions in all, over
    /// the cards and split as given.
    fn over(
        path: &Path,
        model: &ModelConfig,
        (cards, split): (&[usize], SplitMode),
        (slots, positions): (u32, u32),
        mmproj: Option<PathBuf>,
        block: Option<PathBuf>,
    ) -> Self {
        const DRAFTS: u32 = 3;
        let cache = CacheConfig::with_defaults(model.clone()).expect("cache configuration");
        let page = cache.attention_block_size();
        let drafts = if block.is_some() { DRAFTS } else { 0 };
        let watermark = DEFAULT_WATERMARK_FRACTION;
        let sched = SchedulerConfig::new(4096, page, slots, watermark, drafts)
            .expect("scheduler configuration")
            .with_prefill_slice(cache.gdn_retention_interval());
        let devices = Devices::sharing(DeviceBackend::Cuda, cards.iter().copied(), split);
        let engine = Engine::with_workers(vec![WorkerPlan {
            devices,
            card: String::new(),
            cache,
            sched,
            attention_blocks: positions / page,
            gdn_slots: slots,
        }]);
        let serving = ServingConfig {
            // Three a slot, with the one on the card.
            snapshot_slots: SnapshotArenaSize::dense(3 * slots as usize - 1),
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

    /// Step until the requests `ids` have ended, whatever else runs beside them:
    /// the tokens of each, and of those that began meanwhile how much of their
    /// prompts was computed already.
    fn run(&mut self, ids: &[u64]) -> (Vec<Vec<i32>>, BTreeMap<u64, u32>) {
        let mut tokens: BTreeMap<u64, Vec<i32>> = ids.iter().map(|&id| (id, vec![])).collect();
        let (mut begun, mut done) = (BTreeMap::new(), 0);
        for _ in 0..200 {
            for (_, step) in self.engine.step_devices().expect("the step runs") {
                assert!(step.refused.is_empty(), "refused: {:?}", step.refused);
                begun.extend(step.begun.iter().map(|&(id, reused)| (id.0, reused)));
                for (id, token) in step.generated {
                    tokens.entry(id.0).and_modify(|all| all.push(token));
                }
                let ours = step.completed.iter().filter(|id| ids.contains(&id.0));
                done += ours.count();
            }
            if done == ids.len() {
                return (ids.iter().map(|id| tokens[id].clone()).collect(), begun);
            }
        }
        panic!("{done} of {} requests completed", ids.len());
    }

    /// Why request `id`, the only one there is, was refused.
    fn refused(&mut self, id: u64) -> RuntimeError {
        for (_, step) in self.engine.step_devices().expect("the step runs") {
            assert!(step.generated.is_empty() && step.completed.is_empty());
            if let Some((refused, why)) = step.refused.into_iter().next() {
                assert_eq!(refused, RequestId(id));
                return why;
            }
        }
        panic!("request {id} was not refused");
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

const GIB: usize = 1 << 30;

/// What of the cards' memory is not the engine's.
struct Others {
    streams: Vec<Arc<CudaStream>>,
    held: Vec<CudaSlice<u8>>,
}

impl Others {
    fn on(cards: &[usize]) -> Self {
        let open = |&card: &usize| Cuda::new_stream(&Cuda::open(card).expect("it opens"));
        Self {
            streams: cards.iter().map(|c| open(c).expect("a stream")).collect(),
            held: Vec::new(),
        }
    }

    /// Bytes each card has free, by the driver's count.
    fn free(&self) -> Vec<usize> {
        let free = |stream: &Arc<CudaStream>| {
            let device = Cuda::stream_device(stream);
            Cuda::synchronize_device(device).expect("it ends");
            Cuda::memory_info(device).expect("its memory").free as usize
        };
        self.streams.iter().map(free).collect()
    }

    /// Take all of each card but `bytes` of it, and nothing of one that has no
    /// more: what each has free then.
    fn leave(&mut self, bytes: &[usize]) -> Vec<usize> {
        let free = self.free();
        for ((stream, free), bytes) in self.streams.iter().zip(free).zip(bytes) {
            let more = free.saturating_sub(*bytes);
            if more > 0 {
                // SAFETY: nothing reads it.
                let held = unsafe { Cuda::alloc_uninit::<u8>(stream, more) };
                self.held.push(held.expect("what is free"));
            }
        }
        self.free()
    }
}

/// A server of some slots on cards that have as much left, once it has loaded,
/// as it leaves of a fuller one: what the slots were planned for and 2 GiB. The
/// rest of what it found is the dense weights' in binary16, and the test's.
struct Tight {
    served: Served,
    others: Others,
    /// What a sequence takes of each card, and positions of a slot's share.
    takes: Vec<Takes>,
    share: usize,
    /// What each card was left with.
    left: Vec<usize>,
}

impl Tight {
    /// So many slots, of some `bytes` each on the card that has the most of
    /// them. One card has some 8.7 GiB beside the smallest file of the model and
    /// a pass's memory, for the slots, 2 GiB and the weights that are kept.
    fn load(
        path: &Path,
        model: &ModelConfig,
        (cards, split): (&[usize], SplitMode),
        (slots, bytes): (u32, usize),
        mmproj: Option<PathBuf>,
    ) -> Self {
        let file = GgufFile::open(path).expect("the file parses");
        let capacity = |&card: &usize| {
            let device = Cuda::open(card).expect("it opens");
            Cuda::memory_info(&device).expect("its memory").total
        };
        let capacities: Vec<u64> = cards.iter().map(capacity).collect();
        let takes = |positions: u64| {
            let takes = nemochonk::sequence_takes(&file, model, split, positions, &capacities);
            takes.expect("the layers lie on the cards")
        };
        let share = Self::positions(&takes(0), bytes);
        let of_all = (slots, slots * share as u32);
        let takes = takes(of_all.1.into());
        let served = Served::over(path, model, (cards, split), of_all, mmproj, None);
        let planned = |takes: &Takes| slots as usize * Self::bytes(takes, share) + 2 * GIB;
        let planned: Vec<usize> = takes.iter().map(planned).collect();
        let mut others = Others::on(cards);
        // A card whose memory ran out before its matrices did has that much
        // already, but for what the allocator takes beside each of them.
        let left = others.leave(&planned);
        assert!(
            left.iter()
                .zip(&planned)
                .all(|(left, planned)| left + (256 << 20) > *planned),
            "{left:?} bytes free of the {planned:?} that a server leaves"
        );
        Self {
            served,
            others,
            takes,
            share,
            left,
        }
    }

    /// Bytes that a sequence of so many positions takes of a card.
    fn bytes(takes: &Takes, positions: usize) -> usize {
        positions * takes.position as usize + takes.states as usize
    }

    /// Positions that take `bytes` of the card that has the most of them.
    fn positions(takes: &[Takes], bytes: usize) -> usize {
        let most = takes.iter().map(|takes| takes.position as usize).max();
        (bytes / most.expect("a card")).next_multiple_of(1024)
    }

    fn place(&mut self, prompt: &[i32]) -> u64 {
        self.served.place((prompt, &[]), 6)
    }

    /// A prompt of most of the context, while one card after another has next to
    /// nothing free: with all that is kept in binary16 gone that card would
    /// still be short of it, so it is refused and nothing goes, there or on a
    /// card that has the room. No sequence has ended yet that could go first.
    /// It is a long prompt and not a long answer, for which a request may have
    /// no more than its slot's share.
    fn refuse_what_does_not_fit(&mut self, slots: usize) {
        const LITTLE: usize = 256 << 20;
        let most = slots * self.share / 20 * 19;
        let asked = prompt(7, most - 6);
        for stream in self.others.streams.clone() {
            let held = crowded::all_but(&stream, LITTLE);
            let before = self.others.free();
            let id = self.place(&asked);
            let why = self.served.refused(id);
            let after = self.others.free();
            println!("{most} positions with {before:?} bytes free: {why}, {after:?} free");
            let gone = after.iter().zip(&before).map(|(a, b)| a.abs_diff(*b));
            assert!(
                gone.max() < Some(64 << 20),
                "{before:?} free, then {after:?}"
            );
            let no_room = matches!(why, RuntimeError::NoRoom { positions } if positions == most);
            assert!(no_room, "{why}");
            drop(held);
        }
        let given = self.given(&[]);
        assert!(
            given.iter().all(|given| given.abs() < 64 << 20),
            "{given:?}"
        );
    }

    /// Of each card what the weights have given back, with sequences `made` for
    /// so many positions each on it; to some MiB.
    fn given(&self, made: &[usize]) -> Vec<i64> {
        let free = self.others.free();
        let cards = free.iter().zip(&self.left).zip(&self.takes);
        let given = cards.map(|((free, left), takes)| {
            let made: usize = made.iter().map(|&made| Self::bytes(takes, made)).sum();
            (free + made) as i64 - *left as i64
        });
        given.collect()
    }
}

/// The model, its configuration and the cards to serve it from.
fn there() -> Option<(PathBuf, ModelConfig, Vec<usize>)> {
    let (path, file) = nemochonk_common::model_at()?;
    let model = ModelConfig::from_gguf(&file).expect("the configuration reads");
    let cards = nemochonk_common::cards(&file)?;
    Some((path, model, cards))
}

/// One request has 2.5 GiB of caches more than its share, and two that come
/// after it a whole share each. Then one resumes that long sequence, and has
/// all of its caches for the few positions the scheduler counts, beside another
/// that is longer than its share. The cards have that room as long as nothing
/// is kept in it that can be made again. Before all that a request comes that
/// they would not have room for even then, which costs nothing of what is kept.
/// Over two cards in either split.
#[test]
fn a_request_longer_than_its_share_finds_room_beside_others() {
    /// How much of the long prompt is asked for again: past its checkpoints at
    /// 2,048 and 4,096, where it resumes at one of them, and not in place.
    const SHARED: usize = 5_000;
    let _cards = nemochonk_common::alone();
    let Some((path, model, cards)) = there() else {
        return;
    };
    let splits: &[SplitMode] = match cards.len() {
        1 => &[SplitMode::None],
        2 => &[SplitMode::Tensor, SplitMode::Layer],
        _ => &[SplitMode::Layer],
    };
    for &split in splits {
        let mut s = Tight::load(&path, &model, (&cards, split), (3, 3 * GIB / 2), None);
        s.refuse_what_does_not_fit(3);
        let share = s.share;
        let more = |bytes| share + Tight::positions(&s.takes, bytes);
        let (long, longer) = (more(5 * GIB / 2), more(3 * GIB / 4));
        let first = prompt(1, long - 64);
        let (long_one, a, b) = (
            s.place(&first),
            s.place(&prompt(2, 40)),
            s.place(&prompt(3, 40)),
        );
        let (said, begun) = s.served.run(&[a, b]);
        assert!(said.iter().all(|said| said.len() == 6), "{said:?}");
        assert!(begun.values().all(|&reused| reused == 0), "{begun:?}");
        let given = s.given(&[long, share, share]);
        println!("{split:?}: beside one of {long} positions {said:?}, {given:?} bytes given back");
        assert!(given.iter().any(|&given| given > GIB as i64), "{given:?}");

        // It ends early, and is kept with what it has read.
        assert!(s.served.engine.cancel(RequestId(long_one)));
        let (again, other, c) = (
            s.place(&first[..SHARED]),
            s.place(&prompt(5, longer - 64)),
            s.place(&prompt(6, 40)),
        );
        let (said, begun) = s.served.run(&[again, c]);
        assert!(said.iter().all(|said| said.len() == 6), "{said:?}");
        assert!(
            begun[&again] >= 2048 && (begun[&again] as usize) < SHARED,
            "the long sequence was not resumed at a checkpoint: {begun:?}"
        );
        assert_eq!((begun[&other], begun[&c]), (0, 0));
        let more = s.given(&[long, longer, share]);
        println!(
            "{split:?}: resumed at {}, {more:?} given back",
            begun[&again]
        );
        assert!(more.iter().zip(&given).any(|(more, given)| more > given));
        assert!(s.served.engine.cancel(RequestId(other)));
    }
}

/// Requests of a share each find the room that was left for them, and nothing
/// of what is kept goes for it; if somebody else has taken that room, what is
/// kept makes way. Pictures come from an encoder that is in host memory and
/// goes through the card on demand: it works in the passes' memory, and needs
/// none beside it.
#[test]
fn slots_find_the_room_that_was_left_for_them() {
    const LITTLE: usize = 256 << 20;
    let _cards = nemochonk_common::alone();
    let Some((path, mut model, cards)) = there() else {
        return;
    };
    let Some(mmproj) = nemochonk_common::projector() else {
        return;
    };
    // What `--mmproj-on-demand` sets, of the configuration a server serves by.
    let nemo: &mut NemoConfig = model.get_mut().expect("a nemochonk configuration");
    nemo.vision_on_demand = true;
    let split = match (cards.len(), nemochonk_common::halves()) {
        (1, _) => SplitMode::None,
        (2, true) => SplitMode::Tensor,
        _ => SplitMode::Layer,
    };
    let mut s = Tight::load(
        &path,
        &model,
        (&cards, split),
        (4, 3 * GIB / 4),
        Some(mmproj),
    );
    let share = s.share;
    let shown = |s: &mut Tight, first, second| {
        let (tokens, images) = pictures(first, second);
        let id = s.served.place((&tokens, &images), 12);
        let (mut said, begun) = s.served.run(&[id]);
        assert_eq!(begun[&id], 0);
        said.remove(0)
    };
    let said = [shown(&mut s, 0, 1), shown(&mut s, 3, 2)];
    assert!(!said[0].is_empty() && said[0] != said[1], "{said:?}");
    let text = s.place(&prompt(2, 40));
    s.served.run(&[text]);
    let given = s.given(&[share; 3]);
    println!("{split:?}: {said:?}, {given:?} bytes given back");
    assert!(given.iter().all(|given| given.abs() < 128 << 20));

    // Half of the fourth slot's caches are left.
    let half = |takes| Tight::bytes(takes, share) / 2;
    let half: Vec<usize> = s.takes.iter().map(half).collect();
    s.others.leave(&half);
    let text = s.place(&prompt(4, 40));
    let (texts, begun) = s.served.run(&[text]);
    assert_eq!((texts[0].len(), begun[&text]), (6, 0));
    let free = s.others.free();
    println!("{split:?}: {half:?} bytes were left, and {free:?} beside one more");

    // Next to nothing is, for a picture in the place of the first ones.
    s.others.leave(&vec![LITTLE; cards.len()]);
    let again = shown(&mut s, 2, 0);
    assert!(!again.is_empty() && !said.contains(&again), "{again:?}");
    let free = s.others.free();
    println!("{split:?}: {again:?}, {free:?} bytes free");
    assert!(free.iter().all(|&free| free < 2 * LITTLE), "{free:?}");
}

#[test]
fn company_resuming_and_drafts_change_no_token() {
    let _cards = nemochonk_common::alone();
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
