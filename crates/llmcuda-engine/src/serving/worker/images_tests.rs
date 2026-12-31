//! A request's images encoded before it begins, over a stand-in model that
//! writes down what it is asked.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use llmcuda_grammar::ToolConstraint;
use llmcuda_kernels::vision::PreprocessedImage;
use llmcuda_sched::request::BatchDescription;
use smallvec::SmallVec;

use super::*;
use crate::cache::snapshots::SnapshotSlots;
use crate::cache::{Held, PrefixCache, Prompt};
use crate::image::recent::Recent;
use crate::image::{ImagePlacement, SequenceImage};
use crate::sampling::SamplingParams;
use crate::serving::runtime::{DeviceStep, RuntimeError, RuntimeStep};
use crate::serving::{DeviceRuntimeHandle, ModelRuntime};

const BLOCKS: u32 = 256;
/// Tokens of an image, and of the text before each.
const TOKENS: usize = 16;
/// What an encode takes, and a step that decodes.
const ENCODING: Duration = Duration::from_millis(12);
const DECODING: Duration = Duration::from_millis(3);
/// An image that cannot be encoded, and one with rows that are not numbers.
const BROKEN: u64 = 666;
const NOT_NUMBERS: u64 = 667;

#[derive(Debug, Clone, PartialEq, Eq)]
enum Asked {
    /// By its content.
    Encode(u64),
    /// Which of its images came with rows.
    Admit(RequestId, Vec<bool>),
    Decode(RequestId),
    Prompt(RequestId, u32),
}

type Log = Arc<Mutex<Vec<Asked>>>;

/// Kept sequences that share `0` positions with any prompt.
struct Shares(usize);

impl PrefixCache for Shares {
    fn held(&self, _prompt: Prompt<'_>, _full: usize) -> Held {
        Held {
            matched: self.0,
            resume: self.0,
        }
    }
}

struct StandIn {
    /// Whether it encodes before a request is admitted.
    ahead: bool,
    resumes: usize,
    /// Prompt and output tokens left.
    live: HashMap<RequestId, (u32, u32)>,
    log: Log,
}

impl StandIn {
    fn note(&self, asked: Asked) {
        self.log.lock().unwrap().push(asked);
    }
}

impl ModelRuntime for StandIn {
    fn refuse(&self, what: &str) -> RuntimeError {
        RuntimeError::Model("stand-in", what.to_owned())
    }

    fn slots(&self) -> SnapshotSlots {
        SnapshotSlots::none()
    }

    fn kept_here(&self) -> Option<Arc<dyn PrefixCache + Send + Sync>> {
        Some(Arc::new(Shares(self.resumes)))
    }

    fn admit(
        &mut self,
        req: NewRequest,
        _prompt: Vec<i32>,
        images: Vec<SequenceImage>,
        _sampling: SamplingParams,
        _constraint: Option<Box<ToolConstraint>>,
    ) -> Result<u32, RuntimeError> {
        let with_rows = images.iter().map(|image| image.rows.is_some()).collect();
        self.note(Asked::Admit(req.id, with_rows));
        let left = req.prompt_tokens - self.resumes as u32;
        self.live.insert(req.id, (left, req.max_output_tokens));
        Ok(self.resumes as u32)
    }

    fn encode_image(&mut self, image: &SequenceImage) -> Result<Option<Arc<[f32]>>, RuntimeError> {
        if !self.ahead {
            return Ok(None);
        }
        let content = image.placement.content_hash;
        self.note(Asked::Encode(content));
        if content == BROKEN {
            return Err(self.refuse("the image"));
        }
        std::thread::sleep(ENCODING);
        let mut rows = vec![content as f32; TOKENS];
        if content == NOT_NUMBERS {
            rows[TOKENS / 2] = f32::NAN;
        }
        Ok(Some(rows.into()))
    }

    fn remove(&mut self, id: RequestId) -> bool {
        self.live.remove(&id).is_some()
    }

    fn execute(&mut self, scheduled: BatchDescription) -> Result<RuntimeStep, RuntimeError> {
        assert!(!scheduled.is_empty(), "a step with nothing in it");
        let (mut generated, mut completed) = (SmallVec::new(), SmallVec::new());
        for item in &scheduled.prefills {
            self.note(Asked::Prompt(item.id, item.tokens));
            let (left, _) = self.live.get_mut(&item.id).expect("it was admitted");
            *left -= item.tokens.min(*left);
            if *left == 0 {
                generated.push((item.id, 1));
            }
        }
        for item in &scheduled.decodes {
            self.note(Asked::Decode(item.id));
            generated.push((item.id, 1));
        }
        if !scheduled.decodes.is_empty() {
            std::thread::sleep(DECODING);
        }
        for (id, _) in &generated {
            let (_, output) = self.live.get_mut(id).expect("it was admitted");
            *output -= 1;
            if *output == 0 {
                self.live.remove(id);
                completed.push(*id);
            }
        }
        Ok(RuntimeStep {
            scheduled,
            generated,
            completed,
            stopped: SmallVec::new(),
            retained: SmallVec::new(),
            decisions: SmallVec::new(),
        })
    }

    fn settle(&self) -> Result<(), RuntimeError> {
        Ok(())
    }
}

/// A worker that keeps `kept` bytes of rows.
fn worker(ahead: bool, resumes: usize, kept: usize) -> (Worker, Log) {
    let cache = CacheConfig::with_defaults(ModelConfig::qwen3_6_35b_a3b()).unwrap();
    let sched = SchedulerConfig::new(1024, cache.attention_block_size(), 3, 0.0, 0)
        .unwrap()
        .with_max_step(Duration::from_millis(300))
        .with_decode_share(50);
    let mut worker = Worker::new(WorkerId(0), DeviceId::cuda(0), cache, sched, BLOCKS, 3);
    let log = Log::default();
    let model = StandIn {
        ahead,
        resumes,
        live: HashMap::new(),
        log: Arc::clone(&log),
    };
    let handle = DeviceRuntimeHandle::start("test".into(), move || Ok(Box::new(model) as _));
    worker.runtime = Some(handle.expect("it starts"));
    worker.vocab = Some(8);
    worker.share_image_rows(Arc::new(RecentRows::new(Recent::new(kept))));
    (worker, log)
}

/// Ask for `output` tokens after a prompt of `contents`' images, each behind
/// as many tokens of text, and a block of text at the end.
fn ask(worker: &mut Worker, id: u64, contents: &[u64], output: u32) -> RequestId {
    let id = RequestId(id);
    let patches = Arc::new(PreprocessedImage {
        patches: Vec::new(),
        grid_h: 2,
        grid_w: TOKENS as u32 * 2,
    });
    let place = |(at, &content_hash): (usize, &u64)| {
        let placement = ImagePlacement {
            start: (2 * at + 1) * TOKENS,
            grid_h: 1,
            grid_w: TOKENS as u32,
            content_hash,
        };
        SequenceImage::new(placement, Arc::clone(&patches))
    };
    let images = contents.iter().enumerate().map(place).collect();
    let prompt = vec![1; 2 * TOKENS * contents.len() + 256];
    let request = NewRequest {
        id,
        prompt_tokens: prompt.len() as u32,
        max_output_tokens: output,
    };
    worker
        .admit_tokens(request, prompt, images, SamplingParams::GREEDY, None)
        .expect("there is room")
}

/// Step until `id` ends, and what each step gave.
fn until(worker: &mut Worker, id: RequestId) -> Vec<DeviceStep> {
    let mut steps = Vec::new();
    while steps.len() < 1000 {
        let step = worker.step_device().expect("steps");
        let ended = step.completed.contains(&id) || step.refused.iter().any(|(r, _)| *r == id);
        steps.push(step);
        if ended {
            return steps;
        }
    }
    panic!("{id:?} does not end");
}

#[test]
fn an_image_is_encoded_a_step_and_the_request_begins_after_the_last() {
    let (mut worker, log) = worker(true, 0, 0);
    let id = ask(&mut worker, 1, &[7, 8], 1);
    for _ in 0..2 {
        let step = worker.step_device().unwrap();
        assert_eq!((step.decode_items, step.prefill_items), (0, 0));
        assert!(step.begun.is_empty() && worker.scheduler.is_running(id));
    }
    let step = worker.step_device().unwrap();
    assert_eq!(step.begun.as_slice(), [(id, 0)]);
    assert_eq!(
        *log.lock().unwrap(),
        [
            Asked::Encode(7),
            Asked::Encode(8),
            Asked::Admit(id, vec![true, true]),
            // All of its prompt, as if nothing had been granted before.
            Asked::Prompt(id, 4 * TOKENS as u32 + 256),
        ]
    );
    assert_eq!(step.completed.as_slice(), [id]);
    assert_eq!(worker.capacity().attention_free_blocks, BLOCKS);
}

#[test]
fn a_session_that_decodes_has_its_share_of_the_time_between_images() {
    let (mut worker, log) = worker(true, 0, 0);
    let writes = ask(&mut worker, 1, &[], 900);
    for _ in 0..4 {
        worker.step_device().unwrap();
    }
    let images: Vec<u64> = (1..=5).collect();
    let reads = ask(&mut worker, 2, &images, 1);
    // Two with images at once: still one encode a step.
    let after = ask(&mut worker, 3, &[6], 1);
    until(&mut worker, reads);
    if worker.scheduler.is_running(after) {
        until(&mut worker, after);
    }
    let log = log.lock().unwrap();
    let encodes: Vec<usize> = (0..log.len())
        .filter(|&at| matches!(log[at], Asked::Encode(_)))
        .collect();
    assert_eq!(encodes.len(), 6);
    for between in encodes.windows(2) {
        let written = log[between[0]..between[1]]
            .iter()
            .filter(|asked| **asked == Asked::Decode(writes))
            .count();
        // 12 ms of encoding are paid for with as many of steps of 3 ms or a
        // little more.
        assert!(written >= 2, "{written} tokens between two images");
    }
}

#[test]
fn an_image_that_is_resumed_past_is_not_encoded() {
    // To the end of the second image.
    let (mut worker, log) = worker(true, 4 * TOKENS, 0);
    let id = ask(&mut worker, 1, &[7, 8, 9], 1);
    until(&mut worker, id);
    let log = log.lock().unwrap();
    let admitted = Asked::Admit(id, vec![false, false, true]);
    assert_eq!(log[..2], [Asked::Encode(9), admitted]);
}

#[test]
fn an_image_lately_encoded_is_not_encoded_again() {
    let (mut worker, log) = worker(true, 0, 1 << 20);
    let first = ask(&mut worker, 1, &[7, 8], 1);
    until(&mut worker, first);
    let again = ask(&mut worker, 2, &[7, 8, 9, 9], 1);
    until(&mut worker, again);
    let log = log.lock().unwrap();
    let encoded: Vec<&Asked> = log
        .iter()
        .filter(|asked| matches!(asked, Asked::Encode(_)))
        .collect();
    assert_eq!(
        encoded,
        [&Asked::Encode(7), &Asked::Encode(8), &Asked::Encode(9)]
    );
    assert!(log.contains(&Asked::Admit(again, vec![true; 4])));
}

#[test]
fn a_tower_that_is_there_at_admission_alone_is_asked_once() {
    let (mut worker, log) = worker(false, 0, 1 << 20);
    let id = ask(&mut worker, 1, &[7, 8], 1);
    let step = worker.step_device().unwrap();
    assert_eq!(step.completed.as_slice(), [id]);
    assert_eq!(log.lock().unwrap()[0], Asked::Admit(id, vec![false, false]));
}

#[test]
fn a_request_whose_image_fails_ends_and_nobody_elses() {
    let (mut worker, log) = worker(true, 0, 1 << 20);
    let writes = ask(&mut worker, 1, &[], 900);
    worker.step_device().unwrap();
    // The last again: what is no use is not kept either.
    for (id, content) in [(2, BROKEN), (3, NOT_NUMBERS), (4, NOT_NUMBERS)] {
        let fails = ask(&mut worker, id, &[7, content], 1);
        let steps = until(&mut worker, fails);
        let refused = &steps.last().unwrap().refused;
        assert_eq!((refused.len(), refused[0].0), (1, fails));
        assert!(worker.scheduler.is_running(writes) && !worker.scheduler.is_running(fails));
        let step = worker.step_device().unwrap();
        assert_eq!(step.generated.as_slice(), [(writes, 1)]);
    }
    let log = log.lock().unwrap();
    let encodes = |of| log.iter().filter(|a| **a == Asked::Encode(of)).count();
    assert_eq!((encodes(7), encodes(NOT_NUMBERS)), (1, 2));
}

#[test]
fn a_request_cancelled_among_its_images_leaves_nothing() {
    let (mut worker, log) = worker(true, 0, 0);
    let id = ask(&mut worker, 1, &[7, 8, 9], 1);
    worker.step_device().unwrap();
    assert!(worker.cancel(id));
    assert_eq!(worker.capacity().attention_free_blocks, BLOCKS);
    let next = ask(&mut worker, 2, &[], 1);
    until(&mut worker, next);
    let log = log.lock().unwrap();
    let encoded = log.iter().filter(|a| matches!(a, Asked::Encode(_))).count();
    assert_eq!(encoded, 1);
}
