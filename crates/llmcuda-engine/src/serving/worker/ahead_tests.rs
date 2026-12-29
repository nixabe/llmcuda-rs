//! Prompt steps given to a device before it has finished the last ones,
//! over a stand-in model that writes down what it is asked.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use llmcuda_grammar::ToolConstraint;
use llmcuda_sched::Outlook;
use llmcuda_sched::request::BatchDescription;
use smallvec::SmallVec;

use super::*;
use crate::cache::snapshots::SnapshotSlots;
use crate::image::SequenceImage;
use crate::sampling::SamplingParams;
use crate::serving::runtime::{RuntimeError, RuntimeStep};
use crate::serving::{DeviceRuntimeHandle, ModelRuntime};

/// Tokens of prompt a step carries when nothing limits it.
const PIECE: u32 = 1024;
/// How long the stand-in takes to get as far as a mark.
const REACHING: Duration = Duration::from_millis(20);
const BLOCKS: u32 = 256;
/// The longest prompt the stand-in takes.
const LONGEST: u32 = 32 * PIECE;
/// A step with this request in it fails.
const BROKEN: RequestId = RequestId(666);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Asked {
    /// A piece of a prompt, up to a position; whether it yields a token,
    /// which is waited for.
    Prompt(RequestId, u32, bool),
    Decode(RequestId),
    Mark(usize),
    Reach(usize),
    Settle,
    Remove(RequestId),
}

type Log = Arc<Mutex<Vec<Asked>>>;

struct Live {
    prompt: u32,
    read: u32,
    output_left: u32,
}

struct StandIn {
    steps_ahead: usize,
    live: HashMap<RequestId, Live>,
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

    fn admit(
        &mut self,
        req: NewRequest,
        _prompt: Vec<i32>,
        _images: Vec<SequenceImage>,
        _sampling: SamplingParams,
        _constraint: Option<Box<ToolConstraint>>,
    ) -> Result<u32, RuntimeError> {
        if req.prompt_tokens > LONGEST {
            return Err(self.refuse("so long a prompt"));
        }
        let live = Live {
            prompt: req.prompt_tokens,
            read: 0,
            output_left: req.max_output_tokens,
        };
        self.live.insert(req.id, live);
        Ok(0)
    }

    fn remove(&mut self, id: RequestId) -> bool {
        self.note(Asked::Remove(id));
        self.live.remove(&id).is_some()
    }

    fn execute(&mut self, scheduled: BatchDescription) -> Result<RuntimeStep, RuntimeError> {
        if scheduled.prefills.iter().any(|item| item.id == BROKEN) {
            return Err(self.refuse("the step"));
        }
        let mut generated = SmallVec::new();
        for item in &scheduled.decodes {
            self.note(Asked::Decode(item.id));
            generated.push((item.id, 1));
        }
        for item in &scheduled.prefills {
            let live = self.live.get_mut(&item.id).expect("it was admitted");
            live.read = (live.read + item.tokens).min(live.prompt);
            let (read, last) = (live.read, live.read == live.prompt);
            self.note(Asked::Prompt(item.id, read, last));
            if last {
                generated.push((item.id, 1));
            }
        }
        let mut completed = SmallVec::new();
        for (id, _) in &generated {
            let live = self.live.get_mut(id).expect("it was admitted");
            live.output_left -= 1;
            if live.output_left == 0 {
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
        self.note(Asked::Settle);
        Ok(())
    }

    fn steps_ahead(&self) -> usize {
        self.steps_ahead
    }

    fn mark(&mut self, slot: usize) -> Result<(), RuntimeError> {
        self.note(Asked::Mark(slot));
        Ok(())
    }

    fn reach(&self, slot: usize) -> Result<(), RuntimeError> {
        std::thread::sleep(REACHING);
        self.note(Asked::Reach(slot));
        Ok(())
    }
}

/// A worker whose model has `steps_ahead` steps with it at most.
fn worker(steps_ahead: usize) -> (Worker, Log) {
    let cache = CacheConfig::with_defaults(ModelConfig::qwen3_6_35b_a3b()).unwrap();
    let sched = SchedulerConfig::new(PIECE, cache.attention_block_size(), 3, 0.0, 0)
        .unwrap()
        .with_max_step(Duration::from_millis(300));
    let mut worker = Worker::new(WorkerId(0), DeviceId::cuda(0), cache, sched, BLOCKS, 3);
    let log = Log::default();
    let model = StandIn {
        steps_ahead,
        live: HashMap::new(),
        log: Arc::clone(&log),
    };
    let handle = DeviceRuntimeHandle::start("test".into(), move || Ok(Box::new(model) as _));
    worker.runtime = Some(handle.expect("it starts"));
    worker.vocab = Some(8);
    (worker, log)
}

fn ask(worker: &mut Worker, id: u64, prompt_tokens: u32, max_output_tokens: u32) -> RequestId {
    let id = RequestId(id);
    let request = NewRequest {
        id,
        prompt_tokens,
        max_output_tokens,
    };
    let prompt = vec![1; prompt_tokens as usize];
    worker
        .admit_tokens(request, prompt, Vec::new(), SamplingParams::GREEDY, None)
        .expect("there is room")
}

/// How many earlier steps with prompt had not been waited for when each step
/// with prompt was given out, by the marks after them.
fn unfinished(log: &[Asked]) -> Vec<usize> {
    let mut marks: Vec<usize> = Vec::new();
    let mut before = Vec::new();
    for asked in log {
        match *asked {
            Asked::Prompt(..) => before.push(marks.len()),
            Asked::Mark(slot) => {
                assert!(!marks.contains(&slot), "a mark not reached is noted over");
                marks.push(slot);
            }
            Asked::Reach(slot) => {
                assert_eq!(marks.remove(0), slot, "the oldest is waited for");
            }
            Asked::Settle => marks.clear(),
            Asked::Decode(_) | Asked::Remove(_) => {}
        }
    }
    before
}

#[test]
fn a_lone_prompts_next_piece_is_given_before_the_last_ones_are_finished() {
    let (mut worker, log) = worker(3);
    let id = ask(&mut worker, 1, 8 * PIECE, 1);
    for _ in 0..8 {
        worker.step_device().unwrap();
    }
    let log = log.lock().unwrap();
    // Two are unfinished when the third is given, and never more: it is the
    // oldest of three that is waited for.
    assert_eq!(unfinished(&log), [0, 1, 2, 2, 2, 2, 2, 2]);
    assert!(!log.contains(&Asked::Settle));
    let at = |asked| log.iter().position(|a| *a == asked).unwrap();
    assert!(at(Asked::Prompt(id, 3 * PIECE, false)) < at(Asked::Reach(0)));
    assert!(at(Asked::Reach(0)) < at(Asked::Prompt(id, 4 * PIECE, false)));
}

#[test]
fn a_model_on_one_card_is_asked_what_it_was_and_no_more() {
    let (mut worker, log) = worker(0);
    let id = ask(&mut worker, 1, 4 * PIECE, 2);
    for _ in 0..5 {
        worker.step_device().unwrap();
    }
    let mut asked: Vec<Asked> = (1..=4)
        .map(|n| Asked::Prompt(id, n * PIECE, n == 4))
        .collect();
    asked.push(Asked::Decode(id));
    assert_eq!(*log.lock().unwrap(), asked);
}

#[test]
fn a_cancelled_prompt_gets_no_more_pieces_and_leaves_none_unfinished_behind() {
    let (mut worker, log) = worker(3);
    let first = ask(&mut worker, 1, 16 * PIECE, 1);
    for _ in 0..4 {
        worker.step_device().unwrap();
    }
    assert!(worker.cancel(first));
    assert_eq!(worker.capacity().attention_free_blocks, BLOCKS);
    let second = ask(&mut worker, 2, 4 * PIECE, 1);
    let mut completed = Vec::new();
    for _ in 0..4 {
        completed.extend(worker.step_device().unwrap().completed);
    }
    assert_eq!(completed, [second]);

    let log = log.lock().unwrap();
    let removed = log.iter().position(|a| *a == Asked::Remove(first)).unwrap();
    assert!(
        log[removed..]
            .iter()
            .all(|a| !matches!(a, Asked::Prompt(id, ..) if *id == first))
    );
    // The new request's pieces follow the cancelled one's, and are held to
    // the same count.
    assert_eq!(unfinished(&log), [0, 1, 2, 2, 2, 2, 2, 2]);
}

#[test]
fn a_session_that_decodes_comes_first_and_is_not_charged_for_the_steps_before() {
    let (mut worker, log) = worker(3);
    let long = ask(&mut worker, 1, 32 * PIECE, 1);
    for _ in 0..4 {
        worker.step_device().unwrap();
    }
    let block = worker.cache.attention_block_size();
    let short = ask(&mut worker, 2, block, 6);
    let first = worker.step_device().unwrap();
    assert!(first.generated.iter().any(|&(id, _)| id == short));

    // Every step from here to its end has its next token.
    let from = log.lock().unwrap().len();
    for nth in 0..5 {
        let step = worker.step_device().unwrap();
        assert_eq!(step.generated.as_slice(), [(short, 1)]);
        if nth > 0 {
            continue;
        }
        // The wait for the steps before is no part of what this one cost.
        let mut outlook = Outlook::idle(worker.scheduler.capacity());
        worker.scheduler.outlook_into(&mut outlook);
        let each = outlook.pace.prompt_cost().beside.expect("it was measured");
        assert!(
            each * f64::from(block) < REACHING.as_secs_f64(),
            "a block of prompt is taken to cost {:.1} ms",
            each * f64::from(block) * 1e3
        );
    }
    let log = log.lock().unwrap();
    let steps = &log[from..];
    // What was unfinished is waited for before the first of them, and each
    // is waited for in full, for its time to be known.
    assert!(matches!(steps[0], Asked::Reach(_)));
    assert!(matches!(steps[1], Asked::Reach(_)));
    assert_eq!(steps[2], Asked::Decode(short));
    assert_eq!(unfinished(&log)[6..], [0; 5]);
    let settled = steps.iter().filter(|a| **a == Asked::Settle).count();
    assert_eq!(settled, 5);
    // The long prompt goes on beside it, a piece the limit allows at a time:
    // before anything was measured, a block.
    let pieces: Vec<u32> = log
        .iter()
        .filter_map(|a| match a {
            Asked::Prompt(id, to, _) if *id == long => Some(*to),
            _ => None,
        })
        .collect();
    let beside = &pieces[pieces.len() - 6..];
    assert_eq!(beside[1] - beside[0], block);
    assert!(beside.windows(2).all(|w| w[1] > w[0]));
}

#[test]
fn a_request_the_model_does_not_take_ends_alone() {
    let (mut worker, log) = worker(0);
    let writes = ask(&mut worker, 1, PIECE, 8);
    assert_eq!(worker.step_device().unwrap().generated.len(), 1);
    let free = worker.capacity().attention_free_blocks;

    let block = worker.cache.attention_block_size();
    let long = ask(&mut worker, 2, LONGEST + block, 1);
    let step = worker.step_device().unwrap();
    let refused: Vec<RequestId> = step.refused.iter().map(|(id, _)| *id).collect();
    assert_eq!(refused, [long]);
    assert!(step.refused[0].1.to_string().contains("so long a prompt"));
    // The one beside it has its token of that very step, and the worker is as
    // it was before the other came.
    assert_eq!(step.generated.as_slice(), [(writes, 1)]);
    assert_eq!(worker.capacity().attention_free_blocks, free);
    assert!(!worker.scheduler.is_running(long) && !worker.scheduler.is_waiting(long));

    // Its slot is the next one's.
    let next = ask(&mut worker, 3, block, 1);
    let mut completed = Vec::new();
    for _ in 0..8 {
        let step = worker.step_device().unwrap();
        assert!(step.refused.is_empty());
        completed.extend(step.completed);
    }
    completed.sort_by_key(|id| id.0);
    assert_eq!(completed, [writes, next]);
    let log = log.lock().unwrap();
    assert!(
        !log.iter()
            .any(|a| matches!(a, Asked::Prompt(id, ..) if *id == long))
    );
}

/// Whoever waits for a request of a step that failed is told by its id, also
/// of one the model had turned away before the step did.
#[test]
fn a_failed_step_gives_up_every_request_the_worker_had() {
    let (mut worker, _) = worker(0);
    // First, for the long one to share its step and not to fill one.
    ask(&mut worker, BROKEN.0, 256, 1);
    let refused = ask(&mut worker, 1, LONGEST + PIECE, 1);
    // More than run at once, so that some wait.
    let others = [3, 4, 5].map(|id| ask(&mut worker, id, 256, 1));
    assert!(worker.step_device().is_err());
    assert_eq!(worker.refused.len(), 1, "it was let go of before that");
    let mut lost = worker.abandon();
    lost.sort_by_key(|id| id.0);
    for id in [refused, BROKEN].into_iter().chain(others) {
        assert!(lost.contains(&id), "{id:?} of {lost:?}");
    }
    assert_eq!(lost.len(), 5, "each once");
    assert_eq!(worker.scheduler().requests().count(), 0);
    assert_eq!(worker.kv_utilization(), 0.0);
    // And it goes on with the next.
    ask(&mut worker, 9, 256, 1);
    assert_eq!(
        worker.step_device().unwrap().completed.as_slice(),
        [RequestId(9)]
    );
}
