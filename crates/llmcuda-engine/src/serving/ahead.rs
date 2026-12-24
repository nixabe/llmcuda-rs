//! Prompt steps a device was given and has not finished.
//!
//! One card computes one thing at a time, and what its model waits for is
//! its own affair. The cards of a layer split each compute a step of their
//! own, so a prompt goes through them at the speed of one card's share only
//! while the next steps are already with the first card when it is done. So
//! the thread that gives them out waits for the oldest step and no other,
//! and for that one only when [`ModelRuntime::steps_ahead`] are unfinished:
//! more would do nothing for the cards, and is what a request that comes in
//! meanwhile waits behind.
//!
//! A step that decodes is not given out ahead. Its tokens are waited for in
//! any case, and its time is what the next one's share of prompt goes by, so
//! what is unfinished before it is waited for first and counted apart.

use std::collections::VecDeque;
use std::time::{Duration, Instant};

use llmcuda_sched::request::BatchDescription;

use super::model_runtime::ModelRuntime;
use super::runtime::{RuntimeError, RuntimeStep};

/// A step that was given to the device.
pub(crate) struct Executed {
    pub step: RuntimeStep,
    /// How long it stood behind the steps before it.
    pub behind: Duration,
}

/// The unfinished steps of one runtime.
#[derive(Default)]
pub(super) struct Ahead {
    /// The marks after each, the oldest first.
    marks: VecDeque<usize>,
    next: usize,
}

impl Ahead {
    /// Give `runtime` the step `batch`; with `settle`, wait for it.
    pub fn execute(
        &mut self,
        runtime: &mut dyn ModelRuntime,
        batch: BatchDescription,
        settle: bool,
    ) -> Result<Executed, RuntimeError> {
        let most = runtime.steps_ahead();
        let mut behind = Duration::ZERO;
        if !batch.decodes.is_empty() && !self.marks.is_empty() {
            let started = Instant::now();
            self.wait_down_to(runtime, 0)?;
            behind = started.elapsed();
        }
        let step = runtime.execute(batch)?;
        if settle {
            runtime.settle()?;
            self.marks.clear();
        } else if most > 0 && step.scheduled.has_prefill() {
            runtime.mark(self.next)?;
            self.marks.push_back(self.next);
            self.next = (self.next + 1) % most;
            // After the step and not before the next one: that is scheduled
            // when this returns, from the requests there are then.
            self.wait_down_to(runtime, most - 1)?;
        }
        Ok(Executed { step, behind })
    }

    /// Wait until no more than `left` steps are unfinished.
    fn wait_down_to(
        &mut self,
        runtime: &mut dyn ModelRuntime,
        left: usize,
    ) -> Result<(), RuntimeError> {
        while self.marks.len() > left {
            let oldest = self.marks.pop_front().expect("there are some");
            runtime.reach(oldest)?;
        }
        Ok(())
    }
}
