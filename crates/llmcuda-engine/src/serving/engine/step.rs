//! One worker's step, and what it leaves for the others.

use std::sync::Arc;

use llmcuda_sched::request::RequestId;
use smallvec::SmallVec;
use tracing::{debug, warn};

use super::error::{EngineExecutionError, StepFailure};
use super::fleet::Engine;
use crate::cache::prefix::SequenceChain;
use crate::cache::snapshots::SequenceSnapshot;
use crate::serving::runtime::DeviceStep;
use crate::serving::worker::WorkerId;

impl Engine {
    /// Publish a snapshot into the shared prefix tree, named by the chain of
    /// the sequence that produced it.
    ///
    /// Returns `false` when the snapshot was not shared. That is a normal
    /// outcome, not a failure — the sequence keeps using it locally either
    /// way — and it happens when the chain cannot name the snapshot's
    /// position, when the chain and the runtime disagree about what token
    /// followed it, or when the worker's snapshot arena has no room to spare.
    fn install_snapshot(
        &self,
        worker: WorkerId,
        snapshot: Arc<SequenceSnapshot>,
        chain: &SequenceChain,
    ) -> Result<bool, EngineExecutionError> {
        // Take what this needs from the worker and drop the guard, rather
        // than reading through it further down. Everything below touches the
        // shared prefix tree and snapshot map, and holding a worker lock
        // across those would be the one place in the engine where two locks
        // are held at once — an ordering constraint to get right later for
        // no gain, since both values are `Copy` or cheaply cloned.
        let (interval, slots) = {
            let source = self
                .worker(worker)
                .ok_or(EngineExecutionError::MissingWorker(worker))?;
            (
                source.cache_config().gdn_retention_interval(),
                source.snapshot_slots().cloned(),
            )
        };
        let position = snapshot.position();
        if position == 0 || !(position as u32).is_multiple_of(interval) {
            return Err(EngineExecutionError::SnapshotNotRetained { position, interval });
        }
        let Some(hashes) = chain.hashes_for(position) else {
            debug!(
                position,
                named = chain.position(),
                "sequence has not named this snapshot's position yet; not sharing it"
            );
            return Ok(false);
        };

        // The chain is assembled here, from the tokens the runtime reported;
        // the snapshot's `next_token` was recorded there, by the runtime, at
        // the same position. They are two independent records of the same
        // fact, so comparing them catches a chain that has drifted out of
        // step with the sequence it names — the one failure that would
        // otherwise be silent, and would resume a later request from a prefix
        // it never sent. It answers only for snapshots past the prompt, which
        // are exactly the ones the chain had to grow to reach.
        if let (Some(followed), Some(predicted)) =
            (chain.generated_token_at(position), snapshot.next_token())
            && followed != predicted as u32
        {
            warn!(
                position,
                followed,
                predicted,
                "prefix chain disagrees with the runtime about this sequence; not sharing it"
            );
            return Ok(false);
        }

        // Every published snapshot pins at least one of this worker's arena
        // slots until it is dropped. Yield before publishing rather than let
        // a live sequence hit `SnapshotArenaExhausted`, which would switch
        // that sequence's retention off permanently.
        if let Some(slots) = slots {
            let reserve = self.slot_reserve;
            if !self
                .prefixes(worker)
                .reclaim_for(worker, reserve, || slots.available())
            {
                return Ok(false);
            }
        }
        if chain.junction() == Some(position) {
            snapshot.keep_state();
        }

        self.prefixes(worker).publish(hashes, worker, snapshot);
        Ok(true)
    }

    /// Execute one scheduler step on a single worker.
    ///
    /// This is the unit the server drives: one thread per worker, each
    /// looping at its own pace. Only that worker's lock is taken, and it is
    /// released before the step's cache bookkeeping runs, so a card that is
    /// prefilling holds nothing another card's decode needs.
    ///
    /// `Ok(None)` means the worker has no device bound and there was nothing
    /// to step.
    pub fn step_worker(&self, worker: WorkerId) -> Result<Option<DeviceStep>, StepFailure> {
        let mut step = {
            let Some(mut guard) = self.worker(worker) else {
                return Err(StepFailure {
                    error: EngineExecutionError::MissingWorker(worker),
                    requests: Vec::new(),
                });
            };
            if !guard.is_device_bound() {
                return Ok(None);
            }
            match guard.step_device() {
                Ok(step) => step,
                Err(source) => {
                    let requests = guard.abandon();
                    guard.board().failed();
                    drop(guard);
                    let error = EngineExecutionError::Worker { worker, source };
                    return Err(self.lost(worker, error, requests));
                }
            }
        };
        if let Err(error) = self.apply_step(worker, &mut step) {
            // Those that ended with the step are not the worker's any more,
            // and nobody has been told of them.
            let guard = self.worker(worker);
            let mut requests = guard.map_or_else(Vec::new, |mut guard| guard.abandon());
            requests.extend(&step.completed);
            requests.extend(step.refused.iter().map(|(request, _)| request));
            return Err(self.lost(worker, error, requests));
        }
        Ok(Some(step))
    }

    /// Forget `requests`, which ended with a step of `worker`'s that failed.
    fn lost(
        &self,
        worker: WorkerId,
        error: EngineExecutionError,
        requests: Vec<RequestId>,
    ) -> StepFailure {
        for &request in &requests {
            self.forget(worker, request);
        }
        StepFailure { error, requests }
    }

    /// Drop what is kept of a request beside its worker: its chain, and its
    /// hold on the blocks it began with.
    fn forget(&self, worker: WorkerId, request: RequestId) {
        self.request_chains.lock().remove(&(worker, request));
        let hashes = self.request_refs.lock().remove(&(worker, request));
        if let Some(hashes) = hashes {
            self.prefixes(worker).tree().decr_ref_chain(&hashes);
        }
    }

    /// Fold one worker's completed step into the shared cache bookkeeping.
    ///
    /// Runs with no worker lock held. The maps are keyed by worker, so
    /// concurrent callers for different workers never touch the same rows.
    fn apply_step(
        &self,
        worker: WorkerId,
        step: &mut DeviceStep,
    ) -> Result<(), EngineExecutionError> {
        // Extend the chains *before* installing this step's snapshots,
        // and the order is load-bearing rather than incidental.
        //
        // Within a step the runtime interleaves the two: a speculative
        // round retains at position p and then emits the token at p, and
        // the next round does the same at p+1. Taking the generated
        // tokens first means every chain has reached at least the deepest
        // position this step retained, and `hashes_for` reads only the
        // blocks below that — so no snapshot is ever named by a chain
        // that has not yet caught up to it.
        {
            let mut chains = self.request_chains.lock();
            for (request, token) in &step.generated {
                if let Some(chain) = chains.get_mut(&(worker, *request)) {
                    chain.push(*token);
                }
            }
        }
        for (request, snapshot) in std::mem::take(&mut step.retained) {
            // Clone the chain rather than install through the map guard:
            // `install_snapshot` reaches for the prefix tree and the shared
            // snapshot map, and holding the chain lock across that would
            // stall every other worker's bookkeeping behind this one.
            let chain = self.request_chains.lock().get(&(worker, request)).cloned();
            if let Some(chain) = chain {
                self.install_snapshot(worker, snapshot, &chain)?;
            }
        }
        let refused = step.refused.iter().map(|(request, _)| request);
        for request in step.completed.iter().chain(refused) {
            self.forget(worker, *request);
        }
        Ok(())
    }

    /// Step every device-bound worker once, concurrently, and join them.
    ///
    /// Retained for the smoke binary and the tests, which want one bounded
    /// unit of fleet-wide progress. The server does *not* drive the engine
    /// this way — the join is exactly the barrier that made every card run
    /// at the speed of the slowest. See [`Self::step_worker`].
    pub fn step_devices(
        &self,
    ) -> Result<SmallVec<[(WorkerId, DeviceStep); 3]>, EngineExecutionError> {
        std::thread::scope(|scope| {
            let handles: SmallVec<[_; 3]> = (0..self.workers.len())
                .map(|index| {
                    let worker = WorkerId(index as u32);
                    (worker, scope.spawn(move || self.step_worker(worker)))
                })
                .collect();
            handles
                .into_iter()
                .filter_map(|(worker, handle)| match handle.join() {
                    Ok(Ok(Some(step))) => Some(Ok((worker, step))),
                    Ok(Ok(None)) => None,
                    Ok(Err(failure)) => Some(Err(failure.error)),
                    Err(_) => Some(Err(EngineExecutionError::WorkerPanicked(worker))),
                })
                .collect()
        })
    }
}
