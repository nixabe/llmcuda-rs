//! The threads of a team, joined to each other, and the jobs they run.

use std::rc::Rc;
use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaStream, DevicePtr};
use llmcuda_backend::Backend;

use super::crew::Crew;
use super::kernels::{Kernels, Links, TURNS};
use super::mailbox::{self, Shared, Signal, open_path};
use super::runs::Runs;
use super::{Comm, CommConfig, CommError, Joined, MAX_RANKS, open};
use crate::backend::Cuda;

/// One card of a team, as the code that runs on it sees it.
pub struct Rank {
    pub device: Arc<CudaContext>,
    /// The stream the rank's work goes to, [`Self::comm`]'s included.
    pub stream: Arc<CudaStream>,
    pub comm: Comm,
}

impl Rank {
    /// The card at `ordinal` by itself, on the calling thread: what a model
    /// served whole runs the same code with.
    pub fn solo(ordinal: usize) -> Result<Self, CommError> {
        let (device, stream) = open(ordinal)?;
        Ok(Self {
            device,
            stream,
            comm: Comm::solo(),
        })
    }

    /// Wait until the card has done all the rank has given it.
    fn synchronize(&self) -> Result<(), CommError> {
        self.stream.synchronize()?;
        let joined = self.comm.joined.as_ref();
        let runs = joined.and_then(|j| j.runs.as_ref());
        runs.map_or(Ok(()), Runs::synchronize)
    }
}

/// What went wrong in a job, and on which rank first.
#[derive(Debug)]
pub struct TeamError<E> {
    pub rank: usize,
    pub cause: Cause<E>,
}

/// How a rank failed.
#[derive(Debug)]
pub enum Cause<E> {
    /// Its job returned this.
    Failed(E),
    /// Its job panicked. The team runs no more jobs.
    Panicked(String),
    /// The team had stopped before: a job panicked, or a device could not
    /// be brought to rest after one failed.
    Stopped,
}

impl<E: core::fmt::Display> core::fmt::Display for TeamError<E> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "card {} of the team ", self.rank)?;
        match &self.cause {
            Cause::Failed(e) => write!(f, "failed: {e}"),
            Cause::Panicked(what) => write!(f, "panicked: {what}"),
            Cause::Stopped => write!(f, "has stopped after an earlier failure"),
        }
    }
}

impl<E: core::fmt::Debug + core::fmt::Display> core::error::Error for TeamError<E> {}

/// What one thread owns. The state goes before the rank whose card it is on.
struct Member<S> {
    state: Option<S>,
    rank: Option<Rank>,
}

impl<S> Default for Member<S> {
    fn default() -> Self {
        Self {
            state: None,
            rank: None,
        }
    }
}

/// Cards that work on one model: a thread each, with a [`Rank`] and an `S`,
/// the rank's part of the model.
///
/// `S` is made, used and dropped on its rank's thread, so it may hold what
/// cannot leave one.
pub struct Team<S: 'static> {
    crew: Crew<Member<S>>,
    size: usize,
    /// `None` for one card, which has nobody to tell.
    signal: Option<Arc<Signal>>,
    stopped: bool,
}

impl<S: 'static> Team<S> {
    /// Join the cards at `ordinals`, in the order of their ranks, and make
    /// each one's state with `init`, all at once.
    pub fn new<E>(
        ordinals: &[usize],
        config: &CommConfig,
        init: impl Fn(&Rank) -> Result<S, E> + Sync,
    ) -> Result<Self, TeamError<E>>
    where
        E: From<CommError> + Send,
    {
        let size = ordinals.len();
        let refuse = |why: String| TeamError {
            rank: 0,
            cause: Cause::Failed(E::from(CommError::Unsupported(why))),
        };
        if size == 0 || size > MAX_RANKS {
            return Err(refuse(format!(
                "a team has 1 to {MAX_RANKS} cards, not {size}"
            )));
        }
        let crew = Crew::new("llmcuda-rank", size)
            .map_err(|e| refuse(format!("a rank's thread did not start: {e}")))?;
        let mut team = Self {
            crew,
            size,
            signal: None,
            stopped: false,
        };
        team.join(ordinals, config).map_err(|e| TeamError {
            rank: e.rank,
            cause: match e.cause {
                Cause::Failed(e) => Cause::Failed(E::from(e)),
                Cause::Panicked(what) => Cause::Panicked(what),
                Cause::Stopped => Cause::Stopped,
            },
        })?;
        team.each(|_, member| {
            let rank = member.rank.as_ref().expect("joined above");
            member.state = Some(init(rank)?);
            Ok(())
        })?;
        Ok(team)
    }

    /// Cards in the team.
    pub fn size(&self) -> usize {
        self.size
    }

    /// Run `job` on every rank and wait for all of them to return: their
    /// results in order, or the first failure.
    ///
    /// A job returns when its work is submitted; it waits for its device
    /// where it needs a result. After an error every rank is brought to rest
    /// and the team can go on, with whatever the job left in each state;
    /// after a panic it cannot.
    pub fn run<T: Send, E>(
        &mut self,
        job: impl Fn(&Rank, &mut S) -> Result<T, E> + Sync,
    ) -> Result<Vec<T>, TeamError<E>>
    where
        E: From<CommError> + Send,
    {
        self.run_beside(job, || ())
    }

    /// As [`Self::run`], with `beside` run on the caller's thread at the
    /// same time: work of the host's that a job only comes to wait for, by
    /// a lock that `beside` holds, when it is under way.
    pub fn run_beside<T: Send, E>(
        &mut self,
        job: impl Fn(&Rank, &mut S) -> Result<T, E> + Sync,
        beside: impl FnOnce(),
    ) -> Result<Vec<T>, TeamError<E>>
    where
        E: From<CommError> + Send,
    {
        self.each_beside(
            |_, member| {
                let (Some(rank), Some(state)) = (&member.rank, &mut member.state) else {
                    return Err(E::from(CommError::Unsupported(
                        "the rank was never made".to_owned(),
                    )));
                };
                job(rank, state)
            },
            beside,
        )
    }

    /// Run `f` on every thread; on a failure, release the others at once and
    /// bring all to rest.
    fn each<T: Send, E>(
        &mut self,
        f: impl Fn(usize, &mut Member<S>) -> Result<T, E> + Sync,
    ) -> Result<Vec<T>, TeamError<E>>
    where
        E: From<CommError> + Send,
    {
        self.each_beside(f, || ())
    }

    fn each_beside<T: Send, E>(
        &mut self,
        f: impl Fn(usize, &mut Member<S>) -> Result<T, E> + Sync,
        beside: impl FnOnce(),
    ) -> Result<Vec<T>, TeamError<E>>
    where
        E: From<CommError> + Send,
    {
        if self.stopped {
            return Err(TeamError {
                rank: 0,
                cause: Cause::Stopped,
            });
        }
        let signal = self.signal.clone();
        let work = |index: usize, member: &mut Member<S>| {
            let guard = Guard {
                signal: signal.as_deref(),
                rank: index,
            };
            let result = f(index, member).and_then(|done| {
                match member.rank.as_ref().map(|rank| rank.comm.check()) {
                    Some(Err(e)) => Err(E::from(e)),
                    _ => Ok(done),
                }
            });
            if result.is_ok() {
                core::mem::forget(guard);
            }
            result
        };
        let (results, ()) = self.crew.run_beside(work, beside);
        if results.iter().all(|r| matches!(r, Ok(Ok(_)))) {
            return Ok(results.into_iter().flatten().flatten().collect());
        }

        let first = self.signal.as_ref().and_then(|s| s.first());
        let panicked = results.iter().any(Result::is_err);
        let failures = results.into_iter().enumerate().filter_map(|(rank, r)| {
            let cause = match r {
                Ok(Ok(_)) => return None,
                Ok(Err(e)) => Cause::Failed(e),
                Err(what) => Cause::Panicked(what),
            };
            Some(TeamError { rank, cause })
        });
        // The others failed because it did.
        let error = failures
            .min_by_key(|e| Some(e.rank) != first)
            .expect("one of them failed");
        self.stopped = panicked || !self.rest();
        Err(error)
    }

    /// Bring every rank to rest after a failure, their mailboxes empty and
    /// their counts equal. Whether that was possible.
    fn rest(&mut self) -> bool {
        let Some(signal) = self.signal.clone() else {
            return true;
        };
        let rested = |done: Vec<Result<bool, String>>| done.into_iter().all(|r| r == Ok(true));
        // All of them idle before any mailbox is emptied.
        rested(
            self.crew
                .run(|_, member| member.rank.as_ref().is_none_or(|r| r.synchronize().is_ok())),
        ) && rested(self.crew.run(|_, member| {
            member.rank.as_mut().is_none_or(|r| {
                let joined = r.comm.joined.as_ref();
                joined.is_none_or(|j| j.clear().is_ok())
            })
        })) && {
            signal.clear(self.size);
            true
        }
    }

    /// Open every card and join them.
    fn join(
        &mut self,
        ordinals: &[usize],
        config: &CommConfig,
    ) -> Result<(), TeamError<CommError>> {
        let size = self.size;
        let opened = self.each(|index, member| {
            let rank = Rank::solo(ordinals[index])?;
            let context = Arc::clone(&rank.device);
            member.rank = Some(rank);
            Ok::<_, CommError>(context)
        })?;
        if size == 1 {
            return Ok(());
        }
        let signal = Signal::new(&opened[0], size).map_err(|e| TeamError {
            rank: 0,
            cause: Cause::Failed(CommError::Driver(e)),
        })?;
        let signal = Arc::new(signal);
        self.signal = Some(Arc::clone(&signal));

        // `reach[from][to]`: whether one can write to the other's card.
        let reach = self.each(|index, _| {
            let to = opened.iter().enumerate();
            to.map(|(other, to)| Ok(other != index && open_path(&opened[index], to, config.path)?))
                .collect::<Result<Vec<bool>, CommError>>()
        })?;
        let relay = config.relay();
        // Each rank's own mailboxes: of its card, for whoever can write to
        // it, and of the host for the others.
        let made = self.each(|index, _| {
            (0..size)
                .filter(|&from| from != index)
                .map(|from| {
                    let bytes = mailbox::mailbox_bytes(from, index, relay, config.run());
                    Ok(Shared::new(&opened[index], bytes, !reach[from][index])?)
                })
                .collect::<Result<Vec<Shared>, CommError>>()
        })?;
        // `at[to][from]`: where `to` reads what `from` writes.
        let at: Vec<[u64; MAX_RANKS]> = made
            .iter()
            .enumerate()
            .map(|(to, boxes)| {
                let mut row = [0; MAX_RANKS];
                let others = (0..size).filter(|&from| from != to);
                for (from, mailbox) in others.zip(boxes) {
                    row[from] = mailbox.address();
                }
                row
            })
            .collect();

        let made = made.into_iter().map(|m| std::sync::Mutex::new(Some(m)));
        let made: Vec<_> = made.collect();
        self.each(|index, member| {
            let rank = member.rank.as_mut().expect("opened above");
            let turns = Cuda::alloc_zeros::<u32>(&rank.stream, TURNS)?;
            let clock = rank.device.attribute(
                cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_CLOCK_RATE,
            )?;
            let mut out = [0; MAX_RANKS];
            for (to, row) in at.iter().enumerate() {
                out[to] = row[index];
            }
            let links = Links {
                out,
                into: at[index],
                turns: Cuda::address(&turns, &rank.stream).raw(),
                halt: signal.halt_address(),
                late: signal.late_address(index),
                // The clock is in kHz.
                patience: (config.patience.as_secs_f64() * f64::from(clock) * 1e3) as u64,
            };
            let mailboxes = made[index].lock().ok().and_then(|mut m| m.take());
            let kernels = Kernels::new(&rank.stream, links, index, size, config.word_limit)?;
            let runs = (config.run() > 0)
                .then(|| Runs::new(&rank.stream, kernels.take_run.clone(), links, config.run()));
            let joined = Joined {
                rank: index,
                size,
                kernels,
                runs: runs.transpose()?,
                stream: Arc::clone(&rank.stream),
                relay: (config.relay_words > 0).then_some(relay),
                signal: Arc::clone(&signal),
                mailboxes: mailboxes.unwrap_or_default(),
                turns,
            };
            joined.clear()?;
            rank.comm = Comm {
                joined: Some(Rc::new(joined)),
            };
            Ok::<_, CommError>(())
        })?;
        Ok(())
    }
}

/// Tells the others, if its rank's job does not get to the end.
struct Guard<'a> {
    signal: Option<&'a Signal>,
    rank: usize,
}

impl Drop for Guard<'_> {
    fn drop(&mut self) {
        if let Some(signal) = self.signal {
            signal.raise(self.rank);
        }
    }
}

impl Joined {
    /// Empty the mailboxes this rank reads, and count from zero again. No
    /// rank may be using them.
    fn clear(&self) -> Result<(), CommError> {
        for mailbox in &self.mailboxes {
            mailbox.clear(&self.stream)?;
        }
        let (turns, _record) = self.turns.device_ptr(&self.stream);
        // SAFETY: the kernels alone write to the counts otherwise, and none
        // is running.
        unsafe {
            cudarc::driver::result::memset_d8_async(
                turns,
                0,
                self.turns.num_bytes(),
                self.stream.cu_stream(),
            )
        }?;
        self.stream.synchronize()?;
        if let Some(runs) = &self.runs {
            runs.clear();
        }
        Ok(())
    }
}

impl<S: 'static> Drop for Team<S> {
    fn drop(&mut self) {
        // A rank frees mailboxes the others write to: none may be running.
        if let Some(signal) = &self.signal {
            signal.halt();
        }
        self.crew.run(|_, member| {
            if let Some(rank) = &member.rank {
                let _ = rank.synchronize();
            }
        });
    }
}
