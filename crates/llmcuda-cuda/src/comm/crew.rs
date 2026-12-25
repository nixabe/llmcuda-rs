//! A thread for each rank of a [`Team`](super::Team), and jobs run on all of
//! them at once. Nothing here knows of a device.

use std::any::Any;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::Mutex;
use std::sync::mpsc::{Receiver, SyncSender, TryRecvError, sync_channel};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// How long a thread that is done with a job looks for the next before it
/// sleeps. Waking takes some 60 us on a virtual machine, and a decode step
/// starts with a wake while its cards have nothing to do; between two steps
/// of a sequence a thread stays awake, as it did when it waited for the
/// device itself.
const AWAKE: Duration = Duration::from_millis(50);

/// The next job, or `None` when there will be none.
fn next<T>(inbox: &Receiver<T>) -> Option<T> {
    let since = Instant::now();
    while since.elapsed() < AWAKE {
        match inbox.try_recv() {
            Ok(job) => return Some(job),
            Err(TryRecvError::Disconnected) => return None,
            // Whatever else wants the processor goes first.
            Err(TryRecvError::Empty) => std::thread::yield_now(),
        }
    }
    inbox.recv().ok()
}

/// Threads that each own a `W`, made, used and dropped on that thread alone,
/// so `W` need not be [`Send`].
pub(super) struct Crew<W> {
    hands: Vec<Hand<W>>,
    /// Each thread says here that it is done with a job.
    done: Receiver<()>,
}

struct Hand<W> {
    /// `None` once the thread has been told to end.
    jobs: Option<SyncSender<Job<W>>>,
    thread: Option<JoinHandle<()>>,
}

/// A call into a [`Work`] on the stack of [`Crew::run`], which does not
/// return before every thread is done with it.
struct Job<W> {
    work: *const (),
    call: unsafe fn(*const (), usize, &mut W),
}

// SAFETY: `work` points at a `Work<F, T>` that is `Sync` (`F: Sync`, and the
// results are behind mutexes that hold a `T: Send`), and is used only while
// `Crew::run` keeps it alive.
unsafe impl<W> Send for Job<W> {}

/// What the threads of one [`Crew::run`] share.
struct Work<'a, F, T> {
    f: &'a F,
    results: Vec<Mutex<Option<Result<T, String>>>>,
}

/// # Safety
/// `work` is the `Work<F, T>` of a [`Crew::run`] that has not returned.
unsafe fn call<W, F, T>(work: *const (), index: usize, w: &mut W)
where
    F: Fn(usize, &mut W) -> T,
{
    // SAFETY: the caller's contract.
    let work = unsafe { &*work.cast::<Work<'_, F, T>>() };
    let result =
        catch_unwind(AssertUnwindSafe(|| (work.f)(index, w))).map_err(|p| message(p.as_ref()));
    if let Ok(mut slot) = work.results[index].lock() {
        *slot = Some(result);
    }
}

/// What a panic said.
fn message(payload: &(dyn Any + Send)) -> String {
    payload
        .downcast_ref::<&str>()
        .map(|s| (*s).to_owned())
        .or_else(|| payload.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "a panic without a message".to_owned())
}

impl<W: Default + 'static> Crew<W> {
    /// Start `count` threads, named after `name` and their number.
    pub(super) fn new(name: &str, count: usize) -> std::io::Result<Self> {
        let (done_tx, done) = sync_channel(count);
        let hands = (0..count)
            .map(|index| {
                let (jobs, inbox) = sync_channel::<Job<W>>(1);
                let done = done_tx.clone();
                let thread = std::thread::Builder::new()
                    .name(format!("{name}-{index}"))
                    .spawn(move || {
                        let mut w = W::default();
                        // Asleep until the first; then see `next`.
                        let mut job = inbox.recv().ok();
                        while let Some(Job { work, call }) = job {
                            // SAFETY: `run` sent it, and waits for the word
                            // sent below before it returns.
                            unsafe { call(work, index, &mut w) };
                            if done.send(()).is_err() {
                                break;
                            }
                            job = next(&inbox);
                        }
                    })?;
                Ok(Hand {
                    jobs: Some(jobs),
                    thread: Some(thread),
                })
            })
            .collect::<std::io::Result<_>>()?;
        Ok(Self { hands, done })
    }

    /// Run `f` on every thread and wait for all of them: each one's result
    /// in order, or what it panicked with.
    pub(super) fn run<T: Send>(
        &mut self,
        f: impl Fn(usize, &mut W) -> T + Sync,
    ) -> Vec<Result<T, String>> {
        self.run_beside(f, || ()).0
    }

    /// As [`Self::run`], with `beside` run on this thread at the same time.
    pub(super) fn run_beside<T: Send, R>(
        &mut self,
        f: impl Fn(usize, &mut W) -> T + Sync,
        beside: impl FnOnce() -> R,
    ) -> (Vec<Result<T, String>>, R) {
        fn job<W, F, T>(work: &Work<'_, F, T>) -> Job<W>
        where
            F: Fn(usize, &mut W) -> T,
        {
            Job {
                work: core::ptr::from_ref(work).cast(),
                call: call::<W, F, T>,
            }
        }
        let work = Work {
            f: &f,
            results: self.hands.iter().map(|_| Mutex::new(None)).collect(),
        };
        let mut sent = 0;
        for hand in &self.hands {
            let job = job(&work);
            if hand
                .jobs
                .as_ref()
                .is_some_and(|jobs| jobs.send(job).is_ok())
            {
                sent += 1;
            }
        }
        // The threads use what is on this stack until they say they are done,
        // so a panic here waits for them too.
        let beside = catch_unwind(AssertUnwindSafe(beside));
        for _ in 0..sent {
            // An error is every thread gone, and none left to use `work`.
            if self.done.recv().is_err() {
                break;
            }
        }
        let results = work.results.into_iter().map(|slot| {
            slot.into_inner()
                .ok()
                .flatten()
                .unwrap_or_else(|| Err("the thread is gone".to_owned()))
        });
        match beside {
            Ok(beside) => (results.collect(), beside),
            Err(panic) => resume_unwind(panic),
        }
    }
}

impl<W> Drop for Crew<W> {
    fn drop(&mut self) {
        for hand in &mut self.hands {
            hand.jobs = None;
        }
        for hand in &mut self.hands {
            if let Some(thread) = hand.thread.take() {
                let _ = thread.join();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_thread_runs_a_job_on_its_own_state() {
        // An `Rc` cannot leave its thread, and need not.
        let mut crew: Crew<std::rc::Rc<std::cell::Cell<usize>>> = Crew::new("crew", 4).unwrap();
        let added = [10, 20, 30, 40];
        for round in 1..=1000 {
            let sums = crew.run(|index, w| {
                w.set(w.get() + added[index]);
                w.get()
            });
            let sums: Vec<usize> = sums.into_iter().map(Result::unwrap).collect();
            assert_eq!(sums, added.map(|a| a * round));
        }
    }

    #[test]
    fn a_panic_is_that_threads_result_and_ends_nothing() {
        let mut crew: Crew<()> = Crew::new("crew", 3).unwrap();
        let results = crew.run(|index, ()| {
            assert!(index != 1, "not {index}");
            index
        });
        assert_eq!(results[0], Ok(0));
        assert_eq!(results[1], Err("not 1".to_owned()));
        assert_eq!(results[2], Ok(2));
        assert!(crew.run(|_, ()| ()).iter().all(Result::is_ok));
    }

    #[test]
    fn a_job_can_wait_for_what_runs_beside_it() {
        let mut crew: Crew<()> = Crew::new("crew", 3).unwrap();
        let shared = Mutex::new(0);
        for round in 1..=100 {
            let mut held = shared.lock().unwrap();
            let (seen, beside) = crew.run_beside(
                |_, ()| *shared.lock().unwrap(),
                || {
                    *held = round;
                    drop(held);
                    "beside"
                },
            );
            assert_eq!(seen, vec![Ok(round); 3]);
            assert_eq!(beside, "beside");
        }
    }

    #[test]
    fn a_panic_beside_the_threads_waits_for_them() {
        let mut crew: Crew<()> = Crew::new("crew", 2).unwrap();
        let ended = Mutex::new(0);
        let caught = catch_unwind(AssertUnwindSafe(|| {
            crew.run_beside(
                |_, ()| {
                    std::thread::sleep(Duration::from_millis(20));
                    *ended.lock().unwrap() += 1;
                },
                || panic!("beside"),
            )
        }));
        assert!(caught.is_err());
        assert_eq!(*ended.lock().unwrap(), 2);
        assert!(crew.run(|_, ()| ()).iter().all(Result::is_ok));
    }
}
