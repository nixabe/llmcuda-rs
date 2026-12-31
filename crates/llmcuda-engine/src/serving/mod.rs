//! The device thread: one a card, owning whichever model's runtime the card
//! serves, and the bounded channel the worker commands it through.
//!
//! The thread and its loop are the same for every model. What differs is
//! behind `ModelRuntime`, one object a card, called once a command and
//! never inside a layer loop; the thread that made it is the only one that
//! touches it, or its device context.

mod admission;
mod ahead;
pub(crate) mod board;
pub mod decision;
pub mod engine;
mod model_runtime;
pub mod router;
pub mod runtime;
pub mod worker;

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::thread::JoinHandle;

use llmcuda_grammar::ToolConstraint;
use llmcuda_model::ModelConfig;
use llmcuda_sched::request::{BatchDescription, NewRequest, RequestId};

pub(crate) use admission::check_prompt;
pub(crate) use model_runtime::ModelRuntime;

use self::ahead::{Ahead, Executed};
use crate::cache::PrefixCache;
use crate::cache::snapshots::{SequenceSnapshot, SnapshotSlots};
use crate::image::SequenceImage;
use crate::models;
use crate::sampling::SamplingParams;
use crate::serving::decision::DecisionSpans;
use crate::serving::runtime::{RuntimeConfig, RuntimeError};

/// Answer commands until the handle stops the thread or is gone.
fn serve(runtime: &mut dyn ModelRuntime, commands: &Receiver<RuntimeCommand>) {
    let mut ahead = Ahead::default();
    while let Ok(command) = commands.recv() {
        match command {
            RuntimeCommand::Admit {
                req,
                prompt,
                images,
                snapshot,
                sampling,
                constraint,
                decision,
                reply,
            } => {
                let result = match (snapshot, decision) {
                    (_, Some(spans)) => runtime
                        .admit_decision(req, prompt, images, spans)
                        .map(|()| Admitted::default()),
                    (Some(snapshot), None) => runtime
                        .admit_restored(req, prompt, images, snapshot, sampling, constraint)
                        // Waited for, so that what it took is known: the
                        // router weighs it against computing the prompt.
                        .and_then(|copied| {
                            runtime.settle()?;
                            Ok(Admitted {
                                computed: 0,
                                copied,
                            })
                        }),
                    (None, None) => runtime
                        .admit(req, prompt, images, sampling, constraint)
                        .map(|computed| Admitted {
                            computed,
                            copied: false,
                        }),
                };
                let _ = reply.send(result);
            }
            RuntimeCommand::Encode { image, reply } => {
                let _ = reply.send(runtime.encode_image(&image));
            }
            RuntimeCommand::Remove { id, reply } => {
                let _ = reply.send(runtime.remove(id));
            }
            RuntimeCommand::Execute {
                batch,
                settle,
                reply,
            } => {
                let _ = reply.send(ahead.execute(runtime, batch, settle));
            }
            RuntimeCommand::Snapshot { id, reply } => {
                let _ = reply.send(runtime.snapshot(id));
            }
            RuntimeCommand::Stop => break,
        }
    }
}

/// What became of an admission.
#[derive(Clone, Copy, Default)]
struct Admitted {
    /// How many of the prompt's tokens the runtime already had computed:
    /// zero, but for one resuming a sequence it kept.
    computed: u32,
    /// Whether a snapshot's caches were copied to the card.
    copied: bool,
}

enum RuntimeCommand {
    Admit {
        req: NewRequest,
        prompt: Vec<i32>,
        images: Vec<SequenceImage>,
        snapshot: Option<Arc<SequenceSnapshot>>,
        sampling: SamplingParams,
        constraint: Option<Box<ToolConstraint>>,
        decision: Option<DecisionSpans>,
        reply: SyncSender<Result<Admitted, RuntimeError>>,
    },
    Encode {
        image: SequenceImage,
        reply: SyncSender<Result<Option<Arc<[f32]>>, RuntimeError>>,
    },
    Remove {
        id: RequestId,
        reply: SyncSender<bool>,
    },
    Execute {
        batch: BatchDescription,
        /// Whether to answer only once the device is done with the step.
        settle: bool,
        reply: SyncSender<Result<Executed, RuntimeError>>,
    },
    Snapshot {
        id: RequestId,
        reply: SyncSender<Result<Arc<SequenceSnapshot>, RuntimeError>>,
    },
    Stop,
}

/// Bounded command handle for a permanently thread-owned device runtime.
pub struct DeviceRuntimeHandle {
    commands: SyncSender<RuntimeCommand>,
    thread: Option<JoinHandle<()>>,
    slots: SnapshotSlots,
    kept_here: Option<Arc<dyn PrefixCache + Send + Sync>>,
}

/// What a loaded runtime shares with the threads above it.
struct Ready {
    slots: SnapshotSlots,
    kept_here: Option<Arc<dyn PrefixCache + Send + Sync>>,
}

impl DeviceRuntimeHandle {
    /// Start the thread of `runtime`'s device, or of the several a model is
    /// split over, and load the model from it. Returns once the model is
    /// loaded, or with why it could not be.
    pub fn spawn(
        model_path: PathBuf,
        config: ModelConfig,
        runtime: RuntimeConfig,
    ) -> Result<Self, RuntimeError> {
        let load =
            models::loader(config.architecture, &runtime.devices).map_err(RuntimeError::Schema)?;
        let ordinals: Vec<String> = runtime
            .devices
            .ordinals()
            .iter()
            .map(usize::to_string)
            .collect();
        Self::start(ordinals.join("+"), move || {
            load(&model_path, config, runtime)
        })
    }

    /// Start the thread `name` of the runtime `load` makes on it.
    fn start(
        name: String,
        load: impl FnOnce() -> Result<Box<dyn ModelRuntime>, RuntimeError> + Send + 'static,
    ) -> Result<Self, RuntimeError> {
        let (commands, receiver) = sync_channel::<RuntimeCommand>(1);
        let (ready_tx, ready_rx) = sync_channel::<Result<Ready, RuntimeError>>(0);
        let thread = std::thread::Builder::new()
            .name(format!("llmcuda-gpu-{name}"))
            .spawn(move || match load() {
                Ok(mut runtime) => {
                    let ready = Ready {
                        slots: runtime.slots(),
                        kept_here: runtime.kept_here(),
                    };
                    if ready_tx.send(Ok(ready)).is_ok() {
                        serve(runtime.as_mut(), &receiver);
                    }
                }
                Err(error) => {
                    let _ = ready_tx.send(Err(error));
                }
            })
            .map_err(|_| RuntimeError::RuntimeStopped)?;
        let Ready { slots, kept_here } = ready_rx
            .recv()
            .map_err(|_| RuntimeError::RuntimeStopped)??;
        Ok(Self {
            commands,
            thread: Some(thread),
            slots,
            kept_here,
        })
    }

    /// How much room this device's pinned snapshot arena has left.
    pub fn snapshot_slots(&self) -> &SnapshotSlots {
        &self.slots
    }

    /// The prefixes only this device can resume.
    pub(crate) fn kept_here(&self) -> Option<&Arc<dyn PrefixCache + Send + Sync>> {
        self.kept_here.as_ref()
    }

    fn request<T>(
        &self,
        build: impl FnOnce(SyncSender<T>) -> RuntimeCommand,
    ) -> Result<T, RuntimeError> {
        let (reply, receive) = sync_channel(0);
        self.commands
            .send(build(reply))
            .map_err(|_| RuntimeError::RuntimeStopped)?;
        receive.recv().map_err(|_| RuntimeError::RuntimeStopped)
    }

    /// Admit a sequence. The count returned is how many of its prompt's
    /// tokens the runtime already had computed and will not run again.
    pub fn admit(
        &self,
        req: NewRequest,
        prompt: Vec<i32>,
        images: Vec<SequenceImage>,
        sampling: SamplingParams,
        constraint: Option<Box<ToolConstraint>>,
    ) -> Result<u32, RuntimeError> {
        self.request(|reply| RuntimeCommand::Admit {
            req,
            prompt,
            images,
            snapshot: None,
            sampling,
            constraint,
            decision: None,
            reply,
        })?
        .map(|admitted| admitted.computed)
    }

    /// Admit a decision request: prefill only, scored by the decision head.
    pub fn admit_decision(
        &self,
        req: NewRequest,
        prompt: Vec<i32>,
        images: Vec<SequenceImage>,
        spans: DecisionSpans,
    ) -> Result<(), RuntimeError> {
        self.request(|reply| RuntimeCommand::Admit {
            req,
            prompt,
            images,
            snapshot: None,
            sampling: SamplingParams::GREEDY,
            constraint: None,
            decision: Some(spans),
            reply,
        })?
        .map(|_| ())
    }

    /// Admit a sequence from a snapshot. Whether its caches were copied to
    /// the card, which still had them otherwise.
    pub fn admit_restored(
        &self,
        req: NewRequest,
        prompt: Vec<i32>,
        images: Vec<SequenceImage>,
        snapshot: Arc<SequenceSnapshot>,
        sampling: SamplingParams,
        constraint: Option<Box<ToolConstraint>>,
    ) -> Result<bool, RuntimeError> {
        self.request(|reply| RuntimeCommand::Admit {
            req,
            prompt,
            images,
            snapshot: Some(snapshot),
            sampling,
            constraint,
            decision: None,
            reply,
        })?
        .map(|admitted| admitted.copied)
    }

    /// The rows of an image whose request is not admitted yet; `None` where
    /// it is encoded as that is.
    pub(crate) fn encode_image(
        &self,
        image: SequenceImage,
    ) -> Result<Option<Arc<[f32]>>, RuntimeError> {
        self.request(|reply| RuntimeCommand::Encode { image, reply })?
    }

    pub fn remove(&self, id: RequestId) -> Result<bool, RuntimeError> {
        self.request(|reply| RuntimeCommand::Remove { id, reply })
    }

    /// Run one scheduler step; with `settle`, wait for all of its device
    /// work and not only for what its tokens depend on.
    pub(crate) fn execute(
        &self,
        batch: BatchDescription,
        settle: bool,
    ) -> Result<Executed, RuntimeError> {
        self.request(|reply| RuntimeCommand::Execute {
            batch,
            settle,
            reply,
        })?
    }

    pub fn snapshot(&self, id: RequestId) -> Result<Arc<SequenceSnapshot>, RuntimeError> {
        self.request(|reply| RuntimeCommand::Snapshot { id, reply })?
    }
}

impl Drop for DeviceRuntimeHandle {
    fn drop(&mut self) {
        let _ = self.commands.send(RuntimeCommand::Stop);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}
