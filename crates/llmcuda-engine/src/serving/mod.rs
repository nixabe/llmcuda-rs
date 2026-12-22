//! The device thread: one a card, owning whichever model's runtime the card
//! serves, and the bounded channel the worker commands it through.
//!
//! The thread and its loop are the same for every model. What differs is
//! behind [`ModelRuntime`], one object a card, called once a command and
//! never inside a layer loop; the thread that made it is the only one that
//! touches it, or its device context.

mod admission;
mod model_runtime;

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::thread::JoinHandle;

use llmcuda_grammar::ToolConstraint;
use llmcuda_model::ModelConfig;
use llmcuda_sched::request::{BatchDescription, NewRequest, RequestId};

pub(crate) use admission::check_prompt;
pub(crate) use model_runtime::ModelRuntime;

use crate::decision::DecisionSpans;
use crate::image::SequenceImage;
use crate::runtime::{RuntimeConfig, RuntimeError, RuntimeStep};
use crate::sampling::SamplingParams;
use crate::state::{SequenceSnapshot, SnapshotSlots};

/// Load a model onto a device, on the thread that will own it.
type Load =
    fn(usize, &Path, ModelConfig, RuntimeConfig) -> Result<Box<dyn ModelRuntime>, RuntimeError>;

/// `$runtime::load`, boxed.
macro_rules! load {
    ($runtime:path) => {{
        fn load(
            device_ordinal: usize,
            model_path: &Path,
            config: ModelConfig,
            runtime: RuntimeConfig,
        ) -> Result<Box<dyn ModelRuntime>, RuntimeError> {
            use $runtime as Runtime;
            Ok(Box::new(Runtime::load(
                device_ordinal,
                model_path,
                config,
                runtime,
            )?))
        }
        load
    }};
}

/// What loads the model `config` describes, in this build.
fn loader(config: &ModelConfig) -> Result<Load, RuntimeError> {
    if config.has::<llmcuda_model::InklingConfig>() {
        return Ok(load!(crate::inkling::serve::InklingRuntime));
    }
    #[cfg(any(feature = "qwen", feature = "qwen4-hip"))]
    if config.has::<llmcuda_model::Qwen4Config>() {
        return Ok(load!(crate::qwen4::serve::Qwen4Runtime));
    }
    #[cfg(any(feature = "qwen", feature = "muse-hip"))]
    if config.has::<llmcuda_model::MuseConfig>() {
        return Ok(load!(crate::muse::serve::MuseRuntime));
    }
    #[cfg(feature = "qwen")]
    return Ok(load!(crate::runtime::DeviceRuntime));
    #[cfg(not(feature = "qwen"))]
    {
        let also: &[&str] = &[
            #[cfg(feature = "qwen4-hip")]
            "qwen4exp",
            #[cfg(feature = "muse-hip")]
            "muse-glimmer",
        ];
        Err(RuntimeError::Schema(format!(
            "this build of the engine serves inkling2_loop{} only, and the model is `{}`",
            also.iter().map(|a| format!(" and {a}")).collect::<String>(),
            config.architecture
        )))
    }
}

/// Answer commands until the handle stops the thread or is gone.
fn serve(runtime: &mut dyn ModelRuntime, commands: &Receiver<RuntimeCommand>) {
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
                        .map(|()| 0),
                    (Some(snapshot), None) => runtime
                        .admit_restored(req, prompt, images, snapshot, sampling, constraint)
                        .map(|()| 0),
                    (None, None) => runtime.admit(req, prompt, images, sampling, constraint),
                };
                let _ = reply.send(result);
            }
            RuntimeCommand::Remove { id, reply } => {
                let _ = reply.send(runtime.remove(id));
            }
            RuntimeCommand::Execute { batch, reply } => {
                let _ = reply.send(runtime.execute(batch));
            }
            RuntimeCommand::Snapshot { id, reply } => {
                let _ = reply.send(runtime.snapshot(id));
            }
            RuntimeCommand::Stop => break,
        }
    }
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
        /// How many of the prompt's tokens the runtime already had computed:
        /// zero, but for one resuming a sequence it kept.
        reply: SyncSender<Result<u32, RuntimeError>>,
    },
    Remove {
        id: RequestId,
        reply: SyncSender<bool>,
    },
    Execute {
        batch: BatchDescription,
        reply: SyncSender<Result<RuntimeStep, RuntimeError>>,
    },
    Snapshot {
        id: RequestId,
        reply: SyncSender<Result<Arc<SequenceSnapshot>, RuntimeError>>,
    },
    Stop,
}

/// Bounded command handle for a permanently thread-owned CUDA runtime.
pub struct DeviceRuntimeHandle {
    commands: SyncSender<RuntimeCommand>,
    thread: Option<JoinHandle<()>>,
    slots: SnapshotSlots,
}

impl DeviceRuntimeHandle {
    /// Start the device's thread and load the model on it. Returns once the
    /// model is loaded, or with why it could not be.
    pub fn spawn(
        device_ordinal: usize,
        model_path: PathBuf,
        config: ModelConfig,
        runtime: RuntimeConfig,
    ) -> Result<Self, RuntimeError> {
        let load = loader(&config)?;
        let (commands, receiver) = sync_channel::<RuntimeCommand>(1);
        let (ready_tx, ready_rx) = sync_channel::<Result<SnapshotSlots, RuntimeError>>(0);
        let thread = std::thread::Builder::new()
            .name(format!("llmcuda-gpu-{device_ordinal}"))
            .spawn(
                move || match load(device_ordinal, &model_path, config, runtime) {
                    Ok(mut runtime) => {
                        if ready_tx.send(Ok(runtime.slots())).is_ok() {
                            serve(runtime.as_mut(), &receiver);
                        }
                    }
                    Err(error) => {
                        let _ = ready_tx.send(Err(error));
                    }
                },
            )
            .map_err(|_| RuntimeError::RuntimeStopped)?;
        let slots = ready_rx
            .recv()
            .map_err(|_| RuntimeError::RuntimeStopped)??;
        Ok(Self {
            commands,
            thread: Some(thread),
            slots,
        })
    }

    /// How much room this device's pinned snapshot arena has left.
    pub fn snapshot_slots(&self) -> &SnapshotSlots {
        &self.slots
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

    pub fn admit_restored(
        &self,
        req: NewRequest,
        prompt: Vec<i32>,
        images: Vec<SequenceImage>,
        snapshot: Arc<SequenceSnapshot>,
        sampling: SamplingParams,
        constraint: Option<Box<ToolConstraint>>,
    ) -> Result<(), RuntimeError> {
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
        .map(|_| ())
    }

    pub fn remove(&self, id: RequestId) -> Result<bool, RuntimeError> {
        self.request(|reply| RuntimeCommand::Remove { id, reply })
    }

    pub(crate) fn execute(&self, batch: BatchDescription) -> Result<RuntimeStep, RuntimeError> {
        self.request(|reply| RuntimeCommand::Execute { batch, reply })?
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
