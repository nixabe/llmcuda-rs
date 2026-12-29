//! GPU, process and endpoint monitoring, sampled once a second on a thread
//! of its own and delivered to the UI as a [`Snapshot`].
//!
//! What the numbers are and where they come from is `llmcuda-monitor`'s.
//! Every value is optional; a missing one is shown as missing, never as 0.

mod http;

use gpui::{Context, Task};
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

pub use http::ServedModel;
use llmcuda_monitor::Sampler;
pub use llmcuda_monitor::{GpuSample, HostSample, ProcessSample};

/// Samples of history kept per GPU, at one a second.
pub const HISTORY: usize = 120;

#[derive(Debug, Clone)]
pub struct EndpointSample {
    pub url: String,
    pub health: Result<Duration, String>,
    pub model: Option<ServedModel>,
}

#[derive(Debug, Clone, Default)]
pub struct Snapshot {
    pub gpus: Vec<GpuSample>,
    pub gpu_errors: Vec<String>,
    pub nvidia_present: bool,
    pub process: Option<ProcessSample>,
    pub host: HostSample,
    pub endpoint: Option<EndpointSample>,
}

/// What the sampler should watch besides the GPUs.
#[derive(Debug, Clone, Default)]
pub struct Target {
    pub pid: Option<u32>,
    pub host: String,
    pub port: u16,
    pub api_key: Option<String>,
}

pub struct Monitor {
    latest: Snapshot,
    /// Per GPU, utilisation and memory fractions, oldest first.
    history: Vec<(VecDeque<f32>, VecDeque<f32>)>,
    target: Arc<Mutex<Target>>,
    sampled_at: Option<Instant>,
    _pump: Task<()>,
}

impl Monitor {
    pub fn new(cx: &mut Context<Self>) -> Self {
        let target = Arc::new(Mutex::new(Target::default()));
        let (sender, receiver) = async_channel::bounded::<Snapshot>(2);
        let thread_target = target.clone();
        std::thread::Builder::new()
            .name("monitor".into())
            .spawn(move || sample_loop(thread_target, sender))
            .expect("spawn the monitor thread");
        let pump = cx.spawn(async move |this, cx| {
            while let Ok(snapshot) = receiver.recv().await {
                if this
                    .update(cx, |monitor, cx| {
                        monitor.accept(snapshot);
                        cx.notify();
                    })
                    .is_err()
                {
                    break;
                }
            }
        });
        Self {
            latest: Snapshot::default(),
            history: Vec::new(),
            target,
            sampled_at: None,
            _pump: pump,
        }
    }

    fn accept(&mut self, snapshot: Snapshot) {
        self.history
            .resize_with(snapshot.gpus.len(), Default::default);
        for (gpu, (util, mem)) in snapshot.gpus.iter().zip(self.history.iter_mut()) {
            for (series, value) in [
                (&mut *util, gpu.util.map(|u| u / 100.0)),
                (&mut *mem, gpu.mem_fraction()),
            ] {
                if series.len() == HISTORY {
                    series.pop_front();
                }
                series.push_back(value.unwrap_or(0.0).clamp(0.0, 1.0));
            }
        }
        self.latest = snapshot;
        self.sampled_at = Some(Instant::now());
    }

    pub fn latest(&self) -> &Snapshot {
        &self.latest
    }

    pub fn history(&self, gpu: usize) -> Option<&(VecDeque<f32>, VecDeque<f32>)> {
        self.history.get(gpu)
    }

    pub fn has_sampled(&self) -> bool {
        self.sampled_at.is_some()
    }

    pub fn set_target(&self, target: Target) {
        if let Ok(mut current) = self.target.lock() {
            *current = target;
        }
    }
}

fn sample_loop(target: Arc<Mutex<Target>>, sender: async_channel::Sender<Snapshot>) {
    let mut sampler = Sampler::new();
    let mut model_cache: Option<(u32, ServedModel)> = None;
    loop {
        let target = target.lock().map(|t| t.clone()).unwrap_or_default();
        let sample = sampler.sample(target.pid);

        let endpoint = target.pid.map(|pid| {
            let host = http::connect_host(&target.host);
            let url = format!("http://{}:{}", target.host, target.port);
            let health = http::health(&host, target.port);
            if model_cache
                .as_ref()
                .is_none_or(|(cached, _)| *cached != pid)
                && health.is_ok()
                && let Some(model) =
                    http::served_model(&host, target.port, target.api_key.as_deref())
            {
                model_cache = Some((pid, model));
            }
            EndpointSample {
                url,
                health,
                model: model_cache
                    .as_ref()
                    .filter(|(cached, _)| *cached == pid)
                    .map(|(_, model)| model.clone()),
            }
        });

        let snapshot = Snapshot {
            gpus: sample.gpus,
            gpu_errors: sampler.errors().to_vec(),
            nvidia_present: sampler.nvidia_present(),
            process: sample.process,
            host: sample.host,
            endpoint,
        };
        if sender.send_blocking(snapshot).is_err() {
            return;
        }
        std::thread::sleep(Duration::from_secs(1));
    }
}
