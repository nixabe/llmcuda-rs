//! GPU, process and endpoint monitoring, sampled once a second on a thread
//! of its own and delivered to the UI as a [`Snapshot`].
//!
//! Where the numbers come from, by platform:
//!
//! - NVIDIA, anywhere: NVML, loaded at run time from the driver
//!   (`nvml.dll` / `libnvidia-ml.so.1`). Utilisation, memory, temperature,
//!   power, clocks, fan, and the engine process's own memory where the
//!   driver reports it (not under Windows' WDDM).
//! - Any other GPU on Windows: the performance counters Task Manager reads
//!   (`GPU Engine`, `GPU Adapter Memory`, `GPU Process Memory`), matched to
//!   DXGI adapters by LUID. No temperature or power: Windows has no
//!   vendor-neutral counter for them.
//! - AMD on Linux: amdgpu's sysfs files and hwmon.
//!
//! Every value is optional; a missing one is shown as missing, never as 0.

#[cfg(target_os = "linux")]
mod amd;
mod http;
mod nvml;
#[cfg(windows)]
mod win;

use gpui::{Context, Task};
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

pub use http::ServedModel;

/// Samples of history kept per GPU, at one a second.
pub const HISTORY: usize = 120;

#[derive(Debug, Clone, Default)]
pub struct GpuSample {
    pub name: String,
    /// Which interface produced the numbers.
    pub source: &'static str,
    /// Percent, 0..=100.
    pub util: Option<f32>,
    pub mem_used: Option<u64>,
    pub mem_total: Option<u64>,
    pub temp_c: Option<u32>,
    pub power_w: Option<f32>,
    pub power_limit_w: Option<f32>,
    pub sm_clock_mhz: Option<u32>,
    pub mem_clock_mhz: Option<u32>,
    pub fan_pct: Option<u32>,
    /// Device memory the engine process holds on this GPU.
    pub engine_mem: Option<u64>,
}

impl GpuSample {
    pub fn mem_fraction(&self) -> Option<f32> {
        match (self.mem_used, self.mem_total) {
            (Some(used), Some(total)) if total > 0 => Some(used as f32 / total as f32),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ProcessSample {
    pub rss: u64,
    /// Percent of one core.
    pub cpu: f32,
}

#[derive(Debug, Clone, Default)]
pub struct HostSample {
    pub total: u64,
    pub available: u64,
    pub cpus: usize,
}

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

trait GpuSource: Send {
    fn sample(&mut self, engine_pid: Option<u32>) -> Vec<GpuSample>;
}

fn sample_loop(target: Arc<Mutex<Target>>, sender: async_channel::Sender<Snapshot>) {
    let mut errors = Vec::new();
    let mut sources: Vec<Box<dyn GpuSource>> = Vec::new();
    let nvml = match nvml::Nvidia::new() {
        Ok(nvml) => Some(nvml),
        Err(error) => {
            errors.push(format!("NVML: {error}"));
            None
        }
    };
    let nvidia_present = nvml.as_ref().is_some_and(|n| n.device_count() > 0);
    if let Some(nvml) = nvml {
        sources.push(Box::new(nvml));
    }
    #[cfg(windows)]
    match win::WindowsGpus::new(nvidia_present) {
        Ok(gpus) => sources.push(Box::new(gpus)),
        Err(error) => errors.push(format!("performance counters: {error}")),
    }
    #[cfg(target_os = "linux")]
    sources.push(Box::new(amd::AmdGpus::new()));

    let mut system = sysinfo::System::new().ok();
    let mut model_cache: Option<(u32, ServedModel)> = None;
    loop {
        let target = target.lock().map(|t| t.clone()).unwrap_or_default();
        let gpus = sources
            .iter_mut()
            .flat_map(|source| source.sample(target.pid))
            .collect();

        let mut host = HostSample::default();
        let mut process = None;
        if let Some(system) = system.as_mut() {
            system.refresh_memory();
            host.total = system.total_memory();
            host.available = system.available_memory();
            host.cpus = std::thread::available_parallelism().map_or(1, |n| n.get());
            if let Some(pid) = target.pid {
                let pid_ = sysinfo::Pid::from_u32(pid);
                system.refresh_processes_specifics(
                    sysinfo::ProcessesToUpdate::Some(&[pid_]),
                    true,
                    sysinfo::ProcessRefreshKind::nothing()
                        .with_memory()
                        .with_cpu(),
                );
                process = system.process(pid_).map(|p| ProcessSample {
                    rss: p.memory(),
                    cpu: p.cpu_usage(),
                });
            }
        }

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
            gpus,
            gpu_errors: errors.clone(),
            nvidia_present,
            process,
            host,
            endpoint,
        };
        if sender.send_blocking(snapshot).is_err() {
            return;
        }
        std::thread::sleep(Duration::from_secs(1));
    }
}
