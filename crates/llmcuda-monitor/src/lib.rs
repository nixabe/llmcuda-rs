//! What the host is doing: its processor, its memory, its GPUs, and one
//! process on it. The server reports this and the GUI shows it.
//!
//! Where the GPU numbers come from, by platform:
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
//! A value nobody reported is `None`, never 0.

#[cfg(target_os = "linux")]
mod amd;
mod nvml;
#[cfg(windows)]
mod win;

use sysinfo::{Pid, ProcessRefreshKind, ProcessesToUpdate, System};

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
    /// Percent of one core, since the sample before; the first of a process
    /// has none to go by.
    pub cpu: Option<f32>,
}

#[derive(Debug, Clone, Default)]
pub struct HostSample {
    pub cpu_name: Option<String>,
    /// Logical ones.
    pub cpus: usize,
    /// Percent of all of them, 0..=100, since the sample before.
    pub cpu: Option<f32>,
    pub memory: Option<MemorySample>,
}

/// In bytes.
#[derive(Debug, Clone, Copy)]
pub struct MemorySample {
    pub total: u64,
    pub available: u64,
    pub swap_total: u64,
    pub swap_used: u64,
}

impl MemorySample {
    pub fn used(&self) -> u64 {
        self.total.saturating_sub(self.available)
    }
}

/// One look at everything.
#[derive(Debug, Clone, Default)]
pub struct Sample {
    pub host: HostSample,
    pub gpus: Vec<GpuSample>,
    pub process: Option<ProcessSample>,
}

/// What does not change while the host runs.
#[derive(Debug, Clone)]
pub struct Os {
    /// With its version, such as `Ubuntu 24.04`.
    pub name: Option<String>,
    pub kernel: Option<String>,
    pub arch: String,
    pub physical_cores: Option<usize>,
}

impl Os {
    pub fn read() -> Self {
        Self {
            name: System::long_os_version().ok(),
            kernel: System::kernel_version().ok(),
            arch: System::cpu_arch(),
            physical_cores: System::physical_core_count().ok(),
        }
    }
}

/// Seconds since the host started.
pub fn uptime() -> Option<u64> {
    System::uptime().ok()
}

/// Where a card is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Address {
    /// Domain, bus, device.
    pub pci: [u32; 3],
    /// Its adapter's on Windows, by which an AMD card is known there.
    pub luid: Option<u64>,
}

/// The cards of a maker to look at, or all of them where that is `None`.
/// Other makers' are always looked at.
#[derive(Debug, Clone, Default)]
pub struct Only {
    pub nvidia: Option<Vec<Address>>,
    pub amd: Option<Vec<Address>>,
}

/// Whether a card that `is` one of `only` is to be looked at.
fn listed(only: Option<&[Address]>, is: impl Fn(&Address) -> bool) -> bool {
    only.is_none_or(|only| only.iter().any(is))
}

trait GpuSource: Send {
    fn sample(&mut self, engine_pid: Option<u32>) -> Vec<GpuSample>;
}

/// Looks at the host when asked. A look blocks: it is not for an async task.
pub struct Sampler {
    sources: Vec<Box<dyn GpuSource>>,
    errors: Vec<String>,
    nvidia_present: bool,
    system: Option<System>,
    /// Whether the processor was looked at before, and which process was:
    /// how busy they are is told by two looks.
    looked: bool,
    process: Option<u32>,
}

impl Default for Sampler {
    fn default() -> Self {
        Self::new()
    }
}

impl Sampler {
    /// Find the GPUs there are. A source that cannot be used is one of
    /// [`Self::errors`].
    pub fn new() -> Self {
        Self::with_only(Only::default())
    }

    /// As [`Self::new`], but only the cards `only` names.
    pub fn with_only(only: Only) -> Self {
        let mut errors = Vec::new();
        let mut sources: Vec<Box<dyn GpuSource>> = Vec::new();
        let nvml = match nvml::Nvidia::new(only.nvidia) {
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
        match win::WindowsGpus::new(nvidia_present, only.amd.as_deref()) {
            Ok(gpus) => sources.push(Box::new(gpus)),
            Err(error) => errors.push(format!("performance counters: {error}")),
        }
        #[cfg(target_os = "linux")]
        sources.push(Box::new(amd::AmdGpus::new(only.amd.as_deref())));
        Self {
            sources,
            errors,
            nvidia_present,
            system: System::new().ok(),
            looked: false,
            process: None,
        }
    }

    /// The sources of GPU numbers this host does not have, each with why.
    pub fn errors(&self) -> &[String] {
        &self.errors
    }

    /// Whether NVIDIA's driver is here and has a card.
    pub fn nvidia_present(&self) -> bool {
        self.nvidia_present
    }

    /// Look at the host now, and at the process `pid`.
    pub fn sample(&mut self, pid: Option<u32>) -> Sample {
        let gpus = self
            .sources
            .iter_mut()
            .flat_map(|source| source.sample(pid))
            .collect();
        let mut host = HostSample {
            cpus: std::thread::available_parallelism().map_or(1, |n| n.get()),
            ..HostSample::default()
        };
        let mut process = None;
        if let Some(system) = self.system.as_mut() {
            system.refresh_memory();
            system.refresh_cpu_usage();
            let cpus = system.cpus();
            if !cpus.is_empty() {
                host.cpus = cpus.len();
                host.cpu = self.looked.then(|| system.global_cpu_usage());
            }
            let brand = cpus.first().map(|cpu| cpu.brand().trim().to_owned());
            host.cpu_name = brand.filter(|name| !name.is_empty());
            host.memory = (system.total_memory() > 0).then(|| MemorySample {
                total: system.total_memory(),
                available: system.available_memory(),
                swap_total: system.total_swap(),
                swap_used: system.used_swap(),
            });
            self.looked = true;
            if let Some(pid) = pid {
                let id = Pid::from_u32(pid);
                system.refresh_processes_specifics(
                    ProcessesToUpdate::Some(&[id]),
                    true,
                    ProcessRefreshKind::nothing().with_memory().with_cpu(),
                );
                let before = self.process == Some(pid);
                process = system.process(id).map(|process| ProcessSample {
                    rss: process.memory(),
                    cpu: before.then(|| process.cpu_usage()),
                });
            }
            self.process = pid.filter(|_| process.is_some());
        }
        Sample {
            host,
            gpus,
            process,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn how_busy_something_is_takes_two_looks() {
        let mut sampler = Sampler::new();
        let this = Some(std::process::id());
        let first = sampler.sample(this);
        assert!(first.host.cpu.is_none());
        assert!(first.process.expect("this process").cpu.is_none());
        std::thread::sleep(std::time::Duration::from_millis(250));
        let second = sampler.sample(this);
        let busy = second.host.cpu.expect("a second look");
        assert!((0.0..=100.0).contains(&busy), "{busy}");
        assert!(second.host.cpus > 0);
        let memory = second.host.memory.expect("memory");
        assert!(memory.used() > 0 && memory.used() < memory.total);
        let process = second.process.expect("this process");
        assert!(process.rss > 0 && process.rss < memory.total);
        assert!(process.cpu.is_some());
        // Another process, or none, begins again.
        assert!(sampler.sample(None).process.is_none());
        let again = sampler.sample(this).process.expect("this process");
        assert!(again.cpu.is_none());
    }
}
