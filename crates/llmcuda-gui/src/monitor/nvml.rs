//! NVIDIA GPUs through NVML, loaded from the driver at run time.

use super::{GpuSample, GpuSource};
use nvml_wrapper::Nvml;
use nvml_wrapper::enum_wrappers::device::{Clock, TemperatureSensor};
use nvml_wrapper::enums::device::UsedGpuMemory;

pub struct Nvidia {
    nvml: Nvml,
}

impl Nvidia {
    pub fn new() -> Result<Self, String> {
        Nvml::init()
            .map(|nvml| Self { nvml })
            .map_err(|error| error.to_string())
    }

    pub fn device_count(&self) -> u32 {
        self.nvml.device_count().unwrap_or(0)
    }
}

impl GpuSource for Nvidia {
    fn sample(&mut self, engine_pid: Option<u32>) -> Vec<GpuSample> {
        (0..self.device_count())
            .filter_map(|index| {
                let device = self.nvml.device_by_index(index).ok()?;
                let memory = device.memory_info().ok();
                let engine_mem = engine_pid.and_then(|pid| {
                    device
                        .running_compute_processes()
                        .ok()?
                        .into_iter()
                        .find(|process| process.pid == pid)
                        .and_then(|process| match process.used_gpu_memory {
                            UsedGpuMemory::Used(bytes) => Some(bytes),
                            UsedGpuMemory::Unavailable => None,
                        })
                });
                Some(GpuSample {
                    name: device
                        .name()
                        .unwrap_or_else(|_| format!("NVIDIA GPU {index}")),
                    source: "NVML",
                    util: device.utilization_rates().ok().map(|u| u.gpu as f32),
                    mem_used: memory.as_ref().map(|m| m.used),
                    mem_total: memory.as_ref().map(|m| m.total),
                    temp_c: device.temperature(TemperatureSensor::Gpu).ok(),
                    power_w: device.power_usage().ok().map(|mw| mw as f32 / 1000.0),
                    power_limit_w: device
                        .enforced_power_limit()
                        .ok()
                        .map(|mw| mw as f32 / 1000.0),
                    sm_clock_mhz: device.clock_info(Clock::SM).ok(),
                    mem_clock_mhz: device.clock_info(Clock::Memory).ok(),
                    fan_pct: device.fan_speed(0).ok(),
                    engine_mem,
                })
            })
            .collect()
    }
}
