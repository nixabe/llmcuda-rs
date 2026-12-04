//! AMD GPUs on Linux, from amdgpu's sysfs files.

use super::{GpuSample, GpuSource};
use std::fs;
use std::path::{Path, PathBuf};

const VENDOR_AMD: &str = "0x1002";

pub struct AmdGpus {
    devices: Vec<PathBuf>,
}

impl AmdGpus {
    pub fn new() -> Self {
        let mut devices: Vec<PathBuf> = fs::read_dir("/sys/class/drm")
            .into_iter()
            .flatten()
            .flatten()
            .filter(|entry| {
                let name = entry.file_name();
                let name = name.to_string_lossy();
                // `card0`, not `card0-DP-1`.
                name.strip_prefix("card")
                    .is_some_and(|n| !n.is_empty() && n.chars().all(|c| c.is_ascii_digit()))
            })
            .map(|entry| entry.path().join("device"))
            .filter(|device| read(device, "vendor").as_deref() == Some(VENDOR_AMD))
            .filter(|device| device.join("gpu_busy_percent").exists())
            .collect();
        devices.sort();
        Self { devices }
    }
}

fn read(dir: &Path, file: &str) -> Option<String> {
    fs::read_to_string(dir.join(file))
        .ok()
        .map(|text| text.trim().to_owned())
}

fn number(dir: &Path, file: &str) -> Option<u64> {
    read(dir, file)?.parse().ok()
}

/// The device's hwmon directory, where temperature and power live.
fn hwmon(device: &Path) -> Option<PathBuf> {
    fs::read_dir(device.join("hwmon"))
        .ok()?
        .flatten()
        .map(|entry| entry.path())
        .next()
}

impl GpuSource for AmdGpus {
    fn sample(&mut self, _engine_pid: Option<u32>) -> Vec<GpuSample> {
        self.devices
            .iter()
            .enumerate()
            .map(|(index, device)| {
                let hwmon = hwmon(device);
                let power = hwmon.as_ref().and_then(|h| {
                    number(h, "power1_average").or_else(|| number(h, "power1_input"))
                });
                GpuSample {
                    name: read(device, "product_name")
                        .filter(|name| !name.is_empty())
                        .unwrap_or_else(|| format!("AMD GPU {index}")),
                    source: "amdgpu sysfs",
                    util: number(device, "gpu_busy_percent").map(|u| u as f32),
                    mem_used: number(device, "mem_info_vram_used"),
                    mem_total: number(device, "mem_info_vram_total"),
                    temp_c: hwmon
                        .as_ref()
                        .and_then(|h| number(h, "temp1_input"))
                        .map(|milli| (milli / 1000) as u32),
                    power_w: power.map(|micro| micro as f32 / 1e6),
                    power_limit_w: hwmon
                        .as_ref()
                        .and_then(|h| number(h, "power1_cap"))
                        .map(|micro| micro as f32 / 1e6),
                    ..GpuSample::default()
                }
            })
            .collect()
    }
}
