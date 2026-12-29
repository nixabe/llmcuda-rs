//! AMD GPUs on Linux, from amdgpu's sysfs files.

use super::{Address, GpuSample, GpuSource, listed};
use std::fs;
use std::path::{Path, PathBuf};

const VENDOR_AMD: &str = "0x1002";

pub struct AmdGpus {
    devices: Vec<PathBuf>,
}

impl AmdGpus {
    /// `only` as in [`super::Only`].
    pub fn new(only: Option<&[Address]>) -> Self {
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
            .filter(|device| listed(only, |card| Some(card.pci) == pci(device)))
            .collect();
        devices.sort();
        Self { devices }
    }
}

/// Where a device is on the bus: `device` links to a directory of that name.
fn pci(device: &Path) -> Option<[u32; 3]> {
    let target = fs::canonicalize(device).ok()?;
    parse_pci(target.file_name()?.to_str()?)
}

/// `0000:2f:00.0`, in hexadecimal: domain, bus, device and function.
fn parse_pci(name: &str) -> Option<[u32; 3]> {
    let (place, _function) = name.split_once('.')?;
    let mut parts = place.split(':').map(|part| u32::from_str_radix(part, 16));
    let address = [
        parts.next()?.ok()?,
        parts.next()?.ok()?,
        parts.next()?.ok()?,
    ];
    parts.next().is_none().then_some(address)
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_bus_directory_is_an_address() {
        assert_eq!(parse_pci("0000:2f:00.0"), Some([0, 0x2f, 0]));
        assert_eq!(parse_pci("10000:e1:1f.7"), Some([0x10000, 0xe1, 0x1f]));
        for other in [
            "card0",
            "2f:00.0",
            "0000:2f:00",
            "0000:2f:00:1.0",
            "x:2f:00.0",
        ] {
            assert_eq!(parse_pci(other), None, "{other}");
        }
    }
}
