//! What a HIP device reports about itself.

use core::ffi::{c_char, c_int};

use crate::backend::{HipDevice, HipError, check};
use crate::sys;

/// Whether the HIP runtime can be loaded and initialized on this host.
///
/// `false` is the ordinary answer on a machine with no AMD driver, and is
/// what a test reports a skip on.
pub fn runtime_available() -> bool {
    sys::hip().is_ok()
}

/// [`runtime_available`] under the CUDA crate's name, for the tests that
/// are compiled against either backend.
#[doc(hidden)]
pub fn driver_available() -> bool {
    runtime_available()
}

/// Why the runtime is not available, if it is not.
pub fn runtime_unavailable_reason() -> Option<&'static str> {
    sys::hip().err()
}

/// The figures the runtime reports for one device, as it reports them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceInfo {
    pub ordinal: usize,
    /// Product name.
    pub name: String,
    /// The architecture kernels are compiled for, e.g. `gfx1201`.
    pub arch: String,
    /// Total device memory in bytes.
    pub total_memory: u64,
    /// The runtime's "multiprocessor" count: compute units, or — in the
    /// workgroup-processor mode RDNA cards run in by default — workgroup
    /// processors, each of which is two compute units.
    pub compute_units: u32,
    /// Lanes of a wavefront.
    pub warp_size: u32,
    pub max_threads_per_block: u32,
    /// Most shared memory one block may use, in bytes.
    pub max_shared_memory_per_block: u32,
    /// Last-level cache in bytes; zero where the runtime reports none.
    pub l2_cache_bytes: u64,
    /// The runtime's memory clock figure, in kHz.
    ///
    /// Kept for the record and deliberately not turned into a bandwidth: on
    /// the Radeon RX 9070 it reads 1259 MHz beside a 256-bit bus, which by
    /// the arithmetic that is right for an NVIDIA card's figure comes to
    /// 81 GB/s for a card whose 20 Gbit/s GDDR6 pins move 640. What a card
    /// streams is measured (`hip_probe`), not derived from this.
    pub memory_clock_khz: u32,
    /// Memory bus width in bits.
    pub memory_bus_width_bits: u32,
    /// Whether the device is an APU's integrated GPU.
    pub integrated: bool,
}

/// A fixed `char` array as text, up to its NUL.
fn text(field: &[c_char]) -> String {
    let bytes: Vec<u8> = field
        .iter()
        .take_while(|&&c| c != 0)
        .map(|&c| c as u8)
        .collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

fn unsigned(value: c_int) -> u32 {
    u32::try_from(value).unwrap_or(0)
}

fn properties(api: &sys::Hip, ordinal: c_int) -> Result<sys::DeviceProperties, HipError> {
    // SAFETY: the struct is plain integers, arrays and two pointers the
    // runtime fills; all-zero is a valid value of every field.
    let mut properties: sys::DeviceProperties = unsafe { core::mem::zeroed() };
    // SAFETY: the out-pointer is to a struct of the layout this symbol
    // fills; an ordinal the runtime does not have is an error it returns.
    let status = unsafe { (api.hipGetDevicePropertiesR0600)(&mut properties, ordinal) };
    check("hipGetDeviceProperties", status)?;
    Ok(properties)
}

impl DeviceInfo {
    /// [`Self::probe`] under the CUDA crate's name and signature, for the
    /// tests that are compiled against either backend.
    #[doc(hidden)]
    pub fn from_context(_ordinal: usize, device: &HipDevice) -> Result<Self, HipError> {
        Self::probe(device)
    }

    /// Whether the device meets the engine's minimum. Every device this
    /// backend opens does; the CUDA crate's gate is about a compute
    /// capability that has no counterpart here.
    #[doc(hidden)]
    pub fn is_supported(&self) -> bool {
        true
    }

    /// What a preflight says of a fleet of this device beside its name. No
    /// bandwidth: the runtime's memory clock is not one (see
    /// [`Self::memory_clock_khz`]), and a measured figure is `hip_probe`'s
    /// to give.
    pub fn fleet_summary(&self) -> String {
        format!(
            "{}, {:.1} GiB, {}-lane waves each",
            self.arch,
            self.total_memory as f64 / (1u64 << 30) as f64,
            self.warp_size
        )
    }

    /// Read the properties of an opened device.
    pub fn probe(device: &HipDevice) -> Result<Self, HipError> {
        let properties = properties(device.api(), device.raw_ordinal())?;
        Ok(Self {
            ordinal: device.ordinal(),
            name: text(&properties.name),
            arch: text(&properties.gcn_arch_name),
            total_memory: properties.total_global_mem as u64,
            compute_units: unsigned(properties.multi_processor_count),
            warp_size: unsigned(properties.warp_size),
            max_threads_per_block: unsigned(properties.max_threads_per_block),
            max_shared_memory_per_block: u32::try_from(properties.shared_mem_per_block)
                .unwrap_or(u32::MAX),
            l2_cache_bytes: u64::from(unsigned(properties.l2_cache_size)),
            memory_clock_khz: unsigned(properties.memory_clock_rate),
            memory_bus_width_bits: unsigned(properties.memory_bus_width),
            integrated: properties.integrated != 0,
        })
    }
}

/// Lanes of a wavefront the kernels are written for.
pub const WAVE_LANES: u32 = 32;

/// Reasons a set of devices is unsuitable for the kernels this crate holds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GateFailure {
    /// The runtime exposes no device.
    NoDevices,
    /// A device's wavefront is not the width the kernels reduce across.
    Wavefront { ordinal: usize, lanes: u32 },
    /// Devices differ in architecture. Kernels are compiled for one, and the
    /// wave matrix multiply's operand layout was measured on one.
    Heterogeneous { found: Vec<String> },
}

impl core::fmt::Display for GateFailure {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::NoDevices => write!(f, "no HIP devices visible"),
            Self::Wavefront { ordinal, lanes } => write!(
                f,
                "device {ordinal} has {lanes}-lane wavefronts; the kernels are written for {WAVE_LANES}"
            ),
            Self::Heterogeneous { found } => {
                write!(
                    f,
                    "mixed architectures across devices: {}",
                    found.join(", ")
                )
            }
        }
    }
}

impl core::error::Error for GateFailure {}

/// Check that a device set is one the kernels this crate holds can run on.
pub fn check_gate(devices: &[DeviceInfo]) -> Result<(), GateFailure> {
    if devices.is_empty() {
        return Err(GateFailure::NoDevices);
    }
    for d in devices {
        if d.warp_size != WAVE_LANES {
            return Err(GateFailure::Wavefront {
                ordinal: d.ordinal,
                lanes: d.warp_size,
            });
        }
    }
    let mut found: Vec<String> = devices.iter().map(|d| d.arch.clone()).collect();
    found.sort();
    found.dedup();
    if found.len() > 1 {
        return Err(GateFailure::Heterogeneous { found });
    }
    Ok(())
}

/// Every device the runtime exposes, in ordinal order.
pub fn probe_all() -> Result<Vec<DeviceInfo>, HipError> {
    use llmcuda_backend::Backend;

    (0..crate::Hip::device_count()?)
        .map(|ordinal| {
            let device = crate::Hip::open(ordinal)?;
            DeviceInfo::probe(&device)
        })
        .collect()
}

/// A device's PCI address (domain, bus, device), and on Windows its
/// adapter's LUID.
pub type Address = ([u32; 3], Option<u64>);

/// Where every device the runtime exposes is, in ordinal order.
pub fn addresses() -> Result<Vec<Address>, HipError> {
    use llmcuda_backend::Backend;

    let count = crate::Hip::device_count()?;
    let api = crate::backend::runtime()?;
    (0..count)
        .map(|ordinal| {
            let p = properties(api, ordinal as c_int)?;
            let pci = [p.pci_domain_id, p.pci_bus_id, p.pci_device_id].map(|part| part as u32);
            let luid = u64::from_le_bytes(p.luid.map(|byte| byte as u8));
            Ok((pci, cfg!(windows).then_some(luid)))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_device_has_an_address_of_its_own() {
        let Ok(mut addresses) = addresses() else {
            println!("SKIPPED: no HIP device in this environment");
            return;
        };
        let count = addresses.len();
        assert!(addresses.iter().all(|(_, luid)| *luid != Some(0)));
        addresses.sort();
        addresses.dedup();
        assert_eq!(addresses.len(), count);
    }

    #[test]
    fn a_name_field_ends_at_its_nul() {
        let mut field = [0 as c_char; 16];
        for (slot, byte) in field.iter_mut().zip(b"gfx1201") {
            *slot = *byte as c_char;
        }
        field[10] = b'x' as c_char;
        assert_eq!(text(&field), "gfx1201");
        assert_eq!(text(&[0 as c_char; 4]), "");
    }

    fn device(ordinal: usize, arch: &str, lanes: u32) -> DeviceInfo {
        DeviceInfo {
            ordinal,
            name: "a card".into(),
            arch: arch.into(),
            total_memory: 17_095_983_104,
            compute_units: 28,
            warp_size: lanes,
            max_threads_per_block: 1024,
            max_shared_memory_per_block: 65_536,
            l2_cache_bytes: 8 << 20,
            memory_clock_khz: 1_259_000,
            memory_bus_width_bits: 256,
            integrated: false,
        }
    }

    #[test]
    fn the_gate_takes_one_architecture_of_32_lane_waves() {
        assert_eq!(check_gate(&[]), Err(GateFailure::NoDevices));
        assert_eq!(check_gate(&[device(0, "gfx1201", 32)]), Ok(()));
        assert_eq!(
            check_gate(&[device(0, "gfx1201", 32), device(1, "gfx1201", 64)]),
            Err(GateFailure::Wavefront {
                ordinal: 1,
                lanes: 64
            })
        );
        assert_eq!(
            check_gate(&[device(0, "gfx1201", 32), device(1, "gfx1100", 32)]),
            Err(GateFailure::Heterogeneous {
                found: vec!["gfx1100".into(), "gfx1201".into()]
            })
        );
    }

    #[test]
    fn the_summary_names_no_bandwidth() {
        let line = device(0, "gfx1201", 32).fleet_summary();
        assert_eq!(line, "gfx1201, 15.9 GiB, 32-lane waves each");
    }

    #[test]
    fn a_negative_count_is_not_a_large_one() {
        assert_eq!(unsigned(-1), 0);
        assert_eq!(unsigned(28), 28);
    }
}
