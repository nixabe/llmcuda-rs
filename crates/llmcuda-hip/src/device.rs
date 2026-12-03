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

    /// Read the properties of an opened device.
    pub fn probe(device: &HipDevice) -> Result<Self, HipError> {
        // SAFETY: the struct is plain integers, arrays and two pointers the
        // runtime fills; all-zero is a valid value of every field.
        let mut properties: sys::DeviceProperties = unsafe { core::mem::zeroed() };
        // SAFETY: the out-pointer is to a struct of the layout this symbol
        // fills, and the ordinal was checked when the device was opened.
        let status = unsafe {
            (device.api().hipGetDevicePropertiesR0600)(&mut properties, device.raw_ordinal())
        };
        check("hipGetDeviceProperties", status)?;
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

#[cfg(test)]
mod tests {
    use super::*;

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

    #[test]
    fn a_negative_count_is_not_a_large_one() {
        assert_eq!(unsigned(-1), 0);
        assert_eq!(unsigned(28), 28);
    }
}
