//! Any GPU on Windows, from the performance counters Task Manager reads.
//!
//! DXGI names the adapters and gives their dedicated memory; PDH gives
//! per-engine utilisation, per-adapter memory in use and per-process memory,
//! all keyed by the adapter's LUID. Utilisation is what Task Manager shows:
//! the busiest engine type, each type summed over its engines and the
//! processes using them.

use super::{Address, GpuSample, GpuSource, listed};
use std::collections::HashMap;
use windows::Win32::Foundation::LUID;
use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIFactory1};
use windows::Win32::System::Performance::{
    PDH_FMT_COUNTERVALUE_ITEM_W, PDH_FMT_DOUBLE, PDH_HCOUNTER, PDH_HQUERY, PDH_MORE_DATA,
    PdhAddEnglishCounterW, PdhCloseQuery, PdhCollectQueryData, PdhGetFormattedCounterArrayW,
    PdhOpenQueryW,
};
use windows::core::{HSTRING, PCWSTR};

/// `DXGI_ADAPTER_FLAG_SOFTWARE`.
const SOFTWARE_ADAPTER: u32 = 2;
const VENDOR_AMD: u32 = 0x1002;
const VENDOR_NVIDIA: u32 = 0x10de;
const VENDOR_MICROSOFT: u32 = 0x1414;

struct Adapter {
    name: String,
    /// `luid_0x........_0x........`, lower case, as PDH instance names spell it.
    luid: String,
    dedicated: u64,
}

struct Query {
    query: PDH_HQUERY,
    engine: PDH_HCOUNTER,
    adapter_memory: PDH_HCOUNTER,
    process_memory: PDH_HCOUNTER,
}

// The handles belong to no thread, and only one uses them at a time: every
// use is behind the `&mut` of a sample.
unsafe impl Send for Query {}

impl Drop for Query {
    fn drop(&mut self) {
        unsafe {
            PdhCloseQuery(self.query);
        }
    }
}

pub struct WindowsGpus {
    adapters: Vec<Adapter>,
    query: Query,
}

impl WindowsGpus {
    /// `skip_nvidia` when NVML already reports the NVIDIA adapters;
    /// `only_amd` as in [`super::Only`].
    pub fn new(skip_nvidia: bool, only_amd: Option<&[Address]>) -> Result<Self, String> {
        let adapters = adapters(skip_nvidia, only_amd)?;
        let query = Query::open()?;
        // Rate counters need two collections before the first value.
        unsafe {
            PdhCollectQueryData(query.query);
        }
        Ok(Self { adapters, query })
    }
}

fn adapters(skip_nvidia: bool, only_amd: Option<&[Address]>) -> Result<Vec<Adapter>, String> {
    let factory: IDXGIFactory1 =
        unsafe { CreateDXGIFactory1() }.map_err(|error| format!("DXGI: {error}"))?;
    let mut out = Vec::new();
    for index in 0.. {
        let Ok(adapter) = (unsafe { factory.EnumAdapters1(index) }) else {
            break;
        };
        let Ok(desc) = (unsafe { adapter.GetDesc1() }) else {
            continue;
        };
        if desc.Flags & SOFTWARE_ADAPTER != 0
            || desc.VendorId == VENDOR_MICROSOFT
            || (skip_nvidia && desc.VendorId == VENDOR_NVIDIA)
            || (desc.VendorId == VENDOR_AMD
                && !listed(only_amd, |card| card.luid == Some(luid(desc.AdapterLuid))))
        {
            continue;
        }
        let len = desc
            .Description
            .iter()
            .position(|&c| c == 0)
            .unwrap_or(desc.Description.len());
        tracing::debug!(
            "DXGI adapter {index}: {} vendor {:04x} device {:04x} luid {:08x}:{:08x} dedicated {} flags {}",
            String::from_utf16_lossy(&desc.Description[..len]),
            desc.VendorId,
            desc.DeviceId,
            desc.AdapterLuid.HighPart as u32,
            desc.AdapterLuid.LowPart,
            desc.DedicatedVideoMemory,
            desc.Flags
        );
        out.push(Adapter {
            name: String::from_utf16_lossy(&desc.Description[..len]),
            luid: format!(
                "luid_0x{:08x}_0x{:08x}",
                desc.AdapterLuid.HighPart as u32, desc.AdapterLuid.LowPart
            ),
            dedicated: desc.DedicatedVideoMemory as u64,
        });
    }
    Ok(out)
}

fn luid(luid: LUID) -> u64 {
    u64::from(luid.HighPart as u32) << 32 | u64::from(luid.LowPart)
}

impl Query {
    fn open() -> Result<Self, String> {
        let mut query = PDH_HQUERY::default();
        let status = unsafe { PdhOpenQueryW(PCWSTR::null(), 0, &mut query) };
        if status != 0 {
            return Err(format!("PdhOpenQuery failed (0x{status:08x})"));
        }
        let add = |path: &str| -> Result<PDH_HCOUNTER, String> {
            let mut counter = PDH_HCOUNTER::default();
            let status =
                unsafe { PdhAddEnglishCounterW(query, &HSTRING::from(path), 0, &mut counter) };
            if status != 0 {
                return Err(format!(
                    "{path}: PdhAddEnglishCounter failed (0x{status:08x})"
                ));
            }
            Ok(counter)
        };
        let made = (|| {
            Ok::<_, String>(Self {
                query,
                engine: add(r"\GPU Engine(*)\Utilization Percentage")?,
                adapter_memory: add(r"\GPU Adapter Memory(*)\Dedicated Usage")?,
                process_memory: add(r"\GPU Process Memory(*)\Dedicated Usage")?,
            })
        })();
        if made.is_err() {
            unsafe {
                PdhCloseQuery(query);
            }
        }
        made
    }
}

/// Every instance of a wildcard counter, as (lower-cased name, value).
fn read(counter: PDH_HCOUNTER) -> Vec<(String, f64)> {
    let mut size = 0u32;
    let mut count = 0u32;
    let status = unsafe {
        PdhGetFormattedCounterArrayW(counter, PDH_FMT_DOUBLE, &mut size, &mut count, None)
    };
    if status != PDH_MORE_DATA || size == 0 {
        return Vec::new();
    }
    // Items hold pointers and doubles: allocate in 8-byte units.
    let mut buffer = vec![0u64; (size as usize).div_ceil(8)];
    let items = buffer.as_mut_ptr().cast::<PDH_FMT_COUNTERVALUE_ITEM_W>();
    let status = unsafe {
        PdhGetFormattedCounterArrayW(counter, PDH_FMT_DOUBLE, &mut size, &mut count, Some(items))
    };
    if status != 0 {
        return Vec::new();
    }
    let items = unsafe { std::slice::from_raw_parts(items, count as usize) };
    items
        .iter()
        // PDH_CSTATUS_VALID_DATA (0) and PDH_CSTATUS_NEW_DATA (1).
        .filter(|item| item.FmtValue.CStatus <= 1)
        .map(|item| {
            let name = unsafe { item.szName.to_string() }.unwrap_or_default();
            (name.to_ascii_lowercase(), unsafe {
                item.FmtValue.Anonymous.doubleValue
            })
        })
        .collect()
}

/// The `luid_0x…_0x…` part of an instance name.
fn luid_of(instance: &str) -> Option<&str> {
    let start = instance.find("luid_0x")?;
    instance.get(start..start + "luid_0x00000000_0x00000000".len())
}

/// The process id an instance name starts with.
fn pid_of(instance: &str) -> Option<u32> {
    instance
        .strip_prefix("pid_")?
        .split('_')
        .next()?
        .parse()
        .ok()
}

/// Task Manager's utilisation per adapter: per engine type, the sum over
/// every engine instance of that type; per adapter, the busiest type.
fn utilisation(engines: &[(String, f64)]) -> HashMap<String, f64> {
    let mut per_type: HashMap<(String, String), f64> = HashMap::new();
    for (instance, value) in engines {
        let (Some(luid), Some(kind)) = (luid_of(instance), instance.split("engtype_").nth(1))
        else {
            continue;
        };
        *per_type
            .entry((luid.to_owned(), kind.to_owned()))
            .or_default() += value;
    }
    let mut per_adapter: HashMap<String, f64> = HashMap::new();
    for ((luid, _), value) in per_type {
        let busiest = per_adapter.entry(luid).or_default();
        *busiest = busiest.max(value.min(100.0));
    }
    per_adapter
}

impl GpuSource for WindowsGpus {
    fn sample(&mut self, engine_pid: Option<u32>) -> Vec<GpuSample> {
        unsafe {
            PdhCollectQueryData(self.query.query);
        }
        let util = utilisation(&read(self.query.engine));
        let mut adapter_memory: HashMap<String, f64> = HashMap::new();
        for (instance, value) in read(self.query.adapter_memory) {
            if let Some(luid) = luid_of(&instance) {
                *adapter_memory.entry(luid.to_owned()).or_default() += value;
            }
        }
        let mut engine_memory: HashMap<String, f64> = HashMap::new();
        if let Some(pid) = engine_pid {
            for (instance, value) in read(self.query.process_memory) {
                if pid_of(&instance) == Some(pid)
                    && let Some(luid) = luid_of(&instance)
                {
                    *engine_memory.entry(luid.to_owned()).or_default() += value;
                }
            }
        }
        // A card can be enumerated under more than one LUID (an RX 9070
        // shows two, identical but for the LUID); the counters report memory
        // only for the one in use. Two physical cards of the same model
        // each have their own, so this keeps both.
        let counted = |adapter: &&Adapter| {
            adapter_memory.is_empty() || adapter_memory.contains_key(&adapter.luid)
        };
        self.adapters
            .iter()
            .filter(counted)
            .map(|adapter| GpuSample {
                name: adapter.name.clone(),
                source: "Windows counters",
                // An adapter nobody uses has no engine among those listed;
                // with none listed at all the counter was not read.
                util: util
                    .get(&adapter.luid)
                    .map(|&u| u as f32)
                    .or((!util.is_empty()).then_some(0.0)),
                mem_used: adapter_memory.get(&adapter.luid).map(|&b| b as u64),
                mem_total: (adapter.dedicated > 0).then_some(adapter.dedicated),
                engine_mem: engine_pid
                    .map(|_| engine_memory.get(&adapter.luid).map_or(0, |&b| b as u64)),
                ..GpuSample::default()
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn instance_names_are_parsed() {
        let name = "pid_1234_luid_0x00000000_0x0000d1f2_phys_0_eng_0_engtype_3d";
        assert_eq!(luid_of(name), Some("luid_0x00000000_0x0000d1f2"));
        assert_eq!(pid_of(name), Some(1234));
        assert_eq!(pid_of("luid_0x00000000_0x0000d1f2_phys_0"), None);
    }

    #[test]
    fn utilisation_is_the_busiest_engine_type() {
        let engines = vec![
            (
                "pid_1_luid_0x00000000_0x00000001_phys_0_eng_0_engtype_3d".to_owned(),
                20.0,
            ),
            (
                "pid_2_luid_0x00000000_0x00000001_phys_0_eng_0_engtype_3d".to_owned(),
                15.0,
            ),
            (
                "pid_2_luid_0x00000000_0x00000001_phys_0_eng_1_engtype_compute_0".to_owned(),
                60.0,
            ),
            (
                "pid_3_luid_0x00000000_0x00000002_phys_0_eng_0_engtype_3d".to_owned(),
                5.0,
            ),
        ];
        let util = utilisation(&engines);
        assert_eq!(util["luid_0x00000000_0x00000001"], 60.0);
        assert_eq!(util["luid_0x00000000_0x00000002"], 5.0);
    }
}
