//! The device backends this build holds, and what each sees on the host.
//!
//! A backend is compiled in by a feature of this crate — `cuda`, `hip` — and
//! the features are independent, so a build may hold either, both, or
//! neither. Everything here is written against `llmcuda-backend`'s contract
//! rather than against a backend: one generic function asks each backend the
//! same questions, and the only per-backend code is the list of which ones
//! exist.
//!
//! [`cards`] is the same question as a server asks it: the devices of one
//! backend, refused where the engine's kernels would not run on them.

use llmcuda_backend::{Backend, DeviceDescription, Gemm, GraphCapture};

#[cfg(feature = "device")]
use llmcuda_model::DeviceBackend;

#[cfg(feature = "device")]
use crate::serving::worker::DeviceId;

/// The backends of this build, in the order one is picked in.
#[cfg(feature = "device")]
const BUILT: &[DeviceBackend] = &[
    #[cfg(feature = "cuda")]
    DeviceBackend::Cuda,
    #[cfg(feature = "hip")]
    DeviceBackend::Hip,
];

/// The backend to serve on where none is asked for: the first of this build
/// whose driver is on the host, or the first of this build if none is.
#[cfg(feature = "device")]
pub fn preferred() -> DeviceBackend {
    *BUILT
        .iter()
        .find(|&&backend| driver_available(backend))
        .unwrap_or(&BUILT[0])
}

/// Whether `backend` is in this build and its driver on this host.
#[cfg(feature = "device")]
pub fn driver_available(backend: DeviceBackend) -> bool {
    match backend {
        #[cfg(feature = "cuda")]
        DeviceBackend::Cuda => llmcuda_cuda::device::driver_available(),
        #[cfg(feature = "hip")]
        DeviceBackend::Hip => llmcuda_hip::runtime_available(),
        #[allow(unreachable_patterns)]
        _ => false,
    }
}

/// One device a worker can have.
#[cfg(feature = "device")]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Card {
    pub id: DeviceId,
    /// Product name.
    pub name: String,
    /// Bytes.
    pub total_memory: u64,
    /// What a preflight says of it beside its name.
    pub summary: String,
}

/// Every device of `backend`, or why the engine cannot serve on them.
#[cfg(feature = "device")]
pub fn cards(backend: DeviceBackend) -> Result<Vec<Card>, String> {
    /// The two crates' `DeviceInfo` have these under the same names.
    macro_rules! cards {
        ($backend:ident) => {{
            let devices = $backend::device::probe_all().map_err(|e| format!("{e:?}"))?;
            $backend::check_gate(&devices).map_err(|e| e.to_string())?;
            let card = |d: &$backend::DeviceInfo| Card {
                id: DeviceId {
                    backend,
                    ordinal: d.ordinal,
                },
                name: d.name.clone(),
                total_memory: d.total_memory,
                summary: d.fleet_summary(),
            };
            Ok(devices.iter().map(card).collect())
        }};
    }
    match backend {
        #[cfg(feature = "cuda")]
        DeviceBackend::Cuda => cards!(llmcuda_cuda),
        #[cfg(feature = "hip")]
        DeviceBackend::Hip => cards!(llmcuda_hip),
        #[allow(unreachable_patterns)]
        _ => Err(format!("this build does not have {backend}")),
    }
}

/// What one compiled-in backend offers on this host.
#[derive(Debug, Clone, PartialEq)]
pub struct BackendReport {
    /// The backend's own name ([`Backend::NAME`]).
    pub name: &'static str,
    /// Whether its driver could be reached. `false` is an ordinary answer
    /// on a host without that vendor's driver, and is not an error.
    pub available: bool,
    /// Every device it exposes, in ordinal order. Empty if the driver is
    /// not available or [`Self::error`] is set.
    pub devices: Vec<DeviceDescription>,
    /// Why the devices could not be listed, if the driver was reached and
    /// then refused.
    pub error: Option<String>,
    /// Whether the backend implements [`GraphCapture`].
    pub graph_capture: bool,
    /// Whether the backend implements [`Gemm`].
    pub library_gemm: bool,
}

/// Ask a backend what it sees, through the contract alone.
// Like the two helpers below it, uncalled in a build whose features give it
// no backend to be called for.
#[allow(dead_code)]
fn report<B: Backend>() -> BackendReport {
    let mut report = BackendReport {
        name: B::NAME,
        available: B::available(),
        devices: Vec::new(),
        error: None,
        graph_capture: false,
        library_gemm: false,
    };
    if report.available {
        let devices = (|| {
            (0..B::device_count()?)
                .map(|ordinal| B::describe(&B::open(ordinal)?))
                .collect::<Result<Vec<_>, B::Error>>()
        })();
        match devices {
            Ok(devices) => report.devices = devices,
            Err(e) => report.error = Some(e.to_string()),
        }
    }
    report
}

// The two optional capabilities are missing `impl`s where a backend lacks
// them, and a missing `impl` cannot be asked about at run time. These record
// one instead, and compile only for a backend that has it — so a report
// cannot claim a capability the type system does not back.

#[allow(dead_code)]
fn with_graph_capture<B: GraphCapture>(mut report: BackendReport) -> BackendReport {
    debug_assert_eq!(report.name, B::NAME);
    report.graph_capture = true;
    report
}

#[allow(dead_code)]
fn with_library_gemm<B: Gemm>(mut report: BackendReport) -> BackendReport {
    debug_assert_eq!(report.name, B::NAME);
    report.library_gemm = true;
    report
}

/// The names of the backends compiled into this build, in a fixed order.
pub fn compiled() -> &'static [&'static str] {
    &[
        #[cfg(feature = "cuda")]
        <llmcuda_cuda::Cuda as Backend>::NAME,
        #[cfg(feature = "hip")]
        <llmcuda_hip::Hip as Backend>::NAME,
    ]
}

/// One report for each compiled-in backend, in [`compiled`]'s order.
///
/// Opens every device of every reachable backend to describe it, so this is
/// a startup and diagnostic call, not something for a serving path.
pub fn probe() -> Vec<BackendReport> {
    #[allow(unused_mut)]
    let mut reports = Vec::new();
    #[cfg(feature = "cuda")]
    {
        use llmcuda_cuda::Cuda;
        reports.push(with_library_gemm::<Cuda>(with_graph_capture::<Cuda>(
            report::<Cuda>(),
        )));
    }
    #[cfg(feature = "hip")]
    {
        use llmcuda_hip::Hip;
        reports.push(with_graph_capture::<Hip>(report::<Hip>()));
    }
    reports
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_compiled_backends_are_the_enabled_features() {
        let mut want: Vec<&str> = Vec::new();
        if cfg!(feature = "cuda") {
            want.push("cuda");
        }
        if cfg!(feature = "hip") {
            want.push("hip");
        }
        assert_eq!(compiled(), want);
    }

    /// Host-checkable on any machine: the shape of the answer. What a
    /// reachable backend reports about real devices is checked where there
    /// are devices, and said to be skipped where there are none.
    #[test]
    fn every_compiled_backend_reports_once_and_consistently() {
        let reports = probe();
        assert_eq!(
            reports.iter().map(|r| r.name).collect::<Vec<_>>(),
            compiled(),
        );
        for r in &reports {
            if !r.available {
                assert!(r.devices.is_empty() && r.error.is_none());
                println!("SKIPPED: no {} driver in this environment", r.name);
                continue;
            }
            if let Some(e) = &r.error {
                panic!("{}: the driver was reached and then refused: {e}", r.name);
            }
            if r.devices.is_empty() {
                println!("SKIPPED: the {} driver sees no device", r.name);
            }
            for (ordinal, d) in r.devices.iter().enumerate() {
                assert_eq!(
                    d.ordinal, ordinal,
                    "{}: devices are in ordinal order",
                    r.name
                );
                assert!(!d.name.is_empty() && !d.arch.is_empty());
                assert!(d.total_memory > 0 && d.compute_units > 0 && d.warp_size > 0);
            }
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_has_both_optional_capabilities() {
        let r = probe()
            .into_iter()
            .find(|r| r.name == "cuda")
            .expect("compiled in");
        assert!(r.graph_capture && r.library_gemm);
    }

    #[cfg(feature = "hip")]
    #[test]
    fn hip_captures_graphs_and_has_no_library_gemm() {
        let r = probe()
            .into_iter()
            .find(|r| r.name == "hip")
            .expect("compiled in");
        assert!(r.graph_capture && !r.library_gemm);
    }
}
