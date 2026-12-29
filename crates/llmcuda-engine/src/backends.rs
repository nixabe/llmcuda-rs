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
//! backend, less those the engine's kernels would not run on.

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

/// The backends of this build whose driver is on the host.
#[cfg(feature = "device")]
pub fn available() -> Vec<DeviceBackend> {
    let mut found = BUILT.to_vec();
    found.retain(|&backend| driver_available(backend));
    found
}

/// The one backend for a program that runs on one: the first of this build
/// whose driver is on the host, or the first of this build if none is.
#[cfg(feature = "device")]
pub fn preferred() -> DeviceBackend {
    *available().first().unwrap_or(&BUILT[0])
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

/// The devices of one backend a server can use, and those it cannot.
#[cfg(feature = "device")]
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Fleet {
    pub cards: Vec<Card>,
    /// What each device not among them is, and why it is not.
    pub left_out: Vec<String>,
}

/// One device as its backend describes it, before it is chosen.
#[cfg(feature = "device")]
struct Seen {
    card: Card,
    /// Its architecture: what the backend's kernels are compiled for.
    kind: String,
    /// Whether it is part of the processor, and its memory the host's.
    integrated: bool,
    /// Why the engine's kernels would not run on it.
    refusal: Option<String>,
}

/// The devices to serve on: those the kernels run on, of one architecture.
///
/// The workers of a backend resume each other's prefixes, which has been
/// checked between cards of one architecture and no others, so where there
/// are several the one with the most memory is taken. A graphics unit in the
/// processor is taken only where there is no card.
#[cfg(feature = "device")]
fn choose(seen: Vec<Seen>) -> Fleet {
    let usable = |d: &&Seen| d.refusal.is_none();
    let rank = |d: &Seen| {
        let memory: u64 = seen
            .iter()
            .filter(usable)
            .filter(|other| other.kind == d.kind)
            .map(|other| other.card.total_memory)
            .sum();
        (!d.integrated, memory)
    };
    let kind = seen
        .iter()
        .filter(usable)
        // Of equals the first, where `max_by_key` alone keeps the last.
        .rev()
        .max_by_key(|d| rank(d))
        .map(|d| d.kind.clone());
    let mut fleet = Fleet::default();
    for d in seen {
        let why = match (d.refusal, &kind) {
            (Some(why), _) => why,
            (None, Some(kind)) if d.kind != *kind => {
                format!("it is {}, and the cards served on are {kind}", d.kind)
            }
            _ => {
                fleet.cards.push(d.card);
                continue;
            }
        };
        fleet
            .left_out
            .push(format!("{} ({}): {why}", d.card.id, d.card.name));
    }
    fleet
}

/// Every device of `backend`, or why they could not be listed.
#[cfg(feature = "device")]
pub fn cards(backend: DeviceBackend) -> Result<Fleet, String> {
    /// The two crates' `DeviceInfo` have these under the same names, but for
    /// the architecture and whether it is the processor's.
    #[allow(unused_macros)]
    macro_rules! cards {
        ($backend:ident, $kind:expr, $integrated:expr) => {{
            let devices = $backend::device::probe_all().map_err(|e| format!("{e:?}"))?;
            let seen = |d: &$backend::DeviceInfo| Seen {
                card: Card {
                    id: DeviceId {
                        backend,
                        ordinal: d.ordinal,
                    },
                    name: d.name.clone(),
                    total_memory: d.total_memory,
                    summary: d.fleet_summary(),
                },
                kind: $kind(d),
                integrated: $integrated(d),
                refusal: $backend::check_gate(core::slice::from_ref(d))
                    .err()
                    .map(|e| e.to_string()),
            };
            Ok(choose(devices.iter().map(seen).collect()))
        }};
    }
    match backend {
        #[cfg(feature = "cuda")]
        DeviceBackend::Cuda => cards!(
            llmcuda_cuda,
            |d: &llmcuda_cuda::DeviceInfo| format!("compute {}", d.compute_capability),
            |_: &llmcuda_cuda::DeviceInfo| false
        ),
        #[cfg(feature = "hip")]
        DeviceBackend::Hip => cards!(
            llmcuda_hip,
            |d: &llmcuda_hip::DeviceInfo| d.arch.clone(),
            |d: &llmcuda_hip::DeviceInfo| d.integrated
        ),
        #[allow(unreachable_patterns)]
        _ => Err(format!("this build does not have {backend}")),
    }
}

/// Where a card is, by which other lists of the host's cards name it.
#[cfg(feature = "device")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CardAddress {
    /// Domain, bus, device.
    pub pci: [u32; 3],
    /// Of its adapter on Windows, where the backend's driver gives it.
    pub luid: Option<u64>,
}

/// The variables that hide cards from a backend's programs. AMD's runtime
/// goes by `CUDA_VISIBLE_DEVICES` too, where its own is not set.
#[cfg(feature = "device")]
fn hiding(backend: DeviceBackend) -> &'static [&'static str] {
    match backend {
        DeviceBackend::Cuda => &["CUDA_VISIBLE_DEVICES"],
        DeviceBackend::Hip => &[
            "HIP_VISIBLE_DEVICES",
            "CUDA_VISIBLE_DEVICES",
            "ROCR_VISIBLE_DEVICES",
            "GPU_DEVICE_ORDINAL",
        ],
    }
}

/// The cards the environment leaves this process of one backend's, or `None`
/// if no variable hides any or the backend is not in this build.
///
/// The driver is asked and the variables are not read: they may hold UUIDs,
/// or numbers in an order only the driver knows. A driver left no card fails
/// to start, so one that does not answer is one with none.
#[cfg(feature = "device")]
pub fn left_visible(backend: DeviceBackend) -> Option<Vec<CardAddress>> {
    let hides = |name: &&str| std::env::var_os(name).is_some();
    if !BUILT.contains(&backend) || !hiding(backend).iter().any(hides) {
        return None;
    }
    if !driver_available(backend) {
        return Some(Vec::new());
    }
    let addresses: Vec<([u32; 3], Option<u64>)> = match backend {
        #[cfg(feature = "cuda")]
        DeviceBackend::Cuda => llmcuda_cuda::device::pci_addresses()
            .unwrap_or_default()
            .into_iter()
            .map(|pci| (pci, None))
            .collect(),
        #[cfg(feature = "hip")]
        DeviceBackend::Hip => llmcuda_hip::device::addresses().unwrap_or_default(),
        #[allow(unreachable_patterns)]
        _ => Vec::new(),
    };
    let address = |(pci, luid)| CardAddress { pci, luid };
    Some(addresses.into_iter().map(address).collect())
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

    #[cfg(feature = "device")]
    fn seen(ordinal: usize, kind: &str, gib: u64, integrated: bool) -> Seen {
        Seen {
            card: Card {
                id: DeviceId::hip(ordinal),
                name: kind.to_uppercase(),
                total_memory: gib << 30,
                summary: String::new(),
            },
            kind: kind.to_owned(),
            integrated,
            refusal: None,
        }
    }

    #[cfg(feature = "device")]
    fn ordinals(fleet: &Fleet) -> Vec<usize> {
        fleet.cards.iter().map(|card| card.id.ordinal).collect()
    }

    /// A desktop: the processor's own graphics come first, share the host's
    /// 64 GiB, and are not what is served on.
    #[cfg(feature = "device")]
    #[test]
    fn a_card_is_taken_over_the_processors_graphics() {
        let igpu = || seen(0, "gfx1036", 64, true);
        let fleet = choose(vec![igpu(), seen(1, "gfx1201", 16, false)]);
        assert_eq!(ordinals(&fleet), [1]);
        assert_eq!(fleet.left_out.len(), 1);
        assert!(fleet.left_out[0].contains("GFX1036") && fleet.left_out[0].contains("gfx1201"));
        // Alone, they are all there is.
        assert_eq!(ordinals(&choose(vec![igpu()])), [0]);
    }

    #[cfg(feature = "device")]
    #[test]
    fn a_card_the_kernels_do_not_run_on_leaves_the_others() {
        let mut old = seen(0, "compute 6.1", 24, false);
        old.refusal = Some("too old".to_owned());
        let cards = |kind| [seen(1, kind, 48, false), seen(2, kind, 48, false)];
        let mut devices = vec![old, seen(3, "compute 8.6", 24, false)];
        devices.extend(cards("compute 7.5"));
        let fleet = choose(devices);
        assert_eq!(ordinals(&fleet), [1, 2]);
        assert_eq!(fleet.left_out.len(), 2);
        assert!(fleet.left_out[0].ends_with("too old"));
        assert_eq!(choose(Vec::new()), Fleet::default());
    }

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
