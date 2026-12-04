//! Which device backends this build holds, and what each sees here.
//!
//! ```sh
//! cargo run --release -p llmcuda-engine --bin backends                    # cuda
//! cargo run --release -p llmcuda-engine --bin backends --features hip     # cuda and hip
//! cargo run --release -p llmcuda-engine --bin backends \
//!     --no-default-features --features hip                                # hip alone
//! ```
//!
//! Builds under every combination of the backend features, the empty one
//! included. A backend whose driver is not on the host is reported as not
//! available, which is not a failure; the exit status is a failure only if
//! no compiled-in backend found a device, or a reachable driver refused.

use std::process::ExitCode;

use llmcuda_engine::backends;
use tracing::{error, info, warn};

fn main() -> ExitCode {
    llmcuda_log::init_from_args();

    let reports = backends::probe();
    if reports.is_empty() {
        error!("No device backend was compiled into this build. Enable `cuda`, `hip` or both.");
        return ExitCode::FAILURE;
    }
    info!(
        "device backends in this build: {}\n",
        backends::compiled().join(", ")
    );

    let mut devices = 0;
    let mut refused = false;
    for r in &reports {
        info!(
            "{} — graph capture {}, library GEMM {}",
            r.name,
            if r.graph_capture { "yes" } else { "no" },
            if r.library_gemm { "yes" } else { "no" },
        );
        if !r.available {
            warn!("  driver not reachable on this host; nothing was checked\n");
            continue;
        }
        if let Some(e) = &r.error {
            error!("  the driver was reached and then refused: {e}\n");
            refused = true;
            continue;
        }
        if r.devices.is_empty() {
            warn!("  driver present, no device visible\n");
            continue;
        }
        for d in &r.devices {
            devices += 1;
            info!(
                "  device {} — {} ({}), {:.1} GiB, {} compute units, {}-wide",
                d.ordinal,
                d.name,
                d.arch,
                d.total_memory as f64 / (1024.0 * 1024.0 * 1024.0),
                d.compute_units,
                d.warp_size,
            );
            match d.peak_bandwidth_gb_s {
                Some(gb_s) => {
                    info!("    peak bandwidth {gb_s:.0} GB/s, derived from what it reports")
                }
                None => info!("    peak bandwidth not reported; measure it"),
            }
        }
        info!("");
    }

    if cfg!(not(feature = "cuda")) {
        warn!(
            "Built without `cuda`: the workers, the forward pass and the kernel sets are \
             not in this build, and nothing here serves a model."
        );
    }
    if refused || devices == 0 {
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    }
}
