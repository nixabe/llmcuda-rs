//! `/v1/status`: what the host and the engine on it are doing now.
//!
//! The host's numbers are `llmcuda-monitor`'s and the engine's are read off
//! the workers' boards, so asking does not wait for a step. A number nobody
//! could read is `null`, never 0.

use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::Json;
use axum::extract::State;
use axum::http::StatusCode;
use llmcuda_engine::backends::left_visible;
use llmcuda_engine::{Totals, WorkerStatus};
use llmcuda_model::DeviceBackend;
use llmcuda_monitor::{Address, GpuSample, Only, Os, Sample, Sampler};
use serde::Serialize;
use tokio::sync::Mutex;

use super::error::{ApiError, Dialect};
use super::{AppState, unix_now};

/// A look this recent is shown again, however many ask.
const FRESH: Duration = Duration::from_secs(1);
/// How busy something is, is told by two looks. After one longer ago than
/// `LONGEST` the host is looked at twice, `BETWEEN` apart, so that the answer
/// is of now and not of a long while.
const LONGEST: Duration = Duration::from_secs(15);
const BETWEEN: Duration = Duration::from_millis(250);

/// The last look at the host. Nothing looks while nobody asks.
pub(super) struct Host {
    started: Instant,
    last: Arc<Mutex<Last>>,
}

#[derive(Default)]
struct Last {
    sampler: Option<Sampler>,
    look: Option<Look>,
}

#[derive(Clone)]
struct Look {
    at: Instant,
    /// In seconds since the epoch.
    time: u64,
    os: Arc<Os>,
    sample: Arc<Sample>,
}

/// The cards `CUDA_VISIBLE_DEVICES` and its like leave the engine: those it
/// hides are not this server's to report.
fn visible() -> Only {
    let of = |backend| {
        let cards = left_visible(backend)?.into_iter();
        let address = cards.map(|card| Address {
            pci: card.pci,
            luid: card.luid,
        });
        Some(address.collect())
    };
    Only {
        nvidia: of(DeviceBackend::Cuda),
        amd: of(DeviceBackend::Hip),
    }
}

impl Host {
    pub(super) fn new() -> Self {
        Self {
            started: Instant::now(),
            last: Arc::default(),
        }
    }

    /// The host as it is, or was within [`FRESH`]. `None` if looking failed.
    async fn look(&self) -> Option<Look> {
        let mut last = Arc::clone(&self.last).lock_owned().await;
        if let Some(look) = last.look.as_ref().filter(|look| look.at.elapsed() < FRESH) {
            return Some(look.clone());
        }
        // The lock goes along: who asks meanwhile waits for this look
        // without a thread, also when a driver does not answer.
        let looking = tokio::task::spawn_blocking(move || {
            let last = &mut *last;
            let sampler = last
                .sampler
                .get_or_insert_with(|| Sampler::with_only(visible()));
            let this = Some(std::process::id());
            let before = last.look.take();
            if before.as_ref().is_none_or(|b| b.at.elapsed() > LONGEST) {
                sampler.sample(this);
                std::thread::sleep(BETWEEN);
            }
            let look = Look {
                sample: Arc::new(sampler.sample(this)),
                os: before.map_or_else(|| Arc::new(Os::read()), |before| before.os),
                at: Instant::now(),
                time: unix_now(),
            };
            last.look = Some(look.clone());
            look
        });
        looking.await.ok()
    }
}

#[derive(Serialize)]
pub(super) struct Status {
    object: &'static str,
    /// When the host was looked at, in seconds since the epoch.
    sampled_at: u64,
    os: OsStatus,
    cpu: Cpu,
    /// `null` where the system does not say.
    memory: Option<Memory>,
    gpus: Vec<Gpu>,
    engine: EngineStatus,
}

#[derive(Serialize)]
struct OsStatus {
    name: Option<String>,
    kernel: Option<String>,
    arch: String,
    uptime_seconds: Option<u64>,
}

#[derive(Serialize)]
struct Cpu {
    name: Option<String>,
    physical_cores: Option<usize>,
    logical_cores: usize,
    /// Of all cores together, 0 to 100.
    usage_percent: Option<f64>,
}

#[derive(Serialize)]
struct Memory {
    total_bytes: u64,
    used_bytes: u64,
    available_bytes: u64,
    swap_total_bytes: u64,
    swap_used_bytes: u64,
}

#[derive(Serialize)]
struct Gpu {
    name: String,
    /// Which interface the numbers are from.
    source: &'static str,
    usage_percent: Option<f64>,
    memory_total_bytes: Option<u64>,
    memory_used_bytes: Option<u64>,
    /// What this process holds of it.
    engine_memory_bytes: Option<u64>,
    temperature_celsius: Option<u32>,
    power_watts: Option<f64>,
    power_limit_watts: Option<f64>,
    core_clock_mhz: Option<u32>,
    memory_clock_mhz: Option<u32>,
    fan_percent: Option<u32>,
}

#[derive(Serialize)]
struct EngineStatus {
    name: &'static str,
    version: &'static str,
    uptime_seconds: u64,
    process: Process,
    model: String,
    /// As `max_model_len` in `/v1/models`.
    context_length: Option<u32>,
    requests: Requests,
    tokens: Tokens,
    workers: Vec<Worker>,
}

#[derive(Serialize)]
struct Process {
    id: u32,
    memory_bytes: Option<u64>,
    /// Of one core, so it may be over 100.
    cpu_percent: Option<f64>,
}

#[derive(Serialize)]
struct Requests {
    running: usize,
    waiting: usize,
    /// Those begun since the engine started.
    total: u64,
}

/// Since the engine started.
#[derive(Serialize)]
struct Tokens {
    prompt: u64,
    /// Those of `prompt` that an earlier request had computed.
    cached_prompt: u64,
    generated: u64,
}

impl From<Totals> for Tokens {
    fn from(totals: Totals) -> Self {
        Self {
            prompt: totals.prompt_tokens,
            cached_prompt: totals.cached_tokens,
            generated: totals.generated_tokens,
        }
    }
}

#[derive(Serialize)]
struct Worker {
    id: u32,
    /// `failing` while its last step failed.
    state: &'static str,
    backend: &'static str,
    /// The backend's own numbers for its cards, which need not be the order
    /// of `gpus`.
    devices: Vec<usize>,
    card: Option<String>,
    /// Requests it runs at once.
    slots: u32,
    requests: Requests,
    tokens: Tokens,
    context: Context,
}

/// Tokens of context a worker's requests share.
#[derive(Serialize)]
struct Context {
    total_tokens: u64,
    /// Set aside for the requests that run, for their whole length.
    reserved_tokens: u64,
}

/// To a tenth, which is more than any of these is measured to.
fn tenths(value: Option<f32>) -> Option<f64> {
    value.map(|value| (f64::from(value) * 10.0).round() / 10.0)
}

impl From<WorkerStatus> for Worker {
    fn from(status: WorkerStatus) -> Self {
        Self {
            id: status.worker.0,
            state: if status.failing { "failing" } else { "ok" },
            backend: status.devices.backend.flag(),
            devices: status.devices.ordinals().to_vec(),
            card: Some(status.card).filter(|card| !card.is_empty()),
            slots: status.slots,
            requests: Requests {
                running: status.running,
                waiting: status.waiting,
                total: status.totals.requests,
            },
            tokens: status.totals.into(),
            context: Context {
                total_tokens: status.context_tokens,
                reserved_tokens: status
                    .context_tokens
                    .saturating_sub(status.free_context_tokens),
            },
        }
    }
}

impl From<&GpuSample> for Gpu {
    fn from(gpu: &GpuSample) -> Self {
        Self {
            name: gpu.name.clone(),
            source: gpu.source,
            usage_percent: tenths(gpu.util),
            memory_total_bytes: gpu.mem_total,
            memory_used_bytes: gpu.mem_used,
            engine_memory_bytes: gpu.engine_mem,
            temperature_celsius: gpu.temp_c,
            power_watts: tenths(gpu.power_w),
            power_limit_watts: tenths(gpu.power_limit_w),
            core_clock_mhz: gpu.sm_clock_mhz,
            memory_clock_mhz: gpu.mem_clock_mhz,
            fan_percent: gpu.fan_pct,
        }
    }
}

pub(super) async fn status(State(state): State<AppState>) -> Result<Json<Status>, ApiError> {
    let look = state.host.look().await.ok_or_else(|| {
        let message = "the host could not be looked at; the server's log says why";
        ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, Dialect::OpenAi, message)
    })?;
    let Sample {
        host,
        gpus,
        process,
    } = &*look.sample;
    let workers = state.engine.status();
    let mut totals = Totals::default();
    for worker in &workers {
        totals.add(worker.totals);
    }
    Ok(Json(Status {
        object: "status",
        sampled_at: look.time,
        os: OsStatus {
            name: look.os.name.clone(),
            kernel: look.os.kernel.clone(),
            arch: look.os.arch.clone(),
            uptime_seconds: llmcuda_monitor::uptime(),
        },
        cpu: Cpu {
            name: host.cpu_name.clone(),
            physical_cores: look.os.physical_cores,
            logical_cores: host.cpus,
            usage_percent: tenths(host.cpu),
        },
        memory: host.memory.map(|memory| Memory {
            total_bytes: memory.total,
            used_bytes: memory.used(),
            available_bytes: memory.available,
            swap_total_bytes: memory.swap_total,
            swap_used_bytes: memory.swap_used,
        }),
        gpus: gpus.iter().map(Gpu::from).collect(),
        engine: EngineStatus {
            name: "llmcuda-rs",
            version: env!("CARGO_PKG_VERSION"),
            uptime_seconds: state.host.started.elapsed().as_secs(),
            process: Process {
                id: std::process::id(),
                memory_bytes: process.as_ref().map(|process| process.rss),
                cpu_percent: tenths(process.as_ref().and_then(|process| process.cpu)),
            },
            model: state.model.to_string(),
            context_length: state.context_length,
            requests: Requests {
                running: workers.iter().map(|worker| worker.running).sum(),
                waiting: workers.iter().map(|worker| worker.waiting).sum(),
                total: totals.requests,
            },
            tokens: totals.into(),
            workers: workers.into_iter().map(Worker::from).collect(),
        },
    }))
}

#[cfg(test)]
mod tests {
    use axum::body::{Body, to_bytes};
    use axum::http::Request;
    use llmcuda_sched::request::{NewRequest, RequestId};
    use serde_json::Value;
    use tower::ServiceExt as _;

    use super::*;
    use crate::http::router;
    use crate::http::tests::state;

    async fn ask(state: &AppState, key: Option<&str>) -> (StatusCode, Value) {
        let mut request = Request::get("/v1/status");
        if let Some(key) = key {
            request = request.header("authorization", format!("Bearer {key}"));
        }
        let request = request.body(Body::empty()).expect("a request");
        let response = router(state.clone()).oneshot(request).await;
        let response = response.expect("a response");
        let status = response.status();
        let body = to_bytes(response.into_body(), usize::MAX).await;
        let body = serde_json::from_slice(&body.expect("a body"));
        (status, body.expect("JSON"))
    }

    #[tokio::test]
    async fn it_takes_the_engines_key() {
        let state = AppState {
            api_key: Some(Arc::from("sk-1")),
            ..state()
        };
        for key in [None, Some("sk-2")] {
            let (status, body) = ask(&state, key).await;
            assert_eq!(status, StatusCode::UNAUTHORIZED);
            assert_eq!(body["error"]["code"], "invalid_api_key");
            assert!(body["cpu"].is_null() && body["engine"].is_null());
        }
        assert_eq!(ask(&state, Some("sk-1")).await.0, StatusCode::OK);
    }

    #[tokio::test]
    async fn it_says_how_the_host_and_the_engine_are() {
        let state = state();
        let request = NewRequest {
            id: RequestId(1),
            prompt_tokens: 500,
            max_output_tokens: 16,
        };
        state.engine.place(request, &[]).expect("room");
        let (status, body) = ask(&state, None).await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert!(body["memory"]["total_bytes"].as_u64() > Some(0));
        assert!(body["cpu"]["logical_cores"].as_u64() > Some(0));
        // Two looks were taken, for the first answer already.
        assert!(body["cpu"]["usage_percent"].is_number(), "{body}");
        assert!(body["gpus"].is_array());
        let engine = &body["engine"];
        assert_eq!(engine["model"], "stand-in");
        assert_eq!(engine["process"]["id"], std::process::id());
        assert!(engine["process"]["memory_bytes"].as_u64() > Some(0));
        assert_eq!(engine["requests"]["waiting"], 1);
        assert_eq!(engine["tokens"]["generated"], 0);
        let worker = &engine["workers"][0];
        assert_eq!(worker["backend"], "cuda");
        assert_eq!(worker["devices"], serde_json::json!([0]));
        assert_eq!(worker["state"], "ok");
        assert_eq!(worker["slots"], 3);
        // Nobody named the card, and nobody makes a name up.
        assert!(worker["card"].is_null());
        assert_eq!(worker["context"]["total_tokens"], 1024 * 256);
        // Asked again at once, it is the same look, and the engine of now.
        state.engine.cancel(RequestId(1));
        let (_, again) = ask(&state, None).await;
        assert_eq!(again["memory"], body["memory"]);
        assert_eq!(again["engine"]["requests"]["waiting"], 0);
    }
}
