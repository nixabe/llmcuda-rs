//! The HTTP surface: three request dialects, one engine.
//!
//! `/v1/completions` and `/v1/chat/completions` are OpenAI's, `/v1/responses`
//! is OpenAI's newer Responses API, and `/v1/messages` is Anthropic's. They
//! differ only in how a request is unwrapped and how output is wrapped again;
//! all four funnel through [`generate::Generation`], which owns admission,
//! detokenization, stop sequences, and cancellation.
//!
//! `temperature`, `top_p`, `top_k` and `seed` are honoured — decoding
//! samples through the engine's host sampler, and `temperature: 0` is greedy
//! argmax on the device. Tool calling is honoured too: definitions render
//! into the model's own template section and `<tool_call>` blocks are parsed
//! back out of the output. What is still refused, loudly, is anything that
//! would need machinery this server does not have — `n > 1`, `logprobs`, a
//! forced `tool_choice` — so a caller is never handed a reply that silently answers
//! a different question than the one it asked. See `docs/API.md`.

mod anthropic;
mod auth;
mod chat;
mod decide;
mod envelope;
mod error;
mod generate;
mod jinja;
mod markup;
mod material;
mod mcp;
mod media;
mod models;
mod openai;
mod options;
mod prompts;
mod responses;
mod status;
mod systemone;
mod tools;
mod video;
mod vision;

use std::collections::HashMap;
use std::hash::{BuildHasher, Hasher, RandomState};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use axum::Router;
use axum::response::sse::Event;
use axum::routing::{get, post};
use axum::serve::{Listener, ListenerExt};
use llmcuda_engine::{Engine, RuntimeError, StepFailure, WorkerId};
use llmcuda_sched::request::RequestId;
use serde::Serialize;
use tokenizers::Tokenizer;
use tokio::sync::mpsc;
use tracing::{error, info, warn};

pub use generate::SamplingDefaults;
pub use media::MediaConfig;
pub use vision::VisionServingConfig;

use generate::{ClientEvent, EngineFinish, SpanMarkup};
use llmcuda_grammar::{CallSyntax, ToolConstraint};
use markup::{BlockMarkup, HeaderMarkup, ReasoningEnd};
use media::{BODY_LIMIT, files};

type ClientSender = mpsc::UnboundedSender<ClientEvent>;
type ClientMap = Arc<Mutex<HashMap<RequestId, ClientSender>>>;

/// The serving defaults a request may override.
#[derive(Debug, Clone)]
pub struct ServerConfig {
    /// `None` leaves the server open.
    pub api_key: Option<String>,
    pub mcp_config: Option<std::path::PathBuf>,
    /// The model name reported by `/v1/models` and echoed in responses.
    pub model: String,
    /// The output token limit for a request that does not set one, where
    /// the operator has one. See [`AppState::reply_room`].
    pub default_max_tokens: Option<u32>,
    /// Whether a chat request that says nothing about reasoning gets it.
    /// The model's own template defaults this on.
    pub default_reasoning: bool,
    /// What a request that does not set its own sampling fields samples
    /// with. Both dialects document temperature 1.0; a temperature of `0`
    /// makes silent requests greedy.
    pub sampling_defaults: SamplingDefaults,
    /// `Some` when `--mmproj` loaded a vision tower; `None` serves text
    /// only and refuses image parts with a 400 that names the flag.
    pub vision: Option<VisionServingConfig>,
    /// Where images and videos may come from beside the request itself.
    pub media: MediaConfig,
    /// The vocabulary a tool-call grammar masks against, read out of the
    /// same GGUF the tokenizer came from.
    pub grammar_vocab: Arc<llmcuda_grammar::Vocab>,
    /// The model's own `tokenizer.chat_template`, when prompts are to be
    /// rendered with it. `None` hand-renders.
    pub chat_template: Option<String>,
    /// Whether the template is required: `--jinja` asked for explicitly, or a
    /// model (K2, Inkling) whose chat format is its own template. Otherwise a
    /// template this engine cannot compile falls back to the hand-written
    /// ChatML with a warning; required, it fails startup.
    pub jinja_required: bool,
    /// The model is a decision model (`clef`): it serves `/v1/systemone`
    /// and nothing that generates text.
    pub decisions: bool,
    /// Longest prompt a decision request is built to; longer states are
    /// truncated, as the model's reference encoder truncates them.
    pub decision_max_length: usize,
}

#[derive(Clone)]
struct AppState {
    mcp: Option<Arc<llmcuda_mcp::Registry>>,
    engine: Arc<Engine>,
    tokenizer: Arc<Tokenizer>,
    prompts: Arc<prompts::Prompts>,
    clients: ClientMap,
    next_id: Arc<AtomicU64>,
    /// What this process's ids begin with. Counters begin at one in every
    /// process, and a conversation that goes on after a restart must not
    /// hold two calls of one id.
    instance: Arc<str>,
    /// What [`Self::new_key`] has given out.
    keys: Arc<AtomicU64>,
    /// The tokens a request has room for on the smallest worker, prompt and
    /// reply. A longer prompt may still be taken, with little room after it.
    context_length: Option<u32>,
    api_key: Option<Arc<str>>,
    /// The id of `</think>`, looked up once so the generation path can close
    /// the reasoning span on a token comparison.
    think_close_token: Option<i32>,
    /// The text that closes the reasoning span.
    reasoning_end: Arc<ReasoningEnd>,
    /// The markup the model writes tool calls in.
    call_syntax: Arc<CallSyntax>,
    /// The block tokens of a model whose reply is a list of typed blocks
    /// (`inkling2_loop`), when the vocabulary has them.
    block_markup: Option<BlockMarkup>,
    /// The message tokens of a model whose reply is a list of messages to
    /// recipients (`muse-glimmer`), when its template writes them.
    header_markup: Option<HeaderMarkup>,
    /// The tokens that set off a reply's reasoning and calls (`nemochonk`),
    /// when its template writes them.
    span_markup: Option<SpanMarkup>,
    model: Arc<str>,
    default_max_tokens: Option<u32>,
    /// The tokens a slot of the largest worker has room for, and the least
    /// a reply is given however long its prompt.
    longest: u32,
    least_reply: u32,
    default_reasoning: bool,
    sampling_defaults: SamplingDefaults,
    /// The vision serving state, with the pad token already resolved.
    vision: Option<Arc<vision::VisionServing>>,
    /// Uploaded files, fetching, and the disk for both.
    media: Arc<media::Media>,
    /// The token pieces a tool-call grammar is masked against, built once at
    /// startup and shared by every request that offers tools.
    grammar_vocab: Arc<llmcuda_grammar::Vocab>,
    /// `Some` unless `--no-jinja` was given or the file had no usable
    /// template: the model's own template, which renders every prompt in
    /// place of `Conversation::render`.
    chat_template: Option<Arc<jinja::ChatTemplate>>,
    /// Handlers currently blocked trying to take a worker lock to submit a
    /// request. A driver loop holds its worker's lock for a whole GPU step
    /// and would otherwise reacquire it immediately; this is how it learns
    /// to stand aside. See `worker_loop`.
    submit_waiters: Arc<AtomicUsize>,
    /// Whether this model answers `/v1/systemone` instead of generating.
    decisions: bool,
    /// See [`ServerConfig::decision_max_length`].
    decision_max_length: usize,
    /// What `/v1/status` looks at the host with.
    host: Arc<status::Host>,
}

impl AppState {
    /// What serving `config` over an engine and its model's tokenizer needs.
    fn new(engine: Engine, tokenizer: Tokenizer, config: ServerConfig) -> Result<Self, String> {
        let block_markup = BlockMarkup::from_tokenizer(&tokenizer);
        let header_markup =
            HeaderMarkup::from_template(&tokenizer, config.chat_template.as_deref());
        // Compiled once, at startup: a template this engine cannot parse is a
        // configuration error, not something to discover on the first request.
        let chat_template = match config.chat_template.map(jinja::ChatTemplate::compile) {
            None => None,
            Some(Ok(template)) => Some(template),
            Some(Err(failure)) if config.jinja_required => return Err(failure),
            Some(Err(failure)) => {
                warn!(
                    "{failure} — rendering prompts with the built-in ChatML instead \
                     (pass --jinja to make this a startup failure)"
                );
                None
            }
        };
        if chat_template.as_ref().is_some_and(|t| t.drops_calls()) {
            warn!(
                "the chat template has no place for tools: a request's tools and calls do not \
                 reach the model (--chat-template-file takes a template that has one)"
            );
        }
        let call_syntax = chat_template
            .as_ref()
            .map(|template| Arc::clone(template.call_syntax()))
            .unwrap_or_default();
        let span_markup = match *call_syntax {
            CallSyntax::Json => SpanMarkup::from_tokenizer(&tokenizer),
            _ => None,
        };
        let reasoning_end = ReasoningEnd::of(&call_syntax);
        let think_close_token = reasoning_end.token(&tokenizer);
        if think_close_token.is_none() && block_markup.is_none() && header_markup.is_none() {
            // Without it, everything the model emits is reported as answer text,
            // reasoning included. That is a visible quality difference, so it is
            // said out loud rather than discovered in the output.
            error!(
                "tokenizer has no `{}` token — reasoning will not be separated from answers",
                reasoning_end.close[0]
            );
        }
        // Image expansion pivots on the pad token, and the rendered markers must
        // tokenize as the single ids the model was trained on — a vocabulary
        // without them cannot serve images correctly, so that fails startup
        // rather than every request.
        let vision = config
            .vision
            .map(|serving| {
                let markup = serving.images.markup();
                let (around, pad) = (markup.around, markup.pad);
                for spelling in around {
                    if tokenizer.token_to_id(spelling).is_none() {
                        return Err(format!(
                            "--mmproj was given, but the tokenizer has no `{spelling}` token"
                        ));
                    }
                }
                let image_pad = tokenizer.token_to_id(pad).ok_or_else(|| {
                    format!("--mmproj was given, but the tokenizer has no `{pad}` token")
                })?;
                let id = |spelling: &str| {
                    tokenizer.token_to_id(spelling).ok_or_else(|| {
                        format!("--mmproj was given, but the tokenizer has no `{spelling}` token")
                    })
                };
                let pair = |of: Option<(&str, &str)>| match of {
                    Some((a, b)) => Ok::<_, String>(Some((id(a)?, id(b)?))),
                    None => Ok(None),
                };
                let (wrap, row_ends) = (pair(markup.wrap)?, pair(markup.row_ends)?);
                // A video's markup must be the vocabulary's own tokens as
                // images' is.
                let video = match serving.images.video().map(|video| video.markup()) {
                    Some(markup) => {
                        for spelling in markup.stamps {
                            id(spelling)?;
                        }
                        let stamps = tokenizer.clone();
                        Some(vision::VideoMarkup {
                            pad: id(markup.pad)?,
                            dropped: pair(markup.dropped)?,
                            around: pair(markup.around)?,
                            wrap: pair(markup.wrap)?,
                            row: id(markup.row)?,
                            stamp: Arc::new(move |text: &str| {
                                stamps
                                    .encode(text, false)
                                    .map(|e| e.get_ids().to_vec())
                                    .unwrap_or_default()
                            }),
                        })
                    }
                    None => None,
                };
                Ok(Arc::new(vision::VisionServing {
                    images: serving.images,
                    max_tokens: serving.max_tokens,
                    image_pad,
                    wrap,
                    row_ends,
                    video,
                    recent: vision::VisionServing::recent(serving.recent_bytes),
                }))
            })
            .transpose()?;
        let mcp = config
            .mcp_config
            .map(|path| {
                if config.api_key.as_ref().is_none_or(|key| key.is_empty()) {
                    return Err("MCP execution requires --api-key".to_owned());
                }
                let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
                let config =
                    serde_json::from_slice(&bytes).map_err(|e| format!("MCP config: {e}"))?;
                llmcuda_mcp::Registry::new(config).map_err(|e| e.to_string())
            })
            .transpose()?;
        let tokenizer = Arc::new(tokenizer);
        // Read here, before the workers' loops hold their locks.
        let (mut slots, mut least_reply) = (Vec::new(), 1);
        for index in 0..engine.worker_count() {
            if let Some(worker) = engine.worker(WorkerId(index as u32)) {
                slots.push(worker.scheduler().per_slot_token_ceiling());
                least_reply = worker.scheduler().config().block_size();
            }
        }
        let context_length = slots.iter().copied().min().filter(|_| !config.decisions);
        let longest = slots.into_iter().max().unwrap_or(0);
        let mut random = RandomState::new().build_hasher();
        random.write_u64(unix_now());
        let instance = format!("{:08x}", random.finish() as u32);
        Ok(Self {
            mcp,
            engine: Arc::new(engine),
            prompts: Arc::new(prompts::Prompts::new(tokenizer.clone())),
            tokenizer,
            clients: Arc::new(Mutex::new(HashMap::new())),
            next_id: Arc::new(AtomicU64::new(1)),
            instance: Arc::from(instance),
            keys: Arc::new(AtomicU64::new(1)),
            context_length,
            submit_waiters: Arc::new(AtomicUsize::new(0)),
            api_key: config.api_key.map(Arc::from),
            think_close_token,
            reasoning_end: Arc::new(reasoning_end),
            call_syntax,
            block_markup,
            header_markup,
            span_markup,
            model: Arc::from(config.model.as_str()),
            default_max_tokens: config.default_max_tokens,
            longest,
            least_reply,
            default_reasoning: config.default_reasoning,
            sampling_defaults: config.sampling_defaults,
            vision,
            media: Arc::new(media::Media::new(config.media)),
            grammar_vocab: config.grammar_vocab,
            chat_template,
            decisions: config.decisions,
            decision_max_length: config.decision_max_length,
            host: Arc::new(status::Host::new()),
        })
    }

    /// What the ids of the request `id` have in common: unlike any other's,
    /// of this process or an earlier one.
    fn key(&self, id: u64) -> String {
        format!("{}{id}", self.instance)
    }

    /// A key for what is not a request to the engine. The letter keeps it
    /// apart from those.
    fn new_key(&self) -> String {
        let count = self.keys.fetch_add(1, Ordering::Relaxed);
        format!("{}x{count}", self.instance)
    }

    /// The most a reply to `prompt` tokens may be where nobody set a limit:
    /// what is left of a slot. That is what the scheduler would cap a larger
    /// one at (`Capacity::capped`), so a request without a limit takes no
    /// room that is another slot's.
    fn reply_room(&self, prompt: usize) -> u32 {
        let prompt = u32::try_from(prompt).unwrap_or(u32::MAX);
        self.longest.saturating_sub(prompt).max(self.least_reply)
    }

    /// Bring in the images and videos of a request that it only names. To be
    /// done before its prompt is expanded.
    async fn bring_media(
        &self,
        images: &mut [vision::EncodedImage],
        dialect: error::Dialect,
    ) -> Result<(), error::ApiError> {
        let vision = self.vision.as_deref();
        self.media.bring(vision, dialect, images).await
    }

    /// The model name to echo back: whatever the caller asked for, or this
    /// server's own name.
    fn model_name(&self, requested: Option<String>) -> String {
        requested.unwrap_or_else(|| self.model.to_string())
    }

    /// What parses the calls of `tools` out of a reply, and what keeps the
    /// model inside them; neither without tools. `thinking` is whether the
    /// reply begins inside a reasoning span.
    fn tool_calls(
        &self,
        tools: &[tools::ToolDefinition],
        thinking: bool,
    ) -> (Option<tools::ToolCallParser>, Option<Box<ToolConstraint>>) {
        if tools.is_empty() {
            return (None, None);
        }
        let syntax = &self.call_syntax;
        (
            Some(tools::ToolCallParser::of(syntax, tools)),
            tools::constraint(syntax, tools, thinking, &self.grammar_vocab),
        )
    }

    /// Render a conversation to the model's prompt.
    ///
    /// The model's own `tokenizer.chat_template` by default; the hand-written
    /// ChatML under `--no-jinja`, or when the file carried no template this
    /// engine could use. A template that fails on a particular conversation —
    /// one raising `raise_exception`, say — is the caller's problem to see, so
    /// it comes back as a 400 naming what the template said rather than as a
    /// 500.
    ///
    /// `effort` is the reasoning effort a request named, where the model's
    /// template has levels to name (`ChatTemplate::render_at`). A level the
    /// template refuses is its default, with a warning.
    fn render_at(
        &self,
        conversation: &chat::Conversation,
        thinking: bool,
        effort: Option<&str>,
        dialect: error::Dialect,
    ) -> Result<String, error::ApiError> {
        match &self.chat_template {
            Some(template) => template
                .render_at_or_default(conversation, thinking, effort)
                .map(|(prompt, refused)| {
                    if refused {
                        warn!(
                            "reasoning_effort {effort:?} is not a level of this model's chat \
                             template; rendered at the template's default"
                        );
                    }
                    prompt
                })
                .map_err(|failure| error::ApiError::bad_request(dialect, failure)),
            None => Ok(conversation.render(thinking)),
        }
    }
}

/// Seconds since the epoch, for the `created` fields both OpenAI shapes
/// carry.
fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |since| since.as_secs())
}

/// An SSE event carrying a JSON payload.
fn sse_json<T: Serialize>(value: &T) -> Event {
    Event::default()
        .json_data(value)
        .expect("server-owned response types serialize")
}

/// A named SSE event carrying a JSON payload, as the Anthropic and Responses
/// streams use.
fn sse_named<T: Serialize>(name: &str, value: &T) -> Event {
    // `event:` first, then `data:`. The SSE grammar accumulates both until
    // the blank line, so either order dispatches correctly through a
    // conforming parser — but every published example of these two streams
    // puts the name first, and clients that scan for it rather than parse
    // are common enough that matching the wire format costs nothing.
    Event::default()
        .event(name)
        .json_data(value)
        .expect("server-owned response types serialize")
}

async fn health() -> &'static str {
    "ok"
}

/// Drive one worker and fan its output out to waiting clients.
///
/// One of these runs per worker, on its own thread rather than a task
/// because a step is a blocking, GPU-bound call.
///
/// The three loops are deliberately not synchronized: stepping all three
/// workers in lockstep would make every card run at the speed of the slowest
/// one, a decode waiting out whatever prefill chunk another card is grinding
/// through. Each loop takes only its own worker's lock, so the cards
/// interleave at whatever rate their own work allows. See
/// `docs/BENCHMARKS.md`.
fn worker_loop(state: AppState, worker: WorkerId) {
    let mut failing = false;
    loop {
        if state
            .clients
            .lock()
            .expect("client map poisoned")
            .is_empty()
        {
            std::thread::sleep(Duration::from_millis(1));
            continue;
        }
        match state.engine.step_worker(worker) {
            // No device bound: nothing for this loop to drive, ever. Sleep
            // rather than spin — the worker count comes from the engine, so
            // this is only reachable in a partially bound fleet.
            Ok(None) => std::thread::sleep(Duration::from_millis(1)),
            Ok(Some(step)) => {
                failing = false;
                // A client is registered *before* its request reaches the
                // engine (see `generate`), so a non-empty client map does
                // not mean there is work to do. Between those two moments
                // this loop would otherwise spin on the worker lock — and
                // `parking_lot::Mutex` hands off eagerly, but a loop that
                // reacquires immediately still crowds out the handler trying
                // to submit the next request.
                //
                // Measured on three concurrent sessions: 20,636 steps that
                // scheduled nothing in a 27 s run, against 15 in the run that
                // happened to win the lock race. The sessions behind the
                // first one could not be admitted until the prompt in flight
                // finished, which read as a scheduler that refused to share.
                // A 1 ms back-off on an empty step costs nothing when there
                // is work — the branch is never taken then — and hands the
                // lock over when there is not.
                if step.decode_items == 0 && step.prefill_items == 0 {
                    std::thread::sleep(Duration::from_millis(1));
                }
                // Hand the lock to anybody waiting to submit.
                //
                // The idle back-off above is not enough on its own: while a
                // long prompt is prefilling, every step is productive, so
                // the loop takes the lock, holds it for the whole GPU step —
                // over a second at 64K — releases it and takes it straight
                // back. A handler blocked in `place_tokens` scores every
                // worker, so it can be made to wait out an entire prompt.
                //
                // Measured at 64K with three sessions dispatched 2 ms apart:
                // `running=1, waiting=0` for the first 22 steps, the other
                // two sessions not merely unscheduled but never submitted.
                // It reads as a scheduler that will not share; it is a lock
                // that will not yield. One millisecond against a step of a
                // second or more is not a throughput cost, and it only
                // applies when somebody is actually waiting.
                if state.submit_waiters.load(Ordering::Acquire) > 0 {
                    std::thread::sleep(Duration::from_millis(1));
                }
                let mut clients = state.clients.lock().expect("client map poisoned");
                let mut disconnected_ids = Vec::new();
                let stopped = &step.stopped;
                for (id, reused) in step.begun {
                    if let Some(client) = clients.get(&id) {
                        let _ = client.send(ClientEvent::Begun(reused));
                    }
                }
                for (id, token) in step.generated {
                    let disconnected = clients
                        .get(&id)
                        .is_some_and(|client| client.send(ClientEvent::Token(token)).is_err());
                    if disconnected {
                        clients.remove(&id);
                        disconnected_ids.push(id);
                    }
                }
                for (id, scores) in step.decisions {
                    if let Some(client) = clients.get(&id) {
                        let _ = client.send(ClientEvent::Decision(scores));
                    }
                }
                for id in step.completed {
                    if let Some(client) = clients.remove(&id) {
                        let reason = if stopped.contains(&id) {
                            EngineFinish::Eos
                        } else {
                            EngineFinish::Length
                        };
                        let _ = client.send(ClientEvent::Done(reason));
                    }
                }
                // Nothing of these runs: what each asked for is why, and the
                // worker's other sessions go on.
                for (id, why) in step.refused {
                    warn!(worker = worker.0, "request {} is refused: {why}", id.0);
                    if let Some(client) = clients.remove(&id) {
                        let _ = client.send(match why {
                            RuntimeError::TooLong { .. } => ClientEvent::Refused(why.to_string()),
                            _ => ClientEvent::Error(why.to_string()),
                        });
                    }
                }
                drop(clients);
                for id in disconnected_ids {
                    state.engine.cancel(id);
                }
            }
            Err(failure) => {
                // A worker whose device is gone fails every step it is asked
                // for, also those with nothing in them, for as long as the
                // others have clients: said once, and again with each request
                // it takes down.
                if !failing || !failure.requests.is_empty() {
                    error!(worker = worker.0, "device scheduler failed: {failure}");
                }
                failing = true;
                tell_lost(&state.clients, &failure);
                std::thread::sleep(FAILED_STEP_WAIT);
            }
        }
    }
}

/// How long a worker whose step failed waits before its next.
const FAILED_STEP_WAIT: Duration = Duration::from_millis(20);

/// Tell the clients of the requests a failed step ended. The other workers'
/// are on other cards, which go on serving them.
fn tell_lost(clients: &ClientMap, failure: &StepFailure) {
    let mut clients = clients.lock().expect("client map poisoned");
    for id in &failure.requests {
        if let Some(client) = clients.remove(id) {
            let _ = client.send(ClientEvent::Error(failure.to_string()));
        }
    }
}

fn router(state: AppState) -> Router {
    // `/health` stays outside the authenticated routes so a load balancer can
    // probe the server without holding a key.
    let api = Router::new()
        .route("/tools", get(mcp::list_tools).post(mcp::call_tool))
        .route("/mcp/sessions", post(mcp::create_session))
        .route(
            "/mcp/sessions/{id}",
            axum::routing::delete(mcp::close_session),
        )
        .route("/v1/models", get(models::list))
        .route("/v1/models/{*id}", get(models::retrieve))
        .route("/v1/status", get(status::status))
        .route("/v1/completions", post(openai::completions))
        .route("/v1/chat/completions", post(openai::chat_completions))
        .route("/v1/responses", post(responses::create))
        .route("/v1/messages", post(anthropic::messages))
        .route("/v1/messages/count_tokens", post(anthropic::count_tokens))
        .route("/v1/systemone", post(systemone::systemone))
        .route(
            "/v1/files",
            post(files::upload)
                .layer(axum::extract::DefaultBodyLimit::max(files::UPLOAD_LIMIT))
                .get(files::list),
        )
        .route("/v1/files/{id}", get(files::retrieve).delete(files::delete))
        .layer(axum::middleware::from_fn_with_state(
            state.clone(),
            auth::require_api_key,
        ))
        .layer(axum::extract::DefaultBodyLimit::max(BODY_LIMIT));
    Router::new()
        .route("/health", get(health))
        .merge(api)
        .layer(axum::middleware::from_fn_with_state(
            state.clone(),
            envelope::envelope,
        ))
        .with_state(state)
}

/// Bring up the HTTP surface over an already-loaded engine.
pub async fn serve(
    engine: Engine,
    tokenizer: Tokenizer,
    address: &str,
    config: ServerConfig,
) -> Result<(), String> {
    let state = AppState::new(engine, tokenizer, config)?;
    // One driver thread per worker. They share nothing but the client map
    // and the engine's shared prefix cache, so a card that is prefilling
    // does not hold up a card that only has a decode token to emit.
    for index in 0..state.engine.worker_count() {
        let worker_state = state.clone();
        let worker = WorkerId(index as u32);
        std::thread::Builder::new()
            .name(format!("llmcuda-worker-{index}"))
            .spawn(move || worker_loop(worker_state, worker))
            .map_err(|error| error.to_string())?;
    }

    let app = router(state.clone());
    let listener = tokio::net::TcpListener::bind(address)
        .await
        .map_err(|error| error.to_string())?;
    if state.decisions {
        info!("serving decisions at http://{address}");
        info!("                 /v1/systemone  (a decision model: text generation is refused)");
    } else {
        info!("serving OpenAI and Anthropic endpoints at http://{address}");
        info!(
            "                 /v1/completions  /v1/chat/completions  /v1/responses  /v1/messages"
        );
    }
    if state.api_key.is_some() {
        info!("                 API key required (Authorization: Bearer, or x-api-key)");
    } else {
        info!("                 no API key configured — every caller is accepted");
    }
    match &state.vision {
        Some(vision) => {
            info!(
                "                 image{} input enabled — up to {} tokens per image",
                if vision.video.is_some() {
                    " and video"
                } else {
                    ""
                },
                vision.max_tokens
            );
            if state.media.fetches() {
                info!("                 image and video URLs of the public internet are fetched");
            }
        }
        None => info!("                 text only — image parts are refused (no --mmproj)"),
    }
    axum::serve(undelayed(listener), app)
        .await
        .map_err(|error| error.to_string())
}

/// `listener`, whose connections send a piece of a stream when it is written.
/// By default TCP keeps a small piece until the one before it is
/// acknowledged, which a client may put off for 40 ms: several passes.
fn undelayed(
    listener: tokio::net::TcpListener,
) -> impl Listener<Io = tokio::net::TcpStream, Addr = std::net::SocketAddr> {
    listener.tap_io(|stream| {
        if let Err(error) = stream.set_nodelay(true) {
            warn!("a connection's pieces may be held back: {error}");
        }
    })
}

#[cfg(test)]
mod tests;
