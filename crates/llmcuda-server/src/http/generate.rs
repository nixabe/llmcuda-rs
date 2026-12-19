//! The one generation path all three dialects go through.
//!
//! Everything above this file is a wire format. This is where a tokenized
//! prompt becomes an admitted request, and where the scheduler's token stream
//! becomes text: incremental detokenization, stop sequences, and the split
//! between the model's reasoning span and its answer.

use std::collections::{HashMap, VecDeque};
use std::hash::{BuildHasher, Hasher, RandomState};
use std::sync::Arc;
use std::sync::atomic::Ordering;

use axum::http::StatusCode;
use llmcuda_engine::{Engine, SamplingParams};
use llmcuda_sched::request::{NewRequest, RequestId};
use tokenizers::Tokenizer;
use tokio::sync::mpsc;
use tracing::debug;

use super::AppState;
use super::error::{ApiError, Dialect};
use super::tools::{ParsedToolCall, ToolCallParser, ToolEvent, parse_atem_call};

/// What the scheduler thread sends to a waiting client.
pub(crate) enum ClientEvent {
    Token(i32),
    /// A decision request's scores, one per option, sent before its `Done`.
    Decision(Vec<f32>),
    Done(EngineFinish),
    Error(String),
}

/// Why the engine stopped generating. The engine knows about two reasons; a
/// stop sequence is recognized here, above it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum EngineFinish {
    Eos,
    Length,
}

/// Why generation ended, as reported to the client.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Finish {
    /// The model emitted its end-of-turn token.
    EndOfTurn,
    /// `max_tokens` was reached first.
    Length,
    /// One of the caller's stop sequences appeared in the output.
    StopSequence(String),
}

/// A piece of decoded output, routed to the span it belongs to.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Chunk {
    Reasoning(String),
    Text(String),
    ToolCall(ParsedToolCall),
}

/// A prompt that has already been templated and tokenized.
pub(crate) struct GenerationSpec {
    pub(crate) prompt: Vec<u32>,
    /// Preprocessed images paired with their pad spans in `prompt`, built by
    /// `super::vision::expand_images`. Empty for a text-only request.
    pub(crate) images: Vec<llmcuda_engine::image::SequenceImage>,
    pub(crate) max_tokens: u32,
    pub(crate) stop: Vec<String>,
    /// Whether the prompt leaves the model inside an open `<think>` span, so
    /// output up to `</think>` is reasoning rather than answer.
    pub(crate) thinking: bool,
    /// Whether to drop the whitespace that opens the reasoning span and the
    /// answer. A chat reply should not begin with the newlines that separate
    /// it from the markup; a raw completion should be returned untouched.
    pub(crate) trim_spans: bool,
    /// How output tokens are chosen. [`SamplingParams::GREEDY`] is the
    /// on-device argmax path.
    pub(crate) sampling: SamplingParams,
    /// `Some` scans the answer span for `<tool_call>` blocks and reports
    /// them as [`Chunk::ToolCall`] instead of text.
    pub(crate) tool_parser: Option<ToolCallParser>,
    /// `Some` keeps generation inside the tool-call grammar once the model
    /// starts one. Paired with `tool_parser`: the same tools decide both.
    pub(crate) constraint: Option<Box<llmcuda_grammar::ToolConstraint>>,
}

/// The serving defaults a silent request samples with, set at startup by
/// `--temperature`, `--top-p`, `--min-p`, and `--top-k`.
#[derive(Debug, Clone, Copy)]
pub struct SamplingDefaults {
    pub temperature: f32,
    pub top_p: f32,
    pub min_p: f32,
    pub top_k: u32,
}

/// Resolve a request's sampling fields against the server defaults,
/// refusing values that cannot mean what the caller intended.
///
/// `top_p == 0` degenerates to argmax by the nucleus definition (the
/// smallest set reaching zero mass is the single most likely token), and
/// `min_p == 1` keeps only tokens as likely as the most likely one; both are
/// what some clients mean by them, so they are accepted rather than refused
/// and served on the greedy path.
pub(crate) fn resolve_sampling(
    dialect: Dialect,
    defaults: SamplingDefaults,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<u32>,
    min_p: Option<f32>,
    seed: Option<i64>,
) -> Result<SamplingParams, ApiError> {
    let temperature = temperature.unwrap_or(defaults.temperature);
    if !temperature.is_finite() || !(0.0..=2.0).contains(&temperature) {
        return Err(ApiError::bad_request(
            dialect,
            format!("`temperature` must be between 0 and 2, got {temperature}"),
        ));
    }
    let top_p = top_p.unwrap_or(defaults.top_p);
    if !top_p.is_finite() || !(0.0..=1.0).contains(&top_p) {
        return Err(ApiError::bad_request(
            dialect,
            format!("`top_p` must be between 0 and 1, got {top_p}"),
        ));
    }
    let min_p = min_p.unwrap_or(defaults.min_p);
    if !min_p.is_finite() || !(0.0..=1.0).contains(&min_p) {
        return Err(ApiError::bad_request(
            dialect,
            format!("`min_p` must be between 0 and 1, got {min_p}"),
        ));
    }
    let params = SamplingParams {
        temperature,
        top_k: top_k.unwrap_or(defaults.top_k),
        top_p,
        min_p,
        // An unpinned seed still needs to differ between requests, or two
        // identical prompts would stream identical "random" answers.
        seed: seed.map(|seed| seed as u64).unwrap_or_else(|| {
            let mut hasher = RandomState::new().build_hasher();
            hasher.write_u64(0);
            hasher.finish()
        }),
    };
    // Normalize every greedy spelling to the one the engine's fast path
    // matches on.
    Ok(
        if params.is_greedy() || params.top_p == 0.0 || params.min_p >= 1.0 {
            SamplingParams::GREEDY
        } else {
            params
        },
    )
}

/// Cancels its request unless generation reached a terminal state first.
///
/// This is what makes a dropped HTTP connection release engine capacity: the
/// stream body owns the [`Generation`], which owns this.
struct RequestGuard {
    id: RequestId,
    engine: Arc<Engine>,
    armed: bool,
}

impl RequestGuard {
    fn new(id: RequestId, engine: Arc<Engine>) -> Self {
        Self {
            id,
            engine,
            armed: true,
        }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }

    /// Release the request now rather than at drop, for a stop sequence that
    /// ends the response while the engine would happily keep going.
    fn cancel_now(&mut self) {
        if self.armed {
            self.engine.cancel(self.id);
            self.armed = false;
        }
    }
}

impl Drop for RequestGuard {
    fn drop(&mut self) {
        if self.armed {
            self.engine.cancel(self.id);
        }
    }
}

/// Turns a token stream into a text stream, one token at a time.
///
/// A byte-level BPE token is not a string: a multi-byte character can span
/// two tokens, and decoding each token alone yields replacement characters at
/// the seam. So each step decodes a short window ending at the new token and
/// emits only what that window added, which is the standard incremental
/// scheme. The window bounds the work, so the cost per token does not grow
/// with the length of the response.
struct Detokenizer {
    tokenizer: Arc<Tokenizer>,
    tokens: Vec<u32>,
    prefix_offset: usize,
    read_offset: usize,
}

impl Detokenizer {
    fn new(tokenizer: Arc<Tokenizer>, capacity: usize) -> Self {
        Self {
            tokenizer,
            tokens: Vec::with_capacity(capacity),
            prefix_offset: 0,
            read_offset: 0,
        }
    }

    fn decode(&self, range: std::ops::Range<usize>) -> String {
        self.tokenizer
            .decode(&self.tokens[range], false)
            .unwrap_or_default()
    }

    fn push(&mut self, token: u32) -> String {
        self.tokens.push(token);
        let prefix = self.decode(self.prefix_offset..self.read_offset);
        let whole = self.decode(self.prefix_offset..self.tokens.len());
        // A trailing replacement character means the window ends mid-character
        // and the next token will complete it; hold everything back until it
        // does.
        if whole.len() <= prefix.len() || whole.ends_with('\u{fffd}') {
            return String::new();
        }
        let delta = whole
            .strip_prefix(prefix.as_str())
            .map_or(whole.clone(), str::to_owned);
        self.prefix_offset = self.read_offset;
        self.read_offset = self.tokens.len();
        delta
    }
}

/// The longest suffix of `text` that is a proper prefix of some stop
/// sequence, and so cannot be emitted yet without risking a stop sequence
/// being split across two chunks.
fn held_back_len(text: &str, stop: &[impl AsRef<str>]) -> usize {
    let mut held = 0;
    for sequence in stop {
        let sequence = sequence.as_ref();
        for (end, _) in sequence.char_indices().skip(1) {
            if text.len() >= end && text.is_char_boundary(text.len() - end) {
                let candidate = &text[text.len() - end..];
                if candidate == &sequence[..end] {
                    held = held.max(end);
                }
            }
        }
    }
    held
}

/// Where the earliest stop sequence begins in `text`, and which one it was.
fn earliest_stop<'a>(text: &str, stop: &'a [String]) -> Option<(usize, &'a str)> {
    stop.iter()
        .filter_map(|sequence| {
            text.find(sequence.as_str())
                .map(|at| (at, sequence.as_str()))
        })
        .min_by_key(|&(at, _)| at)
}

/// Everything a completed, non-streaming response carries.
#[derive(Debug, Default)]
pub(crate) struct Collected {
    pub(crate) reasoning: String,
    pub(crate) text: String,
    pub(crate) tool_calls: Vec<ParsedToolCall>,
}

/// One in-flight response.
pub(crate) struct Generation {
    id: RequestId,
    guard: RequestGuard,
    receiver: mpsc::UnboundedReceiver<ClientEvent>,
    detokenizer: Detokenizer,
    dialect: Dialect,
    stop: Vec<String>,
    /// Text decoded but not yet emitted, because it might turn out to be the
    /// beginning of a stop sequence.
    pending: String,
    /// The token that closes the model's reasoning span, if the prompt opened
    /// one.
    think_close: Option<i32>,
    /// Set for a model that frames its reply in typed blocks; then the
    /// block tokens open and close the reasoning span, and are not text.
    blocks: Option<super::BlockMarkup>,
    /// Set for a model that frames its reply as messages to recipients;
    /// then the message tokens open and close spans, and a header names the
    /// span the message's text belongs to.
    headers: Option<super::HeaderMarkup>,
    /// With tools offered to a header model: each tool's parameters and
    /// whether each is a string, which its calls' values are typed by.
    header_schemas: Option<HashMap<String, HashMap<String, bool>>>,
    /// Tools were offered to a block model: its tool call blocks are
    /// parsed rather than passed through as text.
    block_tools: bool,
    /// Where the block router is inside a reply.
    block: BlockState,
    reasoning_open: bool,
    trim_spans: bool,
    /// Set at the start of each span; cleared once that span has emitted
    /// something other than whitespace.
    trim_span_start: bool,
    prompt_tokens: usize,
    completion_tokens: usize,
    finish: Option<Finish>,
    drained: bool,
    /// `Some` scans answer text for `<tool_call>` blocks; taken (and flushed)
    /// exactly once, when the token stream ends.
    tool_parser: Option<ToolCallParser>,
    /// Chunks the tool parser produced beyond the one being returned now.
    queued: VecDeque<Chunk>,
    tool_calls: usize,
}

/// Where a block model's reply is, for the tool call block.
enum BlockState {
    /// In a thinking or text block, or between blocks.
    Content,
    /// After a block header, before its content type: a function name, if
    /// the block turns out to be a tool call.
    Header(String),
    /// In a tool call's JSON body.
    ToolBody { name: String, body: String },
}

impl BlockState {
    /// What an unfinished tool call had produced, as the text it was.
    fn take_raw(&mut self) -> Option<String> {
        match std::mem::replace(self, Self::Content) {
            Self::ToolBody { name, body } => Some(name + &body),
            Self::Header(_) | Self::Content => None,
        }
    }
}

/// A tool call block's body: `{"name": NAME, "args": {..}}`. The name is
/// the JSON's, as in llama.cpp's parser (common/parsers/inkling.cpp), not
/// the one the header repeats.
fn parse_block_call(body: &str) -> Option<ParsedToolCall> {
    let serde_json::Value::Object(mut call) = serde_json::from_str(body.trim()).ok()? else {
        return None;
    };
    let serde_json::Value::String(name) = call.remove("name")? else {
        return None;
    };
    let arguments = match call.remove("args") {
        Some(serde_json::Value::Object(arguments)) => arguments,
        None => serde_json::Map::new(),
        Some(_) => return None,
    };
    Some(ParsedToolCall { name, arguments })
}

impl Generation {
    /// Admit a request and take ownership of its client channel.
    ///
    /// Fails before any response has been written, which is what lets a
    /// streaming handler report admission failures with a real status code
    /// rather than an event.
    pub(crate) fn start(
        state: &AppState,
        spec: GenerationSpec,
        dialect: Dialect,
    ) -> Result<Self, ApiError> {
        if state.decisions {
            return Err(ApiError::bad_request(
                dialect,
                "this is a decision model: it generates no text; use /v1/systemone",
            ));
        }
        // A block model writes a tool call as a block of its own, which the
        // block router reads; the text scanner and the grammar built for
        // `<tool_call>` markup have nothing to find in its output.
        let mut spec = spec;
        // A header model writes a tool call as a message to the tool, which
        // the header router reads, typing values by the offered schemas.
        let header_schemas = match (state.header_markup, spec.tool_parser.take()) {
            (Some(_), Some(parser)) => {
                spec.constraint = None;
                Some(parser.schemas().clone())
            }
            (_, parser) => {
                spec.tool_parser = parser;
                None
            }
        };
        let block_tools = header_schemas.is_some()
            || match state.block_markup {
                Some(blocks) if spec.tool_parser.is_some() => {
                    if blocks.invoke.is_none() {
                        return Err(ApiError::bad_request(
                            dialect,
                            "this model's vocabulary has no tool call block",
                        ));
                    }
                    spec.tool_parser = None;
                    spec.constraint = None;
                    true
                }
                _ => false,
            };
        if spec.max_tokens == 0 {
            return Err(ApiError::bad_request(
                dialect,
                "the output token limit must be positive",
            ));
        }
        if spec.prompt.is_empty() {
            return Err(ApiError::bad_request(
                dialect,
                "the prompt must not be empty",
            ));
        }
        let prompt_tokens = u32::try_from(spec.prompt.len()).map_err(|_| {
            ApiError::new(
                StatusCode::PAYLOAD_TOO_LARGE,
                dialect,
                "the tokenized prompt exceeds the request length representation",
            )
        })?;
        let tokens = spec.prompt.iter().map(|&token| token as i32).collect();
        let id = RequestId(state.next_id.fetch_add(1, Ordering::Relaxed));
        let (sender, receiver) = mpsc::unbounded_channel();
        state
            .clients
            .lock()
            .expect("client map poisoned")
            .insert(id, sender);
        // Announce the wait before blocking on the lock, so the driver loop
        // knows to stand aside rather than reacquire it the instant it
        // finishes a step.
        state.submit_waiters.fetch_add(1, Ordering::AcqRel);
        let placement = state.engine.place_tokens(
            NewRequest {
                id,
                prompt_tokens,
                max_output_tokens: spec.max_tokens,
            },
            tokens,
            spec.images,
            spec.sampling,
            spec.constraint,
        );
        // Cleared once the submission is through, not once a lock is held:
        // `place_tokens` takes each worker's lock in turn to score it and
        // then the chosen worker's to admit, so "queueing" spans the call.
        state.submit_waiters.fetch_sub(1, Ordering::AcqRel);
        let placement = match placement {
            Ok(placement) => placement,
            Err(failure) => {
                state
                    .clients
                    .lock()
                    .expect("client map poisoned")
                    .remove(&id);
                return Err(ApiError::unavailable(dialect, failure.to_string()));
            }
        };
        // How much of this prompt the shared prefix cache already held is the
        // one number that says whether the cache is earning its keep, and it
        // is invisible from the response.
        debug!(
            request = id.0,
            worker = %placement.worker,
            prompt_tokens,
            reused_prefix_tokens = placement.reusable_prefix_tokens,
            "admitted"
        );

        Ok(Self {
            id,
            guard: RequestGuard::new(id, Arc::clone(&state.engine)),
            receiver,
            detokenizer: Detokenizer::new(
                Arc::clone(&state.tokenizer),
                spec.max_tokens.min(4096) as usize,
            ),
            dialect,
            stop: spec.stop,
            pending: String::new(),
            think_close: state.think_close_token,
            blocks: state.block_markup,
            headers: state.header_markup,
            header_schemas,
            block_tools,
            // A header model's reply begins inside its first header: the
            // prompt ends `<|start|>assistant`.
            block: if state.header_markup.is_some() {
                BlockState::Header(String::new())
            } else {
                BlockState::Content
            },
            // A block- or header-framed reply says which span it is in;
            // nothing is open until it does.
            reasoning_open: state.block_markup.is_none()
                && state.header_markup.is_none()
                && spec.thinking
                && state.think_close_token.is_some(),
            trim_spans: spec.trim_spans,
            trim_span_start: spec.trim_spans,
            prompt_tokens: spec.prompt.len(),
            completion_tokens: 0,
            finish: None,
            drained: false,
            tool_parser: spec.tool_parser,
            queued: VecDeque::new(),
            tool_calls: 0,
        })
    }

    pub(crate) fn request_id(&self) -> u64 {
        self.id.0
    }

    pub(crate) fn prompt_tokens(&self) -> usize {
        self.prompt_tokens
    }

    pub(crate) fn completion_tokens(&self) -> usize {
        self.completion_tokens
    }

    /// How generation ended. Only meaningful once [`Self::next`] has returned
    /// `None`; before that it reports `Length`, the reason a response that was
    /// cut short here would carry.
    pub(crate) fn finish(&self) -> Finish {
        self.finish.clone().unwrap_or(Finish::Length)
    }

    /// Route decoded text to the span it belongs to, dropping the whitespace
    /// that opens the span.
    ///
    /// `</think>` is followed by a blank line in this model's markup, so
    /// without this every answer would begin with two newlines the caller did
    /// not ask for. A raw completion opts out: there, the model's output is
    /// the response, verbatim.
    fn chunk(&mut self, text: String) -> Option<Chunk> {
        let text = if self.trim_span_start {
            text.trim_start().to_owned()
        } else {
            text
        };
        if text.is_empty() {
            return None;
        }
        self.trim_span_start = false;
        Some(if self.reasoning_open {
            Chunk::Reasoning(text)
        } else {
            Chunk::Text(text)
        })
    }

    /// How many tool calls have been parsed out of the output so far. What
    /// the dialects' `finish_reason` / `stop_reason` decisions read.
    pub(crate) fn tool_call_count(&self) -> usize {
        self.tool_calls
    }

    /// The next piece of output, or `None` once the response is complete.
    ///
    /// When a tool parser is attached, answer text flows through it: text
    /// that turns out to be a `<tool_call>` block arrives as
    /// [`Chunk::ToolCall`], and text that could still become one is held
    /// back until it is decided.
    pub(crate) async fn next(&mut self) -> Result<Option<Chunk>, ApiError> {
        loop {
            if let Some(chunk) = self.queued.pop_front() {
                return Ok(Some(chunk));
            }
            match self.raw_next().await? {
                Some(Chunk::Text(text)) if self.tool_parser.is_some() => {
                    let parser = self.tool_parser.as_mut().expect("matched above");
                    let mut events = Vec::new();
                    parser.push(&text, &mut events);
                    self.enqueue(events);
                }
                Some(chunk) => return Ok(Some(chunk)),
                None => {
                    // The stream is over; flush what the parser was still
                    // holding, exactly once.
                    if let Some(mut parser) = self.tool_parser.take() {
                        let mut events = Vec::new();
                        parser.finish(&mut events);
                        self.enqueue(events);
                    }
                    if self.queued.is_empty() {
                        return Ok(None);
                    }
                }
            }
        }
    }

    fn enqueue(&mut self, events: Vec<ToolEvent>) {
        for event in events {
            self.queued.push_back(match event {
                ToolEvent::Text(text) => Chunk::Text(text),
                ToolEvent::Call(call) => {
                    self.tool_calls += 1;
                    Chunk::ToolCall(call)
                }
            });
        }
    }

    /// The undecoded pipeline: engine events to span-routed text.
    async fn raw_next(&mut self) -> Result<Option<Chunk>, ApiError> {
        if self.drained {
            return Ok(None);
        }
        loop {
            let event = self.receiver.recv().await;
            let token = match event {
                Some(ClientEvent::Token(token)) => token,
                Some(ClientEvent::Done(reason)) => {
                    self.guard.disarm();
                    self.drained = true;
                    self.finish = Some(match reason {
                        EngineFinish::Eos => Finish::EndOfTurn,
                        EngineFinish::Length => Finish::Length,
                    });
                    // A header model's last call ends with the turn.
                    if self.headers.is_some()
                        && let Some(call) = self.take_header_call()
                    {
                        self.tool_calls += 1;
                        self.queued.push_back(Chunk::ToolCall(call));
                    }
                    // A tool call cut short is not a call: what there is of
                    // it goes out as the text it was.
                    if let Some(raw) = self.block.take_raw() {
                        self.pending.push_str(&raw);
                    }
                    let tail = std::mem::take(&mut self.pending);
                    return Ok(self.chunk(tail));
                }
                Some(ClientEvent::Error(message)) => {
                    self.drained = true;
                    return Err(ApiError::internal(self.dialect, message));
                }
                Some(ClientEvent::Decision(_)) => {
                    self.drained = true;
                    return Err(ApiError::internal(
                        self.dialect,
                        "a generation request received decision scores",
                    ));
                }
                None => {
                    self.drained = true;
                    return Err(ApiError::internal(
                        self.dialect,
                        "the scheduler closed the request without a completion status",
                    ));
                }
            };
            self.completion_tokens += 1;

            // A message token is markup: `<|start|>` ends the message in
            // progress and opens a header, `<|message|>` ends the header,
            // whose recipient says which span the text belongs to, and
            // `<|eom|>` ends the message.
            if let Some(headers) = self.headers {
                if token == headers.start || token == headers.eom {
                    if let Some(call) = self.take_header_call() {
                        self.tool_calls += 1;
                        self.block = if token == headers.start {
                            BlockState::Header(String::new())
                        } else {
                            BlockState::Content
                        };
                        return Ok(Some(Chunk::ToolCall(call)));
                    }
                    if let Some(raw) = self.block.take_raw() {
                        self.pending.push_str(&raw);
                    }
                    if token == headers.start {
                        self.block = BlockState::Header(String::new());
                    }
                    let tail = std::mem::take(&mut self.pending);
                    if let Some(flushed) = self.chunk(tail) {
                        return Ok(Some(flushed));
                    }
                    continue;
                }
                if token == headers.message {
                    if let BlockState::Header(text) =
                        std::mem::replace(&mut self.block, BlockState::Content)
                    {
                        let recipient = text
                            .split_once("to=")
                            .map_or("", |(_, r)| r.trim())
                            .to_owned();
                        match recipient.as_str() {
                            "self" => self.reasoning_open = true,
                            "" | "user" | "commentary" => self.reasoning_open = false,
                            _ if self.header_schemas.is_some() => {
                                self.reasoning_open = false;
                                self.block = BlockState::ToolBody {
                                    name: String::new(),
                                    body: String::new(),
                                };
                            }
                            _ => self.reasoning_open = false,
                        }
                        self.trim_span_start = self.trim_spans;
                    }
                    continue;
                }
                match &mut self.block {
                    BlockState::Header(text) | BlockState::ToolBody { body: text, .. } => {
                        text.push_str(&self.detokenizer.push(token as u32));
                        continue;
                    }
                    BlockState::Content => {}
                }
            }

            // A block token is markup: it ends the span in progress, and a
            // content-type token says which span the next text belongs to.
            if let Some(blocks) = self.blocks {
                if [blocks.header, blocks.thinking, blocks.text, blocks.end].contains(&token) {
                    // The end of a tool call's body: the call, or its text
                    // back if it is not one.
                    if token == blocks.end
                        && let BlockState::ToolBody { name, body } =
                            std::mem::replace(&mut self.block, BlockState::Content)
                    {
                        match parse_block_call(&body) {
                            Some(call) => {
                                self.tool_calls += 1;
                                return Ok(Some(Chunk::ToolCall(call)));
                            }
                            None => {
                                self.pending.push_str(&name);
                                self.pending.push_str(&body);
                            }
                        }
                    }
                    // A header's own text is a function name, and markup
                    // either way: nothing of it belongs to a span.
                    self.block = if token == blocks.header && self.block_tools {
                        BlockState::Header(String::new())
                    } else {
                        BlockState::Content
                    };
                    let tail = std::mem::take(&mut self.pending);
                    let flushed = self.chunk(tail);
                    if token == blocks.thinking {
                        self.reasoning_open = true;
                    } else if token == blocks.text {
                        self.reasoning_open = false;
                    }
                    self.trim_span_start = self.trim_spans;
                    if flushed.is_some() {
                        return Ok(flushed);
                    }
                    continue;
                }
                if self.block_tools && Some(token) == blocks.invoke {
                    let name = match std::mem::replace(&mut self.block, BlockState::Content) {
                        BlockState::Header(name) => name,
                        _ => String::new(),
                    };
                    self.block = BlockState::ToolBody {
                        name,
                        body: String::new(),
                    };
                    continue;
                }
                // Inside a header or a call's body the text is held apart
                // from the spans, where no stop sequence can cut it.
                match &mut self.block {
                    BlockState::Header(text) | BlockState::ToolBody { body: text, .. } => {
                        text.push_str(&self.detokenizer.push(token as u32));
                        continue;
                    }
                    BlockState::Content => {}
                }
            }

            // The reasoning span closes on its special token, or on explicit
            // delimiters (`</think>`, `<tool_call>`) appearing in output.
            if self.reasoning_open && Some(token) == self.think_close {
                let tail = std::mem::take(&mut self.pending);
                let flushed = self.chunk(tail);
                self.reasoning_open = false;
                self.trim_span_start = self.trim_spans;
                if flushed.is_some() {
                    return Ok(flushed);
                }
                continue;
            }

            // The engine carries token ids as `i32`; every one of them is a
            // vocabulary index, so the cast is exact.
            let delta = self.detokenizer.push(token as u32);
            if delta.is_empty() {
                continue;
            }
            self.pending.push_str(&delta);

            if self.reasoning_open && self.headers.is_none() {
                if let Some((pos, close_len)) = self
                    .pending
                    .find("</think>")
                    .map(|p| (p, "</think>".len()))
                    .or_else(|| {
                        self.pending
                            .find("</ifm|think>")
                            .map(|p| (p, "</ifm|think>".len()))
                    })
                {
                    let before: String = self.pending[..pos].to_owned();
                    let rest = &self.pending[pos + close_len..];
                    let after = rest.strip_prefix('\n').unwrap_or(rest).to_owned();
                    self.pending = after;
                    let flushed = self.chunk(before);
                    self.reasoning_open = false;
                    self.trim_span_start = self.trim_spans;
                    if flushed.is_some() {
                        return Ok(flushed);
                    }
                    continue;
                }
                if let Some(pos) = self
                    .pending
                    .find("<tool_call>")
                    .or_else(|| self.pending.find("<ifm|tool_calls>"))
                    .or_else(|| self.pending.find("<ifm|tool_call>"))
                {
                    let before: String = self.pending[..pos].to_owned();
                    let rest = self.pending[pos..].to_owned();
                    self.pending = rest;
                    let flushed = self.chunk(before);
                    self.reasoning_open = false;
                    self.trim_span_start = false;
                    if flushed.is_some() {
                        return Ok(flushed);
                    }
                    continue;
                }
            }

            if let Some((at, sequence)) = earliest_stop(&self.pending, &self.stop) {
                let sequence = sequence.to_owned();
                self.pending.truncate(at);
                let text = std::mem::take(&mut self.pending);
                self.guard.cancel_now();
                self.drained = true;
                self.finish = Some(Finish::StopSequence(sequence));
                return Ok(self.chunk(text));
            }

            let held = if self.reasoning_open && self.headers.is_none() {
                held_back_len(&self.pending, &self.stop).max(held_back_len(
                    &self.pending,
                    &["</think>", "</ifm|think>", "<tool_call>", "<ifm|tool_call>"],
                ))
            } else {
                held_back_len(&self.pending, &self.stop)
            };
            let emit = self.pending.len() - held;
            if emit > 0 {
                let text: String = self.pending.drain(..emit).collect();
                if let Some(chunk) = self.chunk(text) {
                    return Ok(Some(chunk));
                }
            }
        }
    }

    /// The tool call a header model's message body holds, if the router is
    /// in one and it parses; the router is back between messages after.
    fn take_header_call(&mut self) -> Option<ParsedToolCall> {
        let schemas = self.header_schemas.as_ref()?;
        let BlockState::ToolBody { body, .. } = &self.block else {
            return None;
        };
        let call = parse_atem_call(body, schemas)?;
        self.block = BlockState::Content;
        Some(call)
    }

    /// Run to completion, accumulating the reasoning span, the answer, and
    /// any tool calls.
    pub(crate) async fn collect(&mut self) -> Result<Collected, ApiError> {
        let mut collected = Collected::default();
        while let Some(chunk) = self.next().await? {
            match chunk {
                Chunk::Reasoning(part) => collected.reasoning.push_str(&part),
                Chunk::Text(part) => collected.text.push_str(&part),
                Chunk::ToolCall(call) => collected.tool_calls.push(call),
            }
        }
        Ok(collected)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A tool call block's body is the call's JSON; the name is the JSON's
    /// and the arguments its `args` object. Anything else is not a call,
    /// and the router hands it back as text.
    #[test]
    fn a_tool_call_block_parses_to_its_name_and_arguments() {
        let call = parse_block_call(r#" {"name":"get_weather","args":{"city":"Paris","n":2}} "#)
            .expect("a call");
        assert_eq!(call.name, "get_weather");
        assert_eq!(call.arguments_json(), r#"{"city":"Paris","n":2}"#);
        assert_eq!(
            parse_block_call(r#"{"name":"now"}"#)
                .expect("no args")
                .arguments
                .len(),
            0
        );
        for not_a_call in [
            r#"{"name":"f","args":[1]}"#,
            r#"{"args":{}}"#,
            r#"{"name":7,"args":{}}"#,
            r#"{"name":"f","args":{"#,
            "[]",
            "",
        ] {
            assert!(parse_block_call(not_a_call).is_none(), "{not_a_call}");
        }
    }

    #[test]
    fn a_partial_stop_sequence_is_held_back() {
        let stop = vec!["<|end|>".to_owned()];
        assert_eq!(held_back_len("hello <|en", &stop), 4);
        assert_eq!(held_back_len("hello", &stop), 0);
        // A complete match is not "held back"; `earliest_stop` claims it.
        assert_eq!(
            earliest_stop("hello <|end|> more", &stop),
            Some((6, "<|end|>"))
        );
    }

    #[test]
    fn holding_back_never_splits_a_character() {
        // The held-back suffix is measured in bytes, so a multi-byte character
        // adjacent to a stop-sequence prefix must not be sliced through.
        let stop = vec!["世界".to_owned()];
        assert_eq!(held_back_len("你好世", &stop), 3);
        assert_eq!(held_back_len("你好", &stop), 0);
    }

    fn neutral() -> SamplingDefaults {
        SamplingDefaults {
            temperature: 1.0,
            top_p: 1.0,
            min_p: 0.0,
            top_k: 0,
        }
    }

    #[test]
    fn greedy_spellings_normalize_to_the_device_argmax_path() {
        // temperature 0, top_k 1, top_p 0, and min_p 1 are all argmax in
        // disguise; the engine's fast path matches on SamplingParams::GREEDY
        // exactly.
        for (temperature, top_k, top_p, min_p) in [
            (Some(0.0), None, None, None),
            (None, Some(1), None, None),
            (None, None, Some(0.0), None),
            (None, None, None, Some(1.0)),
        ] {
            let params = resolve_sampling(
                Dialect::OpenAi,
                neutral(),
                temperature,
                top_p,
                top_k,
                min_p,
                None,
            )
            .expect("greedy spellings resolve");
            assert_eq!(params, SamplingParams::GREEDY);
        }
    }

    #[test]
    fn a_silent_request_gets_the_server_defaults() {
        let defaults = SamplingDefaults {
            temperature: 0.8,
            top_p: 0.95,
            min_p: 0.05,
            top_k: 20,
        };
        let sampled = resolve_sampling(Dialect::OpenAi, defaults, None, None, None, None, Some(7))
            .expect("defaults resolve");
        assert_eq!(sampled.temperature, 0.8);
        assert_eq!(sampled.top_p, 0.95);
        assert_eq!(sampled.min_p, 0.05);
        assert_eq!(sampled.top_k, 20);
        assert_eq!(sampled.seed, 7);
        let greedy_default = resolve_sampling(
            Dialect::OpenAi,
            SamplingDefaults {
                temperature: 0.0,
                ..neutral()
            },
            None,
            None,
            None,
            None,
            None,
        )
        .expect("defaults resolve");
        assert_eq!(greedy_default, SamplingParams::GREEDY);
    }

    #[test]
    fn out_of_range_sampling_parameters_are_refused() {
        let bad = [
            (Some(2.5), None, None),
            (Some(-0.1), None, None),
            (Some(f32::NAN), None, None),
            (None, Some(1.5), None),
            (None, Some(-0.5), None),
            (None, None, Some(1.5)),
            (None, None, Some(-0.5)),
        ];
        for (temperature, top_p, min_p) in bad {
            assert!(
                resolve_sampling(
                    Dialect::OpenAi,
                    neutral(),
                    temperature,
                    top_p,
                    None,
                    min_p,
                    None
                )
                .is_err(),
                "{temperature:?} {top_p:?} {min_p:?} should be refused"
            );
        }
    }

    #[test]
    fn unpinned_seeds_differ_between_requests() {
        let a = resolve_sampling(
            Dialect::OpenAi,
            neutral(),
            Some(0.8),
            None,
            None,
            None,
            None,
        )
        .expect("resolves");
        let b = resolve_sampling(
            Dialect::OpenAi,
            neutral(),
            Some(0.8),
            None,
            None,
            None,
            None,
        )
        .expect("resolves");
        assert_ne!(a.seed, b.seed, "two unpinned requests drew the same seed");
    }

    #[test]
    fn the_earliest_of_several_stop_sequences_wins() {
        let stop = vec!["END".to_owned(), "STOP".to_owned()];
        assert_eq!(earliest_stop("a STOP b END", &stop), Some((2, "STOP")));
        assert_eq!(earliest_stop("nothing here", &stop), None);
    }
}
