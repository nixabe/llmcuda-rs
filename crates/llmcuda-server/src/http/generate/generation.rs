//! One request, from its placement to its last chunk.

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use std::sync::atomic::Ordering;

use axum::http::StatusCode;
#[cfg(test)]
use llmcuda_engine::EngineExecutionError;
use llmcuda_engine::SamplingParams;
use llmcuda_sched::request::{NewRequest, RequestId};
use tokio::sync::mpsc;
use tracing::debug;

use super::super::AppState;
use super::super::error::{ApiError, Dialect};
use super::super::markup::{BlockMarkup, HeaderMarkup, ReasoningEnd};
use super::super::tools::{ParsedToolCall, ToolCallParser, ToolEvent, parse_atem_call};
use super::admission::{RequestGuard, not_placed};
use super::events::{
    BlockState, Chunk, ClientEvent, Collected, EngineFinish, Finish, parse_block_call,
};
use super::spans::{Ended, Routed, Spans};
use super::text::{Detokenizer, earliest_stop, held_back_len};

/// A prompt that has already been templated and tokenized.
pub(crate) struct GenerationSpec {
    pub(crate) prompt: Vec<u32>,
    /// Preprocessed images paired with their pad spans in `prompt`, built by
    /// `super::super::vision::expand_images`. Empty for a text-only request.
    pub(crate) images: Vec<llmcuda_engine::image::SequenceImage>,
    /// The caller's limit or the operator's; without either the reply goes
    /// on until the model ends it or its slot is full.
    pub(crate) max_tokens: Option<u32>,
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
    /// The caller takes one tool call a turn at most: the reply ends with
    /// its first.
    pub(crate) single_call: bool,
    /// A raw completion: the model's output as it is, whatever markup its
    /// chat replies are framed in.
    pub(crate) raw: bool,
}

/// One in-flight response.
pub(crate) struct Generation {
    guard: RequestGuard,
    receiver: mpsc::UnboundedReceiver<ClientEvent>,
    detokenizer: Detokenizer,
    pub(super) dialect: Dialect,
    pub(super) stop: Vec<String>,
    /// Text decoded but not yet emitted, because it might turn out to be the
    /// beginning of a stop sequence.
    pending: String,
    /// The token that closes the model's reasoning span, if the prompt opened
    /// one.
    think_close: Option<i32>,
    /// The text that closes that span, where it is not written as the token.
    reasoning_end: Arc<ReasoningEnd>,
    /// Set for a model that frames its reply in typed blocks; then the
    /// block tokens open and close the reasoning span, and are not text.
    blocks: Option<BlockMarkup>,
    /// Set for a model that frames its reply as messages to recipients;
    /// then the message tokens open and close spans, and a header names the
    /// span the message's text belongs to.
    headers: Option<HeaderMarkup>,
    /// Set for a model whose reasoning and calls are set off by single
    /// tokens, which open and close the spans.
    spans: Option<Spans>,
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
    /// Prompt tokens that did not have to be computed.
    cached_tokens: usize,
    completion_tokens: usize,
    /// Those of them inside the reasoning span.
    reasoning_tokens: usize,
    /// Whether the slot has room for fewer tokens than were asked for.
    capped: bool,
    single_call: bool,
    /// What this request's ids are made of.
    key: String,
    pub(super) finish: Option<Finish>,
    drained: bool,
    /// `Some` scans answer text for `<tool_call>` blocks; taken (and flushed)
    /// exactly once, when the token stream ends.
    tool_parser: Option<ToolCallParser>,
    /// Chunks the tool parser produced beyond the one being returned now.
    queued: VecDeque<Chunk>,
    pub(super) tool_calls: usize,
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
        let block_markup = state.block_markup.filter(|_| !spec.raw);
        let header_markup = state.header_markup.filter(|_| !spec.raw);
        let span_markup = state.span_markup.filter(|_| !spec.raw);
        // A header model writes a tool call as a message to the tool, which
        // the header router reads, typing values by the offered schemas.
        let header_schemas = match (header_markup, spec.tool_parser.take()) {
            (Some(_), Some(parser)) => {
                spec.constraint = None;
                Some(parser.schemas().clone())
            }
            (_, parser) => {
                spec.tool_parser = parser;
                None
            }
        };
        // Single tokens set such a model's calls off, and the grammar holds
        // what is between them.
        let spans = span_markup.map(|markup| {
            let parser = spec.tool_parser.take();
            Spans::new(markup, parser.map(|parser| parser.schemas().clone()))
        });
        let block_tools = header_schemas.is_some()
            || match block_markup {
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
        let max_tokens = spec
            .max_tokens
            .unwrap_or_else(|| state.reply_room(spec.prompt.len()));
        if max_tokens == 0 {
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
        // These templates write nothing between the spans, so whitespace
        // there is the model's own, and a replayed turn is what it wrote.
        let trim_spans = spec.trim_spans && !state.call_syntax.is_verbatim();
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
        let request = NewRequest {
            id,
            prompt_tokens,
            max_output_tokens: max_tokens,
        };
        #[cfg(not(test))]
        let placement =
            state
                .engine
                .place_tokens(request, tokens, spec.images, spec.sampling, spec.constraint);
        // A worker checks a prompt against the model it is bound to, and a
        // test has no device to bind one on: its request waits without one.
        #[cfg(test)]
        let placement = {
            let _: (Vec<i32>, _) = (tokens, (spec.images, spec.sampling, spec.constraint));
            let placed = state.engine.place(request, &[]);
            placed.map_err(EngineExecutionError::from)
        };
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
                return Err(not_placed(dialect, &failure));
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
            guard: RequestGuard::new(id, Arc::clone(&state.engine), Arc::clone(&state.clients)),
            receiver,
            detokenizer: Detokenizer::new(
                Arc::clone(&state.tokenizer),
                max_tokens.min(4096) as usize,
            ),
            dialect,
            stop: spec.stop,
            pending: String::new(),
            think_close: state.think_close_token,
            reasoning_end: Arc::clone(&state.reasoning_end),
            blocks: block_markup,
            headers: header_markup,
            spans,
            header_schemas,
            block_tools,
            // A header model's reply begins inside its first header: the
            // prompt ends `<|start|>assistant`.
            block: if header_markup.is_some() {
                BlockState::Header(String::new())
            } else {
                BlockState::Content
            },
            // A block- or header-framed reply says which span it is in;
            // nothing is open until it does.
            reasoning_open: block_markup.is_none()
                && header_markup.is_none()
                && span_markup.is_none()
                && spec.thinking
                && state.think_close_token.is_some(),
            trim_spans,
            trim_span_start: trim_spans,
            prompt_tokens: spec.prompt.len(),
            cached_tokens: (placement.reusable_prefix_tokens as usize).min(spec.prompt.len()),
            completion_tokens: 0,
            reasoning_tokens: 0,
            capped: placement.output_ceiling < max_tokens,
            single_call: spec.single_call,
            key: state.key(id.0),
            finish: None,
            drained: false,
            tool_parser: spec.tool_parser,
            queued: VecDeque::new(),
            tool_calls: 0,
        })
    }

    /// What this request's ids are made of: `call_{key}_0`.
    pub(crate) fn key(&self) -> &str {
        &self.key
    }

    pub(crate) fn prompt_tokens(&self) -> usize {
        self.prompt_tokens
    }

    /// Prompt tokens that were computed for an earlier request: what the
    /// router expected until the request runs, and what came of it after.
    pub(crate) fn cached_tokens(&self) -> usize {
        self.cached_tokens
    }

    /// Completion tokens inside the reasoning span, its closing tag not
    /// among them.
    pub(crate) fn reasoning_tokens(&self) -> usize {
        self.reasoning_tokens
    }

    /// Whether the reply was cut off by the end of its slot's context and
    /// not by the caller's limit.
    pub(crate) fn context_ended(&self) -> bool {
        self.capped && self.finish() == Finish::Length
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
        let chunk = self.advance().await?;
        if self.single_call && matches!(chunk, Some(Chunk::ToolCall(_))) {
            self.guard.cancel_now();
            self.drained = true;
            self.finish = Some(Finish::EndOfTurn);
            self.tool_parser = None;
            self.queued.clear();
            self.tool_calls = 1;
        }
        Ok(chunk)
    }

    async fn advance(&mut self) -> Result<Option<Chunk>, ApiError> {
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
                Some(ClientEvent::Begun(reused)) => {
                    self.cached_tokens = (reused as usize).min(self.prompt_tokens);
                    continue;
                }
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
                    match self.spans.as_mut().and_then(Spans::finish) {
                        Some(Ended::Call(call)) => {
                            self.tool_calls += 1;
                            self.queued.push_back(Chunk::ToolCall(call));
                        }
                        Some(Ended::Text(raw)) => self.pending.push_str(&raw),
                        None => {}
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
                Some(ClientEvent::Refused(message)) => {
                    self.drained = true;
                    return Err(ApiError::too_long(self.dialect, message));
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

            if let Some(spans) = self.spans.as_mut() {
                match spans.route(token, &mut self.detokenizer) {
                    Routed::Text => {}
                    Routed::Held => continue,
                    Routed::Turn { ended, reasoning } => {
                        let call = match ended {
                            Some(Ended::Call(call)) => Some(call),
                            Some(Ended::Text(raw)) => {
                                self.pending.push_str(&raw);
                                None
                            }
                            None => None,
                        };
                        let tail = std::mem::take(&mut self.pending);
                        let flushed = self.chunk(tail);
                        self.reasoning_open = reasoning;
                        self.trim_span_start = self.trim_spans;
                        if let Some(call) = call {
                            self.tool_calls += 1;
                            self.queued.push_back(Chunk::ToolCall(call));
                        }
                        if let Some(chunk) = flushed.or_else(|| self.queued.pop_front()) {
                            return Ok(Some(chunk));
                        }
                        continue;
                    }
                }
            }

            // The reasoning span closes on its special token, or on explicit
            // delimiters (`</think>`, `<tool_call>`) appearing in output:
            // `ReasoningEnd` has them.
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

            if self.reasoning_open {
                self.reasoning_tokens += 1;
            }
            // The engine carries token ids as `i32`; every one of them is a
            // vocabulary index, so the cast is exact.
            let delta = self.detokenizer.push(token as u32);
            if delta.is_empty() {
                continue;
            }
            self.pending.push_str(&delta);

            if self.reasoning_open && self.headers.is_none() {
                if let Some((pos, close_len)) =
                    ReasoningEnd::find(&self.reasoning_end.close, &self.pending)
                {
                    self.reasoning_tokens -= 1;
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
                if let Some((pos, _)) = ReasoningEnd::find(&self.reasoning_end.call, &self.pending)
                {
                    self.reasoning_tokens -= 1;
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
                let ends = &self.reasoning_end;
                held_back_len(&self.pending, &self.stop)
                    .max(held_back_len(&self.pending, &ends.close))
                    .max(held_back_len(&self.pending, &ends.call))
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
