//! What the engine sends of a request, and what a caller reads.

use super::super::tools::ParsedToolCall;

/// What the scheduler thread sends to a waiting client.
pub(crate) enum ClientEvent {
    /// The request runs, and this many of its prompt's tokens were computed
    /// already. Sent before its first token.
    Begun(u32),
    Token(i32),
    /// A decision request's scores, one per option, sent before its `Done`.
    Decision(Vec<f32>),
    Done(EngineFinish),
    Error(String),
    /// The request asks for more than this server can ever give it.
    Refused(String),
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

/// Everything a completed, non-streaming response carries.
#[derive(Debug, Default)]
pub(crate) struct Collected {
    pub(crate) reasoning: String,
    pub(crate) text: String,
    pub(crate) tool_calls: Vec<ParsedToolCall>,
}

/// Where a block model's reply is, for the tool call block.
pub(super) enum BlockState {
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
    pub(super) fn take_raw(&mut self) -> Option<String> {
        match std::mem::replace(self, Self::Content) {
            Self::ToolBody { name, body } => Some(name + &body),
            Self::Header(_) | Self::Content => None,
        }
    }
}

/// A tool call block's body: `{"name": NAME, "args": {..}}`. The name is
/// the JSON's, as in llama.cpp's parser (common/parsers/inkling.cpp), not
/// the one the header repeats.
pub(super) fn parse_block_call(body: &str) -> Option<ParsedToolCall> {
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
