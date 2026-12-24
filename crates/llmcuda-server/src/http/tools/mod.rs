//! Tool calling: definitions in three dialects, one prompt shape, and the
//! parser that turns the model's `<tool_call>` markup back into structured
//! calls.
//!
//! Qwen3.6's template (the GGUF's `tokenizer.chat_template`) speaks the
//! XML-parameter format Qwen3-Coder introduced, and which Qwen3.6 kept:
//!
//! ```text
//! <tool_call>
//! <function=get_weather>
//! <parameter=city>
//! Paris
//! </parameter>
//! </function>
//! </tool_call>
//! ```
//!
//! The parsing rules follow llama.cpp's parser for this format — which it
//! selects by what the template contains rather than by the model's name, so
//! Qwen3.6 takes it (`common/chat.cpp` selects
//! `common_chat_params_init_qwen3_coder`, in
//! `common/parsers/qwen3-coder.cpp`): a parameter
//! whose schema type is `string` takes the raw text between its tags, any
//! other parameter is parsed as JSON, and a call may open with a bare
//! `<function=name>` — for a *known* name only — because the model
//! occasionally omits the `<tool_call>` line. Matching only known names is
//! what keeps prose like `#include <functional>` from being eaten.
//!
//! `hy_v4`'s template writes calls in other markup, which
//! [`llmcuda_grammar::CallSyntax`] describes; the typing is the same.
//!
//! A block that does not parse is returned to the client as plain text
//! rather than dropped: the caller can at least see what the model said.

mod call;
mod definition;
mod parser;
#[cfg(test)]
mod tests;

#[cfg(test)]
use serde_json::{Value, json};
#[cfg(test)]
use std::collections::HashMap;

pub(crate) use call::parse_atem_call;
pub(crate) use definition::{OfferedTools, ToolDefinition, constraint};
pub(crate) use llmcuda_server::sandbox::ToolCall as ParsedToolCall;
pub(crate) use parser::{ToolCallParser, ToolEvent};
