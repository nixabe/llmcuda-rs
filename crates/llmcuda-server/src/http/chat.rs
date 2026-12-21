//! Conversations, and the ChatML prompt Qwen3.6 expects.
//!
//! The GGUF carries a Jinja chat template, which `super::jinja` renders by
//! default. This module writes the same markup directly — what serves under
//! `--no-jinja`, or when the file has no template this engine can use — and
//! pins the result with tests. The parts of the template that are
//! reproduced here are: the merged leading system
//! message, the per-role turn markers, the rule that a reasoning span is
//! replayed only for assistant turns after the last user query, and the
//! generation prompt's open — or pre-closed — `<think>` block.
//!
//! The tool-calling section is reproduced too: the `# Tools` system block,
//! the `<tool_call>`/`<function=`/`<parameter=` markup for replayed calls,
//! and tool results as `<tool_response>` blocks inside user turns. Images
//! are reproduced as the template's `<|vision_start|><|image_pad|>
//! <|vision_end|>` markup, with the decoded pixels carried alongside the
//! text (see `super::vision`); they are only meaningful in user messages,
//! and anywhere else they are refused rather than quietly dropped.

use std::fmt::Write as _;

use serde::Deserialize;
use serde_json::Value;
use tracing::warn;

use super::error::{ApiError, Dialect};
use super::tools::{ParsedToolCall, ToolDefinition};
use super::video::{VIDEO_MARKER, decode_video_url};
use super::vision::{DecodedImage, IMAGE_MARKER, decode_base64_image, decode_image_url};

const IM_START: &str = "<|im_start|>";
const IM_END: &str = "<|im_end|>";

/// Message content in either dialect: a bare string, or a list of typed
/// parts.
#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub(crate) enum Content {
    Text(String),
    Parts(Vec<Part>),
    Single(Part),
}

/// One content part this server knows how to render. `text` is OpenAI chat
/// and Anthropic; `input_text` and `output_text` are the Responses API;
/// `thinking` is a reasoning block being replayed; `tool_use` and
/// `tool_result` are Anthropic's tool blocks being replayed.
#[derive(Debug, Deserialize)]
#[serde(tag = "type")]
pub(crate) enum KnownPart {
    #[serde(rename = "text")]
    Text { text: String },
    #[serde(rename = "input_text")]
    InputText { text: String },
    #[serde(rename = "output_text")]
    OutputText { text: String },
    #[serde(rename = "thinking")]
    Thinking { thinking: String },
    /// Responses API: the parts of a `reasoning` item being replayed. The
    /// model's own prior thinking, handed back so an agentic loop keeps its
    /// chain across a tool call — the same role `thinking` plays for
    /// Anthropic.
    #[serde(rename = "reasoning_text")]
    ReasoningText { text: String },
    /// The model declining, replayed from a previous assistant turn. It is
    /// that turn's text as far as the prompt is concerned.
    #[serde(rename = "refusal")]
    Refusal { refusal: String },
    #[serde(rename = "summary_text")]
    SummaryText { text: String },
    #[serde(rename = "tool_use")]
    ToolUse { name: String, input: Value },
    #[serde(rename = "tool_result")]
    ToolResult {
        #[serde(default)]
        content: Option<Value>,
    },
    /// OpenAI chat: `{"type":"image_url","image_url":{"url":"data:..."}}`.
    #[serde(rename = "image_url")]
    ImageUrl { image_url: ImageUrlField },
    /// Anthropic: `{"type":"image","source":{"type":"base64",...}}`.
    #[serde(rename = "image")]
    Image { source: ImageSource },
    /// Responses API: `{"type":"input_image","image_url":"data:..."}`.
    #[serde(rename = "input_image")]
    InputImage {
        #[serde(default)]
        image_url: Option<String>,
    },
    /// A clip, as llama.cpp's server takes one:
    /// `{"type":"video_url","video_url":{"url":"data:..."}}`.
    #[serde(rename = "video_url")]
    VideoUrl { video_url: VideoField },
    /// The same as `{"type":"input_video","input_video":{"data":"data:..."}}`.
    #[serde(rename = "input_video")]
    InputVideo { input_video: VideoField },
}

/// A video part's field: the URL, or an object with it as `url` or `data`
/// (llama.cpp's server reads `data` first).
#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub(crate) enum VideoField {
    Url(String),
    Object {
        #[serde(default)]
        data: Option<String>,
        #[serde(default)]
        url: Option<String>,
    },
}

impl VideoField {
    fn url(&self) -> Result<&str, String> {
        match self {
            Self::Url(url) => Ok(url),
            Self::Object { data, url } => data
                .as_deref()
                .or(url.as_deref())
                .ok_or_else(|| "a video part needs a `url` or `data`".to_owned()),
        }
    }
}

/// OpenAI's `image_url` field: the documented object, or the bare string
/// some clients send.
#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub(crate) enum ImageUrlField {
    Url(String),
    Object { url: String },
}

impl ImageUrlField {
    fn url(&self) -> &str {
        match self {
            Self::Url(url) | Self::Object { url } => url,
        }
    }
}

/// An Anthropic image source. `media_type` is not needed — the decoder
/// sniffs the container format from the bytes.
#[derive(Debug, Deserialize)]
pub(crate) struct ImageSource {
    #[serde(rename = "type")]
    kind: String,
    #[serde(default)]
    data: Option<String>,
    #[serde(default)]
    url: Option<String>,
}

impl ImageSource {
    fn decode(&self) -> Result<DecodedImage, String> {
        match self.kind.as_str() {
            "base64" => decode_base64_image(
                self.data
                    .as_deref()
                    .ok_or("a base64 image source needs a `data` field")?,
            ),
            "url" => decode_image_url(
                self.url
                    .as_deref()
                    .ok_or("a url image source needs a `url` field")?,
            ),
            kind => Err(format!("image source type `{kind}` is not supported")),
        }
    }
}

/// A content part.
///
/// Anything else — an audio clip, a file reference, a provider's own block —
/// parses as `Other`, and folding decides what it is: content this server
/// cannot read is refused by name, a bare string or a `text` field is taken
/// as text, and the rest is skipped. Letting serde reject it instead would
/// report only that no variant of an untagged enum matched, which tells the
/// caller nothing about what this server cannot do.
#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub(crate) enum Part {
    Known(KnownPart),
    Other(serde_json::Value),
}

/// Content folded down to what the prompt renders.
///
/// Each image part contributes its [`IMAGE_MARKER`] to `text` (so the
/// markup sits exactly where the part sat) and its pixels to `images`, in
/// the same order — which is what lets the pads and the images be zipped
/// back together after tokenization.
#[derive(Debug, Default)]
pub(crate) struct FoldedContent {
    pub(crate) text: String,
    pub(crate) thinking: String,
    pub(crate) tool_calls: Vec<ParsedToolCall>,
    pub(crate) tool_results: Vec<ToolResult>,
    pub(crate) images: Vec<DecodedImage>,
}

/// One tool result, folded to what its `<tool_response>` block renders.
///
/// `text` carries an [`IMAGE_MARKER`] wherever an image block sat and
/// `images` holds those images in the same order, on the same terms as
/// [`FoldedContent`] — the result's own images travel with the result
/// rather than with the message's, because the result renders as its own
/// turn, ahead of any text beside it in the same message.
#[derive(Debug, Default)]
pub(crate) struct ToolResult {
    pub(crate) text: String,
    pub(crate) images: Vec<DecodedImage>,
}

impl ToolResult {
    /// A result that is only text — what every dialect's plain string, and a
    /// `tool` role message's own content, folds to.
    pub(crate) fn text(text: String) -> Self {
        Self {
            text,
            images: Vec::new(),
        }
    }
}

/// Whether a JSON array is a list of typed content blocks rather than data a
/// tool happened to return as an array.
///
/// A Responses `function_call_output` is free-form JSON and is handed to the
/// model as its JSON spelling; only an array that is content gets folded as
/// content, so `[1, 2, 3]` reaches the model as `[1,2,3]`.
pub(crate) fn is_content_blocks(values: &[Value]) -> bool {
    !values.is_empty()
        && values
            .iter()
            .all(|value| value.get("type").and_then(Value::as_str).is_some())
}

/// A `tool_result` block's content: a bare string, or content blocks.
///
/// The blocks are the same content parts every other message carries, so
/// they fold through the same path: text joins, an image contributes its
/// marker and its pixels, a part this server cannot read is refused by name,
/// and a part some provider invented is skipped rather than failing the
/// turn: a tool that returns a screenshot is a normal agent shape, and the
/// model's own template renders vision markup inside a `tool` turn.
fn fold_tool_result(content: Option<&Value>) -> Result<ToolResult, String> {
    let blocks = match content {
        None => return Ok(ToolResult::default()),
        Some(Value::String(text)) => return Ok(ToolResult::text(text.clone())),
        Some(Value::Array(blocks)) => blocks,
        Some(_) => {
            return Err("tool_result `content` must be a string or a list of blocks".to_owned());
        }
    };
    Content::fold_blocks(blocks)
}

/// Content this server must refuse rather than skip.
///
/// The default for an unrecognized part is to skip it, because the parts a
/// provider invents are overwhelmingly its own artifacts — a redacted or
/// signed reasoning block, a trace of a search it ran — and refusing the
/// request over one throws away a conversation this server could have served.
///
/// These are the exception, and the distinction is who the content belongs
/// to. They carry the *caller's* material: a document, a file, audio. This
/// server cannot read any of them, and skipping one means answering about
/// something it never saw — a wrong answer where the 400 is merely an
/// unsupported one.
const CONTENT_THIS_SERVER_CANNOT_READ: &[&str] = &[
    "input_file",
    "file",
    "document",
    "input_audio",
    "audio",
    "output_audio",
    "container_upload",
    // No dialect's video part but `video_url` and `input_video`, which are
    // read (for a model that takes video).
    "video",
];

impl Content {
    fn fold_part(part: &Part, folded: &mut FoldedContent) -> Result<(), String> {
        let (target, value): (_, &str) = match part {
            Part::Known(
                KnownPart::Text { text: value }
                | KnownPart::InputText { text: value }
                | KnownPart::OutputText { text: value }
                | KnownPart::Refusal { refusal: value },
            ) => (&mut folded.text, value.as_str()),
            Part::Known(
                KnownPart::Thinking { thinking: value }
                | KnownPart::ReasoningText { text: value }
                | KnownPart::SummaryText { text: value },
            ) => (&mut folded.thinking, value.as_str()),
            Part::Known(KnownPart::ToolUse { name, input }) => {
                if name.is_empty() || name.contains(['<', '>', '\n']) {
                    return Err("tool_use needs a non-empty, renderable `name`".to_owned());
                }
                let arguments = llmcuda_server::sandbox::parse_arguments(input)
                    .map_err(|failure| format!("tool_use `{name}`: {failure}"))?;
                folded.tool_calls.push(ParsedToolCall {
                    name: name.clone(),
                    arguments,
                });
                return Ok(());
            }
            Part::Known(KnownPart::ToolResult { content }) => {
                folded
                    .tool_results
                    .push(fold_tool_result(content.as_ref())?);
                return Ok(());
            }
            Part::Known(KnownPart::ImageUrl { image_url }) => {
                folded.images.push(decode_image_url(image_url.url())?);
                (&mut folded.text, IMAGE_MARKER)
            }
            Part::Known(KnownPart::Image { source }) => {
                folded.images.push(source.decode()?);
                (&mut folded.text, IMAGE_MARKER)
            }
            Part::Known(KnownPart::InputImage { image_url }) => {
                let url = image_url.as_deref().ok_or(
                    "an `input_image` part needs an `image_url`; file ids are not supported",
                )?;
                folded.images.push(decode_image_url(url)?);
                (&mut folded.text, IMAGE_MARKER)
            }
            Part::Known(
                KnownPart::VideoUrl { video_url: field }
                | KnownPart::InputVideo { input_video: field },
            ) => {
                folded
                    .images
                    .push(DecodedImage::video(decode_video_url(field.url()?)?));
                (&mut folded.text, VIDEO_MARKER)
            }
            Part::Other(value) => {
                let kind = value
                    .get("type")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or("(untyped)");
                if matches!(kind, "tool_use" | "tool_result") {
                    return Err(format!("malformed `{kind}` content block"));
                }
                if CONTENT_THIS_SERVER_CANNOT_READ.contains(&kind) {
                    return Err(format!(
                        "content parts of type `{kind}` are not supported; this server \
                         reads text and images. Dropping one would answer about \
                         something it never saw"
                    ));
                }
                if let Some(text) = value.as_str() {
                    if !folded.text.is_empty() {
                        folded.text.push('\n');
                    }
                    folded.text.push_str(text);
                    return Ok(());
                }
                if let Some(text) = value.get("text").and_then(Value::as_str) {
                    if !folded.text.is_empty() {
                        folded.text.push('\n');
                    }
                    folded.text.push_str(text);
                    return Ok(());
                }
                warn!("skipping content part of type `{kind}`: nothing here produced it");
                return Ok(());
            }
        };
        if !target.is_empty() {
            target.push('\n');
        }
        target.push_str(value);
        Ok(())
    }

    /// Fold content into its text, reasoning, and replayed tool blocks.
    pub(crate) fn fold(&self) -> Result<FoldedContent, String> {
        let mut folded = FoldedContent::default();
        match self {
            Self::Text(text) => {
                folded.text = text.clone();
            }
            Self::Single(part) => {
                Self::fold_part(part, &mut folded)?;
            }
            Self::Parts(parts) => {
                for part in parts {
                    Self::fold_part(part, &mut folded)?;
                }
            }
        }
        Ok(folded)
    }

    /// Fold a list of raw content blocks into one tool result.
    ///
    /// The blocks go through the same [`fold_part`](Self::fold_part) every
    /// other message's content does, so a result's text, images and refusals
    /// all behave the way they do anywhere else.
    pub(crate) fn fold_blocks(blocks: &[Value]) -> Result<ToolResult, String> {
        let parts: Vec<Part> = serde_json::from_value(Value::Array(blocks.to_vec()))
            .map_err(|failure| format!("tool result content blocks do not parse: {failure}"))?;
        let mut folded = FoldedContent::default();
        for part in &parts {
            Self::fold_part(part, &mut folded)?;
        }
        if !folded.tool_calls.is_empty() || !folded.tool_results.is_empty() {
            return Err("a tool result cannot contain tool blocks of its own".to_owned());
        }
        Ok(ToolResult {
            text: folded.text,
            images: folded.images,
        })
    }

    /// Split content into its answer text and its reasoning text, for the
    /// places where tool blocks and images have no meaning.
    pub(crate) fn split(&self) -> Result<(String, String), String> {
        let folded = self.fold()?;
        if !folded.tool_calls.is_empty() || !folded.tool_results.is_empty() {
            return Err(
                "`tool_use` and `tool_result` content blocks are not valid here".to_owned(),
            );
        }
        if !folded.images.is_empty() {
            return Err(image_misplaced().to_owned());
        }
        Ok((folded.text, folded.thinking))
    }

    pub(crate) fn text(&self) -> Result<String, String> {
        self.split().map(|(text, _)| text)
    }
}

/// One conversation turn, after the dialect-specific wrapper is stripped off.
#[derive(Debug)]
pub(crate) enum Turn {
    User(String),
    System(String),
    Assistant {
        reasoning: String,
        content: String,
        tool_calls: Vec<ParsedToolCall>,
    },
    /// Consecutive tool results, which the template renders as one user turn
    /// of `<tool_response>` blocks.
    ToolResults(Vec<String>),
}

#[cfg(test)]
impl Turn {
    pub(crate) fn assistant_text(reasoning: String, content: String) -> Self {
        Self::Assistant {
            reasoning,
            content,
            tool_calls: Vec::new(),
        }
    }
}

/// A conversation ready to render.
#[derive(Debug, Default)]
pub(crate) struct Conversation {
    pub(crate) system: Option<String>,
    pub(crate) turns: Vec<Turn>,
    /// Tools offered to the model. Non-empty adds the template's `# Tools`
    /// system section; the caller's `tool_choice: "none"` simply leaves this
    /// empty while tool history still renders.
    pub(crate) tools: Vec<ToolDefinition>,
    /// Decoded images, in the order their markers appear across the user
    /// turns — the order `expand_images` zips them back to their pads in.
    pub(crate) images: Vec<DecodedImage>,
}

/// The template's tool-format instructions, verbatim from the GGUF's
/// `tokenizer.chat_template`.
const TOOL_INSTRUCTIONS: &str = "\n\nIf you choose to call a function ONLY reply in the \
following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n\
<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\n\
This is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n\
</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the \
specified format: an inner <function=...></function> block must be nested within \
<tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may \
provide optional reasoning for your function call in natural language BEFORE the function \
call, but NOT after\n- If there is no function call available, answer the question like \
normal with your current knowledge and do not tell the user about function calls\n\
</IMPORTANT>";

/// How a replayed call argument appears between its `<parameter>` tags.
///
/// Strings verbatim, containers as JSON, scalars through Python's `str()`
/// (`True`, `None`), as the model's template does under llama.cpp's
/// `common/jinja`.
fn parameter_value(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        Value::Bool(value) => if *value { "True" } else { "False" }.to_owned(),
        Value::Null => "None".to_owned(),
        other => super::jinja::prompt_json(other).expect("JSON values serialize"),
    }
}

impl Conversation {
    /// Render the ChatML prompt, ending with the assistant's generation
    /// prompt.
    ///
    /// `thinking` decides whether that generation prompt leaves the `<think>`
    /// block open for the model to fill, or hands it back already closed and
    /// empty — which is how this model is told to answer without reasoning.
    pub(crate) fn render(&self, thinking: bool) -> String {
        let mut out = String::new();
        let system = self
            .system
            .as_deref()
            .map(str::trim)
            .filter(|system| !system.is_empty());
        if self.tools.is_empty() {
            if let Some(system) = system {
                let _ = write!(out, "{IM_START}system\n{system}{IM_END}\n");
            }
        } else {
            // With tools, the system turn always exists and the caller's own
            // system text follows the tool section.
            let _ = write!(
                out,
                "{IM_START}system\n# Tools\n\nYou have access to the following functions:\n\n<tools>"
            );
            for tool in &self.tools {
                out.push('\n');
                out.push_str(
                    &super::jinja::prompt_json(&tool.wrapper).expect("tool wrappers serialize"),
                );
            }
            out.push_str("\n</tools>");
            out.push_str(TOOL_INSTRUCTIONS);
            if let Some(system) = system {
                let _ = write!(out, "\n\n{system}");
            }
            let _ = writeln!(out, "{IM_END}");
        }
        // An assistant turn replays its reasoning only if it came after the
        // caller's last *question*; earlier reasoning is dropped, exactly as
        // the template drops it. Tool results are not questions — neither a
        // `tool` turn nor a user turn that is one `<tool_response>` block —
        // which is what keeps reasoning replayed across an agentic loop's
        // intermediate steps.
        let last_query = self
            .turns
            .iter()
            .rposition(|turn| match turn {
                Turn::User(content) => {
                    let trimmed = content.trim();
                    !(trimmed.starts_with("<tool_response>")
                        && trimmed.ends_with("</tool_response>"))
                }
                _ => false,
            })
            .unwrap_or(self.turns.len().saturating_sub(1));
        for (index, turn) in self.turns.iter().enumerate() {
            match turn {
                Turn::User(content) => {
                    let _ = write!(out, "{IM_START}user\n{}{IM_END}\n", content.trim());
                }
                Turn::System(content) => {
                    let _ = write!(out, "{IM_START}system\n{}{IM_END}\n", content.trim());
                }
                Turn::Assistant {
                    reasoning,
                    content,
                    tool_calls,
                } => {
                    let content = content.trim();
                    if index > last_query {
                        let _ = write!(
                            out,
                            "{IM_START}assistant\n<think>\n{}\n</think>\n\n{content}",
                            reasoning.trim()
                        );
                    } else {
                        let _ = write!(out, "{IM_START}assistant\n{content}");
                    }
                    for (call_index, call) in tool_calls.iter().enumerate() {
                        if call_index > 0 {
                            out.push('\n');
                        } else if !content.is_empty() {
                            out.push_str("\n\n");
                        }
                        let _ = write!(out, "<tool_call>\n<function={}>\n", call.name);
                        for (key, value) in &call.arguments {
                            let _ = write!(
                                out,
                                "<parameter={key}>\n{}\n</parameter>\n",
                                parameter_value(value)
                            );
                        }
                        out.push_str("</function>\n</tool_call>");
                    }
                    let _ = writeln!(out, "{IM_END}");
                }
                Turn::ToolResults(results) => {
                    let _ = write!(out, "{IM_START}user");
                    for result in results {
                        let _ = write!(
                            out,
                            "\n<tool_response>\n{}\n</tool_response>",
                            result.trim()
                        );
                    }
                    let _ = writeln!(out, "{IM_END}");
                }
            }
        }
        let _ = writeln!(out, "{IM_START}assistant");
        out.push_str(if thinking {
            "<think>\n"
        } else {
            "<think>\n\n</think>\n\n"
        });
        out
    }

    /// Append a tool result, merging into a preceding results turn the way
    /// the template merges consecutive `tool` messages into one user turn.
    ///
    /// The result's images join the conversation's here, which is what keeps
    /// them in render order: a results turn is always pushed before any text
    /// turn from the same message, so its markers come first in the prompt
    /// and its images must come first in the list that zips against them.
    pub(crate) fn push_tool_result(&mut self, result: ToolResult) {
        self.images.extend(result.images);
        if let Some(Turn::ToolResults(results)) = self.turns.last_mut() {
            results.push(result.text);
        } else {
            self.turns.push(Turn::ToolResults(vec![result.text]));
        }
    }
}

/// Reject a role this server has no prompt markup for.
pub(crate) fn unsupported_role(dialect: Dialect, role: &str) -> ApiError {
    ApiError::bad_request(dialect, format!("the `{role}` role is not supported"))
}

/// The refusal for an image anywhere the template has no vision markup for.
///
/// The model's template only places vision markup in user turns; rendering
/// it elsewhere would feed the encoder's output where the model never saw
/// one. A tool result is not an exception to that rule but an instance of
/// it: the template renders one inside a user turn, which is why an image
/// may travel in a `tool_result` block or a `tool` role message.
pub(crate) fn image_misplaced() -> &'static str {
    "image content is only supported in user messages and tool results"
}

/// Reject a `tool_choice` that would require constrained decoding.
///
/// `"auto"` and `"none"` cost nothing to honour. Forcing a call — `required`,
/// `any`, or a named function — is a *guarantee* about the output, and
/// nothing here makes the model start a call: the tool grammar only keeps
/// one well-formed once it begins. A request answered with prose where a
/// call was guaranteed is a wrong answer, not an approximate one.
pub(crate) fn unsupported_tool_choice(dialect: Dialect, choice: &str) -> ApiError {
    ApiError::bad_request(
        dialect,
        format!(
            "`tool_choice` `{choice}` is not supported: forcing a call would require \
             constrained decoding; use `auto` or `none`"
        ),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parts(value: serde_json::Value) -> Content {
        serde_json::from_value(value).expect("content parses")
    }

    #[test]
    fn a_refusal_part_renders_as_the_turn_s_text() {
        // `refusal` is a valid assistant content type, so a harness replaying
        // an assistant turn that contained one must not be refused.
        let folded = parts(serde_json::json!([{"type": "refusal", "refusal": "I can't help."}]))
            .fold()
            .expect("a refusal is content, not an error");
        assert_eq!(folded.text, "I can't help.");
    }

    #[test]
    fn an_unrecognized_part_is_skipped_rather_than_failing_the_turn() {
        // A part a provider invented is its own artifact; the text beside it
        // is the conversation, and it must still serve.
        let folded = parts(serde_json::json!([
            {"type": "text", "text": "before"},
            {"type": "redacted_thinking", "data": "opaque"},
            {"type": "text", "text": "after"},
        ]))
        .fold()
        .expect("an unknown part must not fail the request");
        assert_eq!(folded.text, "before\nafter");
    }

    #[test]
    fn content_the_server_cannot_read_is_still_refused() {
        // The exception, and the reason it is one: these carry the caller's
        // own material. Skipping a document means answering about something
        // never seen, which is worse than saying it is unsupported.
        for kind in ["input_file", "document", "input_audio"] {
            let refused = parts(serde_json::json!([{"type": kind}])).fold();
            assert!(refused.is_err(), "`{kind}` must be refused, not skipped");
        }
    }

    fn user(text: &str) -> Turn {
        Turn::User(text.to_owned())
    }

    fn assistant(reasoning: &str, content: &str) -> Turn {
        Turn::assistant_text(reasoning.to_owned(), content.to_owned())
    }

    #[test]
    fn a_single_question_renders_the_documented_chatml() {
        let conversation = Conversation {
            system: Some("You are terse.".to_owned()),
            turns: vec![user("Hi")],
            tools: Vec::new(),
            images: Vec::new(),
        };
        assert_eq!(
            conversation.render(true),
            "<|im_start|>system\nYou are terse.<|im_end|>\n\
             <|im_start|>user\nHi<|im_end|>\n\
             <|im_start|>assistant\n<think>\n"
        );
    }

    #[test]
    fn thinking_off_hands_back_a_closed_empty_think_block() {
        let conversation = Conversation {
            system: None,
            turns: vec![user("Hi")],
            tools: Vec::new(),
            images: Vec::new(),
        };
        assert_eq!(
            conversation.render(false),
            "<|im_start|>user\nHi<|im_end|>\n\
             <|im_start|>assistant\n<think>\n\n</think>\n\n"
        );
    }

    #[test]
    fn reasoning_before_the_last_question_is_dropped() {
        // Replaying every past reasoning span would grow the prompt without
        // bound and is not what the model was trained to read back.
        let conversation = Conversation {
            system: None,
            turns: vec![user("First"), assistant("pondering", "One"), user("Second")],
            tools: Vec::new(),
            images: Vec::new(),
        };
        let rendered = conversation.render(true);
        assert!(
            !rendered.contains("pondering"),
            "an assistant turn before the last user query must not replay its reasoning"
        );
        assert!(rendered.contains("<|im_start|>assistant\nOne<|im_end|>"));
    }

    #[test]
    fn reasoning_after_the_last_question_is_replayed() {
        let conversation = Conversation {
            system: None,
            turns: vec![user("First"), assistant("pondering", "One")],
            tools: Vec::new(),
            images: Vec::new(),
        };
        assert!(
            conversation
                .render(true)
                .contains("<|im_start|>assistant\n<think>\npondering\n</think>\n\nOne<|im_end|>")
        );
    }

    #[test]
    fn an_empty_system_message_adds_no_turn() {
        let conversation = Conversation {
            system: Some("   ".to_owned()),
            turns: vec![user("Hi")],
            tools: Vec::new(),
            images: Vec::new(),
        };
        assert!(!conversation.render(true).contains("system"));
    }

    #[test]
    fn content_parts_are_joined_and_reasoning_kept_apart() {
        let content: Content = serde_json::from_str(
            r#"[{"type":"thinking","thinking":"why"},{"type":"text","text":"a"},{"type":"text","text":"b"}]"#,
        )
        .expect("content parts should parse");
        assert_eq!(
            content.split().expect("known parts should fold"),
            ("a\nb".to_owned(), "why".to_owned())
        );
    }

    #[test]
    fn a_bare_string_is_content() {
        let content: Content = serde_json::from_str(r#""hello""#).expect("string should parse");
        assert_eq!(
            content.split().expect("a string should fold"),
            ("hello".to_owned(), String::new())
        );
    }

    fn weather_tool() -> ToolDefinition {
        ToolDefinition::from_openai(&serde_json::json!({
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {
                    "type": "object",
                    "properties": { "city": { "type": "string" } },
                },
            },
        }))
        .expect("a well-formed tool parses")
    }

    fn weather_call() -> ParsedToolCall {
        ParsedToolCall {
            name: "get_weather".to_owned(),
            arguments: serde_json::json!({ "city": "Paris", "days": 3 })
                .as_object()
                .expect("object")
                .clone(),
        }
    }

    #[test]
    fn tools_render_the_templates_system_section_with_the_system_text_after() {
        let conversation = Conversation {
            system: Some("Be terse.".to_owned()),
            turns: vec![user("Hi")],
            tools: vec![weather_tool()],
            images: Vec::new(),
        };
        let rendered = conversation.render(true);
        let expected_open = "<|im_start|>system\n# Tools\n\nYou have access to the following \
             functions:\n\n<tools>\n{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", \"description\": \"\", \
             \"parameters\": {\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"string\"}}}}}\
             \n</tools>";
        assert!(rendered.starts_with(expected_open), "{rendered}");
        assert!(rendered.contains("ONLY reply in the following format with NO suffix"));
        assert!(
            rendered.contains("</IMPORTANT>\n\nBe terse.<|im_end|>\n"),
            "the caller's system text must follow the tool section: {rendered}"
        );
    }

    #[test]
    fn a_replayed_tool_call_renders_the_function_parameter_markup() {
        let conversation = Conversation {
            system: None,
            turns: vec![
                user("Weather?"),
                Turn::Assistant {
                    reasoning: String::new(),
                    content: String::new(),
                    tool_calls: vec![weather_call()],
                },
                Turn::ToolResults(vec!["Sunny".to_owned()]),
            ],
            tools: vec![weather_tool()],
            images: Vec::new(),
        };
        let rendered = conversation.render(true);
        // Empty content: the call follows the header with no blank line. The
        // assistant turn is after the last real query, so its (empty)
        // reasoning is replayed, exactly as the template does.
        assert!(
            rendered.contains(
                "<|im_start|>assistant\n<think>\n\n</think>\n\n<tool_call>\n\
                 <function=get_weather>\n<parameter=city>\nParis\n</parameter>\n\
                 <parameter=days>\n3\n</parameter>\n</function>\n</tool_call><|im_end|>\n"
            ),
            "{rendered}"
        );
        assert!(
            rendered
                .contains("<|im_start|>user\n<tool_response>\nSunny\n</tool_response><|im_end|>\n"),
            "{rendered}"
        );
    }

    #[test]
    fn a_call_after_content_gets_a_blank_line_and_parallel_calls_one_newline() {
        let conversation = Conversation {
            system: None,
            turns: vec![
                user("Weather?"),
                Turn::Assistant {
                    reasoning: String::new(),
                    content: "Checking two cities.".to_owned(),
                    tool_calls: vec![weather_call(), weather_call()],
                },
            ],
            tools: Vec::new(),
            images: Vec::new(),
        };
        let rendered = conversation.render(true);
        assert!(
            rendered.contains("Checking two cities.\n\n<tool_call>\n"),
            "{rendered}"
        );
        assert!(
            rendered.contains("</tool_call>\n<tool_call>\n"),
            "{rendered}"
        );
    }

    #[test]
    fn consecutive_tool_results_share_one_user_turn() {
        let conversation = Conversation {
            system: None,
            turns: vec![
                user("Go"),
                Turn::assistant_text(String::new(), "ok".to_owned()),
                Turn::ToolResults(vec!["one".to_owned(), "two".to_owned()]),
            ],
            tools: Vec::new(),
            images: Vec::new(),
        };
        let rendered = conversation.render(true);
        assert!(
            rendered.contains(
                "<|im_start|>user\n<tool_response>\none\n</tool_response>\n\
                 <tool_response>\ntwo\n</tool_response><|im_end|>\n"
            ),
            "{rendered}"
        );
    }

    #[test]
    fn tool_results_do_not_count_as_the_last_query() {
        // The template's multi_step_tool rule: reasoning stays replayed
        // across an agentic loop's tool steps, because a tool response is not
        // a user question.
        let conversation = Conversation {
            system: None,
            turns: vec![
                user("Weather?"),
                Turn::Assistant {
                    reasoning: "let me check".to_owned(),
                    content: String::new(),
                    tool_calls: vec![weather_call()],
                },
                Turn::ToolResults(vec!["Sunny".to_owned()]),
            ],
            tools: Vec::new(),
            images: Vec::new(),
        };
        assert!(
            conversation.render(true).contains("let me check"),
            "reasoning before a tool response must be replayed"
        );
    }

    #[test]
    fn malformed_tool_use_cannot_silently_lose_arguments() {
        for input in [
            serde_json::json!(null),
            serde_json::json!([]),
            serde_json::json!("broken"),
            serde_json::json!("[]"),
            serde_json::json!(42),
        ] {
            assert!(
                parts(serde_json::json!([{"type":"tool_use", "name":"run", "input":input}]))
                    .fold()
                    .is_err()
            );
        }
        for block in [
            serde_json::json!({"type":"tool_use", "input":{}}),
            serde_json::json!({"type":"tool_use", "name":"run"}),
            serde_json::json!({"type":"tool_use", "name":"", "input":{}}),
        ] {
            assert!(parts(serde_json::json!([block])).fold().is_err());
        }
        let folded = parts(serde_json::json!([{"type":"tool_use", "name":"run", "input":"{\"command\":\"echo ok\"}"}])).fold().unwrap();
        assert_eq!(folded.tool_calls[0].arguments["command"], "echo ok");
    }

    #[test]
    fn anthropic_tool_blocks_fold_into_calls_and_results() {
        let content: Content = serde_json::from_str(
            r#"[{"type":"tool_use","id":"tu_1","name":"get_weather","input":{"city":"Paris"}},
                {"type":"text","text":"done"}]"#,
        )
        .expect("tool_use blocks parse");
        let folded = content.fold().expect("tool blocks fold");
        assert_eq!(folded.tool_calls.len(), 1);
        assert_eq!(folded.tool_calls[0].name, "get_weather");
        assert_eq!(folded.text, "done");

        let result: Content = serde_json::from_str(
            r#"[{"type":"tool_result","tool_use_id":"tu_1","content":[{"type":"text","text":"Sunny"}]}]"#,
        )
        .expect("tool_result blocks parse");
        let results = result.fold().expect("results fold").tool_results;
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].text, "Sunny");
        assert!(results[0].images.is_empty());
    }

    #[test]
    fn split_refuses_tool_blocks_where_they_have_no_meaning() {
        let content: Content =
            serde_json::from_str(r#"[{"type":"tool_use","id":"tu_1","name":"f","input":{}}]"#)
                .expect("tool_use blocks parse");
        assert!(content.split().is_err());
    }

    #[test]
    fn non_string_parameter_values_render_as_json() {
        assert_eq!(parameter_value(&serde_json::json!("plain")), "plain");
        assert_eq!(parameter_value(&serde_json::json!(true)), "True");
        assert_eq!(parameter_value(&serde_json::json!(false)), "False");
        assert_eq!(parameter_value(&serde_json::Value::Null), "None");
        assert_eq!(
            parameter_value(&serde_json::json!({ "a": 1 })),
            r#"{"a": 1}"#
        );
    }

    /// A 1x1 red PNG, small enough to inline in every image test.
    const PNG_1X1: &str = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4\
                           2mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==";

    /// A 2x1 PNG, so a test that cares which image landed where can tell it
    /// from [`PNG_1X1`] by its width rather than by trusting the order it
    /// asserts.
    const PNG_2X1: &str = "iVBORw0KGgoAAAANSUhEUgAAAAIAAAABCAIAAAB7QOjdAAAADUlEQVR4\
                           nGNgYPgPRAAFAgH/wSuWnwAAAABJRU5ErkJggg==";

    #[test]
    fn a_tool_result_folds_its_image_to_a_marker_and_its_pixels() {
        // A tool that returns a screenshot. The marker has to sit where the
        // block sat, because that is what the pads zip against.
        let result: Content = serde_json::from_str(&format!(
            r#"[{{"type":"tool_result","tool_use_id":"tu_1","content":[
                {{"type":"text","text":"here is the page"}},
                {{"type":"image","source":{{"type":"base64","media_type":"image/png","data":"{PNG_1X1}"}}}}
            ]}}]"#
        ))
        .expect("a tool_result with an image parses");
        let results = result.fold().expect("the result folds").tool_results;
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].text, format!("here is the page\n{IMAGE_MARKER}"));
        assert_eq!(results[0].images.len(), 1);
        assert_eq!(results[0].images[0].width, 1);
    }

    #[test]
    fn every_dialects_image_block_works_inside_a_tool_result() {
        // Anthropic `image`, OpenAI `image_url` and Responses `input_image`
        // all reach this path, because a tool result folds through the same
        // part folding every other message's content does.
        for block in [
            format!(r#"{{"type":"image","source":{{"type":"base64","data":"{PNG_1X1}"}}}}"#),
            format!(
                r#"{{"type":"image_url","image_url":{{"url":"data:image/png;base64,{PNG_1X1}"}}}}"#
            ),
            format!(r#"{{"type":"input_image","image_url":"data:image/png;base64,{PNG_1X1}"}}"#),
        ] {
            let blocks: Vec<Value> =
                serde_json::from_str(&format!("[{block}]")).expect("block parses");
            let folded = Content::fold_blocks(&blocks).expect("the block folds");
            assert_eq!(folded.text, IMAGE_MARKER, "in {block}");
            assert_eq!(folded.images.len(), 1, "in {block}");
        }
    }

    #[test]
    fn a_tool_result_carrying_something_unreadable_is_still_refused() {
        // The exception the module draws holds inside a tool result too: a
        // document is the caller's own material, and folding it away would
        // answer about something never seen.
        let blocks: Vec<Value> =
            serde_json::from_str(r#"[{"type":"input_file","file_id":"f_1"}]"#).expect("parses");
        assert!(Content::fold_blocks(&blocks).is_err());
    }

    #[test]
    fn a_tool_results_image_joins_the_conversation_ahead_of_a_later_turns() {
        // The ordering rule, and the one that is easy to get wrong: pads and
        // images zip positionally, a results turn renders before any text
        // turn pushed after it, so the result's images must be in the list
        // first. The 2x1 image is the tool result's; the 1x1 is the user's.
        let mut conversation = Conversation::default();
        let blocks: Vec<Value> = serde_json::from_str(&format!(
            r#"[{{"type":"image","source":{{"type":"base64","data":"{PNG_2X1}"}}}}]"#
        ))
        .expect("parses");
        conversation.push_tool_result(Content::fold_blocks(&blocks).expect("folds"));
        conversation
            .images
            .push(decode_base64_image(PNG_1X1).expect("the user's own image decodes"));
        conversation
            .turns
            .push(Turn::User(format!("and this one {IMAGE_MARKER}")));

        assert_eq!(conversation.images.len(), 2);
        assert_eq!(conversation.images[0].width, 2, "the tool result's, first");
        assert_eq!(conversation.images[1].width, 1, "the user's, second");

        let rendered = conversation.render(true);
        assert_eq!(
            rendered.matches(IMAGE_MARKER).count(),
            conversation.images.len(),
            "one marker per image, or the pads misplace every span after: {rendered}"
        );
        let results_at = rendered.find("<tool_response>").expect("a results turn");
        let user_at = rendered.find("and this one").expect("a user turn");
        assert!(results_at < user_at, "results render first: {rendered}");
    }

    #[test]
    fn each_dialects_image_part_folds_to_the_same_marker_and_pixels() {
        let openai = format!(
            r#"[{{"type":"text","text":"look"}},
                {{"type":"image_url","image_url":{{"url":"data:image/png;base64,{PNG_1X1}"}}}}]"#
        );
        let anthropic = format!(
            r#"[{{"type":"text","text":"look"}},
                {{"type":"image","source":{{"type":"base64","media_type":"image/png","data":"{PNG_1X1}"}}}}]"#
        );
        let responses = format!(
            r#"[{{"type":"input_text","text":"look"}},
                {{"type":"input_image","image_url":"data:image/png;base64,{PNG_1X1}"}}]"#
        );
        for body in [openai, anthropic, responses] {
            let content: Content = serde_json::from_str(&body).expect("image parts parse");
            let folded = content.fold().expect("image parts fold");
            assert_eq!(folded.text, format!("look\n{IMAGE_MARKER}"));
            assert_eq!(folded.images.len(), 1);
            assert_eq!(
                (folded.images[0].width, folded.images[0].height),
                (1, 1),
                "{body}"
            );
        }
    }

    #[test]
    fn a_remote_image_url_is_refused_with_the_data_uri_hint() {
        let content: Content = serde_json::from_str(
            r#"[{"type":"image_url","image_url":{"url":"https://example.com/cat.png"}}]"#,
        )
        .expect("the part parses");
        let failure = content.fold().expect_err("remote fetch is refused");
        assert!(failure.contains("does not fetch"), "{failure}");
    }

    #[test]
    fn split_refuses_images_where_only_text_belongs() {
        let content: Content = serde_json::from_str(&format!(
            r#"[{{"type":"input_image","image_url":"data:image/png;base64,{PNG_1X1}"}}]"#
        ))
        .expect("the part parses");
        let failure = content.split().expect_err("split has no image channel");
        assert!(failure.contains("user messages"), "{failure}");
    }

    #[test]
    fn an_unknown_part_is_refused_by_name() {
        // Serde would report only that no variant of an untagged enum
        // matched, which does not tell the caller what this server refused.
        let content: Content = serde_json::from_str(r#"[{"type":"input_file","file_id":"x"}]"#)
            .expect("an unknown part should still parse");
        let failure = content.split().expect_err("a file part should be refused");
        assert!(failure.contains("`input_file`"), "{failure}");
        assert!(failure.contains("not supported"), "{failure}");
    }

    #[test]
    fn a_video_part_folds_to_its_marker() {
        // Its URL is checked as it folds; it is decoded when expanded.
        for part in [
            r#"{"type":"video_url","video_url":{"url":"data:video/mp4;base64,AAAA"}}"#,
            r#"{"type":"input_video","input_video":{"data":"data:video/mp4;base64,AAAA"}}"#,
        ] {
            let content: Content =
                serde_json::from_str(&format!("[{part}]")).expect("the part parses");
            let folded = content.fold().expect("a video folds");
            assert_eq!(folded.text, crate::http::video::VIDEO_MARKER, "{part}");
            assert_eq!(folded.images.len(), 1);
            assert!(folded.images[0].video.is_some());
        }
        let remote: Content = serde_json::from_str(
            r#"[{"type":"video_url","video_url":{"url":"https://example.com/a.mp4"}}]"#,
        )
        .expect("the part parses");
        let failure = remote.fold().expect_err("a remote clip is refused");
        assert!(failure.contains("data:"), "{failure}");
    }

    #[test]
    fn single_object_and_string_array_contents_fold_cleanly() {
        let single_obj: Content =
            serde_json::from_str(r#"{"type":"text","text":"hello single"}"#).unwrap();
        assert_eq!(single_obj.fold().unwrap().text, "hello single");

        let single_untyped: Content = serde_json::from_str(r#"{"text":"hello untyped"}"#).unwrap();
        assert_eq!(single_untyped.fold().unwrap().text, "hello untyped");

        let string_array: Content =
            serde_json::from_str(r#"["hello part 1", "hello part 2"]"#).unwrap();
        assert_eq!(
            string_array.fold().unwrap().text,
            "hello part 1\nhello part 2"
        );
    }

    #[test]
    fn turn_system_renders_system_chatml() {
        let conv = Conversation {
            system: None,
            turns: vec![
                Turn::User("Hi".to_owned()),
                Turn::System("Context injection".to_owned()),
            ],
            tools: Vec::new(),
            images: Vec::new(),
        };
        assert!(
            conv.render(true)
                .contains("<|im_start|>system\nContext injection<|im_end|>\n")
        );
    }
}
