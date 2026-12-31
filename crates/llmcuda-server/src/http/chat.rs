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
use super::vision::{EncodedImage, IMAGE_MARKER, decode_base64_image, decode_image_url};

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
    ToolUse {
        #[serde(default)]
        id: Option<String>,
        name: String,
        input: Value,
    },
    #[serde(rename = "tool_result")]
    ToolResult {
        #[serde(default)]
        tool_use_id: Option<String>,
        #[serde(default)]
        content: Option<Value>,
        #[serde(default)]
        is_error: Option<bool>,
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
    /// The same as `{"type":"input_video","input_video":{"data":"data:..."}}`,
    /// also llama.cpp's, or as Meta's Responses API has it, after OpenAI's
    /// `input_image`: `{"type":"input_video","video_url":"data:..."}`.
    #[serde(rename = "input_video")]
    InputVideo {
        #[serde(default)]
        input_video: Option<VideoField>,
        #[serde(default)]
        video_url: Option<VideoField>,
    },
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

    fn decode(&self) -> Result<EncodedImage, String> {
        decode_video_url(self.url()?).map(EncodedImage::video)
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
    fn decode(&self) -> Result<EncodedImage, String> {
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
    /// The id of each of `tool_calls`, where the block had one.
    pub(crate) call_ids: Vec<Option<String>>,
    pub(crate) tool_results: Vec<ToolResult>,
    pub(crate) images: Vec<EncodedImage>,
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
    pub(crate) images: Vec<EncodedImage>,
    /// The id of the call it answers.
    pub(crate) call_id: Option<String>,
}

impl ToolResult {
    /// A result that is only text — what every dialect's plain string, and a
    /// `tool` role message's own content, folds to.
    pub(crate) fn text(text: String) -> Self {
        Self {
            text,
            ..Self::default()
        }
    }

    /// Say that the call failed, in the words `llmcuda_server::sandbox` has
    /// for it: no template here has a mark of its own, and an error's text
    /// alone can read like an answer.
    fn mark_failed(&mut self) {
        let said = "Tool execution reported an error.";
        // As `sandbox` writes a failed result's blocks itself.
        if self.text.starts_with(said) {
            return;
        }
        self.text = if self.text.is_empty() {
            said.to_owned()
        } else {
            format!("{said}\n{}", self.text)
        };
    }

    /// The same result, as the answer to the call with this id.
    pub(crate) fn answering(mut self, call_id: Option<String>) -> Self {
        self.call_id = call_id;
        self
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

/// The parts this server does read that are not text. One that did not parse
/// as such is refused, for skipping it would answer about something never
/// seen.
const MEDIA: &[&str] = &[
    "image_url",
    "image",
    "input_image",
    "video_url",
    "input_video",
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
            Part::Known(KnownPart::ToolUse { id, name, input }) => {
                if name.is_empty() || name.contains(['<', '>', '\n']) {
                    return Err("tool_use needs a non-empty, renderable `name`".to_owned());
                }
                let arguments = llmcuda_server::sandbox::parse_arguments(input)
                    .map_err(|failure| format!("tool_use `{name}`: {failure}"))?;
                folded.tool_calls.push(ParsedToolCall {
                    name: name.clone(),
                    arguments,
                });
                folded.call_ids.push(id.clone());
                return Ok(());
            }
            Part::Known(KnownPart::ToolResult {
                tool_use_id,
                content,
                is_error,
            }) => {
                let mut result = fold_tool_result(content.as_ref())?;
                if *is_error == Some(true) {
                    result.mark_failed();
                }
                folded
                    .tool_results
                    .push(result.answering(tool_use_id.clone()));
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
            Part::Known(KnownPart::VideoUrl { video_url }) => {
                folded.images.push(video_url.decode()?);
                (&mut folded.text, VIDEO_MARKER)
            }
            Part::Known(KnownPart::InputVideo {
                input_video,
                video_url,
            }) => {
                let field = input_video.as_ref().or(video_url.as_ref()).ok_or(
                    "an `input_video` part needs a `video_url`; file ids are not supported",
                )?;
                folded.images.push(field.decode()?);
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
                if MEDIA.contains(&kind) {
                    return Err(format!(
                        "malformed `{kind}` content part: it does not say what to look at"
                    ));
                }
                if let Some(text) = super::material::text_of(value) {
                    if !folded.text.is_empty() {
                        folded.text.push('\n');
                    }
                    folded.text.push_str(&text);
                    return Ok(());
                }
                // A result that names tools to load; all of them are offered
                // from the start here.
                if let ("tool_reference", Some(name)) = (kind, value.get("tool_name")) {
                    if !folded.text.is_empty() {
                        folded.text.push('\n');
                    }
                    folded.text.push_str(name.as_str().unwrap_or_default());
                    return Ok(());
                }
                if CONTENT_THIS_SERVER_CANNOT_READ.contains(&kind) {
                    return Err(format!(
                        "content parts of type `{kind}` are not supported; this server \
                         reads text and images (a `document` only as text). Dropping one would answer about \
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
            call_id: None,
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
    pub(crate) images: Vec<EncodedImage>,
    /// The caller's ids of the calls of an assistant turn, and of the calls
    /// that a turn of results answers, each beside the turn's index and in
    /// the turn's order. See [`Self::ids_of`].
    pub(crate) call_ids: Vec<(usize, Option<String>)>,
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
        self.identify([result.call_id]);
    }

    /// Note the ids of the calls just added to the last turn.
    pub(crate) fn identify(&mut self, ids: impl IntoIterator<Item = Option<String>>) {
        let turn = self.turns.len().saturating_sub(1);
        self.call_ids.extend(ids.into_iter().map(|id| (turn, id)));
    }

    /// The ids of turn `index`'s `count` calls or results, if the caller
    /// gave every one of them.
    pub(crate) fn ids_of(&self, index: usize, count: usize) -> Option<Vec<&str>> {
        let ids: Option<Vec<&str>> = self
            .call_ids
            .iter()
            .filter(|(turn, _)| *turn == index)
            .map(|(_, id)| id.as_deref())
            .collect();
        ids.filter(|ids| ids.len() == count)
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
mod tests;
