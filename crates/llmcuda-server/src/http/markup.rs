//! The markup of a model's reply: what separates its reasoning from its
//! answer, for the models that say so in typed blocks, in messages, or with
//! a closing tag.

use llmcuda_grammar::CallSyntax;
use tokenizers::Tokenizer;

fn token_id(tokenizer: &Tokenizer, token: &str) -> Option<i32> {
    let id = tokenizer.token_to_id(token)?;
    i32::try_from(id).ok()
}

/// What ends the reasoning span of a model that writes it between tags.
#[derive(Debug)]
pub(crate) struct ReasoningEnd {
    /// The closing tag, in every spelling it may have.
    pub(crate) close: Vec<String>,
    /// What opens a tool call, for a model whose reasoning a call ends too:
    /// the call is not part of either span.
    pub(crate) call: Vec<String>,
}

impl ReasoningEnd {
    /// For a model that writes its calls this way. Qwen's and IFM's
    /// reasoning ends at a call, as in llama.cpp's parser of that format;
    /// that of the models with [`CallSyntax::ArgTags`] only at its closing
    /// tag, as in llama.cpp's and vLLM's (`hy_v4_reasoning_parser.py`).
    pub(crate) fn of(syntax: &CallSyntax) -> Self {
        let own = |texts: &[&str]| texts.iter().map(|&text| text.to_owned()).collect();
        match syntax {
            CallSyntax::Xml => Self {
                close: own(&["</think>", "</ifm|think>"]),
                call: own(&["<tool_call>", "<ifm|tool_calls>", "<ifm|tool_call>"]),
            },
            // The tokens that set these spans off are routed before this is
            // asked (`generate::SpanMarkup`).
            CallSyntax::Json => Self {
                close: own(&["[/THINK]"]),
                call: own(&["[TOOL_CALLS]"]),
            },
            CallSyntax::ArgTags(tags) => Self {
                close: vec![tags.think.close.clone()],
                call: Vec::new(),
            },
        }
    }

    /// The vocabulary entry of the closing tag.
    pub(crate) fn token(&self, tokenizer: &Tokenizer) -> Option<i32> {
        self.close.iter().find_map(|tag| token_id(tokenizer, tag))
    }

    /// Where the first of `ends` begins in `text`, and its length.
    pub(crate) fn find(ends: &[String], text: &str) -> Option<(usize, usize)> {
        ends.iter()
            .find_map(|end| text.find(end.as_str()).map(|at| (at, end.len())))
    }
}

/// The tokens that frame an Inkling reply. The model writes its own turn as
/// blocks, each `<|message_model|>`, a content-type token, the content, and
/// `<|end_message|>`:
///
/// ```text
/// <|message_model|><|content_thinking|>...<|end_message|>
/// <|message_model|><|content_text|>...<|end_message|>
/// ```
///
/// so reasoning and answer are told apart by which block the text is in, not
/// by a closing tag. (llama.cpp `common/parsers/inkling.cpp`,
/// `common_chat_params_init_inkling`.)
#[derive(Debug, Clone, Copy)]
pub(crate) struct BlockMarkup {
    pub(crate) header: i32,
    pub(crate) thinking: i32,
    pub(crate) text: i32,
    pub(crate) end: i32,
    /// Opens a tool call's JSON body; the block's header carries the
    /// function's name before it.
    pub(crate) invoke: Option<i32>,
}

impl BlockMarkup {
    pub(super) fn from_tokenizer(tokenizer: &Tokenizer) -> Option<Self> {
        let id = |token| token_id(tokenizer, token);
        Some(Self {
            header: id("<|message_model|>")?,
            thinking: id("<|content_thinking|>")?,
            text: id("<|content_text|>")?,
            end: id("<|end_message|>")?,
            invoke: id("<|content_invoke_tool_json|>"),
        })
    }
}

/// The tokens that frame a `muse-glimmer` reply. The model writes its turn
/// as messages, each a header naming a recipient, `<|message|>`, the
/// content, and `<|eom|>` — or `<|eot|>`, which ends the turn:
///
/// ```text
/// <|start|>assistant to=self<|message|>...<|eom|>
/// <|start|>assistant to=user<|message|>...<|eot|>
/// <|start|>assistant to=NAME<|message|><atem:function_calls>...<|eom|>
/// ```
///
/// The generation prompt ends `<|start|>assistant`, so a reply begins
/// inside its first header. `self` is reasoning, `user` (or none) the
/// answer, and any other recipient a tool call. (llama.cpp
/// `common/parsers/muse-glimmer.cpp`, `common_chat_params_init_muse_glimmer`.)
#[derive(Debug, Clone, Copy)]
pub(crate) struct HeaderMarkup {
    pub(crate) start: i32,
    pub(crate) message: i32,
    pub(crate) eom: i32,
}

impl HeaderMarkup {
    /// The tokens, for a template that writes messages this way: chosen by
    /// what the template renders, not by the model's name.
    pub(super) fn from_template(tokenizer: &Tokenizer, template: Option<&str>) -> Option<Self> {
        let template = template?;
        if !(template.contains("<|start|>assistant to=") && template.contains("<|eom|>")) {
            return None;
        }
        let id = |token| token_id(tokenizer, token);
        Some(Self {
            start: id("<|start|>")?,
            message: id("<|message|>")?,
            eom: id("<|eom|>")?,
        })
    }
}
