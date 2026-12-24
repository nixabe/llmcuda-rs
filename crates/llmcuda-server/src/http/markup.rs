//! The markup of a model's reply: what separates its reasoning from its
//! answer, for the models that say so in typed blocks or in messages.

use tokenizers::Tokenizer;

fn token_id(tokenizer: &Tokenizer, token: &str) -> Option<i32> {
    let id = tokenizer.token_to_id(token)?;
    i32::try_from(id).ok()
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
