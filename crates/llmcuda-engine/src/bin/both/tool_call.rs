//! A tool call for a bench to pick tokens in: one in Qwen's XML, whatever the
//! model writes its own in.

use std::sync::Arc;

use llmcuda_engine::sampling::{SamplingParams, TokenPicker};
use llmcuda_gguf::GgufFile;
use llmcuda_grammar::{
    CallSyntax, JsonSpec, ParamSpec, ToolConstraint, ToolGrammar, ToolSpec, ValueSpec, Vocab,
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// A tool call under way: its grammar, and the tokens that spell its start,
/// one a byte.
pub struct Call {
    grammar: Arc<ToolGrammar>,
    start: Vec<i32>,
}

impl Call {
    /// Of a tool with one argument that is text, `CallSyntax::Xml`.
    pub fn new(file: &GgufFile) -> Result<Self> {
        let pieces = file.get_string_array("tokenizer.ggml.tokens");
        let pieces: Vec<_> = pieces
            .ok_or("no tokens")?
            .iter()
            .map(|piece| spelled(piece))
            .collect();
        let eos = file.get_u32("tokenizer.ggml.eos_token_id");
        let of = |byte: u8| -> Result<i32> {
            let token = pieces.iter().position(|piece| piece[..] == [byte]);
            Ok(token.ok_or("a byte that is no token")? as i32)
        };
        let start = b"<tool_call>\n<function=read>\n<parameter=path>\n";
        let start = start.iter().map(|&byte| of(byte)).collect::<Result<_>>()?;
        let tool = ToolSpec {
            name: "read".into(),
            params: vec![ParamSpec {
                name: "path".into(),
                required: true,
                value: ValueSpec::Text,
                json: JsonSpec::Any,
            }],
        };
        let vocab = Arc::new(Vocab::new(&pieces, eos.as_slice()));
        let grammar = ToolGrammar::new(&CallSyntax::Xml, &[tool], false, vocab);
        Ok(Self {
            grammar: Arc::new(grammar.ok_or("no grammar")?),
            start,
        })
    }

    /// What picks the argument's next token.
    pub fn picker(&self) -> Result<TokenPicker> {
        let mut constraint = ToolConstraint::new(Arc::clone(&self.grammar));
        self.start
            .iter()
            .for_each(|&token| constraint.observe(token));
        if !constraint.is_masking() {
            return Err("the grammar is not in a call".into());
        }
        let constraint = Some(Box::new(constraint));
        Ok(TokenPicker::new(SamplingParams::GREEDY, constraint))
    }
}

/// The bytes of a token in GPT-2's spelling: a byte that prints stands for
/// itself, and the rest in order for the characters from 256 on.
fn spelled(token: &str) -> Vec<u8> {
    let prints = |c: u32| matches!(c, 33..=126 | 161..=172 | 174..=255);
    let hidden = |at: u32| (0..=255).filter(|&c| !prints(c)).nth(at as usize);
    let byte = |c: char| match u32::from(c) {
        c if prints(c) => Some(c as u8),
        c => hidden(c.checked_sub(256)?).map(|c| c as u8),
    };
    // A special token is no such spelling, and is text here.
    let bytes: Option<Vec<u8>> = token.chars().map(byte).collect();
    bytes.unwrap_or_else(|| token.into())
}
