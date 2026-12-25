//! How a model writes a tool call: the markup the grammar enforces and the
//! server's parser reads back.

use std::sync::Arc;

/// The markup of a model's tool calls. Chosen by what its chat template
/// writes, never by the model's name.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum CallSyntax {
    /// Qwen's XML parameters:
    ///
    /// ```text
    /// <tool_call>
    /// <function=NAME>
    /// <parameter=KEY>
    /// VALUE
    /// </parameter>
    /// </function>
    /// </tool_call>
    /// ```
    #[default]
    Xml,
    /// Hunyuan's keys and values, `hy_v4`'s with nothing between the tags.
    ArgTags(Arc<ArgTags>),
    /// Mistral's, the arguments one JSON object, and one such run a call:
    ///
    /// ```text
    /// [TOOL_CALLS]NAME[ARGS]{"KEY": VALUE, ..}
    /// ```
    Json,
}

/// One pair of tags.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Tag {
    pub open: String,
    pub close: String,
}

/// The tags of a turn that calls tools:
///
/// ```text
/// <tool_calls><tool_call>NAME<arg_key>KEY</arg_key><arg_value>VALUE</arg_value>..</tool_call>..</tool_calls>
/// ```
///
/// A checkpoint writes one suffix in every tag, its reasoning's too
/// (`<tool_call:opensource>`), so each tag is a token no other text of the
/// model's is written with.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArgTags {
    /// Around all the calls of a turn.
    pub calls: Tag,
    /// Around one call, whose name follows the opening tag.
    pub call: Tag,
    pub key: Tag,
    pub value: Tag,
    /// Around the reasoning before them.
    pub think: Tag,
}

impl ArgTags {
    /// The tags of a checkpoint that writes `suffix` in them, which may be
    /// empty and otherwise begins with its colon.
    pub fn new(suffix: &str) -> Self {
        let tag = |name: &str| Tag {
            open: format!("<{name}{suffix}>"),
            close: format!("</{name}{suffix}>"),
        };
        Self {
            calls: tag("tool_calls"),
            call: tag("tool_call"),
            key: tag("arg_key"),
            value: tag("arg_value"),
            think: tag("think"),
        }
    }
}

impl CallSyntax {
    /// [`Self::ArgTags`] with this suffix ([`ArgTags::new`]).
    pub fn arg_tags(suffix: &str) -> Self {
        Self::ArgTags(Arc::new(ArgTags::new(suffix)))
    }

    /// Whether the template of this syntax writes text as it is given it and
    /// nothing of its own between the spans: whitespace at a span's ends is
    /// then its author's, in a prompt and in a reply.
    pub const fn is_verbatim(&self) -> bool {
        !matches!(self, Self::Xml)
    }

    /// What ends a parameter's value: a value written as raw text runs to
    /// its first occurrence.
    pub(crate) fn value_close(&self) -> &str {
        match self {
            // No value of JSON arguments is raw text, so none runs to it.
            Self::Xml | Self::Json => XML_VALUE_CLOSE,
            Self::ArgTags(tags) => &tags.value.close,
        }
    }
}

/// llama.cpp's `arg_close` for the XML format,
/// `p.literal("\n</parameter>\n")`.
const XML_VALUE_CLOSE: &str = "\n</parameter>\n";

/// The bytes a [`CallSyntax::value_close`] begins with.
pub(crate) const VALUE_CLOSE_STARTS: [u8; 2] = *b"\n<";

#[cfg(test)]
mod tests {
    use super::*;

    /// The free-text shortcut of [`crate::Vocab`] is built for these bytes
    /// alone; a syntax whose delimiter began with another would lose it.
    #[test]
    fn every_delimiter_begins_with_a_byte_the_vocabulary_knows() {
        for syntax in [CallSyntax::Xml, CallSyntax::Json, CallSyntax::arg_tags("")] {
            assert!(VALUE_CLOSE_STARTS.contains(&syntax.value_close().as_bytes()[0]));
        }
    }
}
