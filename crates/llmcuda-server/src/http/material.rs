//! Caller's material that is text under another name: documents given as
//! text, and search results. Everything else of theirs this server cannot
//! read is refused by name (see `super::chat`).

use serde_json::Value;

/// The text of a `document` or `search_result` block: its title, source and
/// context where it has them, then what it says. `None` for one that is not
/// text, such as a PDF or a file held elsewhere.
pub(super) fn text_of(block: &Value) -> Option<String> {
    let source = block.get("source");
    let (origin, body) = match block.get("type")?.as_str()? {
        "search_result" => (
            source.and_then(Value::as_str),
            texts(block.get("content")?)?,
        ),
        "document" => {
            let source = source?;
            let body = match source.get("type")?.as_str()? {
                "text" => source.get("data")?.as_str()?.to_owned(),
                "content" => texts(source.get("content")?)?,
                _ => return None,
            };
            (None, body)
        }
        _ => return None,
    };
    let field = |name: &str| block.get(name).and_then(Value::as_str);
    let mut text = String::new();
    for (name, value) in [
        ("Title", field("title")),
        ("Source", origin),
        ("Context", field("context")),
    ] {
        if let Some(value) = value.filter(|value| !value.is_empty()) {
            text.push_str(&format!("{name}: {value}\n"));
        }
    }
    text.push_str(&body);
    Some(text)
}

/// The text of a string, or of a list of nothing but text blocks.
fn texts(content: &Value) -> Option<String> {
    if let Some(text) = content.as_str() {
        return Some(text.to_owned());
    }
    let blocks = content.as_array()?.iter();
    let texts: Option<Vec<&str>> = blocks.map(|block| block.get("text")?.as_str()).collect();
    Some(texts?.join("\n"))
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn a_document_of_text_is_its_title_and_its_text() {
        let plain = json!({
            "type": "document", "title": "Notes", "context": "From 2024.",
            "source": { "type": "text", "media_type": "text/plain", "data": "It rained." },
        });
        let expected = "Title: Notes\nContext: From 2024.\nIt rained.";
        assert_eq!(text_of(&plain).as_deref(), Some(expected));
        let blocks = json!({
            "type": "document", "title": null,
            "source": { "type": "content", "content": [
                { "type": "text", "text": "One." }, { "type": "text", "text": "Two." },
            ] },
        });
        assert_eq!(text_of(&blocks).as_deref(), Some("One.\nTwo."));
    }

    #[test]
    fn what_is_not_text_is_not_read_as_any() {
        for source in [
            json!({ "type": "base64", "media_type": "application/pdf", "data": "JVBERi0=" }),
            json!({ "type": "url", "url": "https://example.com/a.pdf" }),
            json!({ "type": "content", "content": [{ "type": "image", "source": {} }] }),
        ] {
            assert_eq!(
                text_of(&json!({ "type": "document", "source": source })),
                None
            );
        }
    }

    #[test]
    fn a_search_result_names_its_source() {
        let result = json!({
            "type": "search_result", "source": "https://example.com", "title": "Rain",
            "content": [{ "type": "text", "text": "It rained." }],
        });
        let expected = "Title: Rain\nSource: https://example.com\nIt rained.";
        assert_eq!(text_of(&result).as_deref(), Some(expected));
    }
}
