//! What a chat template takes from Python: `json.dumps` spelling, `str()`,
//! and the string and mapping methods Jinja itself does not define.

use minijinja::value::{Kwargs, Value as JinjaValue, ValueKind};
use minijinja::{Error, ErrorKind, State};
use serde_json::Value;

struct PromptJsonFormatter;

pub(super) fn prompt_string(value: JinjaValue) -> String {
    match value.kind() {
        ValueKind::None => "None".to_owned(),
        ValueKind::Bool => if value.is_true() { "True" } else { "False" }.to_owned(),
        _ => value.to_string(),
    }
}

impl serde_json::ser::Formatter for PromptJsonFormatter {
    fn begin_array_value<W: std::io::Write + ?Sized>(
        &mut self,
        writer: &mut W,
        first: bool,
    ) -> std::io::Result<()> {
        if first {
            Ok(())
        } else {
            writer.write_all(b", ")
        }
    }

    fn begin_object_key<W: std::io::Write + ?Sized>(
        &mut self,
        writer: &mut W,
        first: bool,
    ) -> std::io::Result<()> {
        if first {
            Ok(())
        } else {
            writer.write_all(b", ")
        }
    }

    fn begin_object_value<W: std::io::Write + ?Sized>(
        &mut self,
        writer: &mut W,
    ) -> std::io::Result<()> {
        writer.write_all(b": ")
    }

    fn write_f64<W: std::io::Write + ?Sized>(
        &mut self,
        writer: &mut W,
        value: f64,
    ) -> std::io::Result<()> {
        writer.write_all(float(serde_json::json!(value).to_string()).as_bytes())
    }
}

/// `text`, a number as serde_json writes it, with the exponent as Python and
/// llama.cpp write it: two digits at least, `1e-07`.
fn float(text: String) -> String {
    match text.split_once("e-") {
        Some((digits, exponent)) if exponent.len() == 1 => format!("{digits}e-0{exponent}"),
        _ => text,
    }
}

/// Default JSON spelling observed in llama.cpp's `/apply-template` output.
pub(crate) fn prompt_json(value: &impl serde::Serialize) -> Result<String, serde_json::Error> {
    let mut bytes = Vec::new();
    value.serialize(&mut serde_json::Serializer::with_formatter(
        &mut bytes,
        PromptJsonFormatter,
    ))?;
    Ok(String::from_utf8(bytes).expect("JSON serialization emits UTF-8"))
}

pub(super) fn prompt_tojson(
    value: JinjaValue,
    indent: Option<usize>,
    kwargs: Kwargs,
) -> Result<JinjaValue, Error> {
    let indent = indent.or(kwargs.get("indent")?);
    // Python's json.dumps keywords, as llama.cpp's `common/jinja` takes them.
    let sort_keys: Option<bool> = kwargs.get("sort_keys")?;
    let separators: Option<Vec<String>> = kwargs.get("separators")?;
    let _ensure_ascii: Option<bool> = kwargs.get("ensure_ascii")?;
    kwargs.assert_all_used()?;
    if sort_keys == Some(true) || separators.is_some() {
        let (item, key) = match separators.as_deref() {
            Some([item, key]) => (item.as_str(), key.as_str()),
            Some(_) => {
                return Err(Error::new(
                    ErrorKind::InvalidOperation,
                    "tojson separators must be (item, key)",
                ));
            }
            None => (", ", ": "),
        };
        let value = serde_json::to_value(&value).map_err(|error| {
            Error::new(ErrorKind::InvalidOperation, "cannot serialize prompt JSON")
                .with_source(error)
        })?;
        let mut out = String::new();
        write_json(&value, sort_keys == Some(true), item, key, &mut out);
        return Ok(JinjaValue::from_safe_string(out));
    }
    let encoded = if let Some(indent) = indent {
        let mut bytes = Vec::new();
        let spaces = " ".repeat(indent);
        let mut serializer = serde_json::Serializer::with_formatter(
            &mut bytes,
            serde_json::ser::PrettyFormatter::with_indent(spaces.as_bytes()),
        );
        serde::Serialize::serialize(&value, &mut serializer)
            .map(|()| String::from_utf8(bytes).expect("JSON serialization emits UTF-8"))
    } else {
        prompt_json(&value)
    };
    encoded.map(JinjaValue::from_safe_string).map_err(|error| {
        Error::new(ErrorKind::InvalidOperation, "cannot serialize prompt JSON").with_source(error)
    })
}

/// JSON with chosen separators and, when asked, every object's keys in
/// byte order at every depth: `json.dumps(sort_keys=True, separators=..)`.
/// Strings are escaped as serde_json escapes them, which leaves non-ASCII
/// and HTML characters alone.
fn write_json(value: &Value, sort: bool, item: &str, key: &str, out: &mut String) {
    match value {
        Value::Array(items) => {
            out.push('[');
            for (index, element) in items.iter().enumerate() {
                if index > 0 {
                    out.push_str(item);
                }
                write_json(element, sort, item, key, out);
            }
            out.push(']');
        }
        Value::Object(map) => {
            let mut entries: Vec<(&String, &Value)> = map.iter().collect();
            if sort {
                entries.sort_by(|a, b| a.0.as_bytes().cmp(b.0.as_bytes()));
            }
            out.push('{');
            for (index, (name, element)) in entries.into_iter().enumerate() {
                if index > 0 {
                    out.push_str(item);
                }
                out.push_str(&Value::String(name.clone()).to_string());
                out.push_str(key);
                write_json(element, sort, item, key, out);
            }
            out.push('}');
        }
        Value::Number(number) => out.push_str(&float(number.to_string())),
        scalar => out.push_str(&scalar.to_string()),
    }
}

/// Python's string and mapping methods, which Jinja itself does not define.
pub(super) fn python_method(
    _state: &State,
    object: &JinjaValue,
    name: &str,
    args: &[JinjaValue],
) -> Result<JinjaValue, Error> {
    let text = || -> Result<&str, Error> {
        object.as_str().ok_or_else(|| {
            Error::new(
                ErrorKind::InvalidOperation,
                format!("`{name}` called on a value that is not a string"),
            )
        })
    };
    let cut = |index: usize| args.get(index).and_then(JinjaValue::as_str);
    let needle = |index: usize| -> Result<&str, Error> {
        cut(index).ok_or_else(|| {
            Error::new(
                ErrorKind::InvalidOperation,
                format!("`{name}` needs a string argument"),
            )
        })
    };
    match name {
        "startswith" => Ok(JinjaValue::from(text()?.starts_with(needle(0)?))),
        "endswith" => Ok(JinjaValue::from(text()?.ends_with(needle(0)?))),
        "strip" => Ok(JinjaValue::from(trim(text()?, cut(0), true, true))),
        "lstrip" => Ok(JinjaValue::from(trim(text()?, cut(0), true, false))),
        "rstrip" => Ok(JinjaValue::from(trim(text()?, cut(0), false, true))),
        "upper" => Ok(JinjaValue::from(text()?.to_uppercase())),
        "lower" => Ok(JinjaValue::from(text()?.to_lowercase())),
        "split" => {
            let parts: Vec<JinjaValue> = match cut(0) {
                Some(separator) => text()?
                    .split(separator)
                    .map(|part| JinjaValue::from(part.to_owned()))
                    .collect(),
                None => text()?
                    .split_whitespace()
                    .map(|part| JinjaValue::from(part.to_owned()))
                    .collect(),
            };
            Ok(JinjaValue::from(parts))
        }
        "format" => format(text()?, args).map(JinjaValue::from),
        "items" if object.kind() == ValueKind::Map => {
            let mut pairs = Vec::new();
            for key in object.try_iter()? {
                let value = object.get_item(&key)?;
                pairs.push(JinjaValue::from(vec![key, value]));
            }
            Ok(JinjaValue::from(pairs))
        }
        "get" if object.kind() == ValueKind::Map => {
            let key = args.first().cloned().unwrap_or(JinjaValue::UNDEFINED);
            let found = object.get_item(&key).unwrap_or(JinjaValue::UNDEFINED);
            Ok(if found.is_undefined() {
                args.get(1).cloned().unwrap_or(JinjaValue::from(()))
            } else {
                found
            })
        }
        other => Err(Error::new(
            ErrorKind::UnknownMethod,
            format!("this engine has no `{other}` method for chat templates"),
        )),
    }
}

/// `str.format` with arguments by position: `{}` takes the next one. A field
/// that names one or formats it is refused rather than left in the prompt.
fn format(text: &str, args: &[JinjaValue]) -> Result<String, Error> {
    let refuse = |what: String| Error::new(ErrorKind::InvalidOperation, what);
    let mut args = args.iter();
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars();
    while let Some(ch) = chars.next() {
        if !matches!(ch, '{' | '}') {
            out.push(ch);
            continue;
        }
        match (ch, chars.next()) {
            (_, Some(next)) if next == ch => out.push(ch),
            ('{', Some('}')) => {
                let arg = args.next().ok_or_else(|| {
                    refuse(format!("`format` has too few arguments for `{text}`"))
                })?;
                out.push_str(&prompt_string(arg.clone()));
            }
            _ => {
                return Err(refuse(format!(
                    "`format` takes only plain `{{}}` fields here, not those of `{text}`"
                )));
            }
        }
    }
    Ok(out)
}

/// Python's `strip` family: a set of characters to remove, or whitespace.
fn trim(text: &str, chars: Option<&str>, start: bool, end: bool) -> String {
    let mut slice = text;
    match chars {
        Some(chars) => {
            if start {
                slice = slice.trim_start_matches(|ch| chars.contains(ch));
            }
            if end {
                slice = slice.trim_end_matches(|ch| chars.contains(ch));
            }
        }
        None => {
            if start {
                slice = slice.trim_start();
            }
            if end {
                slice = slice.trim_end();
            }
        }
    }
    slice.to_owned()
}
