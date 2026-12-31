//! `POST /v1/systemone`: typed decisions from a decision model (`clef`).
//!
//! A decision model generates no text. The prompt is a `state` and a schema of
//! typed questions; the model scores every allowed option of every question
//! in one forward pass, and the answer is a softmax per question.
//!
//! The prompt is built exactly as Cloudflare's `encode_record` builds it in
//! `joint_schema_model.py` (the `Cloudflare/clef-flash` repository): fixed
//! pieces are tokenized **one by one**, without special-token insertion, and
//! the token spans of each question's instructions and each option's
//! description are what the head reads. Tokenizing the whole prompt at once
//! would merge tokens across piece boundaries and move those spans, so the
//! piecewise tokenization is part of the model's contract, not an
//! implementation detail. llama.cpp's `systemone` template in the GGUF
//! encodes the same layout.
//!
//! `images` sit between the `STATE:` prefix and the state, as
//! `_encode_media` places them: one `<|vision_start|><|image_pad|>
//! <|vision_end|>` per image and a newline, each pad expanded to its image's
//! merged-patch count. They are sized as the reference's processor sizes
//! them (`preprocess_hf`: its `smart_resize` and antialiased bicubic
//! stretch), not as the generation path does, up to `--image-max-tokens`.
//!
//! The response body follows the same file's `systemone_answer`.

use std::sync::Arc;

use axum::body::Bytes;
use axum::extract::State;
use axum::response::{IntoResponse, Response};
use serde_json::{Map, Value, json};
use tokenizers::Tokenizer;

use llmcuda_engine::image::SequenceImage;

use super::AppState;
use super::error::{ApiError, Dialect};

use super::vision::{
    EncodedImage, IMAGE_MARKER, Sizing, VisionServing, decode_image_url, expand_images,
    off_the_connections,
};

const DIALECT: Dialect = Dialect::OpenAi;

const SYSTEM_PROMPT: &str = "Read the complete state and schema. Decide every field jointly. \
                             Each answer must be exactly one of that field's allowed options.";

/// Question types, in the order of the head's type embedding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum QuestionKind {
    Noul = 0,
    Choice = 1,
    Score = 2,
}

impl QuestionKind {
    fn parse(s: &str) -> Option<Self> {
        match s {
            "noul" => Some(Self::Noul),
            "choice" => Some(Self::Choice),
            "score" => Some(Self::Score),
            _ => None,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Noul => "noul",
            Self::Choice => "choice",
            Self::Score => "score",
        }
    }
}

/// One question after encoding: its instruction span and its options' spans,
/// all `[start, end)` positions in the final prompt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct EncodedQuestion {
    pub id: String,
    pub kind: QuestionKind,
    pub span: (usize, usize),
    /// `(option_id, span)` in the order the prompt lists them.
    pub options: Vec<(String, (usize, usize))>,
}

/// A whole request, ready for the engine.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct EncodedRecord {
    pub tokens: Vec<i32>,
    pub questions: Vec<EncodedQuestion>,
    /// Where the media tokens [`encode`] was given begin in `tokens`.
    pub media_start: usize,
}

/// `json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)`.
fn compact_sorted(value: &Value) -> String {
    fn sorted(value: &Value) -> Value {
        match value {
            Value::Object(map) => {
                let mut keys: Vec<&String> = map.keys().collect();
                keys.sort();
                let mut out = Map::new();
                for k in keys {
                    out.insert(k.clone(), sorted(&map[k]));
                }
                Value::Object(out)
            }
            Value::Array(items) => Value::Array(items.iter().map(sorted).collect()),
            other => other.clone(),
        }
    }
    serde_json::to_string(&sorted(value)).expect("a serde_json::Value always serializes")
}

/// `render`: strings verbatim, anything else as compact sorted JSON.
fn render(value: &Value) -> String {
    match value {
        Value::String(s) => s.clone(),
        other => compact_sorted(other),
    }
}

/// `question_options`: `(option_id, description)` in prompt order.
fn question_options(
    id: &str,
    kind: QuestionKind,
    q: &Map<String, Value>,
) -> Result<Vec<(String, Value)>, String> {
    let criteria = q.get("criteria").unwrap_or(&Value::Null);
    match kind {
        QuestionKind::Noul => {
            let mut t = Value::String("The proposition is true or the answer is yes.".into());
            let mut f = Value::String("The proposition is false or the answer is no.".into());
            match criteria {
                Value::Null => {}
                Value::Object(c) => {
                    if let Some(v) = c.get("true") {
                        t = v.clone();
                    }
                    if let Some(v) = c.get("false") {
                        f = v.clone();
                    }
                }
                _ => return Err(format!("questions.{id}: \"criteria\" must be an object")),
            }
            Ok(vec![("true".into(), t), ("false".into(), f)])
        }
        QuestionKind::Choice => {
            let Value::Object(c) = criteria else {
                return Err(format!(
                    "questions.{id}: \"criteria\" must be a non-empty object"
                ));
            };
            if c.is_empty() {
                return Err(format!(
                    "questions.{id}: \"criteria\" must be a non-empty object"
                ));
            }
            let mut options: Vec<(String, Value)> =
                c.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
            options.sort_by(|a, b| a.0.cmp(&b.0));
            Ok(options)
        }
        QuestionKind::Score => {
            let Value::Array(levels) = criteria else {
                return Err(format!(
                    "questions.{id}: \"criteria\" must be a non-empty array"
                ));
            };
            if levels.is_empty() {
                return Err(format!(
                    "questions.{id}: \"criteria\" must be a non-empty array"
                ));
            }
            Ok(levels
                .iter()
                .enumerate()
                .map(|(i, v)| (i.to_string(), v.clone()))
                .collect())
        }
    }
}

fn tokens(tokenizer: &Tokenizer, text: &str) -> Result<Vec<i32>, String> {
    let encoding = tokenizer
        .encode(text, false)
        .map_err(|e| format!("tokenizer: {e}"))?;
    Ok(encoding.get_ids().iter().map(|&t| t as i32).collect())
}

/// The request's `images`, decoded; refuses what this server does not
/// serve rather than ignoring it.
///
/// `images` is an array of base64 `data:` URLs. `videos` is refused, and so
/// is `media_kwargs` alongside images — the reference hands it to its
/// processor, so ignoring it would answer a different question.
pub(crate) fn request_images(request: &Map<String, Value>) -> Result<Vec<EncodedImage>, String> {
    let present = |key: &str| {
        request
            .get(key)
            .is_some_and(|v| !v.is_null() && v.as_array().is_none_or(|a| !a.is_empty()))
    };
    if present("videos") {
        return Err("\"videos\" is not supported by this server".into());
    }
    let images = match request.get("images") {
        None | Some(Value::Null) => return Ok(Vec::new()),
        Some(Value::Array(items)) => items,
        Some(_) => return Err("\"images\" must be an array of data: URLs".into()),
    };
    if !images.is_empty()
        && request
            .get("media_kwargs")
            .is_some_and(|v| !v.is_null() && v.as_object().is_none_or(|o| !o.is_empty()))
    {
        return Err(
            "\"media_kwargs\" is not supported by this server; images are sized by \
             --image-max-tokens"
                .into(),
        );
    }
    images
        .iter()
        .enumerate()
        .map(|(i, item)| {
            let Value::String(url) = item else {
                return Err(format!("images[{i}]: must be a data: URL string"));
            };
            let image = decode_image_url(url).map_err(|e| format!("images[{i}]: {e}"))?;
            if image.named.is_some() {
                return Err(format!(
                    "images[{i}]: must be a data: URL; this endpoint does not fetch remote images"
                ));
            }
            Ok(image)
        })
        .collect()
}

/// `_encode_media`: the token span `images` occupy, with placements
/// relative to its first token. Empty, without even the newline, for no
/// images.
pub(crate) fn media(
    tokenizer: &Tokenizer,
    vision: Option<&VisionServing>,
    images: &[EncodedImage],
) -> Result<(Vec<i32>, Vec<SequenceImage>), ApiError> {
    if images.is_empty() {
        return Ok((Vec::new(), Vec::new()));
    }
    let text = format!("{}\n", IMAGE_MARKER.repeat(images.len()));
    let encoding = tokenizer
        .encode(text, false)
        .map_err(|e| ApiError::internal(DIALECT, format!("tokenizer: {e}")))?;
    let tokens = encoding.get_ids().to_vec();
    let (tokens, images) = expand_images(vision, DIALECT, tokens, images, Sizing::Decision)?;
    Ok((tokens.into_iter().map(|t| t as i32).collect(), images))
}

/// `encode_record`, with `media` (see [`media`]) between the prefix and the
/// state.
pub(crate) fn encode(
    tokenizer: &Tokenizer,
    request: &Map<String, Value>,
    max_length: usize,
    media: &[i32],
) -> Result<EncodedRecord, String> {
    let state = request
        .get("state")
        .ok_or_else(|| "\"state\" must be provided".to_string())?;
    let Some(Value::Object(questions)) = request.get("questions") else {
        return Err("\"questions\" must be a non-empty object".into());
    };
    if questions.is_empty() {
        return Err("\"questions\" must be a non-empty object".into());
    }

    let mut schema = tokens(tokenizer, "\n\nSCHEMA FIELDS:\n")?;
    let mut encoded = Vec::with_capacity(questions.len());
    for (index, (id, q)) in questions.iter().enumerate() {
        let Value::Object(q) = q else {
            return Err(format!("questions.{id}: must be an object"));
        };
        let type_name = q.get("type").and_then(Value::as_str).unwrap_or("");
        let kind = QuestionKind::parse(type_name).ok_or_else(|| {
            format!("questions.{id}: \"type\" must be one of: noul, choice, score")
        })?;
        schema.extend(tokens(
            tokenizer,
            &format!(
                "\nFIELD {}\nID: {id}\nTYPE: {}\nINSTRUCTION: ",
                index + 1,
                kind.name()
            ),
        )?);
        let start = schema.len();
        let instructions = match q.get("instructions") {
            None | Some(Value::Null) => Value::String(id.clone()),
            Some(Value::String(s)) if s.is_empty() => Value::String(id.clone()),
            Some(v) => v.clone(),
        };
        schema.extend(tokens(tokenizer, &render(&instructions))?);
        let span = (start, schema.len());
        if span.0 == span.1 {
            return Err(format!(
                "questions.{id}: the instructions must not be empty"
            ));
        }
        schema.extend(tokens(tokenizer, "\nALLOWED OPTIONS:\n")?);
        let mut options = Vec::new();
        for (k, (option_id, description)) in question_options(id, kind, q)?.into_iter().enumerate()
        {
            schema.extend(tokens(tokenizer, &format!("OPTION {}: ", k + 1))?);
            let start = schema.len();
            let mut semantics = Map::new();
            semantics.insert("option_id".into(), Value::String(option_id.clone()));
            if !description.is_null() {
                semantics.insert("description".into(), description);
            }
            schema.extend(tokens(tokenizer, &render(&Value::Object(semantics)))?);
            options.push((option_id, (start, schema.len())));
            schema.extend(tokens(tokenizer, "\n")?);
        }
        schema.extend(tokens(tokenizer, "END FIELD\n")?);
        encoded.push(EncodedQuestion {
            id: id.clone(),
            kind,
            span,
            options,
        });
    }

    let prefix = tokens(
        tokenizer,
        &format!("<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\nSTATE:\n"),
    )?;
    let suffix = tokens(
        tokenizer,
        "\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nJOINT SCHEMA DECISIONS:",
    )?;
    let mut state_ids = tokens(tokenizer, &render(state))?;
    let fixed = prefix.len() + media.len() + schema.len() + suffix.len();
    if fixed > max_length {
        return Err(format!(
            "schema requires {fixed} tokens before state; maximum is {max_length}"
        ));
    }
    state_ids.truncate(max_length - fixed);
    let media_start = prefix.len();
    let offset = media_start + media.len() + state_ids.len();
    for q in &mut encoded {
        q.span = (q.span.0 + offset, q.span.1 + offset);
        for (_, s) in &mut q.options {
            *s = (s.0 + offset, s.1 + offset);
        }
    }
    let mut all = prefix;
    all.extend_from_slice(media);
    all.extend(state_ids);
    all.extend(schema);
    all.extend(suffix);
    Ok(EncodedRecord {
        tokens: all,
        questions: encoded,
        media_start,
    })
}

/// Python's `round(x, 4)` closely enough for a probability in `[0, 1]`.
fn round4(x: f64) -> f64 {
    (x * 1e4).round() / 1e4
}

/// Per-question softmax over the option scores, in the reference's float32.
fn softmax(scores: &[f32]) -> Vec<f64> {
    let max = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let e: Vec<f32> = scores.iter().map(|&s| (s - max).exp()).collect();
    let sum: f32 = e.iter().sum();
    e.iter().map(|&v| f64::from(v / sum)).collect()
}

/// `systemone_answer` for every question, from one score per option in
/// prompt order.
pub(crate) fn answers(
    request: &Map<String, Value>,
    record: &EncodedRecord,
    scores: &[f32],
) -> Result<Value, String> {
    let expected: usize = record.questions.iter().map(|q| q.options.len()).sum();
    if scores.len() != expected {
        return Err(format!(
            "the model returned {} scores for {expected} options",
            scores.len()
        ));
    }
    if scores.iter().any(|s| !s.is_finite()) {
        return Err("the model returned a non-finite score".into());
    }
    let questions = request
        .get("questions")
        .and_then(Value::as_object)
        .expect("encode validated the questions");
    let mut out = Map::new();
    let mut at = 0;
    for q in &record.questions {
        let n = q.options.len();
        let probs = softmax(&scores[at..at + n]);
        at += n;
        let by_id: Vec<(&str, f64)> = q
            .options
            .iter()
            .map(|(id, _)| id.as_str())
            .zip(probs)
            .collect();
        let get = |id: &str| {
            by_id
                .iter()
                .find(|(k, _)| *k == id)
                .map(|(_, p)| *p)
                .unwrap_or(0.0)
        };
        let answer = match q.kind {
            QuestionKind::Noul => json!({"type": "noul", "noul": round4(get("true"))}),
            QuestionKind::Choice => {
                // The reference lists choices in the request's own order.
                let order: Vec<&String> = questions[&q.id]["criteria"]
                    .as_object()
                    .expect("encode validated the criteria")
                    .keys()
                    .collect();
                let mut best = order[0].as_str();
                for k in &order {
                    if get(k) > get(best) {
                        best = k;
                    }
                }
                let mut probabilities = Map::new();
                for k in &order {
                    probabilities.insert((*k).clone(), json!(round4(get(k))));
                }
                json!({
                    "type": "choice",
                    "choice": best,
                    "confidence": round4(get(best)),
                    "probabilities": probabilities,
                })
            }
            QuestionKind::Score => {
                let levels = questions[&q.id]["criteria"]
                    .as_array()
                    .expect("encode validated the criteria");
                let mut score = 0.0;
                let mut confidence: f64 = 0.0;
                let mut legend = Map::new();
                let mut probabilities = Map::new();
                for (i, level) in levels.iter().enumerate() {
                    let p = get(&i.to_string());
                    score += i as f64 * p;
                    confidence = confidence.max(p);
                    legend.insert(i.to_string(), level.clone());
                    probabilities.insert(i.to_string(), json!(round4(p)));
                }
                json!({
                    "type": "score",
                    "score": round4(score),
                    "confidence": round4(confidence),
                    "legend": legend,
                    "probabilities": probabilities,
                })
            }
        };
        out.insert(q.id.clone(), answer);
    }
    Ok(Value::Object(out))
}

/// The handler. Rejects a model without a decision head.
pub(crate) async fn systemone(State(state): State<AppState>, body: Bytes) -> Response {
    match systemone_inner(&state, &body).await {
        Ok(v) => axum::Json(v).into_response(),
        Err(e) => e.into_response(),
    }
}

async fn systemone_inner(state: &AppState, body: &[u8]) -> Result<Value, ApiError> {
    if !state.decisions {
        return Err(ApiError::bad_request(
            DIALECT,
            "this model has no decision head; /v1/systemone needs a decision model such as clef",
        ));
    }
    let request: Value = super::error::parse_body(body, DIALECT)?;
    let Value::Object(request) = request else {
        return Err(ApiError::bad_request(
            DIALECT,
            "the request must be a JSON object",
        ));
    };
    let images = request_images(&request).map_err(|e| ApiError::bad_request(DIALECT, e))?;
    let (media, mut images) = if images.is_empty() {
        (Vec::new(), Vec::new())
    } else {
        let (tokenizer, vision) = (Arc::clone(&state.tokenizer), state.vision.clone());
        let work = move || media(&tokenizer, vision.as_deref(), &images);
        off_the_connections(DIALECT, work).await?
    };
    let record = encode(
        &state.tokenizer,
        &request,
        state.decision_max_length,
        &media,
    )
    .map_err(|e| ApiError::bad_request(DIALECT, e))?;
    for image in &mut images {
        image.placement.start += record.media_start;
    }
    let scores = super::decide::decide(state, &record, images).await?;
    let answers =
        answers(&request, &record, &scores).map_err(|e| ApiError::internal(DIALECT, e))?;
    let model = request
        .get("model")
        .and_then(Value::as_str)
        .map(str::to_owned)
        .unwrap_or_else(|| state.model.to_string());
    Ok(json!({
        "model": model,
        "answers": answers,
        "usage": {"input_tokens": record.tokens.len(), "output_tokens": 0},
    }))
}

#[cfg(test)]
mod tests;
