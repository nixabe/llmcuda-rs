//! `/v1/files`, in the shape OpenAI and Meta have it: upload an image or a
//! clip once, and name it by its id in as many requests as need it.
//!
//! A file is kept until it is deleted or the server ends. Only what this
//! server can show its model is taken, so what a file is of is settled when
//! it is uploaded, and its id says it: a part is folded, and its place in the
//! prompt marked, before anything is looked up.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use axum::Json;
use axum::extract::multipart::{MultipartError, MultipartRejection};
use axum::extract::{Multipart, Path, Query, State};
use axum::http::header::CONTENT_LENGTH;
use axum::http::{HeaderMap, StatusCode};
use serde::Deserialize;
use serde_json::{Value, json};
use tracing::{info, warn};

use super::space::{Refused, Staged, unguessable};
use super::{Kind, MOST_INLINE, MOST_STAGED};
use crate::http::error::{ApiError, Dialect};
use crate::http::vision::{EncodedImage, vision_disabled};
use crate::http::{AppState, unix_now, video};

const DIALECT: Dialect = Dialect::OpenAi;

/// Room in an upload's body for its form around the file.
const FORM: u64 = 1 << 20;

/// What an upload's body may hold.
pub(crate) const UPLOAD_LIMIT: usize = (MOST_STAGED + FORM) as usize;

/// The most of a file's name that is kept.
const NAME: usize = 255;

/// The most files in one answer, and what a request that sets none gets.
const PAGE: usize = 10_000;

const IMAGE: &str = "file-image-";
const VIDEO: &str = "file-video-";

/// What the file with this id is of; `None` for an id not given out here.
pub(super) fn kind_of(id: &str) -> Option<Kind> {
    if id.starts_with(IMAGE) {
        Some(Kind::Image)
    } else if id.starts_with(VIDEO) {
        Some(Kind::Video)
    } else {
        None
    }
}

#[derive(Default)]
pub(super) struct Files {
    kept: Mutex<Kept>,
}

#[derive(Default)]
struct Kept {
    by_id: HashMap<String, Stored>,
    /// How many there ever were: their order, which seconds do not give.
    count: u64,
}

#[derive(Clone)]
struct Stored {
    order: u64,
    name: String,
    purpose: String,
    created_at: u64,
    staged: Arc<Staged>,
}

impl Stored {
    fn object(&self, id: &str) -> Value {
        json!({
            "id": id,
            "object": "file",
            "bytes": self.staged.bytes(),
            "created_at": self.created_at,
            "filename": self.name,
            "purpose": self.purpose,
            "status": "uploaded",
        })
    }
}

impl Files {
    fn kept(&self) -> std::sync::MutexGuard<'_, Kept> {
        self.kept.lock().expect("no holder panics")
    }

    /// The file `id`, for a part that takes it for one of `kind`. It stays
    /// while the request uses it, even if it is deleted.
    pub(super) fn open(&self, id: &str, kind: Kind) -> Result<Arc<Staged>, String> {
        let kept = self.kept();
        let stored = kept
            .by_id
            .get(id)
            .ok_or_else(|| format!("there is no file `{id}` here"))?;
        match kind_of(id) {
            Some(of) if of != kind => Err(format!("the file `{id}` is of {}", a(of))),
            _ => Ok(Arc::clone(&stored.staged)),
        }
    }

    fn keep(&self, kind: Kind, name: String, purpose: String, staged: Staged) -> Value {
        let mut kept = self.kept();
        kept.count += 1;
        let prefix = match kind {
            Kind::Image => IMAGE,
            Kind::Video => VIDEO,
        };
        let id = format!("{prefix}{}", unguessable());
        let stored = Stored {
            order: kept.count,
            name,
            purpose,
            created_at: unix_now(),
            staged: Arc::new(staged),
        };
        let object = stored.object(&id);
        kept.by_id.insert(id, stored);
        object
    }

    fn page(&self, asked: &Listing) -> Result<Value, String> {
        let kept = self.kept();
        let after = match &asked.after {
            None => None,
            Some(id) => Some(kept.by_id.get(id).ok_or_else(|| no_such(id))?.order),
        };
        let ascending = match asked.order.as_deref() {
            None | Some("desc") => false,
            Some("asc") => true,
            Some(other) => return Err(format!("`order` is `asc` or `desc`, not `{other}`")),
        };
        let limit = asked.limit.unwrap_or(PAGE);
        if !(1..=PAGE).contains(&limit) {
            return Err(format!("`limit` is from 1 to {PAGE}"));
        }
        let past = |order: u64| match after {
            None => true,
            Some(after) if ascending => order > after,
            Some(after) => order < after,
        };
        let purpose = asked.purpose.as_deref();
        let mut found: Vec<_> = kept
            .by_id
            .iter()
            .filter(|(_, file)| past(file.order) && purpose.is_none_or(|p| p == file.purpose))
            .collect();
        found.sort_unstable_by_key(|(_, file)| file.order);
        if !ascending {
            found.reverse();
        }
        let has_more = found.len() > limit;
        found.truncate(limit);
        Ok(json!({
            "object": "list",
            "first_id": found.first().map(|(id, _)| id),
            "last_id": found.last().map(|(id, _)| id),
            "data": found.iter().map(|(id, file)| file.object(id)).collect::<Vec<_>>(),
            "has_more": has_more,
        }))
    }
}

fn a(kind: Kind) -> &'static str {
    match kind {
        Kind::Image => "an image",
        Kind::Video => "a video",
    }
}

fn no_such(id: &str) -> String {
    format!("there is no file `{id}` here")
}

fn not_found(id: &str) -> ApiError {
    ApiError::new(StatusCode::NOT_FOUND, DIALECT, no_such(id))
}

/// Of a list request, as OpenAI's has it.
#[derive(Debug, Default, Deserialize)]
pub(crate) struct Listing {
    #[serde(default)]
    after: Option<String>,
    #[serde(default)]
    limit: Option<usize>,
    #[serde(default)]
    order: Option<String>,
    #[serde(default)]
    purpose: Option<String>,
}

pub(crate) async fn list(
    State(state): State<AppState>,
    asked: Result<Query<Listing>, axum::extract::rejection::QueryRejection>,
) -> Result<Json<Value>, ApiError> {
    let Query(asked) = asked.map_err(|why| ApiError::bad_request(DIALECT, why.body_text()))?;
    let page = state.media.files.page(&asked);
    page.map(Json)
        .map_err(|why| ApiError::bad_request(DIALECT, why))
}

pub(crate) async fn retrieve(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> Result<Json<Value>, ApiError> {
    let kept = state.media.files.kept();
    let stored = kept.by_id.get(&id).ok_or_else(|| not_found(&id))?;
    Ok(Json(stored.object(&id)))
}

pub(crate) async fn delete(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> Result<Json<Value>, ApiError> {
    let gone = state.media.files.kept().by_id.remove(&id);
    // Its disk is given back here, after the lock.
    gone.ok_or_else(|| not_found(&id))?;
    Ok(Json(json!({ "id": id, "object": "file", "deleted": true })))
}

fn refused(why: &Refused) -> ApiError {
    let status = match why {
        Refused::TooLarge { .. } => StatusCode::PAYLOAD_TOO_LARGE,
        // Meta's answer when its storage is full, too.
        Refused::Full { .. } | Refused::Failed(_) => StatusCode::BAD_REQUEST,
    };
    ApiError::new(status, DIALECT, format!("the file was not taken: {why}"))
}

fn unreadable(why: &MultipartError) -> ApiError {
    let message = format!("the upload could not be read: {}", why.body_text());
    ApiError::new(why.status(), DIALECT, message)
}

pub(crate) async fn upload(
    State(state): State<AppState>,
    headers: HeaderMap,
    form: Result<Multipart, MultipartRejection>,
) -> Result<Json<Value>, ApiError> {
    let bad = |why: String| ApiError::bad_request(DIALECT, why);
    let Some(vision) = state.vision.clone() else {
        return Err(vision_disabled(DIALECT));
    };
    let mut form = form.map_err(|why| bad(why.body_text()))?;
    let media = Arc::clone(&state.media);
    // Said before the file is sent, where its size is.
    let length = headers.get(CONTENT_LENGTH);
    let length = length.and_then(|length| length.to_str().ok()?.parse::<u64>().ok());
    if let Some(length) = length {
        let least = length.saturating_sub(FORM);
        if least > MOST_STAGED {
            return Err(refused(&Refused::TooLarge { most: MOST_STAGED }));
        }
        if !media.space.has_room_for(least) {
            let limit = media.space.limit();
            return Err(refused(&Refused::Full { limit }));
        }
    }
    let (mut purpose, mut file) = (None, None);
    while let Some(mut field) = form.next_field().await.map_err(|e| unreadable(&e))? {
        match field.name().unwrap_or_default() {
            "purpose" => {
                let said = field.text().await.map_err(|e| unreadable(&e))?;
                // `vision` is OpenAI's older word for images.
                if !matches!(said.as_str(), "user_data" | "vision") {
                    return Err(bad(format!(
                        "`purpose` is `user_data` here: files are kept for requests to look at, \
                         not for `{said}`"
                    )));
                }
                purpose = Some(said);
            }
            "file" if file.is_none() => {
                let name: String = field.file_name().unwrap_or("upload").to_owned();
                let name = name.chars().take(NAME).collect::<String>();
                let stopped = |why: Refused| refused(&why);
                let mut incoming = media.space.incoming(MOST_STAGED).map_err(stopped)?;
                while let Some(piece) = field.chunk().await.map_err(|e| unreadable(&e))? {
                    incoming.push(piece).await.map_err(stopped)?;
                }
                file = Some((name, incoming.finish().await.map_err(stopped)?));
            }
            "file" => return Err(bad("an upload is of one `file`".to_owned())),
            other => warn!("`{other}` of an upload is ignored: files are kept until deleted"),
        }
    }
    let purpose = purpose.ok_or_else(|| bad("an upload needs a `purpose`".to_owned()))?;
    let (name, staged) = file.ok_or_else(|| bad("an upload needs a `file`".to_owned()))?;
    let takes_video = vision.video.is_some();
    let looked = move || sort(&staged, takes_video).map(|kind| (kind, staged));
    let looked = tokio::task::spawn_blocking(looked).await;
    let looked = looked.map_err(|why| ApiError::internal(DIALECT, why.to_string()))?;
    let (kind, staged) = looked.map_err(bad)?;
    info!("uploaded {} of {} KB", a(kind), staged.bytes() / 1000);
    Ok(Json(media.files.keep(kind, name, purpose, staged)))
}

/// What a file is of, from what is in it.
fn sort(file: &Staged, takes_video: bool) -> Result<Kind, String> {
    if file.bytes() == 0 {
        return Err("the file is empty".to_owned());
    }
    let guessed = image::ImageReader::open(file.path())
        .and_then(image::ImageReader::with_guessed_format)
        .map_err(|why| format!("the file could not be read: {why}"))?;
    let still = guessed.format().is_some_and(|format| {
        // Of those this build decodes; the others may be `ffmpeg`'s to read.
        format.reading_enabled()
    });
    if still {
        if file.bytes() > MOST_INLINE as u64 {
            let limit = super::space::megabytes(MOST_INLINE as u64);
            return Err(format!("the image is over the limit of {limit}"));
        }
        let bytes = std::fs::read(file.path()).map_err(|why| why.to_string())?;
        return EncodedImage::new(bytes).map(|_| Kind::Image);
    }
    if !takes_video {
        return Err(
            "the file is no image this server reads (PNG, JPEG or WebP), and its model takes \
             no video"
                .to_owned(),
        );
    }
    video::check(file.path())
        .map(|()| Kind::Video)
        .map_err(|why| format!("the file is neither a PNG, JPEG or WebP image nor a video: {why}"))
}
