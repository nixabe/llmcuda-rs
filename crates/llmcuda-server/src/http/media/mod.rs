//! Media a request does not hold ready to use: what it names by URL or by
//! the id of an uploaded file, and clips, which `ffmpeg` has to read from a
//! file.
//!
//! A part folds without looking further than itself ([`part`]) into an
//! [`EncodedImage`] that may be [`Named`] only. [`Media::bring`] then brings
//! in all of a request's before its prompt is expanded, on a server that has
//! a tower for them; nothing is fetched or read for a request that will be
//! refused.

mod fetch;
pub(crate) mod files;
pub(crate) mod part;
mod space;

use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use tokio::task::JoinSet;
use tracing::info;

use super::error::{ApiError, Dialect};
use super::video::EncodedVideo;
use super::vision::{EncodedImage, VisionServing, refuse_unseen};
use fetch::Fetcher;
use files::Files;
use space::Space;

pub(crate) use space::Staged;

/// The most one image or clip may hold that is inside a request or that a
/// URL gives an image of: 50 MB, as Meta's API has it. A request may be as
/// large as one such clip takes in base64 and [`BESIDE`].
pub(crate) const MOST_INLINE: usize = 50_000_000;

/// What a request may hold beside a clip of [`MOST_INLINE`].
const BESIDE: usize = 8 << 20;

/// The most a request's body may hold. It is in memory whole, and its text
/// once more while it is read, so what is larger than this is to be uploaded
/// ([`files`]) or named by URL, neither of which is ever in memory.
pub(crate) const BODY_LIMIT: usize = MOST_INLINE.div_ceil(3) * 4 + BESIDE;

/// The most an uploaded file or a clip behind a URL may hold: 1 GiB, as
/// Meta's Files API has it.
pub(crate) const MOST_STAGED: u64 = 1 << 30;

/// The longest a request waits for all it names by URL.
const PATIENCE: Duration = Duration::from_secs(120);

/// What `--media-urls` and `--media-disk` configure.
#[derive(Debug, Clone, Copy)]
pub struct MediaConfig {
    /// Whether URLs a request names are fetched.
    pub urls: bool,
    /// Disk for uploaded files and fetched clips.
    pub disk: u64,
}

/// What a part is of.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Kind {
    Image,
    Video,
}

impl Kind {
    fn name(self) -> &'static str {
        match self {
            Self::Image => "image",
            Self::Video => "video",
        }
    }
}

/// Media that is not here yet.
#[derive(Debug, Clone)]
pub(crate) struct Named {
    pub(crate) kind: Kind,
    pub(crate) source: Source,
}

impl Named {
    /// What `url` names, if it is one to be fetched.
    pub(crate) fn by_url(url: &str, kind: Kind) -> Option<Self> {
        let scheme = url.split_once("://")?.0;
        let web = ["http", "https"]
            .iter()
            .any(|s| scheme.eq_ignore_ascii_case(s));
        web.then(|| Self {
            kind,
            source: Source::Url(url.to_owned()),
        })
    }
}

/// The base64 payload of a `data:` URI.
pub(crate) fn payload(url: &str, kind: Kind) -> Result<&str, String> {
    let name = kind.name();
    let Some(rest) = url.strip_prefix("data:") else {
        // Nobody wants a payload without its prefix quoted back.
        let scheme = url.split_once(':').map_or("", |(scheme, _)| scheme);
        return Err(format!(
            "only `data:`, `http:` and `https:` URLs of a {name} are supported (got {scheme:?}); \
             send the {name} inline as base64"
        ));
    };
    let Some((metadata, payload)) = rest.split_once(',') else {
        return Err(
            "a `data:` URL needs a comma between its media type and its payload".to_owned(),
        );
    };
    if !metadata.ends_with(";base64") {
        return Err("only base64 `data:` URLs are supported".to_owned());
    }
    Ok(payload)
}

#[derive(Debug, Clone)]
pub(crate) enum Source {
    /// An `http` or `https` URL.
    Url(String),
    /// The id of an uploaded file.
    File(String),
    /// A clip that came with the request.
    Clip(Arc<[u8]>),
}

/// The serving state of it all.
pub(crate) struct Media {
    space: Space,
    files: Files,
    fetcher: Option<Fetcher>,
}

impl Media {
    /// Staged under the temporary directory.
    pub(crate) fn new(config: MediaConfig) -> Self {
        Self::under(
            &std::env::temp_dir(),
            config.disk,
            config.urls.then(Fetcher::new),
        )
    }

    fn under(parent: &Path, disk: u64, fetcher: Option<Fetcher>) -> Self {
        Self {
            space: Space::new(parent, disk),
            files: Files::default(),
            fetcher,
        }
    }

    /// Whether URLs are fetched.
    pub(crate) fn fetches(&self) -> bool {
        self.fetcher.is_some()
    }

    /// Bring in what `images` name, in place. What is here already is left
    /// as it is, so a conversation that grows may be brought in again.
    pub(crate) async fn bring(
        self: &Arc<Self>,
        vision: Option<&VisionServing>,
        dialect: Dialect,
        images: &mut [EncodedImage],
    ) -> Result<(), ApiError> {
        if images.iter().all(|image| image.named.is_none()) {
            return Ok(());
        }
        refuse_unseen(vision, dialect, images)?;
        let mut coming = JoinSet::new();
        for (at, image) in images.iter().enumerate() {
            if let Some(named) = image.named.clone() {
                let media = Arc::clone(self);
                coming.spawn(async move { (at, named.kind, media.bring_one(named).await) });
            }
        }
        // Dropped with this future, on a failure or when the caller hangs
        // up, the set ends the transfers still running.
        let all = async {
            while let Some(done) = coming.join_next().await {
                let (at, kind, brought) = done.map_err(|why| {
                    ApiError::internal(dialect, format!("media could not be read: {why}"))
                })?;
                images[at] = brought.map_err(|why| {
                    ApiError::bad_request(dialect, format!("{} {at}: {why}", kind.name()))
                })?;
            }
            Ok(())
        };
        tokio::time::timeout(PATIENCE, all)
            .await
            .unwrap_or_else(|_| {
                let waited = PATIENCE.as_secs();
                Err(ApiError::bad_request(
                    dialect,
                    format!("what the request names by URL did not arrive in {waited} seconds"),
                ))
            })
    }

    async fn bring_one(self: Arc<Self>, named: Named) -> Result<EncodedImage, String> {
        match (named.source, named.kind) {
            (Source::Clip(bytes), _) => {
                let staged = tokio::task::spawn_blocking(move || self.space.hold(&bytes)).await;
                let staged = staged.map_err(|why| why.to_string())?;
                staged.map(clip).map_err(|why| why.to_string())
            }
            (Source::File(id), kind) => {
                let staged = self.files.open(&id, kind)?;
                match kind {
                    Kind::Video => Ok(EncodedImage::video(EncodedVideo::new(staged))),
                    Kind::Image => tokio::task::spawn_blocking(move || {
                        let bytes = std::fs::read(staged.path());
                        EncodedImage::new(bytes.map_err(|why| why.to_string())?)
                    })
                    .await
                    .map_err(|why| why.to_string())?,
                }
            }
            (Source::Url(url), kind) => {
                let fetcher = self.fetcher.as_ref().ok_or_else(|| {
                    format!(
                        "this server does not fetch what a URL names (it was started without \
                         --media-urls); send the {0} inline as a base64 `data:` URL, or upload \
                         it to /v1/files and name its id",
                        kind.name()
                    )
                })?;
                match kind {
                    Kind::Image => {
                        let most = MOST_INLINE as u64;
                        let mut fetched = fetcher.get(&url, most).await?;
                        let mut bytes = Vec::new();
                        while let Some(piece) = fetched.chunk().await? {
                            if bytes.len() + piece.len() > MOST_INLINE {
                                let limit = space::megabytes(most);
                                return Err(format!("it is over the limit of {limit}"));
                            }
                            bytes.extend_from_slice(&piece);
                        }
                        info!("fetched an image of {} KB", bytes.len() / 1000);
                        EncodedImage::new(bytes)
                    }
                    Kind::Video => {
                        let mut fetched = fetcher.get(&url, MOST_STAGED).await?;
                        let refused = |why: space::Refused| why.to_string();
                        let mut incoming = self.space.incoming(MOST_STAGED).map_err(refused)?;
                        while let Some(piece) = fetched.chunk().await? {
                            incoming.push(piece).await.map_err(refused)?;
                        }
                        let staged = incoming.finish().await.map_err(refused)?;
                        if staged.bytes() == 0 {
                            return Err("there is nothing at its URL".to_owned());
                        }
                        info!("fetched a video of {} KB", staged.bytes() / 1000);
                        Ok(clip(staged))
                    }
                }
            }
        }
    }
}

fn clip(staged: Staged) -> EncodedImage {
    EncodedImage::video(EncodedVideo::new(Arc::new(staged)))
}

#[cfg(test)]
pub(crate) mod tests;
