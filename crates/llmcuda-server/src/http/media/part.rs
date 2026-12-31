//! The fields in which a content part says where its image or video is, in
//! each dialect's spelling.

use serde::Deserialize;

use super::files;
use super::{Kind, Named, Source};
use crate::http::video::decode_video_url;
use crate::http::vision::{EncodedImage, decode_base64_image, decode_image_url};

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

    pub(crate) fn decode(&self) -> Result<EncodedImage, String> {
        decode_video_url(self.url()?)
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
    pub(crate) fn decode(&self) -> Result<EncodedImage, String> {
        match self {
            Self::Url(url) | Self::Object { url } => decode_image_url(url),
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
    pub(crate) fn decode(&self) -> Result<EncodedImage, String> {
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

/// The uploaded file `id`, in a part that says what it is of.
pub(crate) fn uploaded(id: &str, kind: Kind) -> EncodedImage {
    EncodedImage::named(Named {
        kind,
        source: Source::File(id.to_owned()),
    })
}

/// The uploaded file `id`, in an `input_file` part, and what it is of.
pub(crate) fn uploaded_file(id: &str) -> Result<(EncodedImage, Kind), String> {
    let kind = files::kind_of(id).ok_or_else(|| {
        format!(
            "an `input_file` part is supported only for an image or a video that was uploaded \
             to /v1/files, and `{id}` is not the id of one"
        )
    })?;
    Ok((uploaded(id, kind), kind))
}
