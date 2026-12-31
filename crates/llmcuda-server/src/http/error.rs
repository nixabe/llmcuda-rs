//! One error type, two envelopes.
//!
//! The OpenAI and Anthropic APIs disagree about where the error object sits
//! and what its `type` field is called, and clients parse those envelopes
//! strictly. Rather than write the failure paths twice, every handler builds
//! the same [`ApiError`] and tags it with the [`Dialect`] its caller speaks.

use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use serde_json::{Value, json};

/// Which request dialect the caller is speaking, and therefore which error
/// envelope it can parse.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Dialect {
    OpenAi,
    Anthropic,
}

impl Dialect {
    /// The dialect of the endpoint at `path`: all there is to go on for a
    /// request that has not reached a handler.
    pub(crate) fn of_path(path: &str) -> Self {
        if path == "/v1/messages" || path.starts_with("/v1/messages/") {
            Self::Anthropic
        } else {
            Self::OpenAi
        }
    }
}

/// OpenAI's code for a request that does not fit the context, which clients
/// match on to shorten a conversation rather than send it again.
const TOO_LONG: &str = "context_length_exceeded";

#[derive(Debug)]
pub(crate) struct ApiError {
    status: StatusCode,
    message: String,
    dialect: Dialect,
    code: Option<&'static str>,
}

impl ApiError {
    pub(crate) fn new(status: StatusCode, dialect: Dialect, message: impl Into<String>) -> Self {
        Self {
            status,
            message: message.into(),
            dialect,
            code: (status == StatusCode::UNAUTHORIZED).then_some("invalid_api_key"),
        }
    }

    pub(crate) fn bad_request(dialect: Dialect, message: impl Into<String>) -> Self {
        Self::new(StatusCode::BAD_REQUEST, dialect, message)
    }

    /// The request asks for more than this server can ever hold. It is the
    /// caller's to change, so it is a 400: clients send a 5xx again as it is.
    ///
    /// Each dialect's clients know this failure by a mark of its own, a code
    /// in OpenAI's and how the message begins in Anthropic's.
    pub(crate) fn too_long(dialect: Dialect, message: impl std::fmt::Display) -> Self {
        let message = match dialect {
            Dialect::OpenAi => message.to_string(),
            Dialect::Anthropic => format!("prompt is too long: {message}"),
        };
        Self::bad_request(dialect, message).with_code(TOO_LONG)
    }

    pub(crate) fn internal(dialect: Dialect, message: impl Into<String>) -> Self {
        Self::new(StatusCode::INTERNAL_SERVER_ERROR, dialect, message)
    }

    pub(crate) fn unavailable(dialect: Dialect, message: impl Into<String>) -> Self {
        Self::new(StatusCode::SERVICE_UNAVAILABLE, dialect, message)
    }

    /// The same error under the code OpenAI's clients tell it by.
    pub(crate) fn with_code(mut self, code: &'static str) -> Self {
        self.code = Some(code);
        self
    }

    pub(crate) fn message(&self) -> &str {
        &self.message
    }

    /// The code of this error where one must be given, as it must in the
    /// `error` of a failed response.
    pub(crate) fn code(&self) -> &'static str {
        self.code.unwrap_or(self.kind())
    }

    /// The error type string this dialect uses for this status.
    pub(crate) fn kind(&self) -> &'static str {
        match (self.dialect, self.status) {
            (Dialect::Anthropic, StatusCode::UNAUTHORIZED) => "authentication_error",
            (Dialect::Anthropic, StatusCode::FORBIDDEN) => "permission_error",
            (Dialect::Anthropic, StatusCode::NOT_FOUND) => "not_found_error",
            (Dialect::Anthropic, StatusCode::PAYLOAD_TOO_LARGE) => "request_too_large",
            (Dialect::Anthropic, StatusCode::TOO_MANY_REQUESTS) => "rate_limit_error",
            (Dialect::Anthropic, StatusCode::SERVICE_UNAVAILABLE) => "overloaded_error",
            (Dialect::Anthropic, StatusCode::GATEWAY_TIMEOUT) => "timeout_error",
            (Dialect::Anthropic, status) if status.is_client_error() => "invalid_request_error",
            (Dialect::Anthropic, _) => "api_error",
            (Dialect::OpenAi, status) if status.is_server_error() => "server_error",
            (Dialect::OpenAi, _) => "invalid_request_error",
        }
    }

    /// The JSON body, also used to report a failure that only becomes visible
    /// after the response status has already been sent as part of an event
    /// stream.
    pub(crate) fn payload(&self) -> Value {
        match self.dialect {
            Dialect::OpenAi => json!({
                "error": {
                    "message": self.message,
                    "type": self.kind(),
                    "param": Value::Null,
                    "code": self.code,
                }
            }),
            Dialect::Anthropic => json!({
                "type": "error",
                "error": { "type": self.kind(), "message": self.message },
            }),
        }
    }
}

/// The body of an [`ApiError`]'s response, kept beside it for
/// [`super::envelope`] to add the request's id to.
#[derive(Clone)]
pub(super) struct ErrorBody(pub(super) Value);

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let payload = self.payload();
        let mut response = (self.status, axum::Json(&payload)).into_response();
        response.extensions_mut().insert(ErrorBody(payload));
        response
    }
}

/// Parse a request body into `T`, reporting a parse failure in the caller's
/// own envelope.
///
/// Handlers take the raw bytes rather than `Json<T>` because axum's extractor
/// rejection is plain text, which no client in either dialect knows how to
/// read. The body is let go of here: with a video in it, it is large, and the
/// reply may take minutes.
pub(crate) fn parse_body<T: serde::de::DeserializeOwned>(
    body: impl AsRef<[u8]>,
    dialect: Dialect,
) -> Result<T, ApiError> {
    serde_json::from_slice(body.as_ref()).map_err(|error| {
        ApiError::bad_request(dialect, format!("could not parse request: {error}"))
    })
}
