//! What every response carries whichever handler wrote it: the request's id,
//! and an error body its caller can parse.
//!
//! A path with no route, a method a route does not take and a body over the
//! limit are answered by axum before a handler runs, with no body or a line
//! of text. Clients of both dialects parse an error's body as JSON.

use axum::Json;
use axum::extract::{Request, State};
use axum::http::header::{CONTENT_LENGTH, CONTENT_TYPE};
use axum::http::{HeaderValue, StatusCode};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use serde_json::json;

use super::AppState;
use super::error::{ApiError, Dialect, ErrorBody};

pub(super) async fn envelope(
    State(state): State<AppState>,
    request: Request,
    next: Next,
) -> Response {
    let id = format!("req_{}", state.new_key());
    let path = request.uri().path().to_owned();
    let dialect = Dialect::of_path(&path);
    let method = request.method().clone();
    let mut response = next.run(request).await;
    let status = response.status();
    // MCP's handlers and the health probe say what they have to in their own
    // way; these three are axum's.
    let axums = match status {
        _ if response.headers().contains_key(CONTENT_TYPE) && !is_text(&response) => None,
        StatusCode::NOT_FOUND => Some(format!("there is no `{path}` here")),
        StatusCode::METHOD_NOT_ALLOWED => Some(format!("`{path}` does not take {method}")),
        StatusCode::PAYLOAD_TOO_LARGE => Some(format!(
            "the request body is over the limit of {} MB; a large image or video can be \
             uploaded to /v1/files and named by its id",
            super::BODY_LIMIT / 1_000_000
        )),
        _ => None,
    };
    if let Some(message) = axums {
        response = with_body(
            response,
            ApiError::new(status, dialect, message).into_response(),
        );
    }
    // Anthropic's clients read the id from an error's body too.
    if dialect == Dialect::Anthropic
        && let Some(ErrorBody(mut body)) = response.extensions_mut().remove::<ErrorBody>()
    {
        body["request_id"] = json!(id);
        response = with_body(response, Json(body).into_response());
    }
    // OpenAI's header, then Anthropic's.
    let id = HeaderValue::from_str(&id).expect("an id is ASCII");
    let headers = response.headers_mut();
    headers.insert("x-request-id", id.clone());
    headers.insert("request-id", id);
    response
}

fn is_text(response: &Response) -> bool {
    let kind = response.headers().get(CONTENT_TYPE);
    kind.is_some_and(|kind| kind.as_bytes().starts_with(b"text/plain"))
}

/// `response` with the body of `other`, and its own status and headers.
fn with_body(response: Response, other: Response) -> Response {
    let (mut parts, _) = response.into_parts();
    let (from, body) = other.into_parts();
    parts.headers.remove(CONTENT_LENGTH);
    for name in [CONTENT_TYPE, CONTENT_LENGTH] {
        if let Some(value) = from.headers.get(&name) {
            parts.headers.insert(name, value.clone());
        }
    }
    parts.extensions.extend(from.extensions);
    Response::from_parts(parts, body)
}

#[cfg(test)]
mod tests;
