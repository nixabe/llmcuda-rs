use axum::body::{Body, to_bytes};
use serde_json::Value;
use tower::ServiceExt as _;

use super::*;
use crate::http::router;
use crate::http::tests::state;

/// The status, the two id headers and the body of what `request` gets.
async fn ask(method: &str, path: &str, body: Vec<u8>) -> (StatusCode, [String; 2], Value) {
    let request = Request::builder().method(method).uri(path);
    let request = request.body(Body::from(body)).expect("a request");
    let response = router(state()).oneshot(request).await.expect("a response");
    let status = response.status();
    let id = |name: &str| {
        let value = response.headers().get(name).expect("an id");
        value.to_str().expect("text").to_owned()
    };
    let ids = [id("x-request-id"), id("request-id")];
    let bytes = to_bytes(response.into_body(), usize::MAX).await;
    let body = serde_json::from_slice(&bytes.expect("a body")).unwrap_or(Value::Null);
    (status, ids, body)
}

#[tokio::test]
async fn what_no_handler_answers_has_an_error_its_client_can_read() {
    let too_much = vec![b' '; crate::http::BODY_LIMIT + 1];
    for (method, path, body, status, kind) in [
        (
            "POST",
            "/v1/messages/batches",
            vec![],
            404,
            "not_found_error",
        ),
        ("GET", "/v1/messages", vec![], 405, "invalid_request_error"),
        (
            "POST",
            "/v1/messages",
            too_much.clone(),
            413,
            "request_too_large",
        ),
        (
            "POST",
            "/v1/embeddings",
            vec![],
            404,
            "invalid_request_error",
        ),
        ("GET", "/v1/responses", vec![], 405, "invalid_request_error"),
        (
            "POST",
            "/v1/completions",
            too_much,
            413,
            "invalid_request_error",
        ),
    ] {
        let (got, ids, body) = ask(method, path, body).await;
        assert_eq!(got.as_u16(), status, "{method} {path}");
        assert_eq!(body["error"]["type"], kind, "{method} {path}: {body}");
        assert!(body["error"]["message"].is_string());
        assert_eq!(ids[0], ids[1]);
        // An Anthropic error names its request, and an OpenAI one does not.
        let named = path.starts_with("/v1/messages").then_some(ids[0].as_str());
        assert_eq!(body["request_id"].as_str(), named, "{path}");
    }
}

#[tokio::test]
async fn a_handlers_own_error_names_its_request_too() {
    let (status, ids, body) = ask("POST", "/v1/messages", b"{}".to_vec()).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(body["type"], "error");
    assert_eq!(body["request_id"], ids[0].as_str());
}

#[tokio::test]
async fn a_model_is_found_by_its_name_alone() {
    let (status, ids, list) = ask("GET", "/v1/models", vec![]).await;
    assert_eq!(status, StatusCode::OK);
    assert!(ids[0].starts_with("req_"));
    let card = &list["data"][0];
    assert_eq!(card["object"], "model");
    assert_eq!(card["type"], "model");
    assert_eq!(list["first_id"], card["id"]);
    assert!(card["max_model_len"].as_u64().is_some_and(|room| room > 0));

    let (_, _, one) = ask("GET", "/v1/models/stand-in", vec![]).await;
    assert_eq!(&one, card);
    let (status, _, other) = ask("GET", "/v1/models/some/other", vec![]).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert_eq!(other["error"]["code"], "model_not_found");
}
