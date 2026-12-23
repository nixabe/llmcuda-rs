use super::*;
use axum::{
    Router,
    body::{Body, to_bytes},
    http::Request,
    routing::{delete, get, post},
};
use tower::ServiceExt;
fn router(state: McpState) -> Router {
    Router::new()
        .route("/tools", get(list_tools).post(call_tool))
        .route("/mcp/sessions", post(create_session))
        .route("/mcp/sessions/{id}", delete(close_session))
        .with_state(state)
}
async fn request(app: Router, method: &str, path: &str, body: Value) -> (StatusCode, Value) {
    let response = app
        .oneshot(
            Request::builder()
                .method(method)
                .uri(path)
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    let status = response.status();
    let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
    (
        status,
        serde_json::from_slice(&bytes).unwrap_or(Value::Null),
    )
}
#[tokio::test]
async fn disabled_endpoints_refuse_execution() {
    let (status, _) = request(
        router(McpState(None)),
        "POST",
        "/mcp/sessions",
        json!({"servers":["x"]}),
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND);
}
#[tokio::test]
async fn explicit_session_list_call_close_flow() {
    let dir = std::env::temp_dir().join(format!("llmcuda-http-mcp-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let config=serde_json::from_value(json!({"mcpServers":{"fixture":{"command":"python3","args":["-u",format!("{}/../llmcuda-mcp/tests/fixtures/server.py",env!("CARGO_MANIFEST_DIR")),dir]}}})).unwrap();
    let app = router(McpState(Some(llmcuda_mcp::Registry::new(config).unwrap())));
    let (status, created) = request(
        app.clone(),
        "POST",
        "/mcp/sessions",
        json!({"servers":["fixture"]}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{created}");
    let id = created["session_id"].as_str().unwrap();
    let (status, listed) = request(
        app.clone(),
        "GET",
        &format!("/tools?session_id={id}"),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let name = listed["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["original_name"] == "echo")
        .unwrap()["tool"]
        .clone();
    let (status, result) = request(
        app.clone(),
        "POST",
        "/tools",
        json!({"session_id":id,"tool":name,"params":{"text":"hello"}}),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(result["structuredContent"]["arguments"]["text"], "hello");
    assert_eq!(
        request(
            app.clone(),
            "DELETE",
            &format!("/mcp/sessions/{id}"),
            Value::Null
        )
        .await
        .0,
        StatusCode::NO_CONTENT
    );
    assert_eq!(
        request(app, "GET", &format!("/tools?session_id={id}"), Value::Null)
            .await
            .0,
        StatusCode::NOT_FOUND
    );
    let _ = std::fs::remove_dir_all(dir);
}
