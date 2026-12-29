//! `/v1/models`, for the clients of both dialects.
//!
//! One card serves both: OpenAI's fields and Anthropic's have one name in
//! common, `id`, and a client reads those it knows.

use axum::Json;
use axum::extract::{Path, State};
use axum::http::StatusCode;
use serde::Serialize;

use super::AppState;
use super::error::{ApiError, Dialect};

#[derive(Serialize)]
struct ModelCard {
    id: String,
    object: &'static str,
    created: u64,
    owned_by: &'static str,
    /// Anthropic's `type`, name to show and date. A model file does not say
    /// when it was released, and the epoch is how their API says it does not
    /// know.
    #[serde(rename = "type")]
    kind: &'static str,
    display_name: String,
    created_at: &'static str,
    /// The tokens a conversation and its reply have room for, by vLLM's
    /// name for it: a slot's share of the smallest worker.
    #[serde(skip_serializing_if = "Option::is_none")]
    max_model_len: Option<u32>,
    architecture: ModelArchitecture,
}

/// What a model reads and what it produces. A decision model produces
/// `decisions` and no text, which is how a client knows to call
/// `/v1/systemone` without probing (the convention llama.cpp's server uses).
#[derive(Serialize)]
struct ModelArchitecture {
    input_modalities: Vec<&'static str>,
    output_modalities: Vec<&'static str>,
}

#[derive(Serialize)]
pub(super) struct ModelList {
    object: &'static str,
    data: Vec<ModelCard>,
    has_more: bool,
    first_id: String,
    last_id: String,
}

fn card(state: &AppState) -> ModelCard {
    ModelCard {
        id: state.model.to_string(),
        object: "model",
        created: 0,
        owned_by: "llmcuda-rs",
        kind: "model",
        display_name: state.model.to_string(),
        created_at: "1970-01-01T00:00:00Z",
        max_model_len: state.context_length,
        architecture: ModelArchitecture {
            input_modalities: if state.vision.is_some() {
                vec!["text", "image"]
            } else {
                vec!["text"]
            },
            output_modalities: if state.decisions {
                vec!["decisions"]
            } else {
                vec!["text"]
            },
        },
    }
}

/// The model list clients probe before their first request.
pub(super) async fn list(State(state): State<AppState>) -> Json<ModelList> {
    Json(ModelList {
        object: "list",
        data: vec![card(&state)],
        has_more: false,
        first_id: state.model.to_string(),
        last_id: state.model.to_string(),
    })
}

/// One model by its name, which may have slashes in it.
pub(super) async fn retrieve(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> Result<Json<impl Serialize>, ApiError> {
    if *id == *state.model {
        return Ok(Json(card(&state)));
    }
    let message = format!("the model `{id}` is not served here; `{}` is", state.model);
    Err(ApiError::new(StatusCode::NOT_FOUND, Dialect::OpenAi, message).with_code("model_not_found"))
}
