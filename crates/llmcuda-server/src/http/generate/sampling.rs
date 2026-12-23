//! A request's sampling, over the server's defaults.

use std::hash::{BuildHasher, Hasher, RandomState};

use llmcuda_engine::SamplingParams;

use super::super::error::{ApiError, Dialect};

/// The serving defaults a silent request samples with, set at startup by
/// `--temperature`, `--top-p`, `--min-p`, and `--top-k`.
#[derive(Debug, Clone, Copy)]
pub struct SamplingDefaults {
    pub temperature: f32,
    pub top_p: f32,
    pub min_p: f32,
    pub top_k: u32,
}

/// Resolve a request's sampling fields against the server defaults,
/// refusing values that cannot mean what the caller intended.
///
/// `top_p == 0` degenerates to argmax by the nucleus definition (the
/// smallest set reaching zero mass is the single most likely token), and
/// `min_p == 1` keeps only tokens as likely as the most likely one; both are
/// what some clients mean by them, so they are accepted rather than refused
/// and served on the greedy path.
pub(crate) fn resolve_sampling(
    dialect: Dialect,
    defaults: SamplingDefaults,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<u32>,
    min_p: Option<f32>,
    seed: Option<i64>,
) -> Result<SamplingParams, ApiError> {
    let temperature = temperature.unwrap_or(defaults.temperature);
    if !temperature.is_finite() || !(0.0..=2.0).contains(&temperature) {
        return Err(ApiError::bad_request(
            dialect,
            format!("`temperature` must be between 0 and 2, got {temperature}"),
        ));
    }
    let top_p = top_p.unwrap_or(defaults.top_p);
    if !top_p.is_finite() || !(0.0..=1.0).contains(&top_p) {
        return Err(ApiError::bad_request(
            dialect,
            format!("`top_p` must be between 0 and 1, got {top_p}"),
        ));
    }
    let min_p = min_p.unwrap_or(defaults.min_p);
    if !min_p.is_finite() || !(0.0..=1.0).contains(&min_p) {
        return Err(ApiError::bad_request(
            dialect,
            format!("`min_p` must be between 0 and 1, got {min_p}"),
        ));
    }
    let params = SamplingParams {
        temperature,
        top_k: top_k.unwrap_or(defaults.top_k),
        top_p,
        min_p,
        // An unpinned seed still needs to differ between requests, or two
        // identical prompts would stream identical "random" answers.
        seed: seed.map(|seed| seed as u64).unwrap_or_else(|| {
            let mut hasher = RandomState::new().build_hasher();
            hasher.write_u64(0);
            hasher.finish()
        }),
    };
    // Normalize every greedy spelling to the one the engine's fast path
    // matches on.
    Ok(
        if params.is_greedy() || params.top_p == 0.0 || params.min_p >= 1.0 {
            SamplingParams::GREEDY
        } else {
            params
        },
    )
}
