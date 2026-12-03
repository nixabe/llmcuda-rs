//! The `inkling2v` vision tower, in a build that has none.
//!
//! The tower (`vision.rs`, the `inkling-vision` feature) runs on the vision
//! kernel set, which a backend may not have. Without the feature this module
//! stands in for it under the same name, so the serving runtime is the same
//! source either way: loading a tower is an error, and the type that would
//! be the loaded tower has no values.

use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaSlice, CudaStream};
use llmcuda_kernels::inkling_vision::{InklingVisionWeights, PreprocessedInklingImage};
use llmcuda_model::InklingVisionConfig;

/// Why a tower could not be loaded: this build has none.
#[derive(Debug)]
pub struct InklingVisionAbsent;

impl std::fmt::Display for InklingVisionAbsent {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "this build of the engine has no inkling2_loop vision tower"
        )
    }
}

impl std::error::Error for InklingVisionAbsent {}

/// The tower resident on one device. Uninhabited.
pub enum InklingVisionForward {}

impl InklingVisionForward {
    /// Refuse: there is no tower to upload `weights` to.
    pub fn new(
        _ctx: &Arc<CudaContext>,
        _stream: Arc<CudaStream>,
        _cfg: &InklingVisionConfig,
        _weights: &InklingVisionWeights,
        _max_patches: usize,
    ) -> Result<Self, InklingVisionAbsent> {
        Err(InklingVisionAbsent)
    }

    /// Refuse, as [`Self::new`] does.
    pub fn on_demand(
        _ctx: &Arc<CudaContext>,
        _stream: Arc<CudaStream>,
        _cfg: &InklingVisionConfig,
        _weights: &InklingVisionWeights,
        _max_patches: usize,
    ) -> Result<Self, InklingVisionAbsent> {
        Err(InklingVisionAbsent)
    }

    /// Nothing to give back.
    pub fn release(&mut self) {
        match *self {}
    }

    /// The tower's configuration.
    pub fn config(&self) -> &InklingVisionConfig {
        match *self {}
    }

    /// Encode one image.
    pub fn encode(
        &mut self,
        _image: &PreprocessedInklingImage,
    ) -> Result<&CudaSlice<f32>, InklingVisionAbsent> {
        match *self {}
    }
}
