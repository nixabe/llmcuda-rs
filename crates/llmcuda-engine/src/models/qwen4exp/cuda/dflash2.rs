//! The DFlash2 drafter is the HIP forward's (`qwen4exp/hip/dflash2.rs`): this
//! forward has no taps for it, and refuses one at load. The types are here
//! so that the serving runtime, which is both forwards', names one thing.

use std::convert::Infallible;
use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaStream};
use llmcuda_gguf::GgufFile;

use super::{Qwen4Error, Qwen4Model, err};

/// A drafter this forward never loads.
pub struct Dflash2(Infallible);

/// A sequence's drafter state, which this forward never makes.
pub struct Dflash2Context(Infallible);

impl Qwen4Model {
    /// Nothing to keep: this forward has no drafter.
    pub fn want_features(&self, _on: bool) {}
}

impl Dflash2Context {
    pub fn end(&self) -> usize {
        match self.0 {}
    }

    pub fn reaches(&self, _position: usize) -> bool {
        match self.0 {}
    }

    pub fn restart(&mut self, _position: usize) {
        match self.0 {}
    }

    pub fn rewind(&mut self, _position: usize) -> bool {
        match self.0 {}
    }

    pub fn bytes(&self) -> usize {
        match self.0 {}
    }
}

impl Dflash2 {
    /// Refuses: the drafter runs on the HIP forward only.
    pub fn load(
        _ctx: &Arc<CudaContext>,
        _stream: &Arc<CudaStream>,
        _file: &Arc<GgufFile>,
        _model: &mut Qwen4Model,
        _max_rows: usize,
    ) -> Result<Self, Qwen4Error> {
        Err(err(
            "the DFlash2 drafter runs on the HIP forward only; this one drafts with the MTP block",
        ))
    }

    pub fn max_drafts(&self) -> usize {
        match self.0 {}
    }

    pub fn window(&self) -> usize {
        match self.0 {}
    }

    pub fn weight_bytes(&self) -> usize {
        match self.0 {}
    }

    pub fn context_bytes(&self) -> u64 {
        match self.0 {}
    }

    pub fn new_context(&self, _stream: &Arc<CudaStream>) -> Result<Dflash2Context, Qwen4Error> {
        match self.0 {}
    }

    pub fn inject(
        &mut self,
        _stream: &Arc<CudaStream>,
        _model: &Qwen4Model,
        _pass: usize,
        _rows: usize,
        _ctx: &mut Dflash2Context,
        _pos: usize,
    ) -> Result<(), Qwen4Error> {
        match self.0 {}
    }

    #[allow(clippy::too_many_arguments)]
    pub fn draft(
        &mut self,
        _stream: &Arc<CudaStream>,
        _model: &Qwen4Model,
        _ctx: &mut Dflash2Context,
        _id_last: i32,
        _n_draft: usize,
        _position: usize,
        _p_min: f32,
        _out: &mut Vec<i32>,
    ) -> Result<(), Qwen4Error> {
        match self.0 {}
    }
}
