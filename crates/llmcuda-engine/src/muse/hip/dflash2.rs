//! The DFlash2 drafter on the HIP forward: not here. [`MuseDflash2::load`]
//! refuses, so no drafter and no drafter context is ever made, and the
//! serving runtime's drafted steps, which are written against the CUDA
//! forward's drafter, never run.
//!
//! The types are uninhabited: they carry the CUDA drafter's API so that the
//! runtime compiles against either forward, and every method is a match on
//! a value that cannot exist. The CUDA drafter's products are its own
//! tensor-core kernels over Q4_K, and its file (1.75 GiB at Q4_K_M) leaves
//! no room on a 16 GiB card beside the trunk and a long cache.

use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaSlice, CudaStream};
use llmcuda_gguf::GgufFile;

use super::MuseModel;
use crate::muse::{Res, err};

enum Never {}

/// A drafter: there is none on this forward.
pub struct MuseDflash2(Never);

/// A sequence's drafter context: there is none on this forward.
pub struct MuseDraftContext(Never);

/// The CUDA drafter's: a run of a pass's rows that extends one context.
pub struct Injection<'a> {
    pub ctx: &'a mut MuseDraftContext,
    pub first: usize,
    pub rows: usize,
    pub pos: usize,
}

/// The CUDA drafter's: one sequence's block in a batched drafter pass.
pub struct DraftBlock<'a> {
    pub ctx: &'a mut MuseDraftContext,
    pub id_last: i32,
    pub position: usize,
    pub n_draft: usize,
}

impl MuseDraftContext {
    pub fn end(&self) -> usize {
        match self.0 {}
    }

    pub fn reaches(&self, _position: usize) -> bool {
        match self.0 {}
    }

    pub fn restart(&mut self, _position: usize) {
        match self.0 {}
    }
}

impl MuseDflash2 {
    /// Refuses: the HIP forward has no drafter.
    pub fn load(
        _ctx: &Arc<CudaContext>,
        _stream: &Arc<CudaStream>,
        _file: &Arc<GgufFile>,
        _target: &Arc<GgufFile>,
        _model: &MuseModel,
        _max_rows: usize,
    ) -> Res<Self> {
        Err(err(
            "the DFlash2 drafter runs on the CUDA forward only; serve without --spec-type",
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

    pub fn new_context(&self, _stream: &Arc<CudaStream>) -> Res<MuseDraftContext> {
        match self.0 {}
    }

    pub fn tap(
        &mut self,
        _stream: &Arc<CudaStream>,
        _model: &MuseModel,
        _layer: usize,
        _h: &CudaSlice<f32>,
        _skip: usize,
        _rows: usize,
    ) -> Res<()> {
        match self.0 {}
    }

    pub fn inject(
        &mut self,
        _stream: &Arc<CudaStream>,
        _model: &MuseModel,
        _ctx: &mut MuseDraftContext,
        _rows: usize,
        _pos: usize,
    ) -> Res<()> {
        match self.0 {}
    }

    pub fn inject_many(
        &mut self,
        _stream: &Arc<CudaStream>,
        _model: &MuseModel,
        _runs: &mut [Injection<'_>],
    ) -> Res<()> {
        match self.0 {}
    }

    #[allow(clippy::too_many_arguments)]
    pub fn draft(
        &mut self,
        _stream: &Arc<CudaStream>,
        _model: &MuseModel,
        _ctx: &mut MuseDraftContext,
        _id_last: i32,
        _n_draft: usize,
        _position: usize,
        _p_min: f32,
        _out: &mut Vec<i32>,
    ) -> Res<()> {
        match self.0 {}
    }

    pub fn draft_many(
        &mut self,
        _stream: &Arc<CudaStream>,
        _model: &MuseModel,
        _blocks: &mut [DraftBlock<'_>],
        _p_min: f32,
        _outs: &mut [Vec<i32>],
    ) -> Res<()> {
        match self.0 {}
    }
}
