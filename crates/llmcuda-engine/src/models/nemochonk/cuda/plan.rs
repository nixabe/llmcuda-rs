//! Where a pass's memory lies, laid out before there is a device.

use std::sync::Arc;

use cudarc::driver::CudaStream;
use llmcuda_cuda::kernels::hgemm::HgemmKernels;
use llmcuda_cuda::kernels::moe_low::LowBuffers;
use llmcuda_cuda::kernels::nemo::GEMV_MAX_ROWS;
use llmcuda_model::{ModelConfig, NemoConfig};

use super::dims::Dims;
use super::ends::Ends;
use super::experts::ExpertPlan;
use super::fp32::Fp32Gemm;
use super::mixer::MixerPlan;
use super::model::NemoModel;
use super::pass::NemoPass;
use super::scratch::{Layout, Part, Scratch};
use super::weights::{InputPlan, by_library};
use super::{Res, err};
use crate::device::cuda::library::LibraryGemm;

/// The parts of the scratch that no block's own lie over, and the
/// feed-forward block's inner rows and the embeddings, which others' do.
pub(super) struct Kept {
    /// The residual streams, `[rows][3][hidden]`.
    pub(super) h: Part<f32>,
    /// A block's output, and the routed experts' beside it.
    pub(super) out: Part<f32>,
    pub(super) out2: Part<f32>,
    pub(super) workspace: Part<f32>,
    pub(super) logits: Part<f32>,
    pub(super) ids: Part<i32>,
    pub(super) up: Part<f32>,
    pub(super) embedded: Part<f32>,
}

/// [`NemoPass`] before it is allocated.
struct Plan {
    layout: Layout,
    parts: Kept,
    mixer: MixerPlan,
    experts: ExpertPlan,
    inner: InputPlan,
    x: InputPlan,
    routed: InputPlan,
    last: InputPlan,
}

impl Plan {
    /// For passes of up to `width` rows over sequences of up to `capacity`
    /// positions, on a card of `sms` shader modules.
    fn new(dims: &Dims, width: usize, capacity: usize, sms: usize) -> Self {
        let n = dims.hidden;
        // The library's product computes whole tiles of rows.
        let wide = Fp32Gemm::padded(width);
        let split = |(rows, k)| HgemmKernels::workspace_elems_on(sms, width, rows, k);
        let workspace = dims.matrices().map(split).max().unwrap_or(0);
        let widest = dims.dense.max(dims.shared);
        let mut layout = Layout::default();
        let to = &mut layout;
        let x = InputPlan::new(to, wide, wide, n);
        let routed = InputPlan::new(to, wide, wide, n);
        let last = InputPlan::new(to, GEMV_MAX_ROWS, GEMV_MAX_ROWS, n);
        let (h, out, out2) = (
            to.part(3 * width * n),
            to.part(width * n),
            to.part(width * n),
        );
        let workspace = to.part(workspace.max(1));
        let logits = to.part(GEMV_MAX_ROWS * dims.vocab);
        let ids = to.part(GEMV_MAX_ROWS);
        let embedded = to.over(|to| to.part(width * n));
        let (up, inner) = to.over(|to| {
            let up = to.part(width * widest);
            (up, InputPlan::new(to, width, 0, widest))
        });
        let mixer = to.over(|to| MixerPlan::new(to, dims, wide, capacity));
        let experts = to.over(|to| ExpertPlan::new(to, &dims.experts, width, wide));
        let parts = Kept {
            h,
            out,
            out2,
            workspace,
            logits,
            ids,
            up,
            embedded,
        };
        Self {
            layout,
            parts,
            mixer,
            experts,
            inner,
            x,
            routed,
            last,
        }
    }
}

/// The matrices a wide pass contracts with through the library.
fn library_shapes(dims: &Dims) -> Vec<(usize, usize, usize)> {
    dims.matrices().filter_map(by_library).collect()
}

impl NemoPass {
    /// For passes of up to `width` rows over sequences of up to `capacity`
    /// positions.
    pub fn new(
        stream: &Arc<CudaStream>,
        model: &NemoModel,
        width: usize,
        capacity: usize,
    ) -> Res<Self> {
        Self::beside(stream, model, width, capacity, 0)
    }

    /// [`Self::new`] with a scratch of at least `least` bytes, for what else
    /// works in it between passes ([`Self::scratch`]).
    pub(super) fn beside(
        stream: &Arc<CudaStream>,
        model: &NemoModel,
        width: usize,
        capacity: usize,
        least: usize,
    ) -> Res<Self> {
        let dims = Dims::new(&model.config, &model.nemo)?;
        let plan = Plan::new(&dims, width, capacity, model.hgemm.shader_modules());
        Ok(Self {
            width,
            scratch: Scratch::new(stream, plan.layout.bytes().max(least))?,
            parts: plan.parts,
            mixer: plan.mixer.make(stream)?,
            experts: plan.experts.make(stream, model, width)?,
            inner: plan.inner.make(stream)?,
            x: plan.x.make(stream)?,
            routed: plan.routed.make(stream)?,
            last: plan.last.make(stream)?,
            fp32: Fp32Gemm::new(stream, width, dims.experts.num_experts, dims.hidden)?,
            library: LibraryGemm::new(stream, width, &library_shapes(&dims)).map_err(err)?,
            embeddings: Vec::with_capacity(width * dims.hidden),
            hidden: dims.hidden,
            ends: Ends::default(),
            drafts: None,
        })
    }

    /// Device bytes such a pass takes, on a card of `sms` shader modules:
    /// its scratch, at least `least` bytes, the experts' buffers, the picked
    /// positions and the library's. A narrow pass's planes, under a megabyte,
    /// are not counted.
    pub(in crate::models::nemochonk) fn bytes_for(
        config: &ModelConfig,
        nemo: &NemoConfig,
        width: usize,
        capacity: usize,
        sms: usize,
        least: usize,
    ) -> Res<usize> {
        let dims = Dims::new(config, nemo)?;
        let plan = Plan::new(&dims, width, capacity, sms);
        let experts = LowBuffers::bytes_for(&dims.experts, width).map_err(err)?;
        let library = LibraryGemm::bytes(width, &library_shapes(&dims));
        Ok(plan.layout.bytes().max(least) + plan.mixer.own_bytes() + experts + library)
    }
}
