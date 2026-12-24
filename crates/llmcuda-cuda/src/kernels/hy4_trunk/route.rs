//! Routing, and the elementwise steps between products.

use std::sync::Arc;

use llmcuda_backend::{Backend, KernelLaunch, PushArg};

use super::{Activations, Res, TrunkError, TrunkKernels, elementwise, grid, need};
use crate::backend::Cuda;
use cudarc::driver::{CudaSlice, CudaStream};

/// Most experts and most picks [`TrunkKernels::route`] takes. Mirrors
/// `H4_LANE_EXPERTS` lanes of a warp, and a lane a pick.
const MAX_EXPERTS: usize = 16 * 32;
const MAX_PICKS: usize = 32;

/// Most positions that get a block each, and its threads. Mirrors
/// `H4_ROUTE_THREADS`.
const FEW: usize = 8;
const FEW_THREADS: u32 = 512;

/// The widths of a feed-forward block's joined input.
#[derive(Debug, Clone, Copy)]
pub struct Join {
    /// The shared expert's hidden width on this card.
    pub hidden: usize,
    /// The routed experts' output width.
    pub latent: usize,
    /// Elements a position takes: the two, and zeros up to it.
    pub stride: usize,
}

impl TrunkKernels {
    /// The experts of every position, best first, and their weights:
    /// `[positions][top_k]` each, from `[positions][experts]` logits.
    #[allow(clippy::too_many_arguments)]
    pub fn route(
        &self,
        stream: &Arc<CudaStream>,
        logits: &CudaSlice<f32>,
        bias: &CudaSlice<f32>,
        ids: &mut CudaSlice<i32>,
        weights: &mut CudaSlice<f32>,
        experts: usize,
        top_k: usize,
        scale: f32,
        positions: usize,
    ) -> Res<()> {
        if experts > MAX_EXPERTS || top_k > MAX_PICKS.min(experts) {
            return Err(TrunkError::Shape("at most 512 experts and 32 picks"));
        }
        need("route logits", positions * experts, logits.len())?;
        need("route bias", experts, bias.len())?;
        need("route ids", positions * top_k, ids.len())?;
        need("route weights", positions * top_k, weights.len())?;
        if positions == 0 {
            return Ok(());
        }
        let shape = [positions as i32, experts as i32, top_k as i32];
        let few = positions <= FEW;
        let kernel = if few { &self.route_few } else { &self.route };
        let mut l = Cuda::launch(stream, kernel);
        l.arg(logits).arg(bias).arg(ids).arg(weights);
        l.arg(&shape[0]).arg(&shape[1]).arg(&shape[2]).arg(&scale);
        let blocks = match few {
            true => grid(positions, 1, FEW_THREADS),
            false => grid(positions.div_ceil(4), 1, 128),
        };
        // SAFETY: a block, or a warp, a position below `positions`, inside
        // the lengths checked above; picks are experts below `experts`, as
        // the rest sort after them.
        unsafe { l.launch(blocks) }?;
        Ok(())
    }

    /// `out = v * sigmoid(gate)` over `n` elements.
    pub fn gate(
        &self,
        stream: &Arc<CudaStream>,
        v: &CudaSlice<f32>,
        gate: &CudaSlice<f32>,
        out: Activations<'_>,
        n: usize,
    ) -> Res<()> {
        need("gate v", n, v.len())?;
        need("gate gate", n, gate.len())?;
        out.need("gate out", n)?;
        if n == 0 {
            return Ok(());
        }
        let n_i = n as i64;
        let null = &self.null;
        let mut l = Cuda::launch(stream, &self.gate);
        l.arg(v).arg(gate);
        match out.full {
            Some(b) => l.arg(b),
            None => l.arg(null),
        };
        match out.half {
            Some(b) => l.arg(b),
            None => l.arg(null),
        };
        l.arg(&n_i);
        // SAFETY: the grid-stride loop is bounded by `n`, checked above; a
        // null output is skipped.
        unsafe { l.launch(elementwise(n)) }?;
        Ok(())
    }

    /// The input of a feed-forward block's last product: the shared expert's
    /// `silu(gate) * up` from `gate_up` (`[positions][2][hidden]`), then the
    /// `routed` experts' output (`[positions][latent]`), then zeros.
    pub fn join(
        &self,
        stream: &Arc<CudaStream>,
        gate_up: &CudaSlice<f32>,
        routed: Option<&CudaSlice<f32>>,
        out: Activations<'_>,
        shape: Join,
        positions: usize,
    ) -> Res<()> {
        let latent = if routed.is_some() { shape.latent } else { 0 };
        if shape.hidden + latent > shape.stride {
            return Err(TrunkError::Shape("a joined row shorter than its parts"));
        }
        need("join gate_up", positions * 2 * shape.hidden, gate_up.len())?;
        if let Some(r) = routed {
            need("join routed", positions * latent, r.len())?;
        }
        let n = positions * shape.stride;
        out.need("join out", n)?;
        if n == 0 {
            return Ok(());
        }
        let widths = [shape.hidden as i32, latent as i32, shape.stride as i32];
        let n_i = n as i64;
        let null = &self.null;
        let mut l = Cuda::launch(stream, &self.join);
        l.arg(gate_up);
        match routed {
            Some(r) => l.arg(r),
            None => l.arg(null),
        };
        match out.full {
            Some(b) => l.arg(b),
            None => l.arg(null),
        };
        match out.half {
            Some(b) => l.arg(b),
            None => l.arg(null),
        };
        l.arg(&widths[0]).arg(&widths[1]).arg(&widths[2]).arg(&n_i);
        // SAFETY: the grid-stride loop is bounded by `n`; an element reads
        // its position's rows of the two inputs, checked above, and `routed`
        // only for channels below a `latent` that is zero without it.
        unsafe { l.launch(elementwise(n)) }?;
        Ok(())
    }
}
