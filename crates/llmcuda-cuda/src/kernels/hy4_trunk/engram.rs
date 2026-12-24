//! The n-gram embedding.

use std::sync::Arc;

use llmcuda_backend::{Backend, KernelLaunch, PushArg};

use super::{
    Activations, MAX_HIDDEN, ROW_THREADS, Res, STREAMS, TrunkError, TrunkKernels, grid, need,
};
use crate::backend::Cuda;
use cudarc::driver::{CudaSlice, CudaStream};

/// Bytes of an IQ4_NL block of 32 weights.
const IQ4_NL_BYTES: usize = 18;

/// One layer's weights for [`TrunkKernels::engram_add`].
pub struct EngramOperands<'a> {
    /// `[STREAMS + 1][n]`.
    pub bias: &'a CudaSlice<f32>,
    /// `[STREAMS][n]`.
    pub gate: &'a CudaSlice<f32>,
    /// `[n]`.
    pub value_scale: &'a CudaSlice<f32>,
    /// `[STREAMS][n]`.
    pub stream_scale: &'a CudaSlice<f32>,
}

impl TrunkKernels {
    /// Gathered table rows, IQ4_NL as the file stores them, each normalized
    /// and scaled by its head's `weight` (`[heads][row_dim]`): `[positions]
    /// [heads * row_dim]`. A position that is not `live` gets zeros.
    #[allow(clippy::too_many_arguments)]
    pub fn engram_rows(
        &self,
        stream: &Arc<CudaStream>,
        rows: &CudaSlice<u8>,
        live: &CudaSlice<i32>,
        weight: &CudaSlice<f32>,
        out: Activations<'_>,
        heads: usize,
        row_dim: usize,
        positions: usize,
        eps: f32,
    ) -> Res<()> {
        if !row_dim.is_multiple_of(32) || row_dim > 128 {
            return Err(TrunkError::Shape(
                "a table row of at most four whole blocks of 32",
            ));
        }
        let count = positions * heads;
        need(
            "engram rows",
            count * row_dim / 32 * IQ4_NL_BYTES,
            rows.len(),
        )?;
        need("engram live", positions, live.len())?;
        need("engram row weights", heads * row_dim, weight.len())?;
        out.need("engram input", count * row_dim)?;
        if count == 0 {
            return Ok(());
        }
        let shape = [positions as i32, heads as i32, row_dim as i32];
        let null = &self.null;
        let mut l = Cuda::launch(stream, &self.engram_rows);
        l.arg(rows).arg(live).arg(weight);
        match out.full {
            Some(b) => l.arg(b),
            None => l.arg(null),
        };
        match out.half {
            Some(b) => l.arg(b),
            None => l.arg(null),
        };
        l.arg(&shape[0]).arg(&shape[1]).arg(&shape[2]).arg(&eps);
        // SAFETY: a warp a row below `positions * heads`, inside the lengths
        // checked above; a null output is skipped.
        unsafe { l.launch(grid(count.div_ceil(8), 1, 256)) }?;
        Ok(())
    }

    /// Add the embedding to the streams, `[positions][STREAMS][n]`, of every
    /// `live` position. `key_value` is `[positions][STREAMS + 1][n]`, the
    /// projection before its bias; `gates` takes `[positions][STREAMS]`.
    #[allow(clippy::too_many_arguments)]
    pub fn engram_add(
        &self,
        stream: &Arc<CudaStream>,
        streams: &mut CudaSlice<f32>,
        key_value: &CudaSlice<f32>,
        w: EngramOperands<'_>,
        live: &CudaSlice<i32>,
        gates: Option<&mut CudaSlice<f32>>,
        n: usize,
        positions: usize,
        eps: f32,
    ) -> Res<()> {
        if n > MAX_HIDDEN {
            return Err(TrunkError::Shape("a hidden state of at most 4,096"));
        }
        need("engram streams", positions * STREAMS * n, streams.len())?;
        need(
            "engram key_value",
            positions * (STREAMS + 1) * n,
            key_value.len(),
        )?;
        need("engram live", positions, live.len())?;
        need("engram bias", (STREAMS + 1) * n, w.bias.len())?;
        need("engram gate", STREAMS * n, w.gate.len())?;
        need("engram value scale", n, w.value_scale.len())?;
        need("engram stream scale", STREAMS * n, w.stream_scale.len())?;
        if let Some(g) = &gates {
            need("engram gates", positions * STREAMS, g.len())?;
        }
        if positions == 0 {
            return Ok(());
        }
        let n_i = n as i32;
        let mut l = Cuda::launch(stream, &self.engram_add);
        l.arg(streams).arg(key_value).arg(w.bias).arg(live);
        l.arg(w.gate).arg(w.value_scale).arg(w.stream_scale);
        match gates {
            Some(g) => l.arg(g),
            None => l.arg(&self.null),
        };
        l.arg(&n_i).arg(&eps);
        // SAFETY: a block a position below `positions`, inside the lengths
        // checked above; null gates are skipped.
        unsafe { l.launch(grid(positions, 1, ROW_THREADS)) }?;
        Ok(())
    }
}
