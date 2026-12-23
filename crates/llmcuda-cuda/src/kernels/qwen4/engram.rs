//! The n-gram embedding.

use std::sync::Arc;

use llmcuda_backend::{Backend, KernelLaunch, LaunchDims, PushArg};

use super::error::{Qwen4Error, need};
use super::shape::{EngramShape, MAX_BLOCK, Streams, elementwise_cfg, row_cfg};
use super::streams::Qwen4Kernels;
use crate::dev::{Cuda, CudaSlice, CudaStream};

/// Bytes of one IQ4_NL block: an fp16 scale and sixteen index bytes.
pub(super) const BLOCK_IQ4_NL_BYTES: usize = 18;

impl Qwen4Kernels {
    /// Gather and dequantize `rows.len()`-many rows of the IQ4_NL n-gram
    /// table resident on the device: `out[i] = table[rows[i]]`.
    ///
    /// `count` rows are gathered; `table_rows` is how many the table holds,
    /// and bounds nothing here — the caller hashes into the head ranges,
    /// which the config checked against the table.
    pub fn engram_gather(
        &self,
        stream: &Arc<CudaStream>,
        e: EngramShape,
        table: &CudaSlice<u8>,
        rows: &CudaSlice<i32>,
        out: &mut CudaSlice<f32>,
        count: usize,
    ) -> Result<(), Qwen4Error> {
        if e.row_dim == 0 || !e.row_dim.is_multiple_of(32) || e.row_dim > MAX_BLOCK {
            return Err(Qwen4Error::UnsupportedShape {
                what: "n-gram table row width",
                value: e.row_dim,
            });
        }
        if !table.len().is_multiple_of(e.row_bytes()) {
            return Err(Qwen4Error::UnsupportedShape {
                what: "n-gram table bytes (not whole rows)",
                value: table.len(),
            });
        }
        need("engram gather rows", count, rows.len())?;
        need("engram gather out", count * e.row_dim, out.len())?;
        if count == 0 {
            return Ok(());
        }
        let row_dim = e.row_dim as i32;
        let mut builder = Cuda::launch(stream, &self.engram_gather);
        builder.arg(table).arg(rows).arg(out).arg(&row_dim);
        let cfg = LaunchDims {
            grid_dim: (count as u32, 1, 1),
            block_dim: (e.row_dim as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: one block per gathered row, one thread per element. The
        // table is whole rows; a row index inside it is the caller's
        // contract, as a token id is the embedding gather's.
        unsafe { builder.launch(cfg) }?;
        Ok(())
    }

    /// The n-gram embedding's gate.
    ///
    /// `key` is `[positions][wide]` and `value` `[positions][hidden]`, both
    /// projected from the gathered embedding; `residual` is the layer's
    /// input. Writes one `gate` per position and stream, `gated =
    /// value * gate` per stream, and `normalized`, the convolution's input.
    #[allow(clippy::too_many_arguments)]
    pub fn engram_gate(
        &self,
        stream: &Arc<CudaStream>,
        g: Streams,
        key: &CudaSlice<f32>,
        value: &CudaSlice<f32>,
        residual: &CudaSlice<f32>,
        norm_key: &CudaSlice<f32>,
        norm_query: &CudaSlice<f32>,
        norm_conv: &CudaSlice<f32>,
        gate: &mut CudaSlice<f32>,
        gated: &mut CudaSlice<f32>,
        normalized: &mut CudaSlice<f32>,
        positions: usize,
        eps: f32,
    ) -> Result<(), Qwen4Error> {
        let n = positions * g.wide();
        need("engram gate key", n, key.len())?;
        need("engram gate value", positions * g.hidden, value.len())?;
        need("engram gate residual", n, residual.len())?;
        need("engram gate key gains", g.wide(), norm_key.len())?;
        need("engram gate query gains", g.wide(), norm_query.len())?;
        need("engram gate conv gains", g.wide(), norm_conv.len())?;
        need("engram gate gate", positions * g.streams, gate.len())?;
        need("engram gate gated", n, gated.len())?;
        need("engram gate normalized", n, normalized.len())?;
        if positions == 0 {
            return Ok(());
        }
        let (width, streams) = (g.hidden as i32, g.streams as i32);
        let mut builder = Cuda::launch(stream, &self.engram_gate);
        builder
            .arg(key)
            .arg(value)
            .arg(residual)
            .arg(norm_key)
            .arg(norm_query)
            .arg(norm_conv)
            .arg(gate)
            .arg(gated)
            .arg(normalized)
            .arg(&width)
            .arg(&streams)
            .arg(&eps);
        // SAFETY: one block per (position, stream) row; every buffer was
        // checked above against the extent that row indexing reaches.
        unsafe { builder.launch(row_cfg(positions * g.streams, g.hidden)) }?;
        Ok(())
    }

    /// The n-gram embedding's convolution and its residual add:
    /// `residual += gated + silu(conv(normalized))`, with `history` standing
    /// for the positions before this launch. `conv_out` receives the SiLU.
    ///
    /// `weight` is `[wide][kernel]`, oldest tap first. Does not advance the
    /// history; see [`Self::engram_advance`].
    #[allow(clippy::too_many_arguments)]
    pub fn engram_conv(
        &self,
        stream: &Arc<CudaStream>,
        g: Streams,
        e: EngramShape,
        normalized: &CudaSlice<f32>,
        history: &CudaSlice<f32>,
        weight: &CudaSlice<f32>,
        gated: &CudaSlice<f32>,
        residual: &mut CudaSlice<f32>,
        conv_out: &mut CudaSlice<f32>,
        positions: usize,
    ) -> Result<(), Qwen4Error> {
        let n = positions * g.wide();
        need("engram conv normalized", n, normalized.len())?;
        need("engram conv history", e.history() * g.wide(), history.len())?;
        need("engram conv weight", g.wide() * e.kernel, weight.len())?;
        need("engram conv gated", n, gated.len())?;
        need("engram conv residual", n, residual.len())?;
        need("engram conv out", n, conv_out.len())?;
        if n == 0 {
            return Ok(());
        }
        let (n_i64, wide) = (n as i64, g.wide() as i32);
        let (kernel, dilation) = (e.kernel as i32, e.dilation as i32);
        let mut builder = Cuda::launch(stream, &self.engram_conv);
        builder
            .arg(normalized)
            .arg(history)
            .arg(weight)
            .arg(gated)
            .arg(residual)
            .arg(conv_out)
            .arg(&n_i64)
            .arg(&wide)
            .arg(&kernel)
            .arg(&dilation);
        // SAFETY: element `i < n` reads taps at or before its own position,
        // from `normalized` or from the `history` rows checked above.
        unsafe { builder.launch(elementwise_cfg(n)) }?;
        Ok(())
    }

    /// Advance a sequence's convolution history past `positions` positions
    /// of `normalized`.
    pub fn engram_advance(
        &self,
        stream: &Arc<CudaStream>,
        g: Streams,
        e: EngramShape,
        history: &mut CudaSlice<f32>,
        normalized: &CudaSlice<f32>,
        positions: usize,
    ) -> Result<(), Qwen4Error> {
        need(
            "engram advance history",
            e.history() * g.wide(),
            history.len(),
        )?;
        need(
            "engram advance normalized",
            positions * g.wide(),
            normalized.len(),
        )?;
        if positions == 0 || e.history() == 0 {
            return Ok(());
        }
        let (tokens, wide, rows) = (positions as i32, g.wide() as i32, e.history() as i32);
        let mut builder = Cuda::launch(stream, &self.engram_advance);
        builder
            .arg(history)
            .arg(normalized)
            .arg(&tokens)
            .arg(&wide)
            .arg(&rows);
        // SAFETY: a thread owns one channel of the `rows`-long history and
        // reads `normalized` below `positions`, both checked above.
        unsafe { builder.launch(elementwise_cfg(g.wide())) }?;
        Ok(())
    }
}
