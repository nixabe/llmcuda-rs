//! The n-gram embedding of a hashing layer.
//!
//! Its keys and value are a product of rows of a table, which depend on the
//! pass's tokens and on nothing a layer computed. So a pass of a few rows
//! has them made ahead, beside the block before the one they are for.

use std::sync::Arc;

use cudarc::driver::CudaStream;
use llmcuda_backend::Collective;
use llmcuda_cuda::kernels::hy4_trunk::{EngramOperands, GEMV_MAX_ROWS, Run};
use llmcuda_model::Hy4Config;

use super::host::Input;
use super::steps::Card;
use super::weights::{EngramWeights, LayerWeights};
use super::{Res, err};

/// A hashing layer's embedding, to be made.
#[derive(Clone, Copy)]
pub(super) struct Hashing<'a> {
    pub weights: &'a EngramWeights,
    /// Where its rows come from.
    pub input: &'a Input,
    /// Whether they are the last thing the card takes from there.
    pub last: bool,
}

impl<'a> Hashing<'a> {
    /// What layer `w` hashes, if it does. `last` is the last of the hashing
    /// layers that the card has.
    pub fn of(w: &'a LayerWeights, input: &'a Input, last: Option<usize>) -> Option<Self> {
        let weights = w.engram.as_ref()?;
        Some(Self {
            weights,
            input,
            last: Some(weights.module) == last,
        })
    }
}

impl Card<'_> {
    /// Make a layer's keys and value, on the stream `on`.
    pub fn hash(&mut self, on: &Arc<CudaStream>, hashing: Hashing<'_>) -> Res<()> {
        let engram = self.hy.engram.as_ref().expect("a layer has its weights");
        let (s, rows, w) = (&mut *self.s, self.rows, hashing.weights);
        let input = hashing.input;
        input.upload_ngrams(on, w.module, &mut s.engram)?;
        if hashing.last {
            input.uploaded(self.rank.comm.rank(), on)?;
        }
        // Another block's buffers are in use while a few rows' are made.
        let (table, keys) = match rows <= GEMV_MAX_ROWS {
            true => (&mut s.hashed_rows, &mut s.hashed),
            false => (&mut s.y, &mut s.wide),
        };
        self.kernels
            .trunk
            .engram_rows(
                on,
                &s.engram[w.module],
                &s.live,
                &w.row_norm,
                table.to(rows),
                engram.heads(),
                engram.row_dim as usize,
                rows,
                Hy4Config::ENGRAM_EPS,
            )
            .map_err(err)?;
        let mut run = [Run::new(&w.key_value, keys)];
        let products = &mut s.products;
        self.kernels.multiply(on, table, &mut run, products, rows)
    }

    /// Add the embedding that [`Self::hash`] made to the streams. Of a
    /// divided pass that is to rows nobody reads as well.
    pub fn engram(&mut self, w: &EngramWeights, layer: usize) -> Res<()> {
        let (s, stream, rows) = (&mut *self.s, &self.rank.stream, self.rows);
        let keys = match rows <= GEMV_MAX_ROWS {
            true => &s.hashed,
            false => &s.wide,
        };
        self.kernels
            .trunk
            .engram_add(
                stream,
                &mut s.streams,
                keys,
                EngramOperands {
                    bias: &w.bias,
                    gate: &w.gate,
                    value_scale: &w.value_scale,
                    stream_scale: &w.stream_scale,
                },
                &s.live,
                None,
                self.hidden,
                rows,
                Hy4Config::ENGRAM_EPS,
            )
            .map_err(err)?;
        let width = self.hy.streams as usize * self.hidden;
        self.seen("engram_out", layer, |s| &s.streams, width);
        Ok(())
    }
}
