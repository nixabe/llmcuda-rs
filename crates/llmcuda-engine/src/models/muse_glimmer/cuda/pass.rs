//! The pass: its scratch, and what a caller reads of it.

use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream};
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_cuda::kernels::muse::{
    Act22, GEMV_MAX_ROWS, HEAD_DIM, MMA_MAX_ROWS, decode_splits_within, decode_workspace,
    prefill_workspace,
};
use llmcuda_model::MuseConfig;

use super::super::{MuseError, Res, err, same_vocab};
use super::model::MuseModel;
use super::state::MuseState;
use super::weights::Product;
use crate::device::cuda::library;

/// Rows of the widest prefill piece.
pub const SERVING_PASS_ROWS: usize = MuseConfig::SERVING_PASS_ROWS as usize;

/// Most sequences one decode step advances together.
pub const MAX_BATCHED_DECODES: usize = GEMV_MAX_ROWS;

/// Most rows of a verify pass on the integer tensor cores
/// ([`MusePass::verify_many`]), which holds several sequences' drafts.
pub const MAX_VERIFY_ROWS: usize = MMA_MAX_ROWS;

/// What [`MusePass::prefill`] shows the residual stream to after each
/// layer: the layer's index and the stream, `[rows][hidden]`.
pub type Tap<'a> = &'a mut dyn FnMut(usize, &CudaSlice<f32>) -> Result<(), MuseError>;

/// Scratch for a pass: the widest prefill piece and the widest decode batch.
pub struct MusePass {
    pub(super) width: usize,
    /// Rows of a decode or verify pass: segments of the cache table.
    pub(super) rows: usize,
    pub(super) h: CudaSlice<f32>,
    pub(super) x16: CudaSlice<u16>,
    pub(super) x32: CudaSlice<f32>,
    pub(super) qkv: CudaSlice<f32>,
    pub(super) q16: CudaSlice<u16>,
    pub(super) a16: CudaSlice<u16>,
    pub(super) o: CudaSlice<f32>,
    pub(super) gu: CudaSlice<f32>,
    pub(super) act16: CudaSlice<u16>,
    /// The decode GEMV's activations, quantized.
    pub(super) act: Act22,
    pub(super) hg_ws: CudaSlice<f32>,
    /// The projections of a piece of [`library::MIN_ROWS`] rows or more.
    pub(super) lib: Option<library::LibraryGemm>,
    pub(super) attn_ws: CudaSlice<f32>,
    pub(super) attn_splits: usize,
    /// Prefill attention's runs' parts (`MuseKernels::prefill_runs`).
    pub(super) attn_runs: CudaSlice<f32>,
    pub(super) logits: CudaSlice<f32>,
    /// Rows of [`Self::logits`] that the last pass left: none while a pass
    /// runs, so none after one that failed, or that was to leave none.
    live: usize,
    vocab: usize,
    pub(super) ids: CudaSlice<i32>,
    pub(super) tokens: CudaSlice<i32>,
    pub(super) table: CudaSlice<u64>,
    pub(super) seg: CudaSlice<i32>,
    pub(super) positions: CudaSlice<i32>,
    host_table: Vec<u64>,
    /// Whether [`Self::table`] holds `host_table`.
    table_there: bool,
    pub(super) host_seg: Vec<i32>,
    pub(super) host_ids: Vec<i32>,
    /// A prefill piece's tokens.
    pub(super) host_tokens: Vec<i32>,
    /// A norm weight of ones: the embedding's norm has none.
    pub(super) ones: CudaSlice<f32>,
}

/// Rows a prefill piece takes in place of token embeddings: an image's or
/// a video's, as the vision encoder made them. Rows `row .. row + count`
/// of the piece become `src`'s rows from `src_row`, each normalized as a
/// token's embedding is (llama.cpp's `embd_norm` follows its embedding
/// input, whether looked up or given).
#[derive(Clone, Copy)]
pub struct EmbedRows<'a> {
    /// First row of the piece.
    pub row: usize,
    /// Rows.
    pub count: usize,
    /// `[..][hidden]` fp32 rows.
    pub src: &'a CudaSlice<f32>,
    /// First row of `src` taken.
    pub src_row: usize,
}

impl MusePass {
    /// Scratch for prefill pieces of up to `width` rows and decode batches
    /// of up to [`MAX_BATCHED_DECODES`] sequences of up to `max_seq`.
    pub fn new(
        stream: &Arc<CudaStream>,
        model: &MuseModel,
        width: usize,
        max_seq: usize,
    ) -> Res<Self> {
        Self::with_rows(stream, model, width, max_seq, MAX_BATCHED_DECODES)
    }

    /// As [`Self::new`], with room for `rows` rows a decode or verify pass,
    /// from [`MAX_BATCHED_DECODES`] to [`MAX_VERIFY_ROWS`]: what
    /// [`Self::verify_many`] takes past the decode step's.
    pub fn with_rows(
        stream: &Arc<CudaStream>,
        model: &MuseModel,
        width: usize,
        max_seq: usize,
        rows: usize,
    ) -> Res<Self> {
        if width == 0 || width > SERVING_PASS_ROWS {
            return Err(err(format!(
                "a pass of {width} rows; the rings are made for at most {SERVING_PASS_ROWS}"
            )));
        }
        if !(MAX_BATCHED_DECODES..=MAX_VERIFY_ROWS).contains(&rows) {
            return Err(err(format!(
                "decode passes of {rows} rows; from {MAX_BATCHED_DECODES} to {MAX_VERIFY_ROWS}"
            )));
        }
        let (hd, q, ffn) = (model.hidden, model.q_heads * HEAD_DIM, model.ffn);
        let b = rows;
        let wide = width.max(b);
        let a = |n: usize| Cuda::alloc_zeros::<f32>(stream, n.max(1)).map_err(err);
        let a16 = |n: usize| Cuda::alloc_zeros::<u16>(stream, n.max(1)).map_err(err);
        let hg = &model.hgemm;
        let hg_ws = [
            hg.workspace_elems(width, model.qkvg_rows(), hd),
            hg.workspace_elems(width, hd, q),
            hg.workspace_elems(width, 2 * ffn, hd),
            hg.workspace_elems(width, hd, ffn),
        ]
        .into_iter()
        .max()
        .unwrap_or(0);
        let splits = decode_splits_within(max_seq.max(1));
        let segments = rows;
        Ok(Self {
            width,
            rows,
            h: a(wide * hd)?,
            x16: a16(width * hd)?,
            x32: a(b * hd)?,
            qkv: a(wide * model.qkvg_rows())?,
            q16: a16(wide * q)?,
            a16: a16(width * q)?,
            o: a(wide * hd)?,
            gu: a(wide * 2 * ffn)?,
            act16: a16(width * ffn)?,
            act: Act22::new(stream, b * hd.max(q).max(ffn)).map_err(err)?,
            hg_ws: a(hg_ws)?,
            lib: library::LibraryGemm::new(
                stream,
                width,
                &[
                    (model.qkvg_rows(), hd, 1),
                    (hd, q, 1),
                    (2 * ffn, hd, 2),
                    (hd, ffn, 1),
                ],
            )
            .map_err(err)?,
            attn_ws: a(decode_workspace(b, model.kv_heads, splits))?,
            attn_splits: splits,
            attn_runs: a(prefill_workspace(width, model.q_heads))?,
            logits: a(b * model.vocab)?,
            live: 0,
            vocab: model.vocab,
            ids: Cuda::alloc_zeros::<i32>(stream, b).map_err(err)?,
            tokens: Cuda::alloc_zeros::<i32>(stream, wide).map_err(err)?,
            table: Cuda::alloc_zeros::<u64>(stream, model.layer_count() * segments * 2)
                .map_err(err)?,
            seg: Cuda::alloc_zeros::<i32>(stream, 2 * segments).map_err(err)?,
            positions: Cuda::alloc_zeros::<i32>(stream, segments).map_err(err)?,
            host_table: vec![0; model.layer_count() * segments * 2],
            table_there: false,
            host_seg: Vec::with_capacity(2 * segments),
            host_ids: vec![0; b],
            host_tokens: Vec::with_capacity(width),
            ones: Cuda::upload(stream, &vec![1.0f32; hd]).map_err(err)?,
        })
    }

    /// Rows of the widest prefill piece.
    pub fn width(&self) -> usize {
        self.width
    }

    /// The same pass with every projection through `hgemm`, at every width,
    /// and the library's scratch given back: what the library route is
    /// held to.
    pub fn without_library(mut self) -> Self {
        self.lib = None;
        self
    }

    /// Make room for decode attention over sequences of up to `max_seq`:
    /// the one allocation a deeper request can cause, at its admission.
    pub fn reserve(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &MuseModel,
        max_seq: usize,
    ) -> Res<()> {
        let splits = decode_splits_within(max_seq.max(1));
        if splits > self.attn_splits {
            self.attn_ws = Cuda::alloc_zeros::<f32>(
                stream,
                decode_workspace(self.rows, model.kv_heads, splits),
            )
            .map_err(err)?;
            self.attn_splits = splits;
        }
        Ok(())
    }

    /// Bytes that [`Self::reserve`] would ask the device for.
    pub fn growth(&self, model: &MuseModel, max_seq: usize) -> usize {
        match decode_splits_within(max_seq.max(1)) {
            splits if splits > self.attn_splits => {
                size_of::<f32>() * decode_workspace(self.rows, model.kv_heads, splits)
            }
            _ => 0,
        }
    }

    /// The logits of the last pass: one row after a prefill piece, a row a
    /// sequence after a decode step. Scaled and soft-capped.
    pub fn logits(&self) -> &CudaSlice<f32> {
        &self.logits
    }

    /// Rows of [`Self::logits`] that are the last pass's: one after a prefill
    /// piece whose logits were asked for and none after another, a row a
    /// sequence after a decode step, and none after a pass that failed.
    pub fn logits_rows(&self) -> usize {
        self.live
    }

    /// How long a row of logits is.
    pub fn vocab(&self) -> usize {
        self.vocab
    }

    /// What a pass of `model` begins with: the logits of the one before are no
    /// longer any pass's. Refused for a model of another vocabulary than this
    /// was made for.
    pub(super) fn begin(&mut self, model: &MuseModel) -> Res<()> {
        self.live = 0;
        same_vocab(self.vocab, model.vocab)
    }

    /// Fill the cache table for `states` (segment `i` is `states[i]`). The
    /// card has the table of the pass before, which for the same sequences is
    /// this one's.
    pub(super) fn table(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &MuseModel,
        states: &[&MuseState],
    ) -> Res<()> {
        let segments = self.rows;
        let mut moved = false;
        for (layer, _) in model.layers.iter().enumerate() {
            for (s, state) in states.iter().enumerate() {
                let (k, v) = &state.caches[layer];
                let at = (layer * segments + s) * 2;
                let to = [k, v].map(|cache| Cuda::address(cache, stream).raw());
                moved |= self.host_table[at..at + 2] != to;
                self.host_table[at..at + 2].copy_from_slice(&to);
            }
        }
        if moved || !self.table_there {
            self.table_there = false;
            Cuda::copy_from_host(stream, &self.host_table, &mut self.table, 0).map_err(err)?;
            self.table_there = true;
        }
        Ok(())
    }

    /// The head over the first `rows` rows of the planes: logits, scaled
    /// and capped.
    pub(super) fn head(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &MuseModel,
        rows: usize,
        product: Product,
    ) -> Res<()> {
        let k = &model.kernels;
        product.run(
            k,
            stream,
            &model.output,
            &self.act,
            &mut self.logits,
            rows,
            model.vocab,
            model.hidden,
        )?;
        k.cap(
            stream,
            &mut self.logits,
            rows * model.vocab,
            model.muse.logit_scale(),
            model.muse.softcap(),
        )
        .map_err(err)?;
        self.live = rows;
        Ok(())
    }

    /// The likeliest token of each of the first `rows` rows of logits, of
    /// which the last pass must have left as many, for a `model` of its
    /// vocabulary.
    pub fn greedy(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &MuseModel,
        rows: usize,
    ) -> Res<&[i32]> {
        same_vocab(self.vocab, model.vocab)?;
        if rows > self.live {
            return Err(err(format!(
                "{rows} rows to choose tokens from, and the last pass left {}",
                self.live
            )));
        }
        model
            .kernels
            .argmax(stream, &self.logits, rows, model.vocab, &mut self.ids)
            .map_err(err)?;
        Cuda::copy_to_host(stream, &self.ids, 0, &mut self.host_ids[..rows]).map_err(err)?;
        Ok(&self.host_ids[..rows])
    }
}
