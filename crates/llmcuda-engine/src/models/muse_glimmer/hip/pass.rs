//! The pass: its scratch, and what a caller reads of it.

use std::sync::Arc;

use llmcuda_backend::Backend;
use llmcuda_hip::kernels::gq::{Format, MUSE_HEAD, Span, Spans};
use llmcuda_hip::{Hip, HipBuffer, HipStream};
use llmcuda_model::{ModelConfig, MuseConfig};

use super::super::{MuseError, Res, err, same_vocab};
use super::model::MuseModel;
use super::state::MuseState;
use super::weights::{Copied, Input, Mat, product};
use crate::stage_profile::Profile;

/// Rows of the widest prefill piece.
pub const SERVING_PASS_ROWS: usize = MuseConfig::SERVING_PASS_ROWS as usize;

/// Most sequences one decode step advances together.
pub const MAX_BATCHED_DECODES: usize = 8;

/// Most rows of a verify pass of several sequences ([`MusePass::verify_many`]).
pub const MAX_VERIFY_ROWS: usize = 16;

/// How a decode or verify row's keys are cut: spans of at least 256 keys,
/// at most 128 of them: at 131,072 positions 256 cost the step 0.1 ms more
/// and 512 a millisecond, joining them being most of a span's price.
pub const DECODE_SPANS: Spans = Spans {
    min_keys: 256,
    max: 128,
};

/// Rows times spans the attention's partials hold, prefill's spans shrinking
/// as its pieces widen: four a row at 512.
const PART_ROWS: usize = MAX_BATCHED_DECODES * 256;

/// How a prefill piece's rows' keys are cut, in a pass of `width` rows:
/// spans of at least 512 keys, as many as the partials hold for every row
/// of the widest piece. A function of the pass, not of the piece, so that a
/// prompt cut into the same pieces gives the same bits.
pub fn prefill_spans(width: usize) -> Spans {
    Spans {
        min_keys: 512,
        max: (PART_ROWS / width.max(1)).clamp(1, 256),
    }
}

/// Which product a pass of a few rows contracts on: always the vector dots
/// at these widths; named for the CUDA forward's API.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Rows {
    /// At most [`MAX_BATCHED_DECODES`] rows.
    Decode,
    /// At most [`MAX_VERIFY_ROWS`] rows.
    Verify,
}

/// What [`MusePass::prefill`] shows the residual stream to after each
/// layer: the layer's index and the stream, `[rows][hidden]`.
pub type Tap<'a> = &'a mut dyn FnMut(usize, &HipBuffer<f32>) -> Result<(), MuseError>;

/// The lengths of a pass's buffers, in their elements, for prefill pieces
/// of `width` rows and steps of `rows`: one place for what is allocated and
/// what is planned for.
struct Sizes {
    /// `[wide][hidden]` floats: the stream, a norm's output, a branch's.
    pub(super) stream: usize,
    /// `[wide][2 q + 2 kv]` floats: the four input projections' outputs.
    pub(super) qkvg: usize,
    /// `[wide][128]` floats: the rotary pairs.
    pub(super) rope: usize,
    /// `[wide][q]`: the queries (binary16) and the gated attention (fp32).
    queries: usize,
    /// `[wide][2 ffn]` floats: the feed-forward's gate and up.
    pub(super) gate_up: usize,
    /// Bytes of a product input's copy: the down projection's, binary16,
    /// the largest (two bytes a value, where q8_1 is 36 bytes a 32).
    pub(super) copy: usize,
    /// Floats of the attention's partials.
    pub(super) part: usize,
    /// `[rows][vocab]` floats.
    pub(super) logits: usize,
    /// `u64`s of the cache table.
    pub(super) table: usize,
}

impl Sizes {
    pub(super) fn new(config: &ModelConfig, width: usize, rows: usize) -> Self {
        let hd = config.hidden_size as usize;
        let q_heads = config.attention.q_heads as usize;
        let q = q_heads * MUSE_HEAD;
        let kv = config.attention.kv_heads as usize * MUSE_HEAD;
        let ffn = config.ffn.dense().map_or(0, |f| f.intermediate as usize);
        let wide = width.max(rows);
        Self {
            stream: wide * hd,
            qkvg: wide * (2 * q + 2 * kv),
            rope: wide * MUSE_HEAD,
            queries: wide * q,
            gate_up: wide * 2 * ffn,
            copy: wide * hd.max(q).max(ffn) * 2,
            part: DECODE_SPANS
                .part_floats(rows, q_heads)
                .max(prefill_spans(width).part_floats(width, q_heads)),
            logits: rows * config.vocab_size as usize,
            table: config.num_layers as usize * rows * 2,
        }
    }
}

/// Scratch for a pass: the widest prefill piece and the widest decode or
/// verify step.
pub struct MusePass {
    pub(super) width: usize,
    /// Rows of a decode or verify pass: segments of the cache table.
    pub(super) rows: usize,
    pub(super) h: HipBuffer<f32>,
    pub(super) x: HipBuffer<f32>,
    pub(super) qkvg: HipBuffer<f32>,
    /// The pass's rotary pairs, a row a position.
    pub(super) rope: HipBuffer<f32>,
    pub(super) q16: HipBuffer<u16>,
    pub(super) attn: HipBuffer<f32>,
    pub(super) o: HipBuffer<f32>,
    pub(super) gate_up: HipBuffer<f32>,
    /// A product input's q8_1 or binary16 copy.
    pub(super) copy: HipBuffer<u8>,
    pub(super) part: HipBuffer<f32>,
    pub(super) logits: HipBuffer<f32>,
    /// Rows of [`Self::logits`] that the last pass left: none while a pass
    /// runs, so none after one that failed, or that was to leave none.
    live: usize,
    vocab: usize,
    ids: HipBuffer<i32>,
    pub(super) table: HipBuffer<u64>,
    pub(super) seg: HipBuffer<i32>,
    pub(super) host_rows: Vec<f32>,
    host_table: Vec<u64>,
    /// What `table` holds on the device, so that a pass whose sequences
    /// are the last pass's does not copy it again.
    uploaded_table: Vec<u64>,
    host_seg: Vec<i32>,
    pub(super) host_ids: Vec<i32>,
    /// Marks every stage of every pass, when a bench asks.
    profile: Option<Profile>,
}

impl MusePass {
    /// Scratch for prefill pieces of up to `width` rows and decode steps of
    /// up to [`MAX_BATCHED_DECODES`] sequences. `max_seq` is the CUDA
    /// forward's argument; the attention's scratch here does not grow with
    /// the depth.
    pub fn new(
        stream: &Arc<HipStream>,
        model: &MuseModel,
        width: usize,
        max_seq: usize,
    ) -> Res<Self> {
        Self::with_rows(stream, model, width, max_seq, MAX_BATCHED_DECODES)
    }

    /// As [`Self::new`], with room for `rows` rows a decode or verify pass,
    /// from [`MAX_BATCHED_DECODES`] to [`MAX_VERIFY_ROWS`].
    pub fn with_rows(
        stream: &Arc<HipStream>,
        model: &MuseModel,
        width: usize,
        _max_seq: usize,
        rows: usize,
    ) -> Res<Self> {
        let most = model.muse.ring_rows() as usize - model.muse.sliding_window as usize;
        if width == 0 || width > SERVING_PASS_ROWS.min(most) {
            return Err(err(format!(
                "a pass of {width} rows; the rings are made for at most {}",
                SERVING_PASS_ROWS.min(most)
            )));
        }
        if !(MAX_BATCHED_DECODES..=MAX_VERIFY_ROWS).contains(&rows) {
            return Err(err(format!(
                "decode passes of {rows} rows; from {MAX_BATCHED_DECODES} to {MAX_VERIFY_ROWS}"
            )));
        }
        let z = Sizes::new(&model.config, width, rows);
        let a = |n: usize| Hip::alloc_zeros::<f32>(stream, n.max(1)).map_err(err);
        let host_table = vec![0; z.table];
        Ok(Self {
            width,
            rows,
            h: a(z.stream)?,
            x: a(z.stream)?,
            qkvg: a(z.qkvg)?,
            rope: a(z.rope)?,
            q16: Hip::alloc_zeros::<u16>(stream, z.queries).map_err(err)?,
            attn: a(z.queries)?,
            o: a(z.stream)?,
            gate_up: a(z.gate_up)?,
            copy: Hip::alloc_zeros::<u8>(stream, z.copy).map_err(err)?,
            part: a(z.part)?,
            logits: a(z.logits)?,
            live: 0,
            vocab: model.vocab,
            ids: Hip::alloc_zeros::<i32>(stream, rows).map_err(err)?,
            table: Hip::alloc_zeros::<u64>(stream, z.table).map_err(err)?,
            seg: Hip::alloc_zeros::<i32>(stream, 2 * rows).map_err(err)?,
            host_rows: Vec::with_capacity(z.stream),
            uploaded_table: vec![0; z.table],
            host_table,
            host_seg: Vec::with_capacity(2 * rows),
            host_ids: vec![0; rows],
            profile: None,
        })
    }

    /// Device bytes [`Self::with_rows`] allocates for a model of `config`:
    /// what a server plans for the pass beside the weights and caches.
    pub fn scratch_bytes(config: &ModelConfig, width: usize, rows: usize) -> u64 {
        let z = Sizes::new(config, width, rows);
        let floats = 3 * z.stream + z.qkvg + z.rope + z.queries + z.gate_up + z.part + z.logits;
        (4 * floats + 2 * z.queries + z.copy + 8 * z.table + 4 * 3 * rows) as u64
    }

    /// The profile every pass marks its stages in, for a bench to set,
    /// clear and read. A product's label is its matrix and its format.
    pub fn profile(&mut self) -> &mut Option<Profile> {
        &mut self.profile
    }

    /// The end of a stage, when profiling; `w` is the matrix a product
    /// stage read.
    pub(super) fn mark(
        &self,
        stream: &Arc<HipStream>,
        stage: &'static str,
        w: Option<&Mat>,
    ) -> Res<()> {
        let Some(profile) = &self.profile else {
            return Ok(());
        };
        match w {
            Some(w) => profile.mark(stream, format!("{stage} {}", Format(w.ty as u32).name())),
            None => profile.mark(stream, stage),
        }
        .map_err(err)
    }

    /// Rows of the widest prefill piece.
    pub fn width(&self) -> usize {
        self.width
    }

    /// Make room for decode attention over sequences of up to `max_seq`:
    /// nothing here, whose attention's scratch is cut by spans, not depth.
    pub fn reserve(
        &mut self,
        _stream: &Arc<HipStream>,
        _model: &MuseModel,
        _max_seq: usize,
    ) -> Res<()> {
        Ok(())
    }

    /// Bytes that [`Self::reserve`] would ask the device for: none.
    pub fn growth(&self, _model: &MuseModel, _max_seq: usize) -> usize {
        0
    }

    /// The logits of the last pass that made any: one row after a prefill
    /// piece asked for them, a row a sequence after a decode step. Scaled
    /// and soft-capped.
    pub fn logits(&self) -> &HipBuffer<f32> {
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

    /// Fill the cache table for `states` (segment `i` is `states[i]`), and
    /// copy it to the device if it is not what is there.
    pub(super) fn table(
        &mut self,
        stream: &Arc<HipStream>,
        model: &MuseModel,
        states: &[&MuseState],
    ) -> Res<()> {
        let segments = self.rows;
        for layer in 0..model.layer_count() {
            for (s, state) in states.iter().enumerate() {
                let (k, v) = &state.caches[layer];
                let at = (layer * segments + s) * 2;
                self.host_table[at] = Hip::address(k, stream).raw();
                self.host_table[at + 1] = Hip::address(v, stream).raw();
            }
        }
        if self.host_table != self.uploaded_table {
            Hip::copy_from_host(stream, &self.host_table, &mut self.table, 0).map_err(err)?;
            self.uploaded_table.copy_from_slice(&self.host_table);
        }
        Ok(())
    }

    /// The rows' segments: `(first row, first position)` each.
    pub(super) fn segments(&mut self, stream: &Arc<HipStream>, segs: &[(usize, usize)]) -> Res<()> {
        self.host_seg.clear();
        for &(row, position) in segs {
            self.host_seg.extend([row as i32, position as i32]);
        }
        Hip::copy_from_host(stream, &self.host_seg, &mut self.seg, 0).map_err(err)
    }

    /// The head over `rows` rows of the output norm's planes from row
    /// `first`: logits, scaled and capped, into [`Self::logits`]. With
    /// `made`, the rows' q8_1 is in `copy` already.
    pub(super) fn head(
        &mut self,
        stream: &Arc<HipStream>,
        model: &MuseModel,
        first: usize,
        rows: usize,
        made: bool,
    ) -> Res<()> {
        let hd = model.hidden;
        let x = Span::of(&self.x, stream).skip::<f32>(first * hd);
        // A step's rows are all the head's, and the last layer's norm left
        // their q8_1.
        let made = if made { Copied::Q8 } else { Copied::Nothing };
        let input = Input::made(x, hd, hd, Span::of(&self.copy, stream), made);
        product(
            &model.gq,
            stream,
            &model.output,
            &input,
            rows,
            Span::of(&self.logits, stream),
            model.vocab,
        )?;
        self.mark(stream, "head", Some(&model.output))?;
        model
            .k
            .cap(
                stream,
                Span::of(&self.logits, stream),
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
        stream: &Arc<HipStream>,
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
            .k
            .argmax(
                stream,
                Span::of(&self.logits, stream),
                rows,
                model.vocab,
                // Nothing of the attention's is wanted by now.
                Span::of(&self.part, stream),
                Span::of(&self.ids, stream),
            )
            .map_err(err)?;
        Hip::copy_to_host(stream, &self.ids, 0, &mut self.host_ids[..rows]).map_err(err)?;
        Ok(&self.host_ids[..rows])
    }
}
