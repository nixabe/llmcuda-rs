//! `muse-glimmer`'s kernels on this backend, around the [`GqKernels`]
//! products (`native/gq_muse.h`): the row norms, the heads' norms and
//! rotation with the cache append, the attention and its gated merge, the
//! logit cap and the argmax.
//!
//! The CUDA backend's set for this model (`llmcuda_cuda::kernels::muse`)
//! is built on `mma.sync`, `ldmatrix` and `dp4a`, and its products read
//! Q4_K and IQ4_XS only; the quants that fit a 16 GiB card mix IQ2_S,
//! IQ3_XXS, IQ3_S and the K formats within a layer. So here the products
//! are [`GqKernels`]'s, every format as the file stores it, and this set is
//! the rest of the layer. Its row kernels are the CUDA set's arithmetic;
//! its attention is this backend's, on the wave matrix multiply.
//!
//! # What a launch may touch
//!
//! Every pointer argument is a [`Span`], checked against the extent the
//! launch reaches, as in the rest of [`super`] — but for the caches. The
//! attention reaches a row's caches through a table of device addresses
//! the pass fills (a layer's keys and values, a segment of rows each), as
//! the CUDA set does, so that one launch serves rows of several sequences;
//! those addresses cannot be checked here, and the two launches that read
//! them are `unsafe`.
//!
//! [`GqKernels`]: super::GqKernels

use std::sync::Arc;

use llmcuda_backend::{Backend, DeviceAddress, KernelLaunch, PushArg};

use super::{GqError, Q8_1_BLOCK, Q8_1_BYTES, Span, grid};
use crate::dev::{Cuda, CudaContext, CudaFunction, CudaStream, DriverError};

/// Values a head: the only head width the kernels are written for.
pub const MUSE_HEAD: usize = 128;
/// Most query heads a key-value head: the queries of one wave-matrix
/// product.
pub const MUSE_MAX_GROUP: usize = 16;
/// Floats one (row, head, span) partial of the attention takes: the
/// running maximum, the sum, and the 128 weighted value sums.
pub const MUSE_PART_FLOATS: usize = 2 + MUSE_HEAD;
/// Bytes one head's row of a q8_0 cache takes: its 128 codes and its four
/// binary16 scales.
pub const MUSE_Q8_HEAD_BYTES: usize = 136;

/// Widest row the row kernels take: 1,024 threads of eight values.
const ROW_MAX: usize = 8192;
/// Rows a block of the prefill attention takes, `GM_WR`.
const WIDE_ROWS: usize = 16;
/// Rows from which a launch of one sequence's takes it: past a verify
/// pass's, whose rows must have a decode step's bits.
const WIDE_MIN_ROWS: usize = 25;
/// Most spans a row: what the merge holds the weights of, `GM_MAX_SPANS`.
const MAX_SPANS: usize = 1024;
/// Values of a row a block of the pick reads, `GM_TOP_PART`.
const TOP_PART: usize = 2048;

/// Words (of four bytes) of the scratch [`GqMuse::top_k`] takes for `rows`
/// rows of `n` values and `k` candidates; [`GqMuse::argmax`] for one.
pub const fn top_k_scratch(rows: usize, n: usize, k: usize) -> usize {
    2 * rows * n.div_ceil(TOP_PART) * k
}
/// Threads a row kernel's block.
const ROW_THREADS: usize = 1024;

/// How the attention cuts a row's keys into spans: as many as spans of
/// `min_keys` keys make, and at most `max`. The cut is a function of the
/// row's position and these two alone, so a row's bits do not depend on
/// the rows beside it, nor on how many there are.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Spans {
    /// Fewest keys a span.
    pub min_keys: usize,
    /// Most spans a row: the partials' stride, and the grid's depth.
    pub max: usize,
}

impl Spans {
    /// What `rows` rows of `q_heads` heads leave in the partials' buffer,
    /// in floats.
    pub fn part_floats(self, rows: usize, q_heads: usize) -> usize {
        rows * q_heads * self.max * MUSE_PART_FLOATS
    }
}

/// Bytes one position's row of a cache takes: binary16, or with `q8`
/// q8_0.
pub fn muse_cache_row_bytes(kv_heads: usize, q8: bool) -> usize {
    if q8 {
        kv_heads * MUSE_Q8_HEAD_BYTES
    } else {
        kv_heads * MUSE_HEAD * 2
    }
}

/// The geometry of a layer's attention.
#[derive(Clone, Copy, Debug)]
pub struct MuseAttn {
    pub q_heads: usize,
    pub kv_heads: usize,
    /// Positions a row reads, its own included; zero for every earlier one.
    pub window: usize,
    /// Position `j` is cache row `j & mask`: a ring's rows less one, or -1
    /// for a linear cache.
    pub mask: i32,
    /// The caches are q8_0, not binary16.
    pub q8: bool,
}

/// Where a pass's rows read and write their caches.
#[derive(Clone, Copy, Debug)]
pub struct MuseRows<'a> {
    /// `[layers][max_segments][2]` device addresses, `u64`: a segment's key
    /// and value caches for each layer.
    pub table: Span<'a>,
    /// The layer whose caches the launch uses.
    pub layer: usize,
    /// Segments a layer of the table holds.
    pub max_segments: usize,
    /// `[segments][2]` `i32`s: a segment's first row and its first
    /// position. Row `r` is in the last segment whose first row is at most
    /// `r`, at that segment's first position plus its offset in it.
    pub seg: Span<'a>,
    /// Segments in use.
    pub segments: usize,
}

impl MuseRows<'_> {
    fn args(&self, what: &'static str) -> Result<(DeviceAddress, DeviceAddress), GqError> {
        if self.segments == 0 || self.segments > self.max_segments {
            return Err(GqError::Shape(format!(
                "{what}: {} segments of a table of {}",
                self.segments, self.max_segments
            )));
        }
        let table = self
            .table
            .hold::<u64>("the cache table", (self.layer + 1) * self.max_segments * 2)?;
        let seg = self.seg.ints("the segments", 2 * self.segments)?;
        Ok((table, seg))
    }
}

/// The set, compiled once a model.
pub struct GqMuse {
    norm: CudaFunction,
    post: CudaFunction,
    rope: CudaFunction,
    qk: CudaFunction,
    attn: CudaFunction,
    attn_q8: CudaFunction,
    attn_wide: CudaFunction,
    attn_wide_q8: CudaFunction,
    merge: CudaFunction,
    cap: CudaFunction,
    top: [CudaFunction; 2],
}

/// The set's source.
pub fn muse_source() -> String {
    let mut src = String::new();
    src.push_str(include_str!("../native/wmma.h"));
    src.push_str(include_str!("../native/gq_muse.h"));
    src.push_str(include_str!("../native/gq_muse_attn.h"));
    src
}

/// Where a row kernel writes its `rows` rows of `n` as q8_1, or null.
fn q8_1(what: &str, y: Option<Span<'_>>, rows: usize, n: usize) -> Result<DeviceAddress, GqError> {
    let Some(y) = y else {
        return Ok(DeviceAddress::from_raw(0));
    };
    if !n.is_multiple_of(Q8_1_BLOCK) {
        return Err(GqError::Shape(format!(
            "{what}: rows of {n} are not whole q8_1 blocks"
        )));
    }
    y.hold::<u8>("the q8_1 rows", rows * n / Q8_1_BLOCK * Q8_1_BYTES)
}

fn row_shape(what: &str, n: usize) -> Result<(), GqError> {
    if n == 0 || n > ROW_MAX {
        return Err(GqError::Shape(format!(
            "{what}: rows of {n}; the row kernels take 1 to {ROW_MAX}"
        )));
    }
    Ok(())
}

impl GqMuse {
    /// Compile the set for `ctx`'s device.
    pub fn new(ctx: &Arc<CudaContext>) -> Result<Self, GqError> {
        let image = Cuda::compile(ctx, &muse_source(), "muse-glimmer kernels")
            .map_err(|why| GqError::Driver(DriverError::Kernels(why)))?;
        let module = Cuda::load(ctx, &image)?;
        let k = |name: &str| Cuda::kernel(&module, name);
        Ok(Self {
            norm: k("gm_norm")?,
            post: k("gm_post")?,
            rope: k("gm_rope")?,
            qk: k("gm_qk")?,
            attn: k("gm_attn")?,
            attn_q8: k("gm_attn_q8")?,
            attn_wide: k("gm_attn_wide")?,
            attn_wide_q8: k("gm_attn_wide_q8")?,
            merge: k("gm_attn_merge")?,
            cap: k("gm_cap")?,
            top: [k("gm_top_part")?, k("gm_top_merge")?],
        })
    }

    /// `out = rms_norm(x, w, eps)` over `rows` rows of `n`, `w` none for no
    /// weight (the embedding norm). `out` may be `x`.
    #[allow(clippy::too_many_arguments)]
    pub fn norm(
        &self,
        stream: &Arc<CudaStream>,
        x: Span<'_>,
        w: Option<Span<'_>>,
        out: Span<'_>,
        rows: usize,
        n: usize,
        eps: f32,
    ) -> Result<(), GqError> {
        row_shape("norm", n)?;
        if rows == 0 {
            return Ok(());
        }
        let x = x.floats("norm: the rows", rows * n)?;
        let w = match w {
            Some(w) => w.floats("norm: the weight", n)?,
            None => DeviceAddress::from_raw(0),
        };
        let out = out.floats("norm: the output", rows * n)?;
        let n32 = n as i32;
        let mut l = Cuda::launch(stream, &self.norm);
        l.arg(&x).arg(&w).arg(&out).arg(&n32).arg(&eps);
        // SAFETY: five arguments in the kernel's order; a block a row,
        // reading and writing that row: the extents checked above.
        unsafe { l.launch(grid(rows, 1, 1, ROW_THREADS, 0)) }?;
        Ok(())
    }

    /// The residual add after a branch: `h += rms_norm(o, w_post,
    /// eps_post)` a row, then with `next = (w, eps)` the next pre-norm of
    /// the new stream into `out`, and with `quantized` that norm's q8_1 as
    /// well, as [`super::GqKernels::quantize`] makes it.
    #[allow(clippy::too_many_arguments)]
    pub fn post(
        &self,
        stream: &Arc<CudaStream>,
        h: Span<'_>,
        o: Span<'_>,
        w_post: Span<'_>,
        eps_post: f32,
        next: Option<(Span<'_>, f32)>,
        out: Span<'_>,
        quantized: Option<Span<'_>>,
        rows: usize,
        n: usize,
    ) -> Result<(), GqError> {
        row_shape("post", n)?;
        if rows == 0 {
            return Ok(());
        }
        let h = h.floats("post: the stream", rows * n)?;
        let o = o.floats("post: the branch", rows * n)?;
        let w_post = w_post.floats("post: the branch's norm", n)?;
        let (w_next, eps_next, out) = match next {
            Some((w, eps)) => (
                w.floats("post: the next norm", n)?,
                eps,
                out.floats("post: the output", rows * n)?,
            ),
            None => (DeviceAddress::from_raw(0), 0.0, DeviceAddress::from_raw(0)),
        };
        let y = q8_1("post", quantized, rows, n)?;
        let n32 = n as i32;
        let mut l = Cuda::launch(stream, &self.post);
        l.arg(&h)
            .arg(&o)
            .arg(&w_post)
            .arg(&w_next)
            .arg(&out)
            .arg(&n32)
            .arg(&eps_post)
            .arg(&eps_next)
            .arg(&y);
        // SAFETY: nine arguments in the kernel's order; a block a row,
        // reading and writing that row: the extents checked above.
        unsafe { l.launch(grid(rows, 1, 1, ROW_THREADS, 0)) }?;
        Ok(())
    }

    /// The rotary pairs of `n` rows' positions, base `base`: 64 cosines and
    /// 64 sines a row into `out`, for every [`Self::qk`] of the pass that
    /// rotates.
    pub fn rope(
        &self,
        stream: &Arc<CudaStream>,
        rows: &MuseRows<'_>,
        n: usize,
        base: f32,
        out: Span<'_>,
    ) -> Result<(), GqError> {
        if n == 0 {
            return Ok(());
        }
        let (_, seg) = rows.args("rope")?;
        let out = out.floats("rope: the pairs", n * MUSE_HEAD)?;
        let segs = rows.segments as i32;
        let mut l = Cuda::launch(stream, &self.rope);
        l.arg(&out).arg(&seg).arg(&segs).arg(&base);
        // SAFETY: four arguments in the kernel's order; a block a row,
        // writing its pairs: the extents checked above.
        unsafe { l.launch(grid(n, 1, 1, MUSE_HEAD / 2, 0)) }?;
        Ok(())
    }

    /// The query and key head norms, the rotation (`rope`: a sliding
    /// layer's, [`Self::rope`]'s for the same rows), and the cache append, a row each: `qkv`
    /// holds a row every `stride` floats, the queries at `offsets.0`, the
    /// keys at `.1` and the values at `.2`; the queries go to `q16`
    /// `[rows][q_heads][128]` binary16, the keys and values to row
    /// `position & mask` of the row's segment's caches.
    ///
    /// # Safety
    ///
    /// Every address `rows.table` holds for `rows.layer` and the segments
    /// in use is a live cache of `attn`'s format with a row for `position &
    /// mask` of every row of its segment.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qk(
        &self,
        stream: &Arc<CudaStream>,
        qkv: Span<'_>,
        stride: usize,
        offsets: (usize, usize, usize),
        q_norm: Span<'_>,
        k_norm: Span<'_>,
        q16: Span<'_>,
        rows: &MuseRows<'_>,
        n: usize,
        attn: MuseAttn,
        rope: Option<Span<'_>>,
        eps: f32,
    ) -> Result<(), GqError> {
        let (q_off, k_off, v_off) = offsets;
        let q_rows = attn.q_heads * MUSE_HEAD;
        let kv_rows = attn.kv_heads * MUSE_HEAD;
        if q_off + q_rows > stride || k_off + kv_rows > stride || v_off + kv_rows > stride {
            return Err(GqError::Shape(format!(
                "qk: rows of {stride} with queries at {q_off}, keys at {k_off}, values at {v_off}"
            )));
        }
        if [q_off, k_off, v_off, stride].iter().any(|o| o % 4 != 0) {
            return Err(GqError::Shape(
                "qk: the heads are read as runs of four floats".into(),
            ));
        }
        if n == 0 {
            return Ok(());
        }
        let (table, seg) = rows.args("qk")?;
        let qkv = qkv.floats("qk: the projections", (n - 1) * stride + stride)?;
        let q_norm = q_norm.floats("qk: the query norm", MUSE_HEAD)?;
        let k_norm = k_norm.floats("qk: the key norm", MUSE_HEAD)?;
        let q16 = q16.hold::<u16>("qk: the queries", n * q_rows)?;
        let (st, qo, ko, vo) = (stride as i32, q_off as i32, k_off as i32, v_off as i32);
        let (layer, max_seg, segs) = (
            rows.layer as i32,
            rows.max_segments as i32,
            rows.segments as i32,
        );
        let (qh, kvh) = (attn.q_heads as i32, attn.kv_heads as i32);
        let rope = match rope {
            Some(rope) => rope.floats("qk: the rotary pairs", n * MUSE_HEAD)?,
            None => DeviceAddress::from_raw(0),
        };
        let q8 = i32::from(attn.q8);
        let mut l = Cuda::launch(stream, &self.qk);
        l.arg(&qkv)
            .arg(&st)
            .arg(&qo)
            .arg(&ko)
            .arg(&vo)
            .arg(&q_norm)
            .arg(&k_norm)
            .arg(&q16)
            .arg(&table)
            .arg(&layer)
            .arg(&max_seg)
            .arg(&seg)
            .arg(&segs)
            .arg(&qh)
            .arg(&kvh)
            .arg(&rope)
            .arg(&eps)
            .arg(&attn.mask)
            .arg(&q8);
        // SAFETY: nineteen arguments in the kernel's order; a block a row,
        // reading its row of the projections and writing its queries and
        // its cache rows: the extents checked above, and the caches the
        // caller's.
        unsafe { l.launch(grid(n, 1, 1, ROW_THREADS, 0)) }?;
        Ok(())
    }

    /// Gated attention of `n` rows, each a query at its own position
    /// against its own segment's caches (which [`Self::qk`] has written for
    /// every row of the launch), then the spans' merge and the output gate:
    /// `out[row][h] = attention * sigmoid(gate[row][gate_off + h])`, fp32,
    /// `[rows][q_heads][128]`, the gate a row every `gate_stride` floats.
    /// `part` is scratch of [`Spans::part_floats`] for `n` rows. With
    /// `quantized`, `out`'s q8_1 as well.
    ///
    /// # Safety
    ///
    /// As [`Self::qk`]'s, and every cache holds the rows of every position
    /// up to its row's that the window reaches.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn attention(
        &self,
        stream: &Arc<CudaStream>,
        q16: Span<'_>,
        rows: &MuseRows<'_>,
        part: Span<'_>,
        gate: Span<'_>,
        gate_stride: usize,
        gate_off: usize,
        out: Span<'_>,
        quantized: Option<Span<'_>>,
        n: usize,
        attn: MuseAttn,
        spans: Spans,
    ) -> Result<(), GqError> {
        if attn.kv_heads == 0
            || !attn.q_heads.is_multiple_of(attn.kv_heads)
            || attn.q_heads / attn.kv_heads > MUSE_MAX_GROUP
        {
            return Err(GqError::Shape(format!(
                "attention: {} query heads over {}; a group is at most {MUSE_MAX_GROUP}",
                attn.q_heads, attn.kv_heads
            )));
        }
        if spans.min_keys == 0 || spans.max == 0 || spans.max > MAX_SPANS {
            return Err(GqError::Shape(format!("attention: spans {spans:?}")));
        }
        if n == 0 {
            return Ok(());
        }
        let q_rows = attn.q_heads * MUSE_HEAD;
        if gate_off + q_rows > gate_stride {
            return Err(GqError::Shape(format!(
                "attention: a gate of {q_rows} at {gate_off} in rows of {gate_stride}"
            )));
        }
        let (table, seg) = rows.args("attention")?;
        let q16 = q16.hold::<u16>("attention: the queries", n * q_rows)?;
        let part = part.floats(
            "attention: the partials",
            spans.part_floats(n, attn.q_heads),
        )?;
        let gate = gate.floats("attention: the gate", (n - 1) * gate_stride + gate_stride)?;
        let out = out.floats("attention: the output", n * q_rows)?;
        let y = q8_1("attention", quantized, n, q_rows)?;
        let (layer, max_seg, segs) = (
            rows.layer as i32,
            rows.max_segments as i32,
            rows.segments as i32,
        );
        let (qh, kvh) = (attn.q_heads as i32, attn.kv_heads as i32);
        let (window, min_keys, max_spans) =
            (attn.window as i32, spans.min_keys as i32, spans.max as i32);
        let scale = 1.0f32 / (MUSE_HEAD as f32).sqrt();
        // A piece of one sequence's rows: a block of them decodes a key once.
        let wide = rows.segments == 1 && n >= WIDE_MIN_ROWS;
        let kernel = match (wide, attn.q8) {
            (true, true) => &self.attn_wide_q8,
            (true, false) => &self.attn_wide,
            (false, true) => &self.attn_q8,
            (false, false) => &self.attn,
        };
        let segs = if wide { n as i32 } else { segs };
        let mut l = Cuda::launch(stream, kernel);
        l.arg(&q16)
            .arg(&table)
            .arg(&layer)
            .arg(&max_seg)
            .arg(&seg)
            .arg(&segs)
            .arg(&part)
            .arg(&qh)
            .arg(&kvh)
            .arg(&window)
            .arg(&attn.mask)
            .arg(&min_keys)
            .arg(&scale);
        // SAFETY: thirteen arguments in the kernel's order; a wave a (key-
        // value head, row, span), reading its row's queries and the cache
        // rows its span covers and writing its partials: the extents
        // checked above, and the caches the caller's.
        let (blocks, threads) = if wide {
            (n.div_ceil(WIDE_ROWS), 32 * WIDE_ROWS)
        } else {
            (n, 32)
        };
        unsafe { l.launch(grid(attn.kv_heads, blocks, spans.max, threads, 0)) }?;
        drop(l);
        let segs = rows.segments as i32;
        let wide_rows = if wide { n as i32 } else { 0 };
        let (gs, go) = (gate_stride as i32, gate_off as i32);
        let mut l = Cuda::launch(stream, &self.merge);
        l.arg(&part)
            .arg(&gate)
            .arg(&gs)
            .arg(&go)
            .arg(&seg)
            .arg(&segs)
            .arg(&out)
            .arg(&window)
            .arg(&min_keys)
            .arg(&max_spans)
            .arg(&y)
            .arg(&wide_rows);
        // SAFETY: twelve arguments in the kernel's order; a block a (head,
        // row), a thread an element, reading the partials of the spans that
        // hold keys and writing the row's head: the extents checked above.
        unsafe { l.launch(grid(attn.q_heads, n, 1, MUSE_HEAD, 0)) }?;
        Ok(())
    }

    /// `x = cap * tanh(scale * x / cap)` over `n` values, in place, or
    /// `scale * x` with `cap` zero.
    pub fn cap(
        &self,
        stream: &Arc<CudaStream>,
        x: Span<'_>,
        n: usize,
        scale: f32,
        cap: f32,
    ) -> Result<(), GqError> {
        if n == 0 {
            return Ok(());
        }
        let x = x.floats("cap: the logits", n)?;
        let n64 = n as i64;
        let mut l = Cuda::launch(stream, &self.cap);
        l.arg(&x).arg(&n64).arg(&scale).arg(&cap);
        // SAFETY: four arguments in the kernel's order; a thread a value
        // below `n`: the extent checked above.
        unsafe { l.launch(grid(n.div_ceil(256), 1, 1, 256, 0)) }?;
        Ok(())
    }

    /// The largest value of each of `rows` rows of `n`, and its lowest
    /// index among equals, into `out`; `scratch` as [`top_k_scratch`].
    pub fn argmax(
        &self,
        stream: &Arc<CudaStream>,
        x: Span<'_>,
        rows: usize,
        n: usize,
        scratch: Span<'_>,
        out: Span<'_>,
    ) -> Result<(), GqError> {
        self.top_k(stream, x, rows, n, 1, scratch, out, None)
    }

    /// The `k` largest of each of `rows` rows of `n` values, largest first
    /// and the lowest index first among equals: `ids`, and with `values`
    /// theirs, `[rows][k]`, as `llmcuda_kernels::dflash2::top_k`. `scratch`
    /// holds [`top_k_scratch`] words.
    #[allow(clippy::too_many_arguments)]
    pub fn top_k(
        &self,
        stream: &Arc<CudaStream>,
        x: Span<'_>,
        rows: usize,
        n: usize,
        k: usize,
        scratch: Span<'_>,
        ids: Span<'_>,
        values: Option<Span<'_>>,
    ) -> Result<(), GqError> {
        if rows == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        if k > n || k > TOP_PART || n > i32::MAX as usize {
            return Err(GqError::Shape(format!("the {k} largest of rows of {n}")));
        }
        let x = x.floats("top_k: the rows", rows * n)?;
        let half = top_k_scratch(rows, n, k) / 2;
        let cv = scratch.floats("top_k: the parts' values", half)?;
        let ci = scratch
            .skip::<f32>(half)
            .ints("top_k: the parts' indices", half)?;
        let ids = ids.ints("top_k: the indices", rows * k)?;
        let values = match values {
            Some(v) => v.floats("top_k: the values", rows * k)?,
            None => DeviceAddress::from_raw(0),
        };
        let parts = n.div_ceil(TOP_PART);
        let (n32, k32, parts32) = (n as i32, k as i32, parts as i32);
        let mut l = Cuda::launch(stream, &self.top[0]);
        l.arg(&x).arg(&n32).arg(&k32).arg(&cv).arg(&ci);
        // SAFETY: five arguments in the kernel's order; a block a part of a
        // row, writing its `k` candidates: the extents checked above.
        unsafe { l.launch(grid(parts, rows, 1, 256, 0)) }?;
        let mut l = Cuda::launch(stream, &self.top[1]);
        l.arg(&cv)
            .arg(&ci)
            .arg(&parts32)
            .arg(&k32)
            .arg(&ids)
            .arg(&values);
        // SAFETY: six arguments in the kernel's order; a block a row,
        // reading its candidates and writing its `k`: the extents checked
        // above.
        unsafe { l.launch(grid(rows, 1, 1, 256, 0)) }?;
        Ok(())
    }
}
