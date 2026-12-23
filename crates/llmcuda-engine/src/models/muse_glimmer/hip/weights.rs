//! A matrix in the file's own format, and the products over it.

use std::cell::Cell;
use std::sync::Arc;

use llmcuda_backend::Backend;
use llmcuda_gguf::{GgmlType, GgufFile};
use llmcuda_hip::kernels::gq::{Activations, Format, GqKernels, MMA_ROWS, Matrix, Span};
use llmcuda_hip::{Hip, HipBuffer, HipStream};
use llmcuda_kernels::quant;
use smallvec::SmallVec;

use super::super::{Res, err};
use super::pass::MAX_VERIFY_ROWS;

/// Columns from which a quantized projection runs on the wave matrix
/// multiply rather than the integer vector dots. A pass on it decodes every
/// weight whatever its width, about 150 ms of UD-IQ3_M on an RX 9070 up to
/// 64 rows, where the dots cost about 5 a row. Above [`MAX_VERIFY_ROWS`], so
/// that every verify pass is the decode step's arithmetic.
pub(super) const MMA_MIN_COLUMNS: usize = 25;

const _: () = assert!(MMA_MIN_COLUMNS > MAX_VERIFY_ROWS);

/// Rows below which a projection stays on the vector dots: a block of the
/// wave-matrix product is 128 rows.
const MMA_MIN_ROWS: usize = 64;

/// A weight in the file's own layout: `rows` rows of `cols` values.
pub(super) struct Mat {
    pub(super) bytes: HipBuffer<u8>,
    pub(super) ty: GgmlType,
    pub(super) rows: usize,
    pub(super) cols: usize,
}

impl Mat {
    pub(super) fn matrix(&self, stream: &Arc<HipStream>) -> Matrix<'_> {
        Matrix {
            at: Span::of(&self.bytes, stream),
            ty: Format(self.ty as u32),
            rows: self.rows,
            cols: self.cols,
        }
    }

    pub(super) fn is_float(&self) -> bool {
        matches!(self.ty, GgmlType::F32 | GgmlType::F16 | GgmlType::Bf16)
    }

    pub(super) fn len(&self) -> usize {
        Hip::buffer_len(&self.bytes)
    }
}

/// One layer's weights.
pub(super) struct Layer {
    pub(super) attn_norm: HipBuffer<f32>,
    pub(super) q_norm: HipBuffer<f32>,
    pub(super) k_norm: HipBuffer<f32>,
    pub(super) post_attn_norm: HipBuffer<f32>,
    pub(super) ffn_norm: HipBuffer<f32>,
    pub(super) post_ffw_norm: HipBuffer<f32>,
    /// The projections of the attention's input, `q`, `k`, `v` and the
    /// gate in that order, neighbours of one format stacked into one
    /// matrix: one product, where `k` and `v` alone are too few rows to
    /// fill the card. With each, where its rows sit in a row of `qkvg`.
    pub(super) inputs: SmallVec<[(Mat, usize); 4]>,
    pub(super) o: Mat,
    /// The feed-forward's gate and up, one matrix where they are of one
    /// format. With each, where its rows sit in a row of `gate_up`.
    pub(super) gate_up: SmallVec<[(Mat, usize); 4]>,
    pub(super) ffn_down: Mat,
}

impl Layer {
    pub(super) fn matrices(&self) -> impl Iterator<Item = &Mat> {
        self.inputs
            .iter()
            .chain(&self.gate_up)
            .map(|(m, _)| m)
            .chain([&self.o, &self.ffn_down])
    }
}

pub(super) fn f32_tensor(
    stream: &Arc<HipStream>,
    file: &GgufFile,
    name: &str,
    len: usize,
) -> Res<HipBuffer<f32>> {
    let info = file
        .tensor(name)
        .ok_or_else(|| err(format!("tensor {name} missing")))?;
    let bytes = file
        .tensor_bytes(name)
        .ok_or_else(|| err(format!("tensor {name} has no data")))?;
    let values = quant::dequantize_tensor(info.ggml_type, bytes).map_err(err)?;
    if values.len() != len {
        return Err(err(format!(
            "{name}: {} values, expected {len}",
            values.len()
        )));
    }
    Hip::upload(stream, &values).map_err(err)
}

/// A matrix of `rows` rows of `cols` values, uploaded as the file holds it.
pub(super) fn matrix(
    stream: &Arc<HipStream>,
    file: &GgufFile,
    name: &str,
    rows: usize,
    cols: usize,
) -> Res<Mat> {
    let (ty, bytes) = matrix_bytes(file, name, rows, cols)?;
    file.prefetch([bytes]);
    let uploaded = Hip::upload(stream, bytes).map_err(err)?;
    file.release_range(bytes);
    Ok(Mat {
        bytes: uploaded,
        ty,
        rows,
        cols,
    })
}

/// Matrices of `cols` columns, each a name and its rows, as few as their
/// formats allow: neighbours of one format are one matrix. With each, the
/// rows before it.
pub(super) fn stacked(
    stream: &Arc<HipStream>,
    file: &GgufFile,
    parts: &[(String, usize)],
    cols: usize,
) -> Res<SmallVec<[(Mat, usize); 4]>> {
    let parts = parts
        .iter()
        .map(|(name, rows)| {
            matrix_bytes(file, name, *rows, cols).map(|(ty, bytes)| (ty, bytes, *rows))
        })
        .collect::<Res<Vec<_>>>()?;
    let mut out = SmallVec::new();
    let mut before = 0;
    for run in parts.chunk_by(|a, b| a.0 == b.0) {
        let len = run.iter().map(|p| p.1.len()).sum();
        let mut bytes = Hip::alloc_zeros::<u8>(stream, len).map_err(err)?;
        let (mut at, mut rows) = (0, 0);
        for &(_, part, part_rows) in run {
            file.prefetch([part]);
            Hip::copy_from_host(stream, part, &mut bytes, at).map_err(err)?;
            file.release_range(part);
            at += part.len();
            rows += part_rows;
        }
        let ty = run[0].0;
        out.push((
            Mat {
                bytes,
                ty,
                rows,
                cols,
            },
            before,
        ));
        before += rows;
    }
    Ok(out)
}

/// The format and bytes of a matrix of `rows` rows of `cols` values, in a
/// format the products read.
fn matrix_bytes<'f>(
    file: &'f GgufFile,
    name: &str,
    rows: usize,
    cols: usize,
) -> Res<(GgmlType, &'f [u8])> {
    let info = file
        .tensor(name)
        .ok_or_else(|| err(format!("tensor {name} missing")))?;
    let ty = info.ggml_type;
    if !Format(ty as u32).is_supported() {
        return Err(err(format!(
            "{name} is {}, which the HIP products do not read",
            ty.name()
        )));
    }
    let dims = &info.dims;
    let got_rows = dims[1..].iter().product::<u64>().max(1) as usize;
    if dims[0] as usize != cols || got_rows != rows {
        return Err(err(format!(
            "{name}: {dims:?}, expected {rows} rows of {cols}"
        )));
    }
    let bytes = file
        .tensor_bytes(name)
        .ok_or_else(|| err(format!("tensor {name} has no data")))?;
    Ok((ty, bytes))
}

/// A product's input: fp32 columns, and room for the copy a quantized
/// product reads — q8_1 for the vector dots, binary16 for the wave matrix
/// multiply — made by the first product that needs it and read by every
/// later one of its kind.
pub(super) struct Input<'a> {
    pub(super) x: Span<'a>,
    ldx: usize,
    pub(super) cols: usize,
    pub(super) copy: Span<'a>,
    pub(super) copied: Cell<Copied>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Copied {
    Nothing,
    Q8,
    Half,
}

impl<'a> Input<'a> {
    pub(super) fn new(x: Span<'a>, cols: usize, copy: Span<'a>) -> Self {
        Self::made(x, cols, cols, copy, Copied::Nothing)
    }

    /// Columns of `cols` values every `ldx` floats, whose copy is made
    /// already if `made` says so.
    pub(super) fn made(x: Span<'a>, ldx: usize, cols: usize, copy: Span<'a>, made: Copied) -> Self {
        Self {
            x,
            ldx,
            cols,
            copy,
            copied: Cell::new(made),
        }
    }
}

/// `dst[c] = w x[c]` for `ncols` columns, `dst` a column every
/// `dst_stride` floats: the wave matrix multiply for a pass of
/// `MMA_MIN_COLUMNS` or more against a matrix of at least
/// [`MMA_MIN_ROWS`] rows, the float product for a float weight, and
/// otherwise the integer vector dots.
pub(super) fn product(
    gq: &GqKernels,
    stream: &Arc<HipStream>,
    w: &Mat,
    input: &Input<'_>,
    ncols: usize,
    dst: Span<'_>,
    dst_stride: usize,
) -> Res<()> {
    product_to(gq, stream, w, input, ncols, dst, dst_stride, false)
}

/// [`product`], adding into `dst` with `add`.
#[allow(clippy::too_many_arguments)]
pub(super) fn product_to(
    gq: &GqKernels,
    stream: &Arc<HipStream>,
    w: &Mat,
    input: &Input<'_>,
    ncols: usize,
    dst: Span<'_>,
    dst_stride: usize,
    add: bool,
) -> Res<()> {
    let m = w.matrix(stream);
    if w.is_float() {
        return gq
            .matmul_float(stream, &m, input.x, input.ldx, ncols, dst, dst_stride, add)
            .map_err(err);
    }
    let mma = ncols >= MMA_MIN_COLUMNS && w.rows >= MMA_MIN_ROWS && gq.has_mma(&m);
    if mma {
        if w.rows <= MMA_ROWS && input.copied.get() != Copied::Half {
            let x = Activations::F32 {
                x: input.x,
                stride: input.ldx,
            };
            return gq
                .matmul_mma(stream, &m, x, ncols, dst, dst_stride, add)
                .map_err(err);
        }
        if input.copied.get() != Copied::Half {
            gq.to_half(stream, input.x, input.ldx, input.cols, ncols, input.copy)
                .map_err(err)?;
            input.copied.set(Copied::Half);
        }
        gq.matmul_mma(
            stream,
            &m,
            Activations::Half(input.copy),
            ncols,
            dst,
            dst_stride,
            add,
        )
        .map_err(err)
    } else {
        if input.copied.get() != Copied::Q8 {
            gq.quantize(stream, input.x, input.ldx, input.cols, ncols, input.copy)
                .map_err(err)?;
            input.copied.set(Copied::Q8);
        }
        gq.matmul_q8(stream, &m, input.copy, ncols, dst, dst_stride, add)
            .map_err(err)
    }
}
