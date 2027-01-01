//! A matrix, stacked and in the format its products read.

use std::ops::Range;
use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream};
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_cuda::kernels::hgemm::{HalfWeight, HgemmKernels, IQ4_XS_BYTES, iq4xs_sequential};
use llmcuda_cuda::kernels::muse::{Act22, MuseKernels, MuseWeight};
use llmcuda_gguf::{GgmlType, GgufFile};

use super::super::{Res, err};
use crate::device::cuda::library;

/// Bytes of a Q4_K superblock.
const Q4_K_BYTES: usize = 144;

/// Which product a pass of a few rows contracts on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Product {
    /// The `dp4a` GEMV, at most [`MAX_BATCHED_DECODES`] rows: the decode
    /// step's.
    Gemv,
    /// The integer tensor cores, at most [`MAX_VERIFY_ROWS`] rows.
    Mma,
}

impl Product {
    /// `out = act w^T` over `rows` rows, `w` `[n_rows][k]`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run(
        self,
        k: &MuseKernels,
        stream: &Arc<CudaStream>,
        w: &Matrix,
        act: &Act22,
        out: &mut CudaSlice<f32>,
        rows: usize,
        n_rows: usize,
        k_in: usize,
    ) -> Res<()> {
        match self {
            Self::Gemv => k.gemv(stream, w, act, out, rows, n_rows, k_in),
            Self::Mma => k.mma(stream, w, act, out, rows, n_rows, k_in),
        }
        .map_err(err)
    }
}

/// A matrix on the device: Q4_K as the file stores it, or IQ4_XS with its
/// indices in sequence order (`iq4xs_sequential`, at load).
pub(crate) struct Matrix {
    pub(super) bytes: CudaSlice<u8>,
    iq4: bool,
    /// The same in binary16, where the card had room (`kept.rs`).
    pub(super) kept: Option<CudaSlice<u16>>,
}

impl Matrix {
    /// Q4_K blocks of zeros, for a test.
    #[cfg(test)]
    pub(super) fn zeros_q4k(stream: &Arc<CudaStream>, bytes: usize) -> Self {
        Self {
            bytes: Cuda::alloc_zeros(stream, bytes).unwrap(),
            iq4: false,
            kept: None,
        }
    }

    /// The matrix as the decode and verify products take it.
    pub(crate) fn weight(&self) -> MuseWeight<'_> {
        if self.iq4 {
            MuseWeight::Iq4Xs(&self.bytes)
        } else {
            MuseWeight::Q4K(&self.bytes)
        }
    }

    /// The matrix as `hgemm` takes it.
    pub(super) fn half(&self) -> HalfWeight<'_> {
        if self.iq4 {
            HalfWeight::Iq4Xs { bytes: &self.bytes }
        } else {
            HalfWeight::Q4K { bytes: &self.bytes }
        }
    }

    /// Bytes of the blocks.
    pub(super) fn len(&self) -> usize {
        self.bytes.len()
    }

    /// Rows of `k` it has.
    pub(super) fn rows(&self, k: usize) -> usize {
        let block = if self.iq4 { IQ4_XS_BYTES } else { Q4_K_BYTES };
        self.bytes.len() / (k / 256 * block)
    }
}

impl<'a> From<&'a Matrix> for MuseWeight<'a> {
    fn from(m: &'a Matrix) -> Self {
        m.weight()
    }
}

/// One layer's weights. The attention projections are one matrix,
/// queries, gate, keys, values; the feed-forward's gate and up are another.
pub(super) struct Layer {
    pub(super) attn_norm: CudaSlice<f32>,
    pub(super) q_norm: CudaSlice<f32>,
    pub(super) k_norm: CudaSlice<f32>,
    pub(super) post_attn_norm: CudaSlice<f32>,
    pub(super) ffn_norm: CudaSlice<f32>,
    pub(super) post_ffw_norm: CudaSlice<f32>,
    pub(super) qkvg: Matrix,
    pub(super) o: Matrix,
    pub(super) gate_up: Matrix,
    pub(super) down: Matrix,
}

pub(super) fn f32_tensor(
    stream: &Arc<CudaStream>,
    file: &GgufFile,
    name: &str,
    len: usize,
) -> Res<CudaSlice<f32>> {
    let info = file
        .tensor(name)
        .ok_or_else(|| err(format!("tensor {name} missing")))?;
    if info.ggml_type != GgmlType::F32 {
        return Err(err(format!("{name} is {:?}, not f32", info.ggml_type)));
    }
    let bytes = file
        .tensor_bytes(name)
        .ok_or_else(|| err(format!("tensor {name} has no data")))?;
    if bytes.len() != 4 * len {
        return Err(err(format!(
            "{name}: {} bytes, expected {}",
            bytes.len(),
            4 * len
        )));
    }
    let values: Vec<f32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&b| f32::from_le_bytes(b))
        .collect();
    Cuda::upload(stream, &values).map_err(err)
}

/// Matrices `[rows][k]` of one format, Q4_K or IQ4_XS, stacked along their
/// rows into one. IQ4_XS is put in sequence order on the way.
pub(super) fn stack(
    stream: &Arc<CudaStream>,
    file: &GgufFile,
    parts: &[(&str, usize)],
    k: usize,
) -> Res<Matrix> {
    let tensor = |name: &str| {
        file.tensor(name)
            .ok_or_else(|| err(format!("tensor {name} missing")))
    };
    let (first, _) = parts[0];
    let format = tensor(first)?.ggml_type;
    let (iq4, block) = match format {
        GgmlType::Q4K => (false, Q4_K_BYTES),
        GgmlType::Iq4Xs => (true, IQ4_XS_BYTES),
        other => {
            return Err(err(format!(
                "{first} is {other:?}; this forward reads Q4_K and IQ4_XS matrices only"
            )));
        }
    };
    let row_bytes = k / 256 * block;
    let total: usize = parts.iter().map(|&(_, rows)| rows * row_bytes).sum();
    // SAFETY: every byte is written by the copies below before any read.
    let mut out = unsafe { Cuda::alloc_uninit::<u8>(stream, total) }.map_err(err)?;
    let mut at = 0;
    let mut sequential = Vec::new();
    for &(name, rows) in parts {
        let got = tensor(name)?.ggml_type;
        if got != format {
            return Err(err(format!(
                "{name} is {got:?} where {first} is {format:?}; the matrices stacked with it \
                 must share its format"
            )));
        }
        let bytes = file
            .tensor_bytes(name)
            .ok_or_else(|| err(format!("tensor {name} has no data")))?;
        if bytes.len() != rows * row_bytes {
            return Err(err(format!(
                "{name}: {} bytes, expected {} rows of {row_bytes}",
                bytes.len(),
                rows
            )));
        }
        if iq4 {
            sequential.clear();
            sequential.extend_from_slice(bytes);
            iq4xs_sequential(&mut sequential);
            Cuda::copy_from_host(stream, &sequential, &mut out, at).map_err(err)?;
        } else {
            Cuda::copy_from_host(stream, bytes, &mut out, at).map_err(err)?;
        }
        at += bytes.len();
    }
    Ok(Matrix {
        bytes: out,
        iq4,
        kept: None,
    })
}

/// [`stack`] for a reader of Q4_K only, such as the drafter's.
pub(super) fn q4k_stack(
    stream: &Arc<CudaStream>,
    file: &GgufFile,
    parts: &[(&str, usize)],
    k: usize,
) -> Res<CudaSlice<u8>> {
    let m = stack(stream, file, parts, k)?;
    if m.iq4 {
        return Err(err(format!(
            "{} is IQ4_XS; this reader takes Q4_K only",
            parts[0].0
        )));
    }
    Ok(m.bytes)
}

/// `out[t][..rows] = x[t] w^T` for a prefill piece of `n` rows, `w`
/// `[rows][k]` stacked as `parts` matrices: through the library when the
/// pass has it and the piece is wide enough (`library`), else `hgemm`.
#[allow(clippy::too_many_arguments)]
pub(super) fn project(
    stream: &Arc<CudaStream>,
    hg: &HgemmKernels,
    kernels: &MuseKernels,
    lib: &mut Option<library::LibraryGemm>,
    hg_ws: &mut CudaSlice<f32>,
    (w, parts): (&Matrix, usize),
    x: &CudaSlice<u16>,
    out: &mut CudaSlice<f32>,
    n: usize,
    rows: usize,
    k: usize,
) -> Res<()> {
    match lib {
        Some(lib) if n >= library::MIN_ROWS => {
            let half = |some: Range<usize>, to: &mut CudaSlice<u16>| {
                let done = kernels.half(stream, w.weight(), some.start, to, some.len(), k);
                done.map_err(|e| e.to_string())
            };
            let halves = match &w.kept {
                Some(kept) => library::Halves::Kept(kept),
                None => library::Halves::Made(half),
            };
            let done = lib.project(stream, halves, parts, x, out, n, rows, k);
            done.map_err(err)
        }
        _ => hg
            .gemm(
                stream,
                w.half(),
                x,
                out,
                Some(hg_ws),
                n,
                rows,
                k,
                rows,
                false,
            )
            .map_err(err),
    }
}
