//! The `inkling2_loop` forward pass (Inkling 2 Mini) on one device.
//!
//! [`InklingModel`] holds the weights, [`InklingState`] one sequence's
//! attention caches and short-convolution carries, and [`InklingPass`] the
//! scratch for a fixed number of rows. A pass runs *segments*: runs of
//! consecutive positions, each of one sequence. A prefill chunk is one
//! segment of many rows; a batched decode step is one row from each of
//! several sequences. Everything a row does with weights runs over all rows
//! at once; only what reads or writes a sequence's own state (the
//! convolutions, the cache append, attention) runs per segment.
//!
//! The arithmetic follows `llmcuda_kernels::inkling`, which is held to a
//! llama.cpp capture; `tests/inkling_forward.rs` holds this module to the
//! same capture.
//! Contractions run on the fp16 tensor cores ([`HgemmKernels`]): activations
//! are rounded to binary16 and weights to the binary16 of their stored value
//! (exact for NVFP4 and for bf16 in range), with fp32 accumulation. The
//! router's logits alone stay fp32 end to end, as llama.cpp keeps them.

use llmcuda_backend::{Backend, EventKind};
use llmcuda_cuda::Cuda;
use std::mem::ManuallyDrop;
use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaSlice, CudaStream, DriverError};
use llmcuda_cuda::kernels::hgemm::{
    HalfWeight, HgemmError, HgemmKernels, IQ2S_BLOCK_BYTES, Q2_0_BLOCK_BYTES, Q8_RECORDS,
    bf16_half_exponent, iq2s_tile_major, nv4_tile_major, nv4_tiles_fit, q2_0_tile_major,
    q8_records,
};
use llmcuda_cuda::kernels::inkling::{InkDispatch, InklingError, InklingKernels, kv_q8_row_bytes};
use llmcuda_cuda::kernels::k2_route::{K2Route, K2RouteError};
use llmcuda_cuda::kernels::layer_ops::{GateShape, LayerOpsError, LayerOpsKernels};
use llmcuda_cuda::kernels::q8_repack::{Q8Repack, Q8RepackError};
use llmcuda_gguf::{GgmlType, GgufFile};
use llmcuda_model::{InklingConfig, ModelConfig};

use crate::viewslice::subslice;

mod decode;
pub mod dspark;
pub(super) mod input;
pub(crate) mod serve;
mod snapshot;
pub(super) mod spec;
#[cfg(feature = "inkling-vision")]
pub mod vision;
#[cfg(not(feature = "inkling-vision"))]
#[path = "vision_absent.rs"]
pub mod vision;

pub use decode::InklingDecode;

/// Why loading or running the model failed.
#[derive(Debug)]
pub struct InklingRunError(pub String);

impl core::fmt::Display for InklingRunError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(&self.0)
    }
}

impl core::error::Error for InklingRunError {}

macro_rules! run_error_from {
    ($($ty:ty),*) => {$(
        impl From<$ty> for InklingRunError {
            fn from(e: $ty) -> Self {
                Self(e.to_string())
            }
        }
    )*};
}
run_error_from!(
    DriverError,
    InklingError,
    HgemmError,
    LayerOpsError,
    Q8RepackError,
    K2RouteError
);

fn bad(what: impl Into<String>) -> InklingRunError {
    InklingRunError(what.into())
}

type Res<T = ()> = Result<T, InklingRunError>;

/// A device buffer a weight reads: its own, or rows of one the same layer
/// owns (its decode pack), which it must not outlive.
enum Buf<T> {
    Own(CudaSlice<T>),
    View(ManuallyDrop<CudaSlice<T>>),
}

impl<T> core::ops::Deref for Buf<T> {
    type Target = CudaSlice<T>;

    fn deref(&self) -> &CudaSlice<T> {
        match self {
            Buf::Own(slice) => slice,
            Buf::View(view) => view,
        }
    }
}

impl<T: llmcuda_backend::Element> Buf<T> {
    /// Move the buffer out of `slot`, leaving a one-element view of it
    /// there until it is put back: a borrow of one field around a call
    /// that takes `&mut self`, without allocating a placeholder.
    fn take_out(stream: &Arc<CudaStream>, slot: &mut Buf<T>) -> Buf<T> {
        // SAFETY: one element of the buffer, which the caller puts back
        // before anything reads the slot.
        let stand_in = Buf::View(unsafe { subslice(stream, slot, 0, 1) });
        std::mem::replace(slot, stand_in)
    }
}

impl<T> core::ops::DerefMut for Buf<T> {
    fn deref_mut(&mut self) -> &mut CudaSlice<T> {
        match self {
            Buf::Own(slice) => slice,
            Buf::View(view) => view,
        }
    }
}

/// Device memory a family of passes takes its buffers from: passes of
/// different widths that never run at once.
///
/// A server prebuilds a prefill pass at every power of two up to its chunk,
/// and a decode step at every width up to its widest. Each had its own
/// activations, though only one of them runs at a time and what it writes
/// is read before another runs; the narrower ones together held as much
/// again as the widest. A family carves every member's buffers from one
/// allocation, sized for the widest member, from its start.
///
/// A member's buffers do not start zeroed: they hold what the last member
/// to run left there. Nothing a pass reads is left from an earlier run of
/// its own either, so this is no new condition.
pub struct Arena {
    memory: CudaSlice<u8>,
}

/// Where a pass's buffers come from, as it is built.
enum Carve<'a> {
    /// Each buffer its own allocation.
    Own,
    /// Count the bytes the pass would carve, handing out one-element
    /// placeholders.
    Tally(usize),
    /// Views into `arena`, the next from byte `at`.
    From { arena: &'a Arc<Arena>, at: usize },
}

/// Carved buffers start at multiples of this many bytes.
const CARVE_ALIGN: usize = 256;

impl Carve<'_> {
    /// The arena a member must hold to keep its views alive, if any.
    fn arena(&self) -> Option<Arc<Arena>> {
        match self {
            Carve::From { arena, .. } => Some(Arc::clone(arena)),
            _ => None,
        }
    }

    /// `len` elements of `T`, zeroed when they are an allocation of their
    /// own. An empty buffer is one element long.
    fn take<T: llmcuda_backend::Element>(
        &mut self,
        stream: &Arc<CudaStream>,
        len: usize,
    ) -> Res<Buf<T>> {
        let len = len.max(1);
        let bytes = len * size_of::<T>();
        Ok(match self {
            Carve::Own => Buf::Own(Cuda::alloc_zeros::<T>(stream, len)?),
            Carve::Tally(total) => {
                *total = total.next_multiple_of(CARVE_ALIGN) + bytes;
                Buf::Own(Cuda::alloc_zeros::<T>(stream, 1)?)
            }
            Carve::From { arena, at } => {
                let start = at.next_multiple_of(CARVE_ALIGN);
                if start + bytes > arena.memory.len() {
                    return Err(bad(
                        "a pass carving from an arena must not be wider than the pass it was sized for",
                    ));
                }
                *at = start + bytes;
                let address = Cuda::address(&arena.memory, stream).byte_add(start);
                // SAFETY: `[start, start + bytes)` is inside the arena's
                // allocation, checked above, and the pass holding the view
                // holds the arena too, so the view cannot outlive it.
                Buf::View(unsafe { Cuda::borrow_address::<T>(stream, address, len) })
            }
        })
    }
}

/// Build a family of passes in one arena, widest first: `build` makes the
/// member of a width from a carve and the widest member, if there is one
/// yet. It is called once more beforehand, for the widest with a tally, to
/// size the arena.
fn family<P>(
    stream: &Arc<CudaStream>,
    widths: &[usize],
    mut build: impl FnMut(usize, &mut Carve<'_>, Option<&P>) -> Res<P>,
) -> Res<Vec<P>> {
    let widest = *widths.first().ok_or_else(|| bad("a family of no passes"))?;
    if widths.windows(2).any(|w| w[1] > w[0]) {
        return Err(bad("a family is built widest first"));
    }
    let mut tally = Carve::Tally(0);
    drop(build(widest, &mut tally, None)?);
    let Carve::Tally(bytes) = tally else {
        unreachable!("a tally stays a tally")
    };
    let arena = Arc::new(Arena {
        memory: Cuda::alloc_zeros::<u8>(stream, bytes.max(1))?,
    });
    let mut members: Vec<P> = Vec::with_capacity(widths.len());
    for &width in widths {
        let mut carve = Carve::From {
            arena: &arena,
            at: 0,
        };
        let member = build(width, &mut carve, members.first())?;
        members.push(member);
    }
    Ok(members)
}

/// A matrix `[rows][k]` in a format the fp16 GEMM contracts.
enum Dense {
    /// Split Q8_0: row-major, or with `records` in the records of
    /// [`q8_records`], which the dense GEMMs read and the expert ones do
    /// not.
    Q8 {
        q: Buf<i8>,
        scales: Buf<u16>,
        records: bool,
    },
    Bf16 {
        bytes: CudaSlice<u8>,
        exponent: i32,
    },
}

struct Matrix {
    w: Dense,
    rows: usize,
    k: usize,
}

impl Dense {
    fn half(&self) -> HalfWeight<'_> {
        match self {
            Dense::Q8 {
                q,
                scales,
                records: false,
            } => HalfWeight::Q8_0 { q, scales },
            Dense::Q8 {
                q,
                scales,
                records: true,
            } => HalfWeight::Q8Records { q, scales },
            Dense::Bf16 { bytes, exponent } => HalfWeight::Bf16 {
                bytes,
                exponent: *exponent,
            },
        }
    }
}

impl Matrix {
    fn half(&self) -> HalfWeight<'_> {
        self.w.half()
    }
}

/// Q8_0 as the file stores it, split into its codes and its scales' bits.
fn split_q8_0(bytes: &[u8]) -> (Vec<i8>, Vec<u16>) {
    let blocks = bytes.as_chunks::<34>().0;
    let mut q = Vec::with_capacity(blocks.len() * 32);
    let mut scales = Vec::with_capacity(blocks.len());
    for block in blocks {
        scales.push(u16::from_le_bytes([block[0], block[1]]));
        q.extend(block[2..].iter().map(|b| *b as i8));
    }
    (q, scales)
}

/// One layer's experts for one projection: `[experts][rows][k]`.
enum ExpertStack {
    /// Tile-major (`nv4_tile_major`), partners `partner` rows apart.
    Nvfp4 {
        bytes: CudaSlice<u8>,
        scales: Option<CudaSlice<f32>>,
        partner: usize,
    },
    /// Tile-major (`iq2s_tile_major`); `grid` is the format's codebook.
    Iq2S {
        bytes: CudaSlice<u8>,
        grid: Arc<CudaSlice<u64>>,
        scales: Option<CudaSlice<f32>>,
        partner: usize,
    },
    /// Tile-major (`q2_0_tile_major`).
    Q2 {
        bytes: CudaSlice<u8>,
        scales: Option<CudaSlice<f32>>,
        partner: usize,
    },
    Dense(Dense),
}

struct Experts {
    w: ExpertStack,
    rows: usize,
    k: usize,
}

impl Experts {
    /// The stack as a GEMM operand, and its per-expert scales.
    fn half(&self) -> (HalfWeight<'_>, Option<&CudaSlice<f32>>) {
        match &self.w {
            ExpertStack::Nvfp4 {
                bytes,
                scales,
                partner,
            } => (
                HalfWeight::Nvfp4 {
                    bytes,
                    scale: 1.0,
                    partner: *partner,
                },
                scales.as_ref(),
            ),
            ExpertStack::Iq2S {
                bytes,
                grid,
                scales,
                partner,
            } => (
                HalfWeight::Iq2S {
                    bytes,
                    grid,
                    scale: 1.0,
                    partner: *partner,
                },
                scales.as_ref(),
            ),
            ExpertStack::Q2 {
                bytes,
                scales,
                partner,
            } => (
                HalfWeight::Q2_0 {
                    bytes,
                    scale: 1.0,
                    partner: *partner,
                },
                scales.as_ref(),
            ),
            ExpertStack::Dense(d) => (d.half(), None),
        }
    }
}

struct Controller {
    down: Matrix,
    gain: Matrix,
    forget: Matrix,
}

struct LoopLayer {
    msg_query: CudaSlice<f32>,
    /// Q, K, V, FFN.
    ctrl: [Controller; 4],
}

struct Layer {
    sliding: bool,
    q: Matrix,
    k: Matrix,
    v: Matrix,
    o: Matrix,
    gate: Matrix,
    rel: Matrix,
    sink: Matrix,
    k_conv_proj: Option<Matrix>,
    v_conv_proj: Option<Matrix>,
    /// One norm on a sliding layer; Q, K and V input norms on a full one.
    norms: Vec<CudaSlice<f32>>,
    q_clip: CudaSlice<f32>,
    rel_clip: CudaSlice<f32>,
    rel_bias: CudaSlice<f32>,
    k_conv: CudaSlice<f32>,
    v_conv: CudaSlice<f32>,
    attn_conv: CudaSlice<f32>,
    ffn_conv: CudaSlice<f32>,
    attn_query: Option<CudaSlice<f32>>,
    ffn_query: CudaSlice<f32>,
    ffn_norm: CudaSlice<f32>,
    router: CudaSlice<f32>,
    route_bias: CudaSlice<f32>,
    gate_up: Experts,
    down: Experts,
    looped: Option<LoopLayer>,
    /// The same projections, packed for the decode GEMM.
    decode: decode::DecodeLayer,
}

/// The resident model.
pub struct InklingModel {
    config: ModelConfig,
    k: InklingConfig,
    kernels: InklingKernels,
    hg: HgemmKernels,
    ops: LayerOpsKernels,
    route: K2Route,
    dg: llmcuda_cuda::kernels::inkling::DecodeGemm,
    dec: llmcuda_cuda::kernels::inkling::InklingDecodeKernels,
    layers: Vec<Layer>,
    tok_embd: Embedding,
    embd_bf16: bool,
    tok_norm: CudaSlice<f32>,
    out_norm: CudaSlice<f32>,
    out_query: CudaSlice<f32>,
    /// Every looped layer's `msg_query`, in layer order: `[loop layers][4][n]`,
    /// for a decode step to mix a pass's messages in one launch.
    loop_msg_queries: CudaSlice<f32>,
    head: Matrix,
    weight_bytes: usize,
    /// Whether the full-attention applications keep q8_0 caches.
    kv_q8: bool,
    /// Hidden states every pass and step keeps for a drafter: the residual
    /// stream entering these layer visits, and for the index one past the
    /// last visit the output norm's result. Empty for none.
    feature_taps: Vec<u32>,
}

/// The token embedding table, as stored (Q8_0 or bf16 rows).
enum Embedding {
    Device(CudaSlice<u8>),
    /// On the host: rows are widened there and uploaded a step at a time.
    Host(Vec<u8>),
}

struct Loader<'a> {
    stream: &'a Arc<CudaStream>,
    file: &'a GgufFile,
    mma: Q8Repack,
    bytes: usize,
    /// Host staging for a repacked expert stack, reused across tensors.
    repack: Vec<u8>,
    /// The IQ2_S codebook, uploaded with the first stack that needs it.
    iq2s_grid: Option<Arc<CudaSlice<u64>>>,
}

impl<'a> Loader<'a> {
    fn info(&self, name: &str) -> Res<(GgmlType, &'a [u8], usize)> {
        let file: &'a GgufFile = self.file;
        let info = file
            .tensor(name)
            .ok_or_else(|| bad(format!("missing tensor {name}")))?;
        let bytes = file
            .tensor_bytes(name)
            .ok_or_else(|| bad(format!("tensor {name} has no data")))?;
        let elements = info.dims.iter().product::<u64>() as usize;
        Ok((info.ggml_type, bytes, elements))
    }

    /// A small tensor widened to fp32, on the host.
    fn host_floats(&self, name: &str, elements: usize) -> Res<Vec<f32>> {
        let (ty, bytes, n) = self.info(name)?;
        if n != elements {
            return Err(bad(format!("{name}: {n} elements, expected {elements}")));
        }
        let values: Vec<f32> = match ty {
            GgmlType::F32 => bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect(),
            GgmlType::Bf16 => llmcuda_kernels::quant::dequantize_row_bf16(bytes),
            GgmlType::F16 => llmcuda_kernels::quant::dequantize_row_f16(bytes),
            other => {
                return Err(bad(format!(
                    "{name}: {} is not a float format",
                    other.name()
                )));
            }
        };
        Ok(values)
    }

    /// A small tensor as fp32 on the device.
    fn floats(&mut self, name: &str, elements: usize) -> Res<CudaSlice<f32>> {
        let values = self.host_floats(name, elements)?;
        self.bytes += values.len() * 4;
        Ok(Cuda::upload(self.stream, &values)?)
    }

    fn optional_floats(&mut self, name: &str, elements: usize) -> Res<Option<CudaSlice<f32>>> {
        if self.file.tensor(name).is_none() {
            return Ok(None);
        }
        self.floats(name, elements).map(Some)
    }

    fn dense_from(
        &mut self,
        name: &str,
        ty: GgmlType,
        bytes: &[u8],
        elements: usize,
    ) -> Res<Dense> {
        match ty {
            GgmlType::Q8_0 => {
                let src = Cuda::upload(self.stream, &bytes[..elements / 32 * 34])?;
                let mut q = Cuda::alloc_zeros::<i8>(self.stream, elements)?;
                let mut scales = Cuda::alloc_zeros::<u16>(self.stream, elements / 32)?;
                self.mma
                    .repack_q8_0_half(self.stream, &src, &mut q, &mut scales, elements)?;
                Cuda::synchronize(self.stream)?;
                self.bytes += elements + elements / 16;
                Ok(Dense::Q8 {
                    q: Buf::Own(q),
                    scales: Buf::Own(scales),
                    records: false,
                })
            }
            GgmlType::Bf16 => {
                let bytes = &bytes[..elements * 2];
                self.bytes += bytes.len();
                Ok(Dense::Bf16 {
                    exponent: bf16_half_exponent(bytes),
                    bytes: Cuda::upload(self.stream, bytes)?,
                })
            }
            // Stored fp32, contracted as bf16: round to nearest even. The
            // shipped fp32 controllers are upcasts of bf16, so this is exact
            // for them.
            GgmlType::F32 => {
                let mut out = Vec::with_capacity(elements * 2);
                for c in &bytes.as_chunks::<4>().0[..elements] {
                    let b = u32::from_le_bytes(*c);
                    let rounded = (b.wrapping_add(0x7FFF + ((b >> 16) & 1)) >> 16) as u16;
                    out.extend_from_slice(&rounded.to_le_bytes());
                }
                self.bytes += out.len();
                Ok(Dense::Bf16 {
                    exponent: bf16_half_exponent(&out),
                    bytes: Cuda::upload(self.stream, &out)?,
                })
            }
            other => Err(bad(format!(
                "{name}: {} has no tensor-core path here",
                other.name()
            ))),
        }
    }

    /// A projection `[rows][k]`; `rows` may be a prefix of the stored rows.
    fn matrix(&mut self, name: &str, rows: usize, k: usize) -> Res<Matrix> {
        let (ty, bytes, n) = self.info(name)?;
        if n < rows * k || !n.is_multiple_of(k) {
            return Err(bad(format!("{name}: {n} elements, expected {rows} x {k}")));
        }
        Ok(Matrix {
            w: self.dense_from(name, ty, bytes, rows * k)?,
            rows,
            k,
        })
    }

    /// [`Self::matrix`] for a projection only the dense GEMMs read: a Q8_0
    /// one is held in records where the backend contracts them
    /// ([`Q8_RECORDS`]), the same values in the order its GEMMs load them.
    fn dense_matrix(&mut self, name: &str, rows: usize, k: usize) -> Res<Matrix> {
        let (ty, bytes, n) = self.info(name)?;
        if !Q8_RECORDS || ty != GgmlType::Q8_0 || !k.is_multiple_of(32) {
            return self.matrix(name, rows, k);
        }
        if n < rows * k || !n.is_multiple_of(k) {
            return Err(bad(format!("{name}: {n} elements, expected {rows} x {k}")));
        }
        let (q, scales) = split_q8_0(&bytes[..rows * k / 32 * 34]);
        let (q, scales) = q8_records(&q, &scales, rows, k);
        self.bytes += q.len() + scales.len() * 2;
        Ok(Matrix {
            w: Dense::Q8 {
                q: Buf::Own(Cuda::upload(self.stream, &q)?),
                scales: Buf::Own(Cuda::upload(self.stream, &scales)?),
                records: true,
            },
            rows,
            k,
        })
    }

    /// One layer's experts for one projection. NVFP4 is repacked for the
    /// decode GEMM, whose lanes pair row `g` with row `g + partner`; the
    /// prefill GEMM reads the same bytes through the same map.
    fn experts(
        &mut self,
        name: &str,
        experts: usize,
        rows: usize,
        k: usize,
        partner: usize,
    ) -> Res<Experts> {
        let (ty, bytes, n) = self.info(name)?;
        if n != experts * rows * k {
            return Err(bad(format!(
                "{name}: {n} elements, expected {experts} x {rows} x {k}"
            )));
        }
        // (elements a block, bytes a block, the tile-major repack)
        type Repack = fn(&[u8], &mut [u8], usize, usize, usize);
        let tiled: Option<(usize, usize, Repack)> = match ty {
            GgmlType::Nvfp4 => Some((64, 36, nv4_tile_major)),
            GgmlType::Iq2S => Some((256, IQ2S_BLOCK_BYTES, iq2s_tile_major)),
            GgmlType::Q2_0 => Some((64, Q2_0_BLOCK_BYTES, q2_0_tile_major)),
            _ => None,
        };
        let w = if let Some((block, block_bytes, repack)) = tiled {
            self.bytes += bytes.len();
            if !k.is_multiple_of(block) || !nv4_tiles_fit(rows, partner) {
                return Err(bad(format!(
                    "{name}: {rows} x {k} is not whole {} tiles",
                    ty.name()
                )));
            }
            let per = rows * k / block * block_bytes;
            if bytes.len() != experts * per {
                return Err(bad(format!(
                    "{name}: {} bytes of {}",
                    bytes.len(),
                    ty.name()
                )));
            }
            self.repack.clear();
            self.repack.resize(bytes.len(), 0);
            let threads = std::thread::available_parallelism().map_or(4, |n| n.get().min(16));
            let share = experts.div_ceil(threads) * per;
            std::thread::scope(|scope| {
                for (src, dst) in bytes.chunks(share).zip(self.repack.chunks_mut(share)) {
                    scope.spawn(move || {
                        for (src, dst) in src.chunks_exact(per).zip(dst.chunks_exact_mut(per)) {
                            repack(src, dst, rows, k, partner);
                        }
                    });
                }
            });
            let bytes = Cuda::upload(self.stream, &self.repack)?;
            let scales = self.optional_floats(&name.replace(".weight", ".scale"), experts)?;
            match ty {
                GgmlType::Nvfp4 => ExpertStack::Nvfp4 {
                    bytes,
                    scales,
                    partner,
                },
                GgmlType::Iq2S => {
                    let grid = match &self.iq2s_grid {
                        Some(grid) => grid.clone(),
                        None => {
                            let grid = Arc::new(Cuda::upload(
                                self.stream,
                                &llmcuda_kernels::iq2s_grid::IQ2S_GRID[..],
                            )?);
                            self.iq2s_grid = Some(grid.clone());
                            grid
                        }
                    };
                    ExpertStack::Iq2S {
                        bytes,
                        grid,
                        scales,
                        partner,
                    }
                }
                _ => ExpertStack::Q2 {
                    bytes,
                    scales,
                    partner,
                },
            }
        } else {
            ExpertStack::Dense(self.dense_from(name, ty, bytes, n)?)
        };
        Ok(Experts { w, rows, k })
    }
}

impl InklingModel {
    /// Upload the model in `file`.
    pub fn load(ctx: &Arc<CudaContext>, stream: &Arc<CudaStream>, file: &GgufFile) -> Res<Self> {
        Self::load_with(ctx, stream, file, false)
    }

    /// [`Self::load`] followed by [`Self::keep_embeddings_on_host`], without
    /// the table ever being on the device: loading it there to drop it is
    /// 0.46 GiB (0.86 as bf16) the device has to have free at the peak of
    /// the load and has no use for after.
    pub fn load_embeddings_on_host(
        ctx: &Arc<CudaContext>,
        stream: &Arc<CudaStream>,
        file: &GgufFile,
    ) -> Res<Self> {
        Self::load_with(ctx, stream, file, true)
    }

    fn load_with(
        ctx: &Arc<CudaContext>,
        stream: &Arc<CudaStream>,
        file: &GgufFile,
        embeddings_on_host: bool,
    ) -> Res<Self> {
        let config = ModelConfig::from_gguf(file).map_err(|e| bad(e.to_string()))?;
        let k = config
            .get::<llmcuda_model::InklingConfig>()
            .copied()
            .ok_or_else(|| bad("not an inkling2_loop file"))?;
        let moe = config.moe().ok_or_else(|| bad("no routed experts"))?;
        let n = config.hidden_size as usize;
        let (heads, kv_heads, dim) = (
            config.attention.q_heads as usize,
            config.attention.kv_heads as usize,
            config.attention.head_dim as usize,
        );
        let (n_rel, taps) = (k.relative_length as usize, k.conv_taps as usize);
        let (experts, ff) = (moe.num_experts as usize, moe.expert_intermediate as usize);
        let rank = k.gate_rank as usize;
        let mut l = Loader {
            stream,
            file,
            mma: Q8Repack::new(ctx)?,
            bytes: 0,
            repack: Vec::new(),
            iq2s_grid: None,
        };

        let mut layers = Vec::with_capacity(config.num_layers as usize);
        let mut loop_msg_queries = Vec::new();
        for i in 0..config.num_layers {
            let name = |s: &str| format!("blk.{i}.{s}");
            let sliding = k.is_sliding(i);
            let extent = if sliding {
                k.sliding_window
            } else {
                k.relative_extent
            } as usize;
            let norms = if sliding {
                vec![l.floats(&name("attn_norm.weight"), n)?]
            } else {
                vec![
                    l.floats(&name("attn_q_inp_norm.weight"), n)?,
                    l.floats(&name("attn_k_inp_norm.weight"), n)?,
                    l.floats(&name("attn_v_inp_norm.weight"), n)?,
                ]
            };
            let looped = if (k.loop_start..k.loop_end).contains(&i) {
                let mut ctrl = Vec::with_capacity(4);
                for which in ["q", "k", "v", "ffn"] {
                    let part = |p: &str| name(&format!("loop_{which}_ctrl_{p}.weight"));
                    ctrl.push(Controller {
                        down: l.matrix(&part("down"), rank, 2 * n)?,
                        gain: l.matrix(&part("gain"), n, rank)?,
                        forget: l.matrix(&part("forget"), n, rank)?,
                    });
                }
                let msg_query = l.host_floats(&name("loop_msg_query.weight"), 4 * n)?;
                loop_msg_queries.extend_from_slice(&msg_query);
                l.bytes += msg_query.len() * 4;
                Some(LoopLayer {
                    msg_query: Cuda::upload(stream, &msg_query)?,
                    ctrl: ctrl.try_into().ok().expect("four controllers"),
                })
            } else {
                None
            };
            // The decode pack first: a projection it holds as Q8_0 is the
            // same codes and scales the prefill GEMM reads, so prefill reads
            // those rows instead of keeping a copy (0.6 GiB over the model).
            let pack = decode::DecodeLayer::load(&mut l, i, &config)?;
            let mut projection = |index: usize, tensor: &str, rows: usize| -> Res<Matrix> {
                match pack.q8_rows(stream, index, rows, n) {
                    Some(w) => Ok(Matrix { w, rows, k: n }),
                    None => l.matrix(&name(tensor), rows, n),
                }
            };
            let q = projection(decode::PACK_Q, "attn_q.weight", heads * dim)?;
            let rel = projection(decode::PACK_REL, "attn_rel.weight", heads * n_rel)?;
            let sink = projection(decode::PACK_SINK, "attn_sink_proj.weight", heads)?;
            let gate = projection(decode::PACK_GATE, "attn_gate.weight", heads * dim)?;
            let key = projection(decode::PACK_K, "attn_k.weight", kv_heads * dim)?;
            let value = projection(decode::PACK_V, "attn_v.weight", kv_heads * dim)?;
            let (k_conv_proj, v_conv_proj) = if sliding {
                (None, None)
            } else {
                (
                    Some(projection(
                        decode::PACK_K_TAPS,
                        "attn_k_conv_proj.weight",
                        kv_heads * taps,
                    )?),
                    Some(projection(
                        decode::PACK_V_TAPS,
                        "attn_v_conv_proj.weight",
                        kv_heads * taps,
                    )?),
                )
            };
            layers.push(Layer {
                sliding,
                q,
                k: key,
                v: value,
                o: l.dense_matrix(&name("attn_output.weight"), n, heads * dim)?,
                gate,
                rel,
                sink,
                k_conv_proj,
                v_conv_proj,
                norms,
                q_clip: l.floats(&name("attn_q_clip.weight"), heads * dim)?,
                rel_clip: l.floats(&name("attn_rel_clip.weight"), heads * n_rel)?,
                rel_bias: l.floats(&name("attn_rel_bias.weight"), extent * n_rel)?,
                k_conv: l.floats(&name("attn_k_conv.weight"), kv_heads * dim * taps)?,
                v_conv: l.floats(&name("attn_v_conv.weight"), kv_heads * dim * taps)?,
                attn_conv: l.floats(&name("attn_post_conv.weight"), n * taps)?,
                ffn_conv: l.floats(&name("ffn_post_conv.weight"), n * taps)?,
                attn_query: if i == 0 {
                    None
                } else {
                    Some(l.floats(
                        &name("attn_res_query.weight"),
                        if sliding { n } else { 3 * n },
                    )?)
                },
                ffn_query: l.floats(&name("ffn_res_query.weight"), n)?,
                ffn_norm: l.floats(&name("ffn_norm.weight"), n)?,
                router: l.floats(&name("ffn_gate_inp.weight"), experts * n)?,
                route_bias: match l.optional_floats(&name("exp_probs_b.bias"), experts)? {
                    Some(b) => b,
                    None => Cuda::alloc_zeros::<f32>(stream, experts)?,
                },
                gate_up: l.experts(&name("ffn_gate_up_exps.weight"), experts, 2 * ff, n, ff)?,
                down: l.experts(&name("ffn_down_exps.weight"), experts, n, ff, 8)?,
                looped,
                decode: pack,
            });
        }

        let (ty, bytes, _) = l.info("token_embd.weight")?;
        let embd_bf16 = match ty {
            GgmlType::Q8_0 => false,
            GgmlType::Bf16 => true,
            other => {
                return Err(bad(format!(
                    "token_embd.weight: {} unsupported",
                    other.name()
                )));
            }
        };
        let tok_embd = if embeddings_on_host {
            Embedding::Host(bytes.to_vec())
        } else {
            l.bytes += bytes.len();
            Embedding::Device(Cuda::upload(stream, bytes)?)
        };
        let model = Self {
            tok_embd,
            embd_bf16,
            tok_norm: l.floats("token_embd_norm.weight", n)?,
            out_norm: l.floats("output_norm.weight", n)?,
            out_query: l.floats("output_res_query.weight", n)?,
            loop_msg_queries: {
                l.bytes += loop_msg_queries.len() * 4;
                Cuda::upload(stream, &loop_msg_queries)?
            },
            // Only the real vocabulary's rows: the padded tail is never a
            // token.
            head: l.dense_matrix("output.weight", config.vocab_size as usize, n)?,
            weight_bytes: l.bytes,
            kv_q8: false,
            feature_taps: Vec::new(),
            layers,
            kernels: InklingKernels::new(ctx)?,
            hg: HgemmKernels::new(ctx)?,
            ops: LayerOpsKernels::new(ctx)?,
            route: K2Route::new(ctx)?,
            dg: llmcuda_cuda::kernels::inkling::DecodeGemm::new(ctx)?,
            dec: llmcuda_cuda::kernels::inkling::InklingDecodeKernels::new(ctx)?,
            config,
            k,
        };
        Cuda::synchronize(stream)?;
        Ok(model)
    }

    /// Keep, in every pass and step built after this, the hidden states a
    /// drafter reads: the residual stream entering each of these layer
    /// visits (a looped layer is a visit a pass), or for the index one past
    /// the last visit the output norm's result. They are the planes of
    /// [`InklingPass::features`], in this order.
    pub fn keep_features(&mut self, taps: &[u32]) -> Res {
        let visits = self.slots() as u32;
        if taps.iter().any(|tap| *tap > visits) {
            return Err(bad(format!(
                "a hidden-state tap past the model's {visits} layer visits"
            )));
        }
        self.feature_taps = taps.to_vec();
        Ok(())
    }

    /// Copy `h`, `[rows][n]`, into every feature plane tapping `visit`.
    fn keep_feature(
        &self,
        stream: &Arc<CudaStream>,
        visit: usize,
        h: &CudaSlice<f32>,
        features: Option<&mut CudaSlice<f32>>,
    ) -> Res {
        let Some(features) = features else {
            return Ok(());
        };
        let plane = h.len();
        for (i, _) in self
            .feature_taps
            .iter()
            .enumerate()
            .filter(|(_, tap)| **tap as usize == visit)
        {
            // SAFETY: plane `i` of the `[taps][rows][n]` buffer.
            let mut dst = unsafe { subslice(stream, features, i * plane, plane) };
            Cuda::copy_all(stream, h, &mut *dst)?;
        }
        Ok(())
    }

    /// The configuration the file declared.
    pub fn config(&self) -> &ModelConfig {
        &self.config
    }

    /// Run prefill on the plain reference kernels instead of the
    /// tensor-core attention and the tiled fp32 projection. For A/B
    /// measurement and tests.
    pub fn use_reference_kernels(&self, on: bool) {
        self.kernels.use_reference_kernels(on);
    }

    /// Choose the decode attention kernel. For A/B measurement and tests.
    pub fn use_decode_attention(&self, which: llmcuda_cuda::kernels::inkling::DecodeAttention) {
        self.dec.use_decode_attention(which);
    }

    /// Bytes of weights resident on the device.
    pub fn weight_bytes(&self) -> usize {
        self.weight_bytes
    }

    /// Choose the cache format of sequences built from here on. A q8_0
    /// cache holds the keys and values of the applications that attend over
    /// everything as Q8_0 blocks, 17/32 the bytes, and needs both halves
    /// q8_0; the sliding applications' rings are
    /// [`Self::set_sliding_cache`]'s.
    pub fn set_kv_cache(&mut self, kv: llmcuda_model::KvCacheTypes) -> Res {
        use llmcuda_model::KvCacheType::{F16, Q8_0};
        self.kv_q8 = match (kv.k, kv.v) {
            (F16, F16) => false,
            (Q8_0, Q8_0) => true,
            _ => {
                return Err(bad(
                    "inkling2_loop takes --cache-type-k and --cache-type-v together: both f16 or both q8_0",
                ));
            }
        };
        self.config.kv_cache = kv;
        Ok(())
    }

    /// Choose the format of the sliding applications' ring caches in
    /// sequences built from here on: q8_0 rows as the full applications'
    /// q8_0 cache keeps them, 17/32 the bytes, or binary16 (the default).
    /// Independent of [`Self::set_kv_cache`]. A q8_0 ring is read by the
    /// tensor-core attention alone, which the launches check.
    pub fn set_sliding_cache(&mut self, q8: bool) {
        self.k.sliding_q8 = q8;
        if let Some(k) = self.config.get_mut::<llmcuda_model::InklingConfig>() {
            k.sliding_q8 = q8;
        }
    }

    /// Whether sequences keep q8_0 ring caches for the sliding
    /// applications.
    pub fn sliding_q8(&self) -> bool {
        self.k.sliding_q8
    }

    /// Keep the token embedding table in host memory instead of on the
    /// device: `file` is the file this model was loaded from.
    ///
    /// A step reads one row of it a token, so the table (0.46 GiB as Q8_0,
    /// 0.86 as bf16) earns nothing by being resident; its rows are widened
    /// on the host — the same `q * d`, or the same bf16 bits — and uploaded
    /// with the step. The values are the device table's exactly.
    pub fn keep_embeddings_on_host(&mut self, file: &GgufFile) -> Res {
        let bytes = file
            .tensor_bytes("token_embd.weight")
            .ok_or_else(|| bad("token_embd.weight has no data"))?;
        let held = match &self.tok_embd {
            Embedding::Device(table) => table.len(),
            Embedding::Host(table) => table.len(),
        };
        if bytes.len() != held {
            return Err(bad("not the file this model was loaded from"));
        }
        if matches!(self.tok_embd, Embedding::Device(_)) {
            self.weight_bytes -= held;
        }
        self.tok_embd = Embedding::Host(bytes.to_vec());
        Ok(())
    }

    /// Whether [`Self::keep_embeddings_on_host`] is in effect.
    pub fn embeds_on_host(&self) -> bool {
        matches!(self.tok_embd, Embedding::Host(_))
    }

    /// The embedding rows of `tokens` as fp32 in `out` (`[tokens][n]`,
    /// exactly). `ids` already holds the tokens on the device; `scratch`
    /// is host room for the rows when the table lives there.
    fn embed(
        &self,
        stream: &Arc<CudaStream>,
        tokens: &[i32],
        ids: &CudaSlice<i32>,
        out: &mut CudaSlice<f32>,
        scratch: &mut Vec<f32>,
    ) -> Res {
        let n = self.config.hidden_size as usize;
        match &self.tok_embd {
            Embedding::Device(table) => {
                self.kernels
                    .embed(stream, table, ids, out, n, tokens.len(), self.embd_bf16)?;
            }
            Embedding::Host(table) => {
                // Sized when the scratch was built; no allocation here.
                scratch.clear();
                let row_bytes = if self.embd_bf16 { n * 2 } else { n / 32 * 34 };
                for &token in tokens {
                    let row = &table[token as usize * row_bytes..][..row_bytes];
                    if self.embd_bf16 {
                        scratch.extend(
                            row.as_chunks::<2>()
                                .0
                                .iter()
                                .map(|b| f32::from_bits(u32::from(u16::from_le_bytes(*b)) << 16)),
                        );
                    } else {
                        for block in row.as_chunks::<34>().0 {
                            let d = half::f16::from_bits(u16::from_le_bytes([block[0], block[1]]))
                                .to_f32();
                            scratch.extend(block[2..].iter().map(|q| f32::from(*q as i8) * d));
                        }
                    }
                }
                Cuda::copy_from_host(stream, scratch.as_slice(), out, 0)?;
            }
        }
        Ok(())
    }

    /// Whether sequences keep q8_0 caches for the full-attention
    /// applications.
    pub fn kv_q8(&self) -> bool {
        self.kv_q8
    }

    fn slots(&self) -> usize {
        self.k.slots(self.config.num_layers) as usize
    }

    fn kv_width(&self) -> usize {
        (self.config.attention.kv_heads * self.config.attention.head_dim) as usize
    }
}

/// One layer application's share of a sequence's state.
struct SlotState {
    /// Rows of `k` and `v` when they are a ring: position `j` at row
    /// `j % ring`. `None` when they hold every position.
    ring: Option<usize>,
    /// Whether `k` and `v` are q8_0 rows rather than binary16 ones.
    q8: bool,
    /// Binary16-sized units a cache row takes: the key-value width, or
    /// half a q8_0 row's bytes.
    width: usize,
    k: CudaSlice<u16>,
    v: CudaSlice<u16>,
    k_carry: CudaSlice<f32>,
    v_carry: CudaSlice<f32>,
    attn_carry: CudaSlice<f32>,
    ffn_carry: CudaSlice<f32>,
}

/// One sequence: its caches, convolution carries and position.
pub struct InklingState {
    slots: Vec<SlotState>,
    position: usize,
    capacity: usize,
    /// The widest pass the ring caches leave room for.
    max_pass_rows: usize,
    d_position: CudaSlice<i32>,
}

impl InklingState {
    /// An empty sequence that can grow to `capacity` positions, every
    /// layer application keeping keys and values for all of them.
    pub fn new(stream: &Arc<CudaStream>, model: &InklingModel, capacity: usize) -> Res<Self> {
        Self::build(stream, model, capacity, None)
    }

    /// An empty sequence that can grow to `capacity` positions in passes of
    /// at most `max_pass_rows` rows, with the sliding layers' caches bounded.
    ///
    /// A sliding layer reads `window` positions back from each row, and a
    /// pass appends its rows before it attends, so `window + max_pass_rows`
    /// rows are all it can reach. Its caches are rings of the next power of
    /// two (position `j` at row `j % ring`), instead of `capacity` rows —
    /// which at this model's 40 sliding applications of 48 is most of a
    /// long sequence's memory. Results are the same bits.
    ///
    /// The ring's size depends on `max_pass_rows` alone, not on `capacity`:
    /// sequences of any two lengths can share a decode step.
    pub fn bounded(
        stream: &Arc<CudaStream>,
        model: &InklingModel,
        capacity: usize,
        max_pass_rows: usize,
    ) -> Res<Self> {
        if max_pass_rows == 0 {
            return Err(bad("a pass has at least one row"));
        }
        Self::build(stream, model, capacity, Some(max_pass_rows))
    }

    fn build(
        stream: &Arc<CudaStream>,
        model: &InklingModel,
        capacity: usize,
        max_pass_rows: Option<usize>,
    ) -> Res<Self> {
        let n = model.config.hidden_size as usize;
        let kv = model.kv_width();
        let carry = model.k.conv_taps as usize - 1;
        let layers = model.config.num_layers;
        let mut slots = Vec::with_capacity(model.slots());
        for slot in 0..model.slots() {
            let sliding = model.k.is_sliding(model.k.slot_layer(layers, slot as u32));
            // A ring whatever the capacity, even where `capacity` rows would
            // be fewer: a decode step takes one row mask for all its rows,
            // so every sequence that may share a step holds the same ring.
            let ring = max_pass_rows
                .filter(|_| sliding)
                .map(|pass| (model.k.sliding_window as usize + pass).next_power_of_two());
            let rows = ring.unwrap_or(capacity);
            let q8 = if sliding {
                model.k.sliding_q8
            } else {
                model.kv_q8
            };
            let width = if q8 {
                kv_q8_row_bytes(model.config.attention.kv_heads as usize) / 2
            } else {
                kv
            };
            slots.push(SlotState {
                ring,
                q8,
                width,
                k: Cuda::alloc_zeros::<u16>(stream, rows * width)?,
                v: Cuda::alloc_zeros::<u16>(stream, rows * width)?,
                k_carry: Cuda::alloc_zeros::<f32>(stream, kv * carry)?,
                v_carry: Cuda::alloc_zeros::<f32>(stream, kv * carry)?,
                attn_carry: Cuda::alloc_zeros::<f32>(stream, n * carry)?,
                ffn_carry: Cuda::alloc_zeros::<f32>(stream, n * carry)?,
            });
        }
        Ok(Self {
            slots,
            position: 0,
            capacity,
            max_pass_rows: max_pass_rows.unwrap_or(usize::MAX),
            d_position: Cuda::alloc_zeros::<i32>(stream, 1)?,
        })
    }

    /// Bytes of keys and values this sequence holds on the device.
    pub fn cache_bytes(&self) -> usize {
        self.slots.iter().map(|s| (s.k.len() + s.v.len()) * 2).sum()
    }

    /// Positions consumed so far.
    pub fn position(&self) -> usize {
        self.position
    }

    /// Forget everything: position zero, carries zero. The caches need no
    /// clearing; nothing past the position is ever read.
    pub fn reset(&mut self, stream: &Arc<CudaStream>) -> Res {
        for s in &mut self.slots {
            for c in [
                &mut s.k_carry,
                &mut s.v_carry,
                &mut s.attn_carry,
                &mut s.ffn_carry,
            ] {
                Cuda::zero(stream, c)?;
            }
        }
        self.position = 0;
        Ok(())
    }
}

/// Device time per stage, from CUDA events recorded at the stage
/// boundaries and read back once the pass has finished.
///
/// Events rather than a synchronized host clock: synchronizing at every
/// boundary measured ~115 us a stage of its own, which at a decode step's
/// ~440 stages was more than twice the step.
struct Profile {
    events: Vec<cudarc::driver::CudaEvent>,
    /// The stage each recorded event closes; `None` opens a pass.
    closes: Vec<Option<&'static str>>,
    stages: Vec<(&'static str, f64)>,
}

impl Profile {
    fn start() -> Self {
        Self {
            events: Vec::new(),
            closes: Vec::new(),
            stages: Vec::new(),
        }
    }

    fn record(&mut self, stream: &Arc<CudaStream>, closes: Option<&'static str>) -> Res {
        let at = self.closes.len();
        if at == self.events.len() {
            self.events.push(Cuda::new_event(
                Cuda::stream_device(stream),
                EventKind::Timing,
            )?);
        }
        Cuda::record_event(&self.events[at], stream)?;
        self.closes.push(closes);
        Ok(())
    }

    /// Open a pass: what ran since the last mark was not a stage of it.
    fn restart(&mut self, stream: &Arc<CudaStream>) -> Res {
        self.resolve()?;
        self.record(stream, None)
    }

    /// Close the stage that just ran.
    fn mark(&mut self, stream: &Arc<CudaStream>, stage: &'static str) -> Res {
        self.record(stream, Some(stage))
    }

    /// Wait for the recorded events and add their intervals to the stages.
    fn resolve(&mut self) -> Res {
        if let Some(last) = self.closes.len().checked_sub(1) {
            Cuda::synchronize_event(&self.events[last])?;
        }
        for at in 1..self.closes.len() {
            let Some(stage) = self.closes[at] else {
                continue;
            };
            let dt = f64::from(Cuda::elapsed_ms(&self.events[at - 1], &self.events[at])?) * 1e-3;
            match self.stages.iter_mut().find(|(name, _)| *name == stage) {
                Some((_, total)) => *total += dt,
                None => self.stages.push((stage, dt)),
            }
        }
        self.closes.clear();
        Ok(())
    }
}

/// A pass's expert-sorted scratch, a row a dispatch slot.
struct MoeScratch {
    /// Slots it holds.
    slots: usize,
    /// The gathered activations, binary16.
    xs: Buf<u16>,
    /// The merged gate/up projection, and once SiTU has read it the down
    /// projection: the two are the same width and never live together.
    outputs: Buf<f32>,
    /// SiTU's output, binary16.
    hidden_h: Buf<u16>,
}

/// Scratch for passes of exactly `rows` rows.
pub struct InklingPass {
    model: Arc<InklingModel>,
    /// The memory its buffers are carved from, when they are.
    _arena: Option<Arc<Arena>>,
    rows: usize,
    profile: Option<Profile>,
    d_tokens: Buf<i32>,
    /// Host room for a pass's embedding rows; see
    /// [`InklingModel::keep_embeddings_on_host`].
    host_embd: Vec<f32>,
    h: Buf<f32>,
    input: Buf<f32>,
    prelude: Buf<f32>,
    /// `[states][rows][n]`: the residual blocks, then the current state.
    blocks: Buf<f32>,
    bank: Buf<f32>,
    mixed: Buf<f32>,
    messages: Buf<f32>,
    /// An attention input's controlled state, one at a time; later the
    /// feed-forward input's.
    controlled: Buf<f32>,
    /// An attention input normalized, one at a time on its way to
    /// `normed_h`; later the feed-forward input normalized.
    normed: Buf<f32>,
    normed_h: [Buf<u16>; 3],
    pair_h: Buf<u16>,
    ctrl_gate: Buf<f32>,
    ctrl_gate_h: Buf<u16>,
    q: Buf<f32>,
    k_raw: Buf<f32>,
    v_raw: Buf<f32>,
    k: Buf<f32>,
    v: Buf<f32>,
    /// A pass's keys or values rounded to binary16, on their way into a
    /// q8_0 cache.
    kv_stage: Buf<u16>,
    r: Buf<f32>,
    sink: Buf<f32>,
    k_taps: Buf<f32>,
    v_taps: Buf<f32>,
    /// The reference path's bias table, allocated the first time that
    /// path runs: `rows * heads * (extent + 1)` floats nothing else needs.
    table: Option<CudaSlice<f32>>,
    attended: Buf<f32>,
    gate: Buf<f32>,
    gated: Buf<f32>,
    gated_h: Buf<u16>,
    o_raw: Buf<f32>,
    attn_out: Buf<f32>,
    ffn_inp: Buf<f32>,
    x_mix: Buf<f32>,
    logits: Buf<f32>,
    ids: Buf<i32>,
    route_weights: Buf<f32>,
    /// Expert ids of every routing since [`Self::log_routes`], for tests.
    route_log: Option<Vec<i32>>,
    dispatch: InkDispatch,
    /// The expert-sorted scratch, this pass's own or a wider pass's.
    moe_scratch: Arc<std::sync::Mutex<MoeScratch>>,
    final_norm: Buf<f32>,
    /// `[taps][rows][n]`: what `InklingModel::keep_features` asked for.
    features: Option<Buf<f32>>,
    final_h: Buf<u16>,
    head_logits: Buf<f32>,
}

/// A run of consecutive positions of one sequence within a pass.
pub struct Segment<'a> {
    /// The sequence.
    pub state: &'a mut InklingState,
    /// Rows of the pass it takes.
    pub rows: usize,
}

/// A row range of a `[rows][width]` buffer.
///
/// # Safety
/// As [`subslice`]: the range is inside `base` and the view does not outlive
/// it.
unsafe fn rows_of<T: llmcuda_backend::Element>(
    stream: &Arc<CudaStream>,
    base: &CudaSlice<T>,
    row0: usize,
    rows: usize,
    width: usize,
) -> ManuallyDrop<CudaSlice<T>> {
    unsafe { subslice(stream, base, row0 * width, rows * width) }
}

/// Rows of a pass whose inputs are given: `rows` rows of `from`, starting
/// at its row `first`, in place of the pass's rows from `at`.
#[derive(Clone, Copy)]
pub struct GivenRows<'a> {
    /// The first row of the pass these replace.
    pub at: usize,
    /// `[..][hidden]` fp32 rows.
    pub from: &'a CudaSlice<f32>,
    /// The first row of `from` to take.
    pub first: usize,
    /// How many.
    pub rows: usize,
}

impl InklingPass {
    /// Allocate for passes of exactly `rows` rows.
    pub fn new(model: &Arc<InklingModel>, stream: &Arc<CudaStream>, rows: usize) -> Res<Self> {
        Self::with_logit_rows(model, stream, rows, rows)
    }

    /// As [`Self::new`], with room for the logits of only `logit_rows` rows
    /// at a time: a row of logits is the vocabulary wide, and a server reads
    /// one a pass.
    pub fn with_logit_rows(
        model: &Arc<InklingModel>,
        stream: &Arc<CudaStream>,
        rows: usize,
        logit_rows: usize,
    ) -> Res<Self> {
        Self::build(model, stream, rows, logit_rows, None, &mut Carve::Own)
    }

    /// Passes of each of `widths`, widest first, that run one at a time:
    /// every buffer of each is carved from one [`Arena`] sized for the
    /// widest, and the narrower read and write the widest's expert
    /// scratch.
    ///
    /// That scratch — the gathered activations and the experts' outputs, a
    /// row a dispatch slot — is the bulk of a pass, and a dispatch has a
    /// padded tile for every expert a pair can reach, so a one-row pass
    /// needs nine tiles of it. Nothing in it outlives a layer application.
    ///
    /// What a pass writes — its hidden states, features and logits — is
    /// overwritten by the next pass of the family to run, of whatever
    /// width, so it must be read before then. A server's prefill does.
    pub fn family(
        model: &Arc<InklingModel>,
        stream: &Arc<CudaStream>,
        widths: &[usize],
        logit_rows: usize,
    ) -> Res<Vec<Self>> {
        family(stream, widths, |rows, carve, widest: Option<&Self>| {
            Self::build(
                model,
                stream,
                rows,
                logit_rows,
                widest.map(|w| &w.moe_scratch),
                carve,
            )
        })
    }

    fn build(
        model: &Arc<InklingModel>,
        stream: &Arc<CudaStream>,
        rows: usize,
        logit_rows: usize,
        shared: Option<&Arc<std::sync::Mutex<MoeScratch>>>,
        carve: &mut Carve<'_>,
    ) -> Res<Self> {
        let c = &model.config;
        // Several kernels take a block a row on a grid axis that ends at
        // 65535.
        if rows == 0 || rows > 65_535 {
            return Err(bad(format!("a pass takes 1..=65535 rows, not {rows}")));
        }
        let k = &model.k;
        let n = c.hidden_size as usize;
        let (heads, dim) = (c.attention.q_heads as usize, c.attention.head_dim as usize);
        let kv = model.kv_width();
        let moe = c.moe().expect("routed experts");
        let (experts, topk, ff) = (
            moe.num_experts as usize,
            moe.experts_per_token as usize,
            moe.expert_intermediate as usize,
        );
        let block_states = (c.num_layers / k.res_block) as usize + 1;
        let bank_states = ((k.loop_end - k.loop_start) / k.res_block) as usize;
        let dispatch = InkDispatch::new(stream, rows, topk, experts)?;
        let slots = dispatch.slots();
        let arena = carve.arena();
        let carve = std::cell::RefCell::new(carve);
        let f = |len: usize| carve.borrow_mut().take::<f32>(stream, len);
        let hf = |len: usize| carve.borrow_mut().take::<u16>(stream, len);
        let int = |len: usize| carve.borrow_mut().take::<i32>(stream, len);
        let taps = model.config.attention.kv_heads as usize * k.conv_taps as usize;
        Ok(Self {
            model: model.clone(),
            _arena: arena,
            rows,
            profile: None,
            d_tokens: int(rows)?,
            host_embd: Vec::with_capacity(if model.embeds_on_host() { rows * n } else { 0 }),
            h: f(rows * n)?,
            input: f(rows * n)?,
            prelude: f(rows * n)?,
            blocks: f(block_states * rows * n)?,
            bank: f(bank_states * rows * n)?,
            mixed: f(3 * rows * n)?,
            messages: f(4 * rows * n)?,
            controlled: f(rows * n)?,
            normed: f(rows * n)?,
            normed_h: [hf(rows * n)?, hf(rows * n)?, hf(rows * n)?],
            pair_h: hf(rows * 2 * n)?,
            ctrl_gate: f(rows * k.gate_rank as usize)?,
            ctrl_gate_h: hf(rows * k.gate_rank as usize)?,
            q: f(rows * heads * dim)?,
            k_raw: f(rows * kv)?,
            v_raw: f(rows * kv)?,
            k: f(rows * kv)?,
            v: f(rows * kv)?,
            kv_stage: hf(if model.kv_q8 || model.k.sliding_q8 {
                rows * kv
            } else {
                0
            })?,
            r: f(rows * heads * k.relative_length as usize)?,
            sink: f(rows * heads)?,
            k_taps: f(rows * taps)?,
            v_taps: f(rows * taps)?,
            table: None,
            attended: f(rows * heads * dim)?,
            gate: f(rows * heads * dim)?,
            gated: f(rows * heads * dim)?,
            gated_h: hf(rows * heads * dim)?,
            o_raw: f(rows * n)?,
            attn_out: f(rows * n)?,
            ffn_inp: f(rows * n)?,
            x_mix: f(rows * n)?,
            logits: f(rows * experts)?,
            ids: int(rows * topk)?,
            route_weights: f(rows * topk)?,
            route_log: None,
            moe_scratch: match shared {
                Some(scratch) => {
                    if scratch.lock().expect("scratch lock").slots < slots {
                        return Err(bad(
                            "a pass sharing expert scratch must not be wider than the pass that owns it",
                        ));
                    }
                    scratch.clone()
                }
                None => Arc::new(std::sync::Mutex::new(MoeScratch {
                    slots,
                    xs: hf(slots * n)?,
                    outputs: f(slots * (2 * ff).max(n))?,
                    hidden_h: hf(slots * ff)?,
                })),
            },
            dispatch,
            final_norm: f(rows * n)?,
            features: match model.feature_taps.len() {
                0 => None,
                taps => Some(f(taps * rows * n)?),
            },
            final_h: hf(rows * n)?,
            head_logits: f(logit_rows.min(rows) * c.vocab_size as usize)?,
        })
    }

    /// Record the experts of every routing from here on: `[rows][top_k]`
    /// per layer application, in execution order. A diagnostic; it reads
    /// the device back at every layer.
    pub fn log_routes(&mut self) {
        self.route_log = Some(Vec::new());
    }

    /// What [`Self::log_routes`] has recorded.
    pub fn routes(&self) -> &[i32] {
        self.route_log.as_deref().unwrap_or(&[])
    }

    /// Start timing stages: every stage boundary records a CUDA event from
    /// here on, and each pass first waits for the previous one's events.
    pub fn enable_profiling(&mut self) {
        self.profile = Some(Profile::start());
    }

    /// Seconds per stage since profiling was enabled, in first-seen order.
    pub fn stage_seconds(&mut self) -> Res<&[(&'static str, f64)]> {
        match self.profile.as_mut() {
            Some(p) => {
                p.resolve()?;
                Ok(&p.stages)
            }
            None => Ok(&[]),
        }
    }

    /// Close the stage that just ran.
    fn mark(&mut self, stream: &Arc<CudaStream>, stage: &'static str) -> Res {
        match self.profile.as_mut() {
            Some(p) => p.mark(stream, stage),
            None => Ok(()),
        }
    }

    /// The final normalized hidden states of the last pass, `[rows][n]`.
    pub fn hidden(&self) -> &CudaSlice<f32> {
        &self.final_norm
    }

    /// The hidden states of the last pass the model was told to keep
    /// (`InklingModel::keep_features`), `[taps][rows][n]`.
    pub fn features(&self) -> Option<&CudaSlice<f32>> {
        self.features.as_deref()
    }

    /// The logits [`Self::logits`] last computed, `[rows][vocab]`.
    pub fn head_logits(&self) -> &CudaSlice<f32> {
        &self.head_logits
    }

    /// `out = m . x` for every row, through the fp16 tensor cores.
    fn gemm(
        model: &InklingModel,
        stream: &Arc<CudaStream>,
        m: &Matrix,
        x: &CudaSlice<u16>,
        out: &mut CudaSlice<f32>,
        rows: usize,
    ) -> Res {
        model.hg.gemm(
            stream,
            m.half(),
            x,
            out,
            None,
            rows,
            m.rows,
            m.k,
            m.rows,
            false,
        )?;
        Ok(())
    }

    fn gemm_experts(
        model: &InklingModel,
        stream: &Arc<CudaStream>,
        e: &Experts,
        d: &InkDispatch,
        x: &CudaSlice<u16>,
        out: &mut CudaSlice<f32>,
        experts: usize,
    ) -> Res {
        let (w, scales) = e.half();
        let wide = HgemmKernels::grouped_wide(&w, d.tile());
        model.hg.gemm_grouped_packed(
            stream,
            w,
            experts,
            d.owners(),
            d.sorted(),
            d.pairs() as i32,
            scales,
            x,
            out,
            e.rows,
            e.k,
            wide,
        )?;
        Ok(())
    }

    /// `out = (1 - tanh(forget)) * cur + tanh(gain) * msg`, both gates read
    /// from the normalized pair. The gates are held in `o_raw` and
    /// `attn_out`, which neither of [`Self::layer`]'s two calls has live:
    /// one comes before the output projection, the other after `ffn_inp`
    /// has taken the attention output in and before the experts' sum.
    fn control(
        &mut self,
        stream: &Arc<CudaStream>,
        c: &Controller,
        cur: &CudaSlice<f32>,
        msg: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
    ) -> Res {
        let model = self.model.clone();
        let n = model.config.hidden_size as usize;
        let rows = self.rows;
        let rank = model.k.gate_rank as usize;
        model
            .kernels
            .ctrl_pair(stream, cur, msg, &mut self.pair_h, n, rows)?;
        Self::gemm(
            &model,
            stream,
            &c.down,
            &self.pair_h,
            &mut self.ctrl_gate,
            rows,
        )?;
        model
            .hg
            .to_half(stream, &self.ctrl_gate, &mut self.ctrl_gate_h, rows * rank)?;
        Self::gemm(
            &model,
            stream,
            &c.gain,
            &self.ctrl_gate_h,
            &mut self.o_raw,
            rows,
        )?;
        Self::gemm(
            &model,
            stream,
            &c.forget,
            &self.ctrl_gate_h,
            &mut self.attn_out,
            rows,
        )?;
        model
            .kernels
            .ctrl_apply(stream, cur, msg, &self.o_raw, &self.attn_out, out, rows * n)?;
        Ok(())
    }

    /// One layer application. `self.h` holds the input and takes the output;
    /// `blocks_live` is how many residual blocks the stack holds.
    #[allow(clippy::too_many_lines)]
    fn layer(
        &mut self,
        stream: &Arc<CudaStream>,
        segments: &mut [Segment<'_>],
        slot: usize,
        layer_index: usize,
        blocks_live: &mut usize,
        with_messages: bool,
    ) -> Res {
        let model = self.model.clone();
        let layer = &model.layers[layer_index];
        let c = &model.config;
        let kc = &model.k;
        let n = c.hidden_size as usize;
        let rows = self.rows;
        let plane = rows * n;
        let (heads, kv_heads, dim) = (
            c.attention.q_heads as usize,
            c.attention.kv_heads as usize,
            c.attention.head_dim as usize,
        );
        let kv = kv_heads * dim;
        let n_rel = kc.relative_length as usize;
        let taps = kc.conv_taps as usize;
        let eps = f32::from_bits(kc.rms_eps_bits);
        let log = (!layer.sliding).then(|| {
            (
                f32::from_bits(kc.log_scale_alpha_bits),
                kc.log_scale_floor as f32,
            )
        });
        let (window, extent) = if layer.sliding {
            (kc.sliding_window as usize, kc.sliding_window as usize)
        } else {
            (0, kc.relative_extent as usize)
        };
        let looped = if with_messages {
            Some(
                layer
                    .looped
                    .as_ref()
                    .ok_or_else(|| bad("messages outside the loop"))?,
            )
        } else {
            None
        };

        // The layer input joins the stack as the current state; if this
        // layer opens a block it simply stays there.
        Cuda::copy_all(stream, &self.h, &mut self.input)?;
        {
            let mut top = unsafe { subslice(stream, &self.blocks, *blocks_live * plane, plane) };
            Cuda::copy_all(stream, &self.h, &mut *top)?;
        }

        // Attention inputs: how many distinct ones, and where they come from.
        let n_mixed = match &layer.attn_query {
            Some(query) => {
                let q = if layer.sliding { 1 } else { 3 };
                model.kernels.mix(
                    stream,
                    &self.blocks,
                    query,
                    &mut self.mixed,
                    n,
                    *blocks_live + 1,
                    q,
                    rows,
                )?;
                q
            }
            None => 0,
        };
        let distinct = if looped.is_some() { 3 } else { n_mixed.max(1) };
        for j in 0..distinct {
            let source = match n_mixed {
                0 => unsafe { subslice(stream, &self.input, 0, plane) },
                m => unsafe { subslice(stream, &self.mixed, j.min(m - 1) * plane, plane) },
            };
            let norm = &layer.norms[j.min(layer.norms.len() - 1)];
            if let Some(lp) = looped {
                let msg = unsafe { subslice(stream, &self.messages, j * plane, plane) };
                let mut out = Buf::take_out(stream, &mut self.controlled);
                let r = self.control(stream, &lp.ctrl[j], &source, &msg, &mut out);
                self.controlled = out;
                r?;
                model.ops.rms_norm(
                    stream,
                    &self.controlled,
                    norm,
                    &mut self.normed,
                    rows,
                    n,
                    eps,
                )?;
            } else {
                model
                    .ops
                    .rms_norm(stream, &source, norm, &mut self.normed, rows, n, eps)?;
            }
            model
                .hg
                .to_half(stream, &self.normed, &mut self.normed_h[j], plane)?;
        }
        self.mark(stream, "attn inputs (mix, control, norm)")?;
        let (iq, ik, iv) = (0, 1.min(distinct - 1), 2.min(distinct - 1));

        Self::gemm(
            &model,
            stream,
            &layer.q,
            &self.normed_h[iq],
            &mut self.q,
            rows,
        )?;
        Self::gemm(
            &model,
            stream,
            &layer.rel,
            &self.normed_h[iq],
            &mut self.r,
            rows,
        )?;
        Self::gemm(
            &model,
            stream,
            &layer.sink,
            &self.normed_h[iq],
            &mut self.sink,
            rows,
        )?;
        Self::gemm(
            &model,
            stream,
            &layer.gate,
            &self.normed_h[iq],
            &mut self.gate,
            rows,
        )?;
        Self::gemm(
            &model,
            stream,
            &layer.k,
            &self.normed_h[ik],
            &mut self.k_raw,
            rows,
        )?;
        Self::gemm(
            &model,
            stream,
            &layer.v,
            &self.normed_h[iv],
            &mut self.v_raw,
            rows,
        )?;
        if let (Some(kp), Some(vp)) = (&layer.k_conv_proj, &layer.v_conv_proj) {
            Self::gemm(
                &model,
                stream,
                kp,
                &self.normed_h[ik],
                &mut self.k_taps,
                rows,
            )?;
            Self::gemm(
                &model,
                stream,
                vp,
                &self.normed_h[iv],
                &mut self.v_taps,
                rows,
            )?;
        }

        self.mark(stream, "attn projections")?;
        // Key and value convolutions, each sequence over its own carry.
        let dynamic = layer.k_conv_proj.is_some();
        let mut row0 = 0;
        for seg in segments.iter_mut() {
            let st = &mut seg.state.slots[slot];
            let r = seg.rows;
            for (raw, weight, tap_buf, carry, out) in [
                (
                    &self.k_raw,
                    &layer.k_conv,
                    &self.k_taps,
                    &mut st.k_carry,
                    &mut self.k,
                ),
                (
                    &self.v_raw,
                    &layer.v_conv,
                    &self.v_taps,
                    &mut st.v_carry,
                    &mut self.v,
                ),
            ] {
                let x = unsafe { rows_of(stream, raw, row0, r, kv) };
                let mut o = unsafe { rows_of(stream, out, row0, r, kv) };
                let t = unsafe { rows_of(stream, tap_buf, row0, r, kv_heads * taps) };
                model.kernels.conv(
                    stream,
                    &x,
                    weight,
                    dynamic.then_some((&*t, kv_heads)),
                    carry,
                    &mut o,
                    kv,
                    taps,
                    r,
                )?;
            }
            row0 += r;
        }

        // Clips and the value norm; the position scale needs each segment's
        // own base position.
        model
            .kernels
            .rms_groups(stream, &mut self.v, dim, eps, rows * kv_heads)?;
        let mut row0 = 0;
        for seg in segments.iter_mut() {
            let r = seg.rows;
            let pos = &seg.state.d_position;
            let mut qv = unsafe { rows_of(stream, &self.q, row0, r, heads * dim) };
            model.kernels.clip(
                stream,
                &mut qv,
                Some(&layer.q_clip),
                pos,
                dim,
                heads,
                f32::from_bits(kc.qk_clip_bits),
                log,
                r,
            )?;
            let mut kview = unsafe { rows_of(stream, &self.k, row0, r, kv) };
            model.kernels.clip(
                stream,
                &mut kview,
                None,
                pos,
                dim,
                kv_heads,
                f32::from_bits(kc.qk_clip_bits),
                None,
                r,
            )?;
            let mut rv = unsafe { rows_of(stream, &self.r, row0, r, heads * n_rel) };
            model.kernels.clip(
                stream,
                &mut rv,
                Some(&layer.rel_clip),
                pos,
                n_rel,
                heads,
                f32::from_bits(kc.relative_clip_bits),
                log,
                r,
            )?;
            row0 += r;
        }
        // The reference path looks the bias up in a table of every
        // distance for every row; the fused kernel computes what it reads.
        let fused = model.kernels.fuses_the_bias(dim, n_rel);
        if !fused {
            if self.table.is_none() {
                // Sized for the widest layer: sliding and full layers differ.
                let widest = kc.sliding_window.max(kc.relative_extent) as usize;
                self.table = Some(Cuda::alloc_zeros::<f32>(
                    stream,
                    self.rows * heads * (widest + 1),
                )?);
            }
            model.kernels.rel_table(
                stream,
                &layer.rel_bias,
                &self.r,
                &self.sink,
                self.table.as_mut().expect("just allocated"),
                n_rel,
                extent,
                heads,
                rows,
            )?;
        }

        self.mark(stream, "conv, clips, bias table")?;
        // Append to each sequence's cache, then attend over it.
        let mut row0 = 0;
        for seg in segments.iter_mut() {
            let r = seg.rows;
            let at = seg.state.position;
            let st = &mut seg.state.slots[slot];
            // A ring takes the rows in at most two runs: up to its end, then
            // from its start.
            let first = st.ring.map_or(r, |ring| r.min(ring - at % ring));
            for (src0, dst0, count) in [
                (row0, st.ring.map_or(at, |ring| at % ring), first),
                (row0 + first, 0, r - first),
            ] {
                if count == 0 {
                    continue;
                }
                for (from, cache) in [(&self.k, &mut st.k), (&self.v, &mut st.v)] {
                    let view = unsafe { rows_of(stream, from, src0, count, kv) };
                    if st.q8 {
                        // Round to binary16 as the binary16 cache would
                        // hold the rows, then quantize those.
                        model
                            .hg
                            .to_half(stream, &view, &mut self.kv_stage, count * kv)?;
                        model.kernels.kv_q8_rows(
                            stream,
                            &self.kv_stage,
                            0,
                            cache,
                            dst0,
                            count,
                            kv_heads,
                        )?;
                    } else {
                        let mut dst = unsafe { rows_of(stream, cache, dst0, count, kv) };
                        model.hg.to_half(stream, &view, &mut dst, count * kv)?;
                    }
                }
            }
            let qv = unsafe { rows_of(stream, &self.q, row0, r, heads * dim) };
            let mut out = unsafe { rows_of(stream, &self.attended, row0, r, heads * dim) };
            if fused {
                let rv = unsafe { rows_of(stream, &self.r, row0, r, heads * n_rel) };
                let sv = unsafe { rows_of(stream, &self.sink, row0, r, heads) };
                model.kernels.attn_fused(
                    stream,
                    &qv,
                    &st.k,
                    &st.v,
                    &rv,
                    &sv,
                    &layer.rel_bias,
                    &mut out,
                    &seg.state.d_position,
                    window,
                    extent,
                    heads,
                    kv_heads,
                    r,
                    st.ring,
                    st.q8,
                )?;
            } else {
                let table = self.table.as_ref().expect("filled above");
                let tv = unsafe { rows_of(stream, table, row0, r, heads * (extent + 1)) };
                model.kernels.attn(
                    stream,
                    &qv,
                    &st.k,
                    &st.v,
                    &tv,
                    &mut out,
                    &seg.state.d_position,
                    window,
                    extent,
                    heads,
                    kv_heads,
                    dim,
                    r,
                    st.ring,
                    st.q8,
                )?;
            }
            row0 += r;
        }

        self.mark(stream, "attention")?;
        model.ops.sigmoid_gate(
            stream,
            &self.attended,
            &self.gate,
            // The sigmoid, which nothing reads after: into the queries,
            // which attention has read.
            &mut self.q,
            &mut self.gated,
            rows,
            heads * dim,
            GateShape::Elementwise,
        )?;
        model
            .hg
            .to_half(stream, &self.gated, &mut self.gated_h, rows * heads * dim)?;
        Self::gemm(
            &model,
            stream,
            &layer.o,
            &self.gated_h,
            &mut self.o_raw,
            rows,
        )?;
        let mut row0 = 0;
        for seg in segments.iter_mut() {
            let r = seg.rows;
            let x = unsafe { rows_of(stream, &self.o_raw, row0, r, n) };
            let mut o = unsafe { rows_of(stream, &self.attn_out, row0, r, n) };
            model.kernels.conv(
                stream,
                &x,
                &layer.attn_conv,
                None,
                &mut seg.state.slots[slot].attn_carry,
                &mut o,
                n,
                taps,
                r,
            )?;
            row0 += r;
        }

        // The first layer of a block starts a new residual stream; the one
        // before it joins the mixed blocks (it is already on the stack).
        if (layer_index as u32).is_multiple_of(kc.res_block) {
            *blocks_live += 1;
            Cuda::copy_all(stream, &self.attn_out, &mut self.ffn_inp)?;
        } else {
            model.ops.add(
                stream,
                &self.input,
                &self.attn_out,
                &mut self.ffn_inp,
                plane,
            )?;
        }

        self.mark(stream, "gate, output projection, conv")?;
        // Feed-forward: mix, control, norm, route, experts, convolve. Its
        // states reuse the attention half's, dead by now: the controlled
        // and normalized inputs theirs, the experts' sum the output
        // projection's and the convolved output the attention output's,
        // which `ffn_inp` has taken in.
        {
            let mut top = unsafe { subslice(stream, &self.blocks, *blocks_live * plane, plane) };
            Cuda::copy_all(stream, &self.ffn_inp, &mut *top)?;
        }
        model.kernels.mix(
            stream,
            &self.blocks,
            &layer.ffn_query,
            &mut self.x_mix,
            n,
            *blocks_live + 1,
            1,
            rows,
        )?;
        if let Some(lp) = looped {
            let msg = unsafe { subslice(stream, &self.messages, 3 * plane, plane) };
            let mix = Buf::take_out(stream, &mut self.x_mix);
            let mut out = Buf::take_out(stream, &mut self.controlled);
            let r = self.control(stream, &lp.ctrl[3], &mix, &msg, &mut out);
            self.x_mix = mix;
            self.controlled = out;
            r?;
            model.ops.rms_norm(
                stream,
                &self.controlled,
                &layer.ffn_norm,
                &mut self.normed,
                rows,
                n,
                eps,
            )?;
        } else {
            model.ops.rms_norm(
                stream,
                &self.x_mix,
                &layer.ffn_norm,
                &mut self.normed,
                rows,
                n,
                eps,
            )?;
        }
        let moe = c.moe().expect("routed experts");
        let (experts, topk, ff) = (
            moe.num_experts as usize,
            moe.experts_per_token as usize,
            moe.expert_intermediate as usize,
        );
        self.mark(stream, "ffn input (mix, control, norm)")?;
        model.kernels.linear(
            stream,
            &layer.router,
            &self.normed,
            &mut self.logits,
            experts,
            n,
            n,
            rows,
        )?;
        model.route.route(
            stream,
            &self.logits,
            &layer.route_bias,
            &mut self.ids,
            &mut self.route_weights,
            topk,
            f32::from_bits(kc.expert_weights_scale_bits),
        )?;
        self.mark(stream, "router logits, route")?;
        if let Some(log) = self.route_log.as_mut() {
            let ids = Cuda::download(stream, &self.ids)?;
            log.extend_from_slice(&ids[..rows * topk]);
        }
        model
            .kernels
            .dispatch(stream, &self.ids, &mut self.dispatch)?;
        let scratch = self.moe_scratch.clone();
        let mut scratch = scratch.lock().expect("scratch lock");
        let MoeScratch {
            xs,
            outputs,
            hidden_h,
            ..
        } = &mut *scratch;
        model
            .kernels
            .gather_half(stream, &self.normed, &mut self.dispatch, xs, n)?;
        self.mark(stream, "dispatch, gather")?;
        Self::gemm_experts(
            &model,
            stream,
            &layer.gate_up,
            &self.dispatch,
            xs,
            outputs,
            experts,
        )?;
        self.mark(stream, "expert gate/up")?;
        model.kernels.situ_half(
            stream,
            outputs,
            &self.dispatch,
            hidden_h,
            ff,
            f32::from_bits(kc.situ_beta_bits),
            f32::from_bits(kc.situ_linear_beta_bits),
        )?;
        Self::gemm_experts(
            &model,
            stream,
            &layer.down,
            &self.dispatch,
            hidden_h,
            outputs,
            experts,
        )?;
        self.mark(stream, "situ, expert down")?;
        model.kernels.moe_combine(
            stream,
            outputs,
            &self.route_weights,
            &self.dispatch,
            &mut self.o_raw,
            n,
        )?;
        let mut row0 = 0;
        for seg in segments.iter_mut() {
            let r = seg.rows;
            let x = unsafe { rows_of(stream, &self.o_raw, row0, r, n) };
            let mut o = unsafe { rows_of(stream, &self.attn_out, row0, r, n) };
            model.kernels.conv(
                stream,
                &x,
                &layer.ffn_conv,
                None,
                &mut seg.state.slots[slot].ffn_carry,
                &mut o,
                n,
                taps,
                r,
            )?;
            row0 += r;
        }
        model
            .ops
            .add(stream, &self.ffn_inp, &self.attn_out, &mut self.h, plane)?;
        self.mark(stream, "combine, conv, residual")?;
        Ok(())
    }

    /// Run `tokens` (one id a row, segments in order) and leave the final
    /// normalized hidden states in [`Self::hidden`]. Every segment's
    /// position advances by its rows.
    ///
    /// `tap`, when given, receives each layer application's output by cache
    /// slot, read back from the device.
    pub fn run(
        &mut self,
        stream: &Arc<CudaStream>,
        segments: &mut [Segment<'_>],
        tokens: &[i32],
        tap: Option<&mut dyn FnMut(usize, Vec<f32>)>,
    ) -> Res {
        self.run_with_rows(stream, segments, tokens, &[], tap)
    }

    /// [`Self::run`], with some rows' inputs given rather than looked up:
    /// an image's rows from the vision tower stand where its placeholder
    /// tokens are. They enter as the model's input directly, past the token
    /// embedding's norm, as llama.cpp feeds an embedding batch
    /// (`src/models/inkling2.cpp`: `tok_norm` only `if (ubatch.token)`).
    pub fn run_with_rows(
        &mut self,
        stream: &Arc<CudaStream>,
        segments: &mut [Segment<'_>],
        tokens: &[i32],
        given: &[GivenRows<'_>],
        mut tap: Option<&mut dyn FnMut(usize, Vec<f32>)>,
    ) -> Res {
        let model = self.model.clone();
        let c = &model.config;
        let kc = &model.k;
        let n = c.hidden_size as usize;
        let rows = self.rows;
        let plane = rows * n;
        if tokens.len() != rows || segments.iter().map(|s| s.rows).sum::<usize>() != rows {
            return Err(bad(format!("the pass runs exactly {rows} rows")));
        }
        for seg in segments.iter_mut() {
            if seg.state.position + seg.rows > seg.state.capacity {
                return Err(bad("a sequence would outgrow its cache"));
            }
            if seg.rows > seg.state.max_pass_rows {
                return Err(bad(format!(
                    "a pass of {} rows is wider than the {} this sequence's ring caches were sized for",
                    seg.rows, seg.state.max_pass_rows
                )));
            }
            Cuda::copy_from_host(
                stream,
                &[seg.state.position as i32],
                &mut seg.state.d_position,
                0,
            )?;
        }
        if tokens.iter().any(|t| *t < 0 || *t as u32 >= c.vocab_size) {
            return Err(bad("a token id is outside the vocabulary"));
        }
        if let Some(p) = self.profile.as_mut() {
            p.restart(stream)?;
        }
        Cuda::copy_from_host(stream, tokens, &mut self.d_tokens, 0)?;
        model.embed(
            stream,
            tokens,
            &self.d_tokens,
            &mut self.input,
            &mut self.host_embd,
        )?;
        let eps = f32::from_bits(kc.rms_eps_bits);
        model.ops.rms_norm(
            stream,
            &self.input,
            &model.tok_norm,
            &mut self.h,
            rows,
            n,
            eps,
        )?;
        for g in given {
            if g.at + g.rows > rows || (g.first + g.rows) * n > g.from.len() {
                return Err(bad("given rows fall outside the pass or their source"));
            }
            Cuda::copy(
                stream,
                g.from,
                g.first * n,
                &mut self.h,
                g.at * n,
                g.rows * n,
            )?;
        }

        let layers = c.num_layers as usize;
        let (start, end) = (kc.loop_start as usize, kc.loop_end as usize);
        self.mark(stream, "embed")?;
        let mut live = 0usize;
        let mut visit = 0usize;
        let mut emit = |pass: &Self, slot: usize| -> Res {
            if let Some(t) = tap.as_mut() {
                t(slot, Cuda::download(stream, &pass.h)?);
            }
            Ok(())
        };
        for layer in 0..start {
            model.keep_feature(stream, visit, &self.h, self.features.as_deref_mut())?;
            visit += 1;
            self.layer(stream, segments, layer, layer, &mut live, false)?;
            emit(self, layer)?;
        }
        // Every pass starts from the prelude output.
        Cuda::copy_all(stream, &self.h, &mut self.prelude)?;
        let prelude_live = live;
        for pass in 0..kc.loop_count as usize {
            if pass > 0 {
                // The bank of the previous pass: its blocks after the first
                // core block, then its output.
                let banked = live - prelude_live - 1;
                {
                    let src = unsafe {
                        subslice(
                            stream,
                            &self.blocks,
                            (prelude_live + 1) * plane,
                            banked * plane,
                        )
                    };
                    let mut dst = unsafe { subslice(stream, &self.bank, 0, banked * plane) };
                    Cuda::copy_all(stream, &*src, &mut *dst)?;
                    let mut out = unsafe { subslice(stream, &self.bank, banked * plane, plane) };
                    Cuda::copy_all(stream, &self.h, &mut *out)?;
                }
                Cuda::copy_all(stream, &self.prelude, &mut self.h)?;
                live = prelude_live;
                for layer in start..end {
                    let slot = layers + (pass - 1) * (end - start) + (layer - start);
                    let lp = model.layers[layer]
                        .looped
                        .as_ref()
                        .ok_or_else(|| bad("a looped layer has no controllers"))?;
                    model.keep_feature(stream, visit, &self.h, self.features.as_deref_mut())?;
                    visit += 1;
                    model.kernels.mix(
                        stream,
                        &self.bank,
                        &lp.msg_query,
                        &mut self.messages,
                        n,
                        banked + 1,
                        4,
                        rows,
                    )?;
                    self.layer(stream, segments, slot, layer, &mut live, true)?;
                    emit(self, slot)?;
                }
            } else {
                for layer in start..end {
                    model.keep_feature(stream, visit, &self.h, self.features.as_deref_mut())?;
                    visit += 1;
                    self.layer(stream, segments, layer, layer, &mut live, false)?;
                    emit(self, layer)?;
                }
            }
        }
        for layer in end..layers {
            model.keep_feature(stream, visit, &self.h, self.features.as_deref_mut())?;
            visit += 1;
            self.layer(stream, segments, layer, layer, &mut live, false)?;
            emit(self, layer)?;
        }

        {
            let mut top = unsafe { subslice(stream, &self.blocks, live * plane, plane) };
            Cuda::copy_all(stream, &self.h, &mut *top)?;
        }
        model.kernels.mix(
            stream,
            &self.blocks,
            &model.out_query,
            &mut self.x_mix,
            n,
            live + 1,
            1,
            rows,
        )?;
        model.ops.rms_norm(
            stream,
            &self.x_mix,
            &model.out_norm,
            &mut self.final_norm,
            rows,
            n,
            eps,
        )?;
        model.keep_feature(
            stream,
            visit,
            &self.final_norm,
            self.features.as_deref_mut(),
        )?;
        for seg in segments.iter_mut() {
            seg.state.position += seg.rows;
        }
        self.mark(stream, "loop messages, output mix and norm")?;
        Ok(())
    }

    /// Logits of rows `[row0, row0 + count)` of the last pass over the real
    /// vocabulary, soft-capped, into the head of [`Self::head_logits`].
    pub fn logits(&mut self, stream: &Arc<CudaStream>, row0: usize, count: usize) -> Res {
        let model = self.model.clone();
        let n = model.config.hidden_size as usize;
        let vocab = model.config.vocab_size as usize;
        if row0 + count > self.rows {
            return Err(bad("logit rows outside the pass"));
        }
        if count * vocab > self.head_logits.len() {
            return Err(bad("more logit rows than this pass has room for"));
        }
        if let Some(p) = self.profile.as_mut() {
            p.restart(stream)?;
        }
        let src = unsafe { rows_of(stream, &self.final_norm, row0, count, n) };
        model
            .hg
            .to_half(stream, &src, &mut self.final_h, count * n)?;
        Self::gemm(
            &model,
            stream,
            &model.head,
            &self.final_h,
            &mut self.head_logits,
            count,
        )?;
        let cap = f32::from_bits(model.k.softcap_bits);
        if cap != 0.0 {
            model
                .kernels
                .softcap(stream, &mut self.head_logits, count * vocab, cap)?;
        }
        self.mark(stream, "head")?;
        Ok(())
    }
}
