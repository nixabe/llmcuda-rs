//! The kernels, and one weight times one activation.

use std::sync::Arc;

use llmcuda_backend::{Backend, KernelLaunch, LaunchDims, PushArg};

use super::super::hgemm_library::Library;
use super::error::{HgemmError, need};
use super::low_bit::CODEBOOK_WORDS;
use super::tiles::{HGEMM_BK, HGEMM_BM, IQ4_XS_BYTES, Q8_RECORD_ROWS, Q8_RECORDS};
use super::weight::HalfWeight;
use crate::dev::{Cuda, CudaContext, CudaFunction, CudaSlice, CudaStream};

/// Whether this backend contracts raw GGUF K-quants (`Q6_K`, `Q5_K`, `Q4_K`),
/// and IQ4_XS in sequence order, through [`HgemmKernels::gemm`].
pub const K_QUANTS: bool = crate::dev::K_QUANTS;

const HGEMM_SRC: &str = concat!(
    "\n",
    include_str!("helpers.cuh"),
    include_str!("../iq4.cuh"),
    include_str!("low_bit.cuh"),
    include_str!("gemm.cuh"),
);

/// The same source, its entries the low-bit formats'.
const LOW_BIT_SRC: &str = concat!(
    "\n#define HG_LOW_BIT\n",
    include_str!("helpers.cuh"),
    include_str!("../iq4.cuh"),
    include_str!("low_bit.cuh"),
    include_str!("gemm.cuh"),
);

/// How one launch is shaped: the weight-row tile and the split-K factor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HgemmPlan {
    /// 256 weight rows a block (one block an SM) rather than 128 (two).
    pub wide: bool,
    /// Contraction splits. Above one, each split writes fp32 partials to a
    /// workspace and a second launch sums them in split order.
    pub splits: usize,
}

/// The compiled GEMM module.
pub struct HgemmKernels {
    q8_256: CudaFunction,
    q8_128: CudaFunction,
    bf16_256: CudaFunction,
    bf16_128: CudaFunction,
    nv_256: CudaFunction,
    nv_128: CudaFunction,
    /// Q8_0 in records, `[wide]`, where the backend has the entries.
    q8_records: Option<[CudaFunction; 2]>,
    /// Raw GGUF K-quants and IQ4_XS, `[Q6_K, Q5_K, Q4_K, IQ4_XS][wide]`,
    /// where [`K_QUANTS`] is true.
    k_quants: Option<[[CudaFunction; 2]; 4]>,
    /// The low-bit formats, `[LowBit][wide]`: see [`Self::enable_low_bit`].
    low_bit: Option<[[CudaFunction; 2]; 5]>,
    /// Grouped entries, `[format][wide]`: Q8_0, bf16, NVFP4, IQ2_S, Q2_0.
    pub(super) grouped: [[CudaFunction; 2]; 5],
    to_half: CudaFunction,
    reduce: CudaFunction,
    q8_to_half_w: CudaFunction,
    sms: usize,
    /// cuBLASLt over resident fp16 weights, when enabled. See
    /// [`Self::enable_library`].
    library: Option<std::sync::Mutex<Library>>,
}

/// Most splits a plan uses. Each one costs a `[tokens][n]` fp32 partial
/// written and read back, so past a few the reduction eats the wave gain.
const MAX_SPLITS: usize = 4;

impl HgemmKernels {
    /// Compile for the context's device.
    pub fn new(ctx: &Arc<CudaContext>) -> Result<Self, HgemmError> {
        let ptx = Cuda::compile(ctx, crate::dev::source("hgemm", HGEMM_SRC), "hgemm")
            .map_err(HgemmError::Compile)?;
        let module = Cuda::load(ctx, &ptx)?;
        let rust = super::super::load_rust_kernels(ctx)?;
        let sms = Cuda::describe(ctx)?.compute_units as usize;
        Ok(Self {
            q8_256: Cuda::kernel(&module, "hg_q8_256")?,
            q8_128: Cuda::kernel(&module, "hg_q8_128")?,
            bf16_256: Cuda::kernel(&module, "hg_bf16_256")?,
            bf16_128: Cuda::kernel(&module, "hg_bf16_128")?,
            nv_256: Cuda::kernel(&module, "hg_nv_256")?,
            nv_128: Cuda::kernel(&module, "hg_nv_128")?,
            q8_records: if Q8_RECORDS {
                Some([
                    Cuda::kernel(&module, "hg_q8r_128")?,
                    Cuda::kernel(&module, "hg_q8r_256")?,
                ])
            } else {
                None
            },
            k_quants: if K_QUANTS {
                Some([
                    [
                        Cuda::kernel(&module, "hg_q6k_128")?,
                        Cuda::kernel(&module, "hg_q6k_256")?,
                    ],
                    [
                        Cuda::kernel(&module, "hg_q5k_128")?,
                        Cuda::kernel(&module, "hg_q5k_256")?,
                    ],
                    [
                        Cuda::kernel(&module, "hg_q4k_128")?,
                        Cuda::kernel(&module, "hg_q4k_256")?,
                    ],
                    [
                        Cuda::kernel(&module, "hg_iq4xs_128")?,
                        Cuda::kernel(&module, "hg_iq4xs_256")?,
                    ],
                ])
            } else {
                None
            },
            low_bit: None,
            grouped: [
                [
                    Cuda::kernel(&module, "hg_q8_g128")?,
                    Cuda::kernel(&module, "hg_q8_g256")?,
                ],
                [
                    Cuda::kernel(&module, "hg_bf16_g128")?,
                    Cuda::kernel(&module, "hg_bf16_g256")?,
                ],
                [
                    Cuda::kernel(&module, "hg_nv_g128")?,
                    Cuda::kernel(&module, "hg_nv_g256")?,
                ],
                [
                    Cuda::kernel(&module, "hg_iq2s_g128")?,
                    Cuda::kernel(&module, "hg_iq2s_g256")?,
                ],
                [
                    Cuda::kernel(&module, "hg_q2_g128")?,
                    Cuda::kernel(&module, "hg_q2_g256")?,
                ],
            ],
            to_half: Cuda::kernel(&rust, "hg_to_half")?,
            reduce: Cuda::kernel(&rust, "hg_splitk_reduce")?,
            q8_to_half_w: Cuda::kernel(&rust, "hg_q8_to_half_w")?,
            sms,
            library: None,
        })
    }

    /// Whether `LLMCUDA_LT_GEMM=1` asks for the library path.
    pub fn library_requested() -> bool {
        std::env::var("LLMCUDA_LT_GEMM").as_deref() == Ok("1")
    }

    /// Route Q8_0 contractions through cuBLASLt's fp16 GEMM over a resident
    /// fp16 copy of each weight, instead of `hg_q8_*` over the split int8.
    ///
    /// The operands are the same values: the copy is made by the conversion
    /// the GEMM stages with (`hg_dequant4`), the activations are the staged
    /// fp16, and the output is fp32 from an fp32 accumulation. What differs is
    /// the summation order, which is cuBLASLt's and may change with the token
    /// count, so a row is not promised bit-identical across batch widths.
    ///
    /// **It doubles the weight's footprint**: two bytes an element beside
    /// the 1.0625 of the split int8, which stays resident for the paths that
    /// read it. The copy is made on a weight's first contraction, so the
    /// first pass allocates; that is why this is opt-in and not a default.
    /// Copies are keyed by the int8 weight's device address and shared by
    /// every object given that weight, so the weights passed to
    /// [`Self::gemm`] must outlive every such object and not be replaced in
    /// place.
    ///
    /// `chunk` caps the tokens of one library call (zero for no cap).
    pub fn enable_library(
        &mut self,
        stream: &Arc<CudaStream>,
        chunk: usize,
    ) -> Result<(), HgemmError> {
        self.library = Some(std::sync::Mutex::new(Library::open(stream, chunk)?));
        Ok(())
    }

    /// Compile the entries that contract [`HalfWeight::LowBit`], where
    /// [`K_QUANTS`] is true. A module of its own, since most models have no
    /// weight of these formats and it takes seconds.
    pub fn enable_low_bit(&mut self, ctx: &Arc<CudaContext>) -> Result<(), HgemmError> {
        if !K_QUANTS {
            return Err(HgemmError::Unsupported(
                "low-bit hgemm is not contracted on this backend",
            ));
        }
        let source = crate::dev::source("hgemm_low_bit", LOW_BIT_SRC);
        let ptx = Cuda::compile(ctx, source, "hgemm_low_bit").map_err(HgemmError::Compile)?;
        let module = Cuda::load(ctx, &ptx)?;
        let pair = |f: &str| -> Result<[CudaFunction; 2], HgemmError> {
            Ok([
                Cuda::kernel(&module, &format!("hg_{f}_128"))?,
                Cuda::kernel(&module, &format!("hg_{f}_256"))?,
            ])
        };
        self.low_bit = Some([
            pair("iq2xxs")?,
            pair("iq2s")?,
            pair("iq3xxs")?,
            pair("iq3s")?,
            pair("q6k_field")?,
        ]);
        Ok(())
    }

    /// Bytes of fp16 weight copies this object reads so far. Copies are
    /// shared between objects given the same weight, so the sum over objects
    /// overstates what is resident.
    pub fn library_resident_bytes(&self) -> usize {
        self.library
            .as_ref()
            .map_or(0, |l| l.lock().expect("library lock").resident_bytes())
    }

    /// Round `n` fp32 values to fp16 bits.
    pub fn to_half(
        &self,
        stream: &Arc<CudaStream>,
        x: &CudaSlice<f32>,
        y: &mut CudaSlice<u16>,
        n: usize,
    ) -> Result<(), HgemmError> {
        need("to_half x", x.len(), n)?;
        need("to_half y", y.len(), n)?;
        if n == 0 {
            return Ok(());
        }
        let cfg = LaunchDims {
            grid_dim: ((n as u32).div_ceil(256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let n_i = n as i64;
        let mut b = Cuda::launch(stream, &self.to_half);
        b.arg(x).arg(&mut *y).arg(&n_i);
        // SAFETY: both buffers hold at least `n` elements (checked above) and
        // the grid masks every index past `n`.
        unsafe { b.launch(cfg) }?;
        Ok(())
    }

    /// The launch shape for `tokens x n_rows x k`, from wave arithmetic.
    ///
    /// A 256-row tile halves the activation traffic per weight but runs one
    /// block an SM; the 128-row tile runs two and hides more latency. Measured
    /// at the 27B's shapes (512 tokens, clocks warmed), the narrow tile wins
    /// up to about two and a half waves of the wide one — 10,240 rows at 2.2
    /// waves runs 0.98 ms narrow against 1.06 wide — and loses above it:
    /// 12,288 rows at 2.7 waves is 1.11 ms wide against 1.20 narrow.
    ///
    /// Then the split. A grid of `b` blocks over `slots` resident ones takes
    /// `ceil(b / slots)` rounds, so 160 blocks on 144 slots cost two rounds
    /// for 1.1 rounds of work; splitting the contraction `s` ways makes that
    /// `ceil(s * b / slots) / s` rounds of a full-K block, plus the partials'
    /// round trip, priced at 8% of a round per extra split. Only a grid under
    /// 1.25 waves is considered at all: above it the tail is cheaper than the
    /// model says and every split measured slower (10,240 rows: 0.98 ms whole,
    /// 1.02 / 1.11 / 1.15 split 2 / 3 / 4). Below it the 27B's FFN down
    /// projection goes 1.87 -> 1.61 ms and its 1,024-row k/v 0.20 -> 0.13.
    pub fn plan(&self, tokens: usize, n_rows: usize, k: usize) -> HgemmPlan {
        Self::plan_on(self.sms, tokens, n_rows, k)
    }

    /// Shader modules of the card these are for.
    pub fn shader_modules(&self) -> usize {
        self.sms
    }

    /// [`Self::plan`] for a card of `sms` shader modules.
    fn plan_on(sms: usize, tokens: usize, n_rows: usize, k: usize) -> HgemmPlan {
        let m_tiles = tokens.div_ceil(HGEMM_BM);
        let wide = 2 * n_rows.div_ceil(256) * m_tiles >= 5 * sms;
        let (blocks, slots) = if wide {
            (n_rows.div_ceil(256) * m_tiles, sms)
        } else {
            (n_rows.div_ceil(128) * m_tiles, 2 * sms)
        };
        let kblocks = k / HGEMM_BK;
        // Splits start on a scale8 boundary and the partials are stored in
        // pairs; anything else runs whole.
        if blocks == 0
            || 4 * blocks >= 5 * slots
            || !kblocks.is_multiple_of(8)
            || !n_rows.is_multiple_of(2)
        {
            return HgemmPlan { wide, splits: 1 };
        }
        let cost =
            |s: usize| (s * blocks).div_ceil(slots) as f64 / s as f64 + 0.08 * (s - 1) as f64;
        let splits = (1..=MAX_SPLITS)
            .map(|s| Self::effective_splits(kblocks, s))
            .min_by(|&a, &b| cost(a).total_cmp(&cost(b)).then(a.cmp(&b)))
            .unwrap_or(1);
        HgemmPlan { wide, splits }
    }

    /// The split count `s` requested becomes, once each split is rounded up
    /// to a whole number of 8-block scale groups.
    fn effective_splits(kblocks: usize, s: usize) -> usize {
        kblocks.div_ceil(Self::kps(kblocks, s))
    }

    /// K-blocks per split: a multiple of 8, at least 8.
    fn kps(kblocks: usize, splits: usize) -> usize {
        kblocks.div_ceil(splits).next_multiple_of(8).max(8)
    }

    /// The fp32 workspace, in elements, that [`Self::gemm`] needs to split
    /// any `tokens <= max_tokens` launch of this shape: allocate it once at
    /// construction and the forward pass never has to.
    pub fn workspace_elems(&self, max_tokens: usize, n_rows: usize, k: usize) -> usize {
        Self::workspace_elems_on(self.sms, max_tokens, n_rows, k)
    }

    /// [`Self::workspace_elems`] on a card of `sms` shader modules: for a
    /// memory plan made before there is a device.
    pub fn workspace_elems_on(sms: usize, max_tokens: usize, n_rows: usize, k: usize) -> usize {
        (1..=max_tokens.div_ceil(HGEMM_BM))
            .map(|m_tiles| {
                let t = (m_tiles * HGEMM_BM).min(max_tokens);
                let p = Self::plan_on(sms, t, n_rows, k);
                if p.splits > 1 {
                    p.splits * t * n_rows
                } else {
                    0
                }
            })
            .max()
            .unwrap_or(0)
    }

    /// `out[m][n] (+)= sum_k x[m][k] * half(w)[n][k]` for `m < tokens`,
    /// `n < n_rows`; `out` rows are `ldo` apart. With `accumulate` the result
    /// is added to what `out` holds (a residual), otherwise it overwrites it.
    ///
    /// Shaped by [`Self::plan`]. A split needs `workspace`; without one, or
    /// with one too short, the launch runs whole — slower, same arithmetic
    /// class, never wrong.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm(
        &self,
        stream: &Arc<CudaStream>,
        w: HalfWeight<'_>,
        x: &CudaSlice<u16>,
        out: &mut CudaSlice<f32>,
        workspace: Option<&mut CudaSlice<f32>>,
        tokens: usize,
        n_rows: usize,
        k: usize,
        ldo: usize,
        accumulate: bool,
    ) -> Result<(), HgemmError> {
        if let (Some(library), HalfWeight::Q8_0 { q, scales }) = (self.library.as_ref(), w)
            && !accumulate
            && ldo == n_rows
            && tokens > 0
            && n_rows > 0
        {
            need("gemm x", x.len(), tokens * k)?;
            need("gemm out", out.len(), tokens * n_rows)?;
            need("gemm q8_0 weights", q.len(), n_rows * k)?;
            need("gemm q8_0 scales", scales.len(), n_rows * k / 32)?;
            return library.lock().expect("library lock").gemm(
                &self.q8_to_half_w,
                stream,
                q,
                scales,
                x,
                out,
                tokens,
                n_rows,
                k,
            );
        }
        let mut plan = self.plan(tokens, n_rows, k);
        if matches!(w, HalfWeight::Q8Records { .. }) && plan.wide {
            // A tile of records is one run of memory whichever block reads
            // it, so the wide block's saving, half the activation traffic a
            // weight, is not what bounds it, and the narrow block's waves
            // hold half the operands: 0.51 ms against 0.68 for 8,608 rows
            // of 2,304 at 1,024 tokens on a Radeon RX 9070 (`hip_hgemm`).
            plan = HgemmPlan {
                wide: false,
                splits: 1,
            };
        }
        if workspace
            .as_ref()
            .is_none_or(|ws| ws.len() < plan.splits * tokens * n_rows)
        {
            plan.splits = 1;
        }
        self.gemm_with_plan(
            stream, w, x, out, workspace, tokens, n_rows, k, ldo, accumulate, plan,
        )
    }

    /// [`Self::gemm`] with the shape chosen by the caller. Each output's
    /// contraction is the same products in the same per-split order whatever
    /// the tile; a split changes where the fp32 sum is broken, which is why
    /// the differential test covers every plan rather than trusting one.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_with_plan(
        &self,
        stream: &Arc<CudaStream>,
        w: HalfWeight<'_>,
        x: &CudaSlice<u16>,
        out: &mut CudaSlice<f32>,
        workspace: Option<&mut CudaSlice<f32>>,
        tokens: usize,
        n_rows: usize,
        k: usize,
        ldo: usize,
        accumulate: bool,
        plan: HgemmPlan,
    ) -> Result<(), HgemmError> {
        if !k.is_multiple_of(HGEMM_BK) {
            return Err(HgemmError::RaggedContraction { k });
        }
        if ldo < n_rows || !ldo.is_multiple_of(2) {
            return Err(HgemmError::Stride { ldo, n: n_rows });
        }
        need("gemm x", x.len(), tokens * k)?;
        need(
            "gemm out",
            out.len(),
            tokens.saturating_sub(1) * ldo + n_rows,
        )?;
        match w {
            HalfWeight::Q8_0 { q, scales } => {
                need("gemm q8_0 weights", q.len(), n_rows * k)?;
                need("gemm q8_0 scales", scales.len(), n_rows * k / 32)?;
            }
            HalfWeight::Q8Records { q, scales } => {
                if self.q8_records.is_none() {
                    return Err(HgemmError::Unsupported(
                        "Q8_0 in records is not contracted on this backend",
                    ));
                }
                let padded = n_rows.next_multiple_of(Q8_RECORD_ROWS);
                need("gemm q8_0 records", q.len(), padded * k)?;
                need("gemm q8_0 record scales", scales.len(), padded * k / 32)?;
            }
            HalfWeight::Bf16 { bytes, .. } => {
                need("gemm bf16 weights", bytes.len(), n_rows * k * 2)?
            }
            HalfWeight::Nvfp4 { bytes, .. } => {
                if !k.is_multiple_of(64) {
                    return Err(HgemmError::RaggedContraction { k });
                }
                need("gemm nvfp4 weights", bytes.len(), n_rows * k / 64 * 36)?
            }
            HalfWeight::Iq2S { .. } | HalfWeight::Q2_0 { .. } => {
                return Err(HgemmError::Unsupported(
                    "IQ2_S and Q2_0 weights are contracted by the grouped and decode GEMMs only",
                ));
            }
            HalfWeight::Q6K { bytes } => {
                if self.k_quants.is_none() {
                    return Err(HgemmError::Unsupported(
                        "K-quant hgemm is not contracted on this backend",
                    ));
                }
                if !k.is_multiple_of(256) {
                    return Err(HgemmError::RaggedContraction { k });
                }
                need("gemm q6_k weights", bytes.len(), n_rows * (k / 256) * 210)?;
            }
            HalfWeight::Q5K { bytes } => {
                if self.k_quants.is_none() {
                    return Err(HgemmError::Unsupported(
                        "K-quant hgemm is not contracted on this backend",
                    ));
                }
                if !k.is_multiple_of(256) {
                    return Err(HgemmError::RaggedContraction { k });
                }
                need("gemm q5_k weights", bytes.len(), n_rows * (k / 256) * 176)?;
            }
            HalfWeight::Q4K { bytes } => {
                if self.k_quants.is_none() {
                    return Err(HgemmError::Unsupported(
                        "K-quant hgemm is not contracted on this backend",
                    ));
                }
                if !k.is_multiple_of(256) {
                    return Err(HgemmError::RaggedContraction { k });
                }
                need("gemm q4_k weights", bytes.len(), n_rows * (k / 256) * 144)?;
            }
            HalfWeight::LowBit {
                format,
                bytes,
                codebooks,
            } => {
                if self.low_bit.is_none() {
                    return Err(HgemmError::Unsupported(
                        "low-bit weights before enable_low_bit",
                    ));
                }
                if !k.is_multiple_of(256) {
                    return Err(HgemmError::RaggedContraction { k });
                }
                let block = format.block_bytes();
                need(
                    "gemm low-bit weights",
                    bytes.len(),
                    n_rows * (k / 256) * block,
                )?;
                need("gemm codebooks", codebooks.len(), CODEBOOK_WORDS)?;
            }
            HalfWeight::Iq4Xs { bytes } => {
                if self.k_quants.is_none() {
                    return Err(HgemmError::Unsupported(
                        "IQ4_XS hgemm is not contracted on this backend",
                    ));
                }
                if !k.is_multiple_of(256) {
                    return Err(HgemmError::RaggedContraction { k });
                }
                need(
                    "gemm iq4_xs weights",
                    bytes.len(),
                    n_rows * (k / 256) * IQ4_XS_BYTES,
                )?;
            }
        }
        if tokens == 0 || n_rows == 0 {
            return Ok(());
        }
        let kblocks = k / HGEMM_BK;
        let split = plan.splits > 1;
        if split && (!kblocks.is_multiple_of(8) || !n_rows.is_multiple_of(2)) {
            return Err(HgemmError::Stride { ldo, n: n_rows });
        }
        let kps = if split {
            Self::kps(kblocks, plan.splits)
        } else {
            kblocks
        };
        let splits = kblocks.div_ceil(kps);
        let mut workspace = if split {
            let ws = workspace.ok_or(HgemmError::Length {
                what: "gemm split-K workspace",
                need: splits * tokens * n_rows,
                got: 0,
            })?;
            need("gemm split-K workspace", ws.len(), splits * tokens * n_rows)?;
            Some(ws)
        } else {
            None
        };

        let m_tiles = tokens.div_ceil(HGEMM_BM);
        let bn = if plan.wide { 256 } else { 128 };
        let (func, exponent) = match (w, plan.wide) {
            (HalfWeight::Q8_0 { .. }, true) => (&self.q8_256, 0),
            (HalfWeight::Q8_0 { .. }, false) => (&self.q8_128, 0),
            (HalfWeight::Q8Records { .. }, wide) => match &self.q8_records {
                Some(entries) => (&entries[usize::from(wide)], 0),
                None => unreachable!("rejected above"),
            },
            (HalfWeight::Bf16 { exponent, .. }, true) => (&self.bf16_256, exponent),
            (HalfWeight::Bf16 { exponent, .. }, false) => (&self.bf16_128, exponent),
            (HalfWeight::Nvfp4 { .. }, true) => (&self.nv_256, 0),
            (HalfWeight::Nvfp4 { .. }, false) => (&self.nv_128, 0),
            (HalfWeight::Q6K { .. }, wide) => match &self.k_quants {
                Some(entries) => (&entries[0][usize::from(wide)], 0),
                None => unreachable!("rejected above"),
            },
            (HalfWeight::Q5K { .. }, wide) => match &self.k_quants {
                Some(entries) => (&entries[1][usize::from(wide)], 0),
                None => unreachable!("rejected above"),
            },
            (HalfWeight::Q4K { .. }, wide) => match &self.k_quants {
                Some(entries) => (&entries[2][usize::from(wide)], 0),
                None => unreachable!("rejected above"),
            },
            (HalfWeight::Iq4Xs { .. }, wide) => match &self.k_quants {
                Some(entries) => (&entries[3][usize::from(wide)], 0),
                None => unreachable!("rejected above"),
            },
            (HalfWeight::LowBit { format, .. }, wide) => match &self.low_bit {
                Some(entries) => (&entries[format as usize][usize::from(wide)], 0),
                None => unreachable!("rejected above"),
            },
            (HalfWeight::Iq2S { .. } | HalfWeight::Q2_0 { .. }, _) => {
                unreachable!("rejected above")
            }
        };
        let cfg = LaunchDims {
            grid_dim: (n_rows.div_ceil(bn) as u32, m_tiles as u32, splits as u32),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let (m_i, n_i, k_i, l_i, a_i, kps_i) = (
            tokens as i32,
            n_rows as i32,
            k as i32,
            ldo as i32,
            i32::from(accumulate),
            kps as i32,
        );
        let wscale = 2f32.powi(exponent);
        let alpha = match w {
            HalfWeight::Nvfp4 { scale, .. } => scale,
            HalfWeight::LowBit { format, .. } => format.unit(),
            _ => 2f32.powi(-exponent),
        };
        {
            let mut b = Cuda::launch(stream, func);
            match w {
                HalfWeight::Q8_0 { q, scales } | HalfWeight::Q8Records { q, scales } => {
                    b.arg(q).arg(scales)
                }
                HalfWeight::LowBit {
                    bytes, codebooks, ..
                } => b.arg(bytes).arg(codebooks),
                // The bf16 entry points never read `ws`; any device pointer
                // will do.
                HalfWeight::Bf16 { bytes, .. }
                | HalfWeight::Nvfp4 { bytes, .. }
                | HalfWeight::Iq2S { bytes, .. }
                | HalfWeight::Q2_0 { bytes, .. }
                | HalfWeight::Q6K { bytes }
                | HalfWeight::Q5K { bytes }
                | HalfWeight::Q4K { bytes }
                | HalfWeight::Iq4Xs { bytes } => b.arg(bytes).arg(x),
            };
            b.arg(x).arg(&mut *out);
            // Unsplit launches never touch `part`; any device pointer will do.
            match workspace.as_mut() {
                Some(ws) => b.arg(&mut **ws),
                None => b.arg(x),
            };
            b.arg(&m_i)
                .arg(&n_i)
                .arg(&k_i)
                .arg(&l_i)
                .arg(&a_i)
                .arg(&alpha)
                .arg(&wscale)
                .arg(&kps_i);
            // SAFETY: every buffer was length-checked against the launch shape
            // above — the workspace against `splits * tokens * n_rows` — the
            // kernel masks rows past `tokens` and columns past `n_rows`, and
            // `kps` whole k-blocks per split cover `k` exactly once.
            unsafe { b.launch(cfg) }?;
        }
        if let Some(ws) = workspace {
            let pairs = (tokens * n_rows / 2) as u32;
            let cfg = LaunchDims {
                grid_dim: (pairs.div_ceil(256), 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let s_i = splits as i32;
            let mut b = Cuda::launch(stream, &self.reduce);
            b.arg(&*ws)
                .arg(&mut *out)
                .arg(&m_i)
                .arg(&n_i)
                .arg(&l_i)
                .arg(&s_i)
                .arg(&a_i);
            // SAFETY: `ws` holds `splits * tokens * n_rows` partials, `n_rows`
            // is even so every pair is in one row, and `out` holds `tokens`
            // rows of stride `ldo >= n_rows`; the grid stops at the last pair.
            unsafe { b.launch(cfg) }?;
        }
        Ok(())
    }
}
