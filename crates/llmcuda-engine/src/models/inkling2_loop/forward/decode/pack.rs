//! A layer's projections as the decode products read them.

use std::sync::Arc;

use llmcuda_backend::Backend;
use llmcuda_gguf::GgmlType;
use llmcuda_model::ModelConfig;

use super::super::device::kernels::hgemm::{
    HalfWeight, Q8_RECORD_ROWS, Q8_RECORDS, bf16_half_exponent, q8_records,
};
use super::super::device::kernels::inkling::{ControlWeights, DG_BLOCK_ROWS, ProjOffsets};
use super::super::device::viewslice::subslice;
use super::super::device::{Buffer, Device, Stream};
use super::super::{Dense, Loader, Res, bad};

/// The split-Q8_0 projections of one layer, stacked: `[rows][n]`, in
/// records where the backend contracts them, each projection then starting
/// a tile.
pub(super) struct PackQ8 {
    pub(super) q: Buffer<i8>,
    pub(super) scales: Buffer<u16>,
    pub(super) records: bool,
    pub(super) rows: usize,
    pub(super) b1: usize,
    pub(super) b2: usize,
}

/// The bf16 projections of one layer, stacked.
pub(super) struct PackBf16 {
    pub(super) bytes: Buffer<u8>,
    pub(super) exponent: i32,
    pub(super) rows: usize,
    pub(super) b1: usize,
    pub(super) b2: usize,
}

/// A loop controller's weights as fp32: down, gain, forget.
pub(super) type ControlF32 = [Buffer<f32>; 3];

/// One layer's attention projections packed for the decode GEMM, and the
/// small tensors the fused kernels read in one piece.
///
/// A pack stacks the projections that share a format, grouped by the input
/// they read (the query's, the key's, the value's), each group padded to
/// whole GEMM blocks so one launch contracts all of them. Both packs write
/// one output row, the Q8_0 pack's rows first.
pub(crate) struct DecodeLayer {
    pub(super) q8: Option<PackQ8>,
    pub(super) bf16: Option<PackBf16>,
    /// Per projection, in the order of the `PACK_*` indices: whether it is
    /// in the bf16 pack, and its first row there.
    placed: Vec<(bool, usize)>,
    pub(super) offsets: ProjOffsets,
    /// `[1 or 3][n]`.
    pub(super) norms: Buffer<f32>,
    /// The Q, K and V controllers, each tensor the three concatenated.
    pub(super) ctrl_qkv: Option<ControlF32>,
    pub(super) ctrl_ffn: Option<ControlF32>,
}

/// A projection's index in a pack: the field order of `ProjOffsets`.
pub(crate) const PACK_Q: usize = 0;

pub(crate) const PACK_REL: usize = 1;

pub(crate) const PACK_SINK: usize = 2;

pub(crate) const PACK_GATE: usize = 3;

pub(crate) const PACK_K: usize = 4;

pub(crate) const PACK_V: usize = 5;

pub(crate) const PACK_K_TAPS: usize = 6;

pub(crate) const PACK_V_TAPS: usize = 7;

impl DecodeLayer {
    /// Projection `index`'s `rows` rows of the Q8_0 pack as a matrix of
    /// their own — views, valid while this pack lives — or `None` when the
    /// projection is not in that pack.
    pub(crate) fn q8_rows(
        &self,
        stream: &Arc<Stream>,
        index: usize,
        rows: usize,
        n: usize,
    ) -> Option<Dense> {
        let (is_bf16, row) = *self.placed.get(index)?;
        let pack = self.q8.as_ref().filter(|_| !is_bf16)?;
        // In records a projection is whole tiles: it starts one (`load`
        // places it so), and its last is padded with rows of zeros that are
        // the pack's own.
        let rows = if pack.records {
            rows.next_multiple_of(Q8_RECORD_ROWS)
        } else {
            rows
        };
        if row + rows > pack.rows || (pack.records && !row.is_multiple_of(Q8_RECORD_ROWS)) {
            return None;
        }
        // SAFETY: the rows are inside the pack (checked above, and a pack
        // holds `rows * n` codes and a scale per 32, a tile of records the
        // bytes its sixteen rows would hold row-major), and the layer that
        // holds the result holds the pack.
        Some(unsafe {
            Dense::Q8 {
                q: super::super::Buf::View(subslice(stream, &pack.q, row * n, rows * n)),
                scales: super::super::Buf::View(subslice(
                    stream,
                    &pack.scales,
                    row * n / 32,
                    rows * n / 32,
                )),
                records: pack.records,
            }
        })
    }

    pub(crate) fn load(l: &mut Loader<'_>, layer: u32, config: &ModelConfig) -> Res<Self> {
        let k = config
            .get::<llmcuda_model::InklingConfig>()
            .copied()
            .expect("an inkling2_loop configuration");
        let n = config.hidden_size as usize;
        let (heads, kv_heads, dim) = (
            config.attention.q_heads as usize,
            config.attention.kv_heads as usize,
            config.attention.head_dim as usize,
        );
        let sliding = k.is_sliding(layer);
        let taps = kv_heads * k.conv_taps as usize;
        let name = |s: &str| format!("blk.{layer}.{s}");
        // (tensor, rows, input group); the field order of `ProjOffsets`.
        let mut wanted = vec![
            ("attn_q.weight", heads * dim, 0),
            ("attn_rel.weight", heads * k.relative_length as usize, 0),
            ("attn_sink_proj.weight", heads, 0),
            ("attn_gate.weight", heads * dim, 0),
            ("attn_k.weight", kv_heads * dim, 1),
            ("attn_v.weight", kv_heads * dim, 2),
        ];
        if !sliding {
            wanted.push(("attn_k_conv_proj.weight", taps, 1));
            wanted.push(("attn_v_conv_proj.weight", taps, 2));
        }

        let (mut q8_q, mut q8_s, mut bf) = (Vec::<i8>::new(), Vec::<u16>::new(), Vec::<u8>::new());
        let records = Q8_RECORDS && n.is_multiple_of(32);
        let mut q8_bounds = [0usize; 3];
        let mut bf_bounds = [0usize; 3];
        // (pack is bf16, row within the pack) per wanted tensor.
        let mut placed = vec![(false, 0usize); wanted.len()];
        for group in 0..3 {
            for (index, (tensor, rows, g)) in wanted.iter().enumerate() {
                if *g != group {
                    continue;
                }
                let (ty, bytes, elements) = l.info(&name(tensor))?;
                if elements != rows * n {
                    return Err(bad(format!("{}: unexpected shape", name(tensor))));
                }
                match ty {
                    GgmlType::Q8_0 => {
                        if records {
                            // Each projection from a tile's first row, so
                            // that its rows are a matrix in records of its
                            // own for the prefill GEMM.
                            let rows = (q8_q.len() / n).next_multiple_of(Q8_RECORD_ROWS);
                            q8_q.resize(rows * n, 0);
                            q8_s.resize(rows * n / 32, 0);
                        }
                        placed[index] = (false, q8_q.len() / n);
                        for block in bytes.as_chunks::<34>().0 {
                            q8_s.push(u16::from_le_bytes([block[0], block[1]]));
                            q8_q.extend(block[2..].iter().map(|b| *b as i8));
                        }
                    }
                    GgmlType::Bf16 => {
                        placed[index] = (true, bf.len() / (2 * n));
                        bf.extend_from_slice(bytes);
                    }
                    GgmlType::F32 => {
                        placed[index] = (true, bf.len() / (2 * n));
                        for c in bytes.as_chunks::<4>().0 {
                            let b = u32::from_le_bytes(*c);
                            let rounded = (b.wrapping_add(0x7FFF + ((b >> 16) & 1)) >> 16) as u16;
                            bf.extend_from_slice(&rounded.to_le_bytes());
                        }
                    }
                    other => {
                        return Err(bad(format!(
                            "{}: {} has no decode projection",
                            name(tensor),
                            other.name()
                        )));
                    }
                }
            }
            // Whole GEMM blocks per input group, so a block reads one plane.
            let q8_rows = (q8_q.len() / n).next_multiple_of(DG_BLOCK_ROWS);
            q8_q.resize(q8_rows * n, 0);
            q8_s.resize(q8_rows * n / 32, 0);
            q8_bounds[group] = q8_rows;
            let bf_rows = (bf.len() / (2 * n)).next_multiple_of(DG_BLOCK_ROWS);
            bf.resize(bf_rows * n * 2, 0);
            bf_bounds[group] = bf_rows;
        }
        let (q8_rows, bf_rows) = (q8_bounds[2], bf_bounds[2]);
        let at = |index: usize| {
            let (is_bf, row) = placed[index];
            (if is_bf { q8_rows + row } else { row }) as i32
        };
        let offsets = ProjOffsets {
            ldo: (q8_rows + bf_rows) as i32,
            q: at(0),
            rel: at(1),
            sink: at(2),
            gate: at(3),
            k: at(4),
            v: at(5),
            k_taps: if sliding { -1 } else { at(6) },
            v_taps: if sliding { -1 } else { at(7) },
        };
        l.bytes += q8_q.len() + q8_s.len() * 2 + bf.len();
        let q8 = if q8_rows > 0 {
            if records {
                (q8_q, q8_s) = q8_records(&q8_q, &q8_s, q8_rows, n);
            }
            Some(PackQ8 {
                q: Device::upload(l.stream, &q8_q)?,
                scales: Device::upload(l.stream, &q8_s)?,
                records,
                rows: q8_rows,
                b1: q8_bounds[0],
                b2: q8_bounds[1],
            })
        } else {
            None
        };
        let bf16 = if bf_rows > 0 {
            Some(PackBf16 {
                exponent: bf16_half_exponent(&bf),
                bytes: Device::upload(l.stream, &bf)?,
                rows: bf_rows,
                b1: bf_bounds[0],
                b2: bf_bounds[1],
            })
        } else {
            None
        };

        let norm_names: &[&str] = if sliding {
            &["attn_norm.weight"]
        } else {
            &[
                "attn_q_inp_norm.weight",
                "attn_k_inp_norm.weight",
                "attn_v_inp_norm.weight",
            ]
        };
        let mut norms = Vec::with_capacity(norm_names.len() * n);
        for tensor in norm_names {
            norms.extend(l.host_floats(&name(tensor), n)?);
        }

        let rank = k.gate_rank as usize;
        let mut control = |which: &[&str]| -> Res<ControlF32> {
            let mut parts = [Vec::new(), Vec::new(), Vec::new()];
            for w in which {
                for (part, (suffix, len)) in parts.iter_mut().zip([
                    ("down", rank * 2 * n),
                    ("gain", n * rank),
                    ("forget", n * rank),
                ]) {
                    part.extend(
                        l.host_floats(&name(&format!("loop_{w}_ctrl_{suffix}.weight")), len)?,
                    );
                }
            }
            l.bytes += parts.iter().map(|p| p.len() * 4).sum::<usize>();
            Ok([
                Device::upload(l.stream, &parts[0])?,
                Device::upload(l.stream, &parts[1])?,
                Device::upload(l.stream, &parts[2])?,
            ])
        };
        let looped = (k.loop_start..k.loop_end).contains(&layer);
        let ctrl_qkv = looped.then(|| control(&["q", "k", "v"])).transpose()?;
        let ctrl_ffn = looped.then(|| control(&["ffn"])).transpose()?;
        l.bytes += norms.len() * 4;
        Ok(Self {
            q8,
            bf16,
            placed,
            offsets,
            norms: Device::upload(l.stream, &norms)?,
            ctrl_qkv,
            ctrl_ffn,
        })
    }
}

pub(super) fn control(c: &ControlF32, rank: usize) -> ControlWeights<'_> {
    ControlWeights {
        down: &c[0],
        gain: &c[1],
        forget: &c[2],
        rank,
    }
}

pub(super) fn stack_of(e: &super::super::Experts) -> (HalfWeight<'_>, Option<&Buffer<f32>>) {
    e.half()
}

pub(super) fn dense_half(d: &Dense) -> HalfWeight<'_> {
    d.half()
}
