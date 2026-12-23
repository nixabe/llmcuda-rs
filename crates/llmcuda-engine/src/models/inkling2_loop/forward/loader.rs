//! One tensor at a time out of the file, in the layout its products read.

use std::sync::Arc;

use llmcuda_backend::Backend;
use llmcuda_gguf::{GgmlType, GgufFile};

use super::super::device::kernels::hgemm::{
    IQ2S_BLOCK_BYTES, Q2_0_BLOCK_BYTES, Q8_RECORDS, bf16_half_exponent, iq2s_tile_major,
    nv4_tile_major, nv4_tiles_fit, q2_0_tile_major, q8_records,
};
use super::super::device::kernels::q8_repack::Q8Repack;
use super::super::device::{Buffer, Device, Stream};
use super::error::{Res, bad};
use super::memory::Buf;
use super::weights::{Dense, ExpertStack, Experts, Matrix, split_q8_0};

pub(super) struct Loader<'a> {
    pub(super) stream: &'a Arc<Stream>,
    pub(super) file: &'a GgufFile,
    pub(super) mma: Q8Repack,
    pub(super) bytes: usize,
    /// Host staging for a repacked expert stack, reused across tensors.
    pub(super) repack: Vec<u8>,
    /// The IQ2_S codebook, uploaded with the first stack that needs it.
    pub(super) iq2s_grid: Option<Arc<Buffer<u64>>>,
}

impl<'a> Loader<'a> {
    pub(super) fn info(&self, name: &str) -> Res<(GgmlType, &'a [u8], usize)> {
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
    pub(super) fn host_floats(&self, name: &str, elements: usize) -> Res<Vec<f32>> {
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
    pub(super) fn floats(&mut self, name: &str, elements: usize) -> Res<Buffer<f32>> {
        let values = self.host_floats(name, elements)?;
        self.bytes += values.len() * 4;
        Ok(Device::upload(self.stream, &values)?)
    }

    pub(super) fn optional_floats(
        &mut self,
        name: &str,
        elements: usize,
    ) -> Res<Option<Buffer<f32>>> {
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
                let src = Device::upload(self.stream, &bytes[..elements / 32 * 34])?;
                let mut q = Device::alloc_zeros::<i8>(self.stream, elements)?;
                let mut scales = Device::alloc_zeros::<u16>(self.stream, elements / 32)?;
                self.mma
                    .repack_q8_0_half(self.stream, &src, &mut q, &mut scales, elements)?;
                Device::synchronize(self.stream)?;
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
                    bytes: Device::upload(self.stream, bytes)?,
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
                    bytes: Device::upload(self.stream, &out)?,
                })
            }
            other => Err(bad(format!(
                "{name}: {} has no tensor-core path here",
                other.name()
            ))),
        }
    }

    /// A projection `[rows][k]`; `rows` may be a prefix of the stored rows.
    pub(super) fn matrix(&mut self, name: &str, rows: usize, k: usize) -> Res<Matrix> {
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
    pub(super) fn dense_matrix(&mut self, name: &str, rows: usize, k: usize) -> Res<Matrix> {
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
                q: Buf::Own(Device::upload(self.stream, &q)?),
                scales: Buf::Own(Device::upload(self.stream, &scales)?),
                records: true,
            },
            rows,
            k,
        })
    }

    /// One layer's experts for one projection. NVFP4 is repacked for the
    /// decode GEMM, whose lanes pair row `g` with row `g + partner`; the
    /// prefill GEMM reads the same bytes through the same map.
    pub(super) fn experts(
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
            let bytes = Device::upload(self.stream, &self.repack)?;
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
                            let grid = Arc::new(Device::upload(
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
