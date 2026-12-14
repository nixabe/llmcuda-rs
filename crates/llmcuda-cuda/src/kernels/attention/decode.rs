//! [`AttentionKernels`] decode attention, single row and batched.

use super::*;

impl AttentionKernels {
    /// The two-pass decode path: slice the key window, then merge the slices.
    ///
    /// Split by [`Self::forward`] rather than inlined there because the two
    /// passes need a launch each and share none of the single-launch shapes'
    /// grid arithmetic. Buffer lengths were checked by the caller.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn decode(
        &self,
        stream: &Arc<CudaStream>,
        dec: &mut AttnDecodeScratch,
        q: &CudaSlice<f32>,
        k: &CudaSlice<u16>,
        v: &CudaSlice<u16>,
        out: &mut CudaSlice<f32>,
        key_depth: usize,
        positions: &CudaSlice<i32>,
        compensated: bool,
    ) -> Result<(), AttentionError> {
        let partials = DECODE_SPLITS * self.q_heads;
        Self::expect_len(
            "decode partial sums",
            dec.acc.len(),
            partials * self.head_dim,
        )?;
        Self::expect_len("decode partial maxima", dec.m.len(), partials)?;
        Self::expect_len("decode partial normalizers", dec.l.len(), partials)?;

        let q_heads = self.q_heads as i32;
        let kv_heads = self.kv_heads as i32;
        let head_dim = self.head_dim as i32;
        let scale = self.scale();

        // One warp per split when the geometry allows it: it reads K and V
        // once each instead of staging them for a KV group to share, which at
        // a 128K window is the difference between 27% and most of the card's
        // bandwidth. See the kernel comment. The tensor-core kernel, when
        // active, uses the smaller split count its longer tensor-core blocks
        // prefer; the scalar warp path uses more, shorter slices at shallow
        // depth. Both counts are fixed launch geometry and remain capturable.
        let warp_split = self.decode_warp_is_available();
        let mma = if compensated {
            self.k2_decode_mma_wpo(key_depth)
        } else {
            self.active_decode_mma(key_depth)
        };
        let decode_splits = if mma.is_some() && compensated {
            self.k2_mma_decode_splits
        } else if mma.is_some() {
            self.mma_decode_splits
        } else if compensated {
            K2_WARP_DECODE_SPLITS
        } else {
            WARP_DECODE_SPLITS
        };
        let decode_splits_i32 = decode_splits as i32;
        // Blocks may undershoot the logical split count only on the MMA
        // path, whose kernel grid-strides over splits; the scalar kernels
        // still assume one block per split. The setup-time env switch wins
        // over the per-capture runtime setter, so a whole-process A/B stays
        // a whole-process A/B.
        let grid_blocks = if mma.is_some() {
            let runtime = self
                .decode_mma_blocks
                .load(std::sync::atomic::Ordering::Relaxed);
            let chosen = if self.mma_decode_blocks >= 1 {
                self.mma_decode_blocks
            } else if runtime >= 1 {
                runtime
            } else {
                decode_splits
            };
            chosen.min(decode_splits)
        } else {
            decode_splits
        };
        let split_cfg = LaunchDims {
            grid_dim: (grid_blocks as u32, self.kv_heads as u32, 1),
            block_dim: (
                if let Some(wpo) = mma {
                    (wpo * 32) as u32
                } else if warp_split {
                    32
                } else {
                    (self.gqa_ratio() * 32) as u32
                },
                1,
                1,
            ),
            shared_mem_bytes: if let Some(wpo) = mma {
                Self::dmma_shared_bytes(self.head_dim, wpo) as u32
            } else if warp_split {
                0
            } else {
                self.shared_bytes_decode() as u32
            },
        };
        let f = if let Some(wpo) = mma {
            if compensated && self.head_dim == 128 && wpo == 4 {
                &self.decode_mma_k2_128_wpo4
            } else if compensated && self.head_dim == 128 {
                &self.decode_mma_k2_128_wpo2
            } else if compensated && wpo == 4 {
                &self.decode_mma_k2_wpo4
            } else if compensated {
                &self.decode_mma_k2_wpo2
            } else if wpo == 4 {
                &self.decode_mma_wpo4
            } else {
                &self.decode_mma_wpo2
            }
        } else if warp_split && compensated && self.head_dim == 128 && self.gqa_ratio() == 4 {
            &self.decode_warp_k2_128
        } else if self.kv.is_quantized() {
            return Err(AttentionError::UnsupportedKvFormat {
                kv: self.kv,
                what: "q8_0 decode needs the K2 warp or tensor-core split kernels",
            });
        } else if warp_split {
            &self.decode_warp
        } else {
            &self.decode_split
        };
        let mut builder = Cuda::launch(stream, f);
        builder
            .arg(q)
            .arg(k)
            .arg(v)
            .arg(&mut dec.acc)
            .arg(&mut dec.m)
            .arg(&mut dec.l)
            .arg(&q_heads)
            .arg(&kv_heads)
            .arg(&head_dim)
            .arg(positions)
            .arg(&scale)
            .arg(&decode_splits_i32);
        // SAFETY: the grid is (DECODE_SPLITS, kv_heads) with one warp per query
        // head under that KV head, so `h` stays below `q_heads` and every
        // partial index below `DECODE_SPLITS * q_heads`, which the three
        // `expect_len` calls above sized. The deepest key read is
        // `positions[0]`, which the caller checked against `max_keys`. Shared
        // covers the staged tiles and the per-warp scores, and
        // `decode_split_is_available` established it fits in 48 KiB and that
        // the block is at most 1024 threads.
        unsafe { builder.launch(split_cfg) }?;

        let combine_cfg = LaunchDims {
            grid_dim: (self.q_heads as u32, 1, 1),
            block_dim: (self.head_dim as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut builder = Cuda::launch(stream, &self.decode_combine);
        builder
            .arg(&dec.acc)
            .arg(&dec.m)
            .arg(&dec.l)
            .arg(out)
            .arg(&q_heads)
            .arg(&head_dim)
            .arg(&decode_splits_i32);
        // SAFETY: one block per query head, one thread per head dimension, so
        // the read of `part_acc` stays inside the buffer sized above and the
        // write covers `out` exactly once — `out` is `q_heads * head_dim` at
        // `n_query == 1`, which the caller checked.
        unsafe { builder.launch(combine_cfg) }?;
        Ok(())
    }

    /// The key slices the scalar warp decode read splits a row's window
    /// into, when that is the read [`Self::forward`] makes of one row over
    /// `depth` keys: this geometry and a binary16 cache, and no tensor-core
    /// decode at that depth. What a caller that writes the same partials
    /// itself must match.
    pub fn warp_decode_splits(&self, depth: usize) -> Option<usize> {
        (self.decode_split_is_available()
            && self.decode_warp_is_available()
            && !self.kv.is_quantized()
            && self.active_decode_mma(depth).is_none())
        .then_some(WARP_DECODE_SPLITS)
    }

    /// Merge the per-split partials of `sequences` one-row reads into `out`
    /// (`[sequences][q_heads][head_dim]`), a sequence a plane of the grid:
    /// [`Self::decode`]'s merge for each, in one launch. `dec` holds
    /// `[sequences][splits][q_heads]` partials.
    pub fn decode_combine_batch(
        &self,
        stream: &Arc<CudaStream>,
        dec: &AttnDecodeScratch,
        out: &mut CudaSlice<f32>,
        sequences: usize,
        splits: usize,
    ) -> Result<(), AttentionError> {
        let partials = sequences * splits * self.q_heads;
        Self::expect_at_least(
            "batch merge partial sums",
            dec.acc.len(),
            partials * self.head_dim,
        )?;
        Self::expect_at_least("batch merge partial maxima", dec.m.len(), partials)?;
        Self::expect_at_least("batch merge partial normalizers", dec.l.len(), partials)?;
        Self::expect_at_least(
            "batch merge output",
            out.len(),
            sequences * self.q_heads * self.head_dim,
        )?;
        if sequences == 0 {
            return Ok(());
        }
        let (qh, hd, splits) = (self.q_heads as i32, self.head_dim as i32, splits as i32);
        let mut b = Cuda::launch(stream, &self.decode_combine_k2_batch);
        b.arg(&dec.acc)
            .arg(&dec.m)
            .arg(&dec.l)
            .arg(out)
            .arg(&qh)
            .arg(&hd)
            .arg(&splits);
        // SAFETY: one block a sequence and head, a thread a dimension,
        // inside the partials and the output checked above.
        unsafe {
            b.launch(LaunchDims {
                grid_dim: (self.q_heads as u32, sequences as u32, 1),
                block_dim: (self.head_dim as u32, 1, 1),
                shared_mem_bytes: 0,
            })
        }?;
        Ok(())
    }

    /// The cache formats this kernel set reads and writes.
    pub fn kv_formats(&self) -> KvFormats {
        self.kv
    }

    /// K2's compensated 128-dimensional tensor-core decode selection.
    /// Small windows keep the scalar path; explicit benchmark overrides apply.
    pub fn k2_decode_mma_wpo(&self, depth: usize) -> Option<usize> {
        let lever = self.decode_mma.load(std::sync::atomic::Ordering::Relaxed);
        if lever == 0 && self.head_dim == 128 {
            return (depth >= 512 && self.decode_mma_is_available(2)).then_some(2);
        }
        self.active_decode_mma(depth)
    }

    /// Whether a K2 call can batch the ordinary warp split path.
    pub fn k2_batch_uses_warp(&self, depth: usize) -> bool {
        depth > 32 && self.decode_warp_is_available() && self.k2_decode_mma_wpo(depth).is_none()
    }

    /// Decode independent K2 caches in one grid, retaining the scalar split order.
    ///
    /// # Safety
    /// The first `n` pointer slots must reference live positions and distinct
    /// caches, each containing keys through its position, as checked by the engine.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn decode_batch_k2_raw(
        &self,
        stream: &Arc<CudaStream>,
        dec: &mut AttnDecodeScratch,
        q: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        positions: &[u64],
        k_caches: &[u64],
        v_caches: &[u64],
    ) -> Result<(), AttentionError> {
        // SAFETY: forwarded unchanged from this method's caller contract.
        unsafe {
            self.launch_batch_k2_raw(stream, dec, q, out, positions, k_caches, v_caches, None)
        }
    }

    /// Compensated tensor-core decode for independent 128-dimensional caches.
    ///
    /// # Safety
    /// The pointer-slot contract is identical to `decode_batch_k2_raw`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn decode_batch_k2_mma_raw(
        &self,
        stream: &Arc<CudaStream>,
        dec: &mut AttnDecodeScratch,
        q: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        positions: &[u64],
        k_caches: &[u64],
        v_caches: &[u64],
        wpo: usize,
    ) -> Result<(), AttentionError> {
        if self.head_dim != 128 || ![2, 4].contains(&wpo) || !self.decode_mma_is_available(wpo) {
            return Err(AttentionError::BufferShape {
                what: "K2 batch MMA geometry",
                expected: 128,
                actual: self.head_dim,
            });
        }
        // SAFETY: forwarded unchanged from this method's caller contract.
        unsafe {
            self.launch_batch_k2_raw(
                stream,
                dec,
                q,
                out,
                positions,
                k_caches,
                v_caches,
                Some(wpo),
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn launch_batch_k2_raw(
        &self,
        stream: &Arc<CudaStream>,
        dec: &mut AttnDecodeScratch,
        q: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        positions: &[u64],
        k_caches: &[u64],
        v_caches: &[u64],
        mma: Option<usize>,
    ) -> Result<(), AttentionError> {
        let n = positions.len();
        if n == 0 || n > STEP_SLOTS || !self.decode_warp_is_available() {
            return Err(AttentionError::BufferShape {
                what: "K2 batch warp geometry",
                expected: STEP_SLOTS,
                actual: n,
            });
        }
        Self::expect_len("K2 batch K slots", k_caches.len(), n)?;
        Self::expect_len("K2 batch V slots", v_caches.len(), n)?;
        Self::expect_len(
            "K2 batch queries",
            q.len(),
            n * self.q_heads * self.head_dim,
        )?;
        Self::expect_len("K2 batch output", out.len(), q.len())?;
        let split_count = if mma.is_some() {
            self.k2_mma_decode_splits
        } else {
            K2_WARP_DECODE_SPLITS
        };
        let partials = n * split_count * self.q_heads;
        Self::expect_at_least("K2 batch partials", dec.acc.len(), partials * self.head_dim)?;
        Self::expect_at_least("K2 batch maxima", dec.m.len(), partials)?;
        Self::expect_at_least("K2 batch normalizers", dec.l.len(), partials)?;
        let fill = |src: &[u64]| {
            let mut slots = [src[0]; STEP_SLOTS];
            slots[..n].copy_from_slice(src);
            slots
        };
        let (p, k, v) = (fill(positions), fill(k_caches), fill(v_caches));
        let (qh, kh, hd, splits) = (
            self.q_heads as i32,
            self.kv_heads as i32,
            self.head_dim as i32,
            split_count as i32,
        );
        let scale = self.scale();
        let kernel = match mma {
            Some(4) => &self.decode_mma_k2_batch_wpo4,
            Some(_) => &self.decode_mma_k2_batch_wpo2,
            None if self.head_dim == 128 && self.gqa_ratio() == 4 => &self.decode_warp_k2_128_batch,
            None => &self.decode_warp_k2_batch,
        };
        let mut b = Cuda::launch(stream, kernel);
        b.arg(q);
        if mma.is_some() {
            b.arg(&k[0]).arg(&v[0]);
        }
        b.arg(&mut dec.acc)
            .arg(&mut dec.m)
            .arg(&mut dec.l)
            .arg(&qh)
            .arg(&kh)
            .arg(&hd);
        if mma.is_some() {
            b.arg(&p[0]);
        }
        b.arg(&scale).arg(&splits);
        for slot in p.iter().chain(&k).chain(&v) {
            b.arg(slot);
        }
        // SAFETY: fixed grids bound sequence slots and checked partial buffers;
        // the caller guarantees each cache's valid window and position pointer.
        unsafe {
            b.launch(LaunchDims {
                grid_dim: (split_count as u32, self.kv_heads as u32, n as u32),
                block_dim: (mma.unwrap_or(1) as u32 * 32, 1, 1),
                shared_mem_bytes: mma
                    .map_or(0, |wpo| Self::dmma_shared_bytes(self.head_dim, wpo) as u32),
            })
        }?;
        let mut b = Cuda::launch(stream, &self.decode_combine_k2_batch);
        b.arg(&dec.acc)
            .arg(&dec.m)
            .arg(&dec.l)
            .arg(out)
            .arg(&qh)
            .arg(&hd)
            .arg(&splits);
        // SAFETY: one block per sequence/head, matching the validated output.
        unsafe {
            b.launch(LaunchDims {
                grid_dim: (self.q_heads as u32, n as u32, 1),
                block_dim: (self.head_dim as u32, 1, 1),
                shared_mem_bytes: 0,
            })
        }?;
        Ok(())
    }
}
