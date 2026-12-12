//! [`AttentionKernels`] KV cache appends and row positions.

use super::*;

impl AttentionKernels {
    /// Materialize `n` consecutive absolute positions from a base.
    ///
    /// The attention kernels each read one `positions[0]`, so a caller that
    /// wants to run query rows one at a time — which is what the flash-decode
    /// split shape needs, and what a speculative verify pass wants instead of
    /// a two-block prefill launch — has to hand each row its own device
    /// scalar. This writes them once for the whole pass; the caller then
    /// slices `out` a row at a time.
    pub fn row_positions(
        &self,
        stream: &Arc<CudaStream>,
        base: &CudaSlice<i32>,
        out: &mut CudaSlice<i32>,
        n: usize,
    ) -> Result<(), AttentionError> {
        Self::expect_len("row position base", base.len(), 1)?;
        Self::expect_at_least("row positions", out.len(), n)?;
        if n == 0 {
            return Ok(());
        }
        let cfg = LaunchDims {
            grid_dim: ((n as u32).div_ceil(APPEND_THREADS), 1, 1),
            block_dim: (APPEND_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let n_i = n as i32;
        let mut builder = Cuda::launch(stream, &self.row_positions);
        builder.arg(base).arg(&mut *out).arg(&n_i);
        // SAFETY: one thread per element over a grid that covers `n` and
        // returns above it; `base` holds one int and `out` at least `n`,
        // both checked above.
        unsafe { builder.launch(cfg) }?;
        Ok(())
    }

    /// Write this batch's keys and values into the cache at `positions[0]`.
    ///
    /// `key` and `value` are `[n_tokens][kv_heads][head_dim]`; the caches are
    /// the same layout over `max_keys` positions. A kernel rather than two
    /// device-to-device copies into host-computed slices — see the kernel's
    /// own comment for why the destination is addressed on the device.
    #[allow(clippy::too_many_arguments)]
    pub fn append_kv(
        &self,
        stream: &Arc<CudaStream>,
        key: &CudaSlice<f32>,
        value: &CudaSlice<f32>,
        k_cache: &mut CudaSlice<u16>,
        v_cache: &mut CudaSlice<u16>,
        n_tokens: usize,
        max_keys: usize,
        positions: &CudaSlice<i32>,
    ) -> Result<(), AttentionError> {
        Self::expect_len("append position", positions.len(), 1)?;
        let row = self.kv_heads * self.head_dim;
        let span = n_tokens * row;
        Self::expect_len("append key", key.len(), span)?;
        Self::expect_len("append value", value.len(), span)?;
        Self::expect_at_least(
            "append key cache",
            k_cache.len(),
            max_keys * self.kv.k.row_words(row),
        )?;
        Self::expect_at_least(
            "append value cache",
            v_cache.len(),
            max_keys * self.kv.v.row_words(row),
        )?;

        let cfg = LaunchDims {
            grid_dim: ((2 * span).div_ceil(APPEND_THREADS as usize) as u32, 1, 1),
            block_dim: (APPEND_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let span_i = span as i32;
        let row_i = row as i32;
        let (kq8, vq8) = (
            i32::from(self.kv.k == KvFormat::Q8_0),
            i32::from(self.kv.v == KvFormat::Q8_0),
        );
        let mut builder = Cuda::launch(
            stream,
            if self.kv.is_quantized() {
                &self.append_kv8
            } else {
                &self.append
            },
        );
        builder
            .arg(key)
            .arg(value)
            .arg(&mut *k_cache)
            .arg(&mut *v_cache)
            .arg(positions)
            .arg(&span_i)
            .arg(&row_i);
        if self.kv.is_quantized() {
            // A whole warp per q8_0 block: `row` is a multiple of 32 (the
            // constructor holds head_dim at 128) and APPEND_THREADS of 32.
            builder.arg(&kq8).arg(&vq8);
        }
        // SAFETY: every thread past `2 * span` returns, both sources hold
        // exactly `span` floats, and the deepest destination index is
        // `positions[0] * row + span - 1` — inside `max_keys * row`, which
        // both caches were checked to hold, for any position the caller's own
        // `max_seq` check admits.
        unsafe { builder.launch(cfg) }?;
        Ok(())
    }

    /// [`Self::rope`] on the query and the key and [`Self::append_kv`] for
    /// every sequence of a decode step, in one launch.
    ///
    /// `q_in`/`q_out` are `[n][q_heads][head_dim]`, `k_in`/`k_out` and
    /// `v_in` `[n][kv_heads][head_dim]`, sequence-major. `rope_positions[i]`
    /// and `positions[i]` are device pointers to sequence `i`'s rotary
    /// position and cache position; `k_caches[i]`/`v_caches[i]` its cache
    /// bases. `n` is at most [`STEP_SLOTS`].
    ///
    /// Bit-identical to the three separate launches; see the kernel.
    ///
    /// # Safety
    ///
    /// Every pointer in the first `n` slots must be live for this launch:
    /// the positions one `i32` each, the caches at least `max_keys *
    /// kv_heads * head_dim` halves each, for a `max_keys` above every
    /// position, and the caches must be distinct sequences' (the kernel
    /// writes them without synchronization between blocks).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn rope_append_batch_raw(
        &self,
        stream: &Arc<CudaStream>,
        q_in: &CudaSlice<f32>,
        q_out: &mut CudaSlice<f32>,
        k_in: &CudaSlice<f32>,
        k_out: &mut CudaSlice<f32>,
        v_in: &CudaSlice<f32>,
        rope_positions: &[u64],
        positions: &[u64],
        k_caches: &[u64],
        v_caches: &[u64],
        rope_dim: usize,
        theta_base: f32,
    ) -> Result<(), AttentionError> {
        let n = rope_positions.len();
        if n == 0 || n > STEP_SLOTS {
            return Err(AttentionError::BufferShape {
                what: "rope/append batch (1..=STEP_SLOTS sequences)",
                expected: STEP_SLOTS,
                actual: n,
            });
        }
        Self::expect_len("rope/append batch positions", positions.len(), n)?;
        Self::expect_len("rope/append batch key caches", k_caches.len(), n)?;
        Self::expect_len("rope/append batch value caches", v_caches.len(), n)?;
        if !rope_dim.is_multiple_of(2) || rope_dim > self.head_dim {
            return Err(AttentionError::UnsupportedRopeDim {
                rope_dim,
                head_dim: self.head_dim,
            });
        }
        let q_n = n * self.q_heads * self.head_dim;
        let kv_n = n * self.kv_heads * self.head_dim;
        Self::expect_len("rope/append batch q_in", q_in.len(), q_n)?;
        Self::expect_len("rope/append batch q_out", q_out.len(), q_n)?;
        Self::expect_len("rope/append batch k_in", k_in.len(), kv_n)?;
        Self::expect_len("rope/append batch k_out", k_out.len(), kv_n)?;
        Self::expect_len("rope/append batch v_in", v_in.len(), kv_n)?;

        let fill = |src: &[u64]| {
            let mut slots = [src[0]; STEP_SLOTS];
            slots[..n].copy_from_slice(src);
            slots
        };
        let (rp, ap, kc, vc) = (
            fill(rope_positions),
            fill(positions),
            fill(k_caches),
            fill(v_caches),
        );
        let cfg = LaunchDims {
            grid_dim: ((self.q_heads + self.kv_heads) as u32, n as u32, 1),
            block_dim: (self.head_dim as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        let (q_heads, kv_heads, head_dim, rope_dim_i) = (
            self.q_heads as i32,
            self.kv_heads as i32,
            self.head_dim as i32,
            rope_dim as i32,
        );
        let mut builder = Cuda::launch(stream, &self.rope_append_batch);
        builder
            .arg(q_in)
            .arg(&mut *q_out)
            .arg(k_in)
            .arg(&mut *k_out)
            .arg(v_in);
        for slot in rp.iter().chain(&ap).chain(&kc).chain(&vc) {
            builder.arg(slot);
        }
        builder
            .arg(&q_heads)
            .arg(&kv_heads)
            .arg(&head_dim)
            .arg(&rope_dim_i)
            .arg(&theta_base);
        // SAFETY: `grid.y = n` bounds the pointer slots to the caller's live
        // sequences, whose validity is the caller's contract above; every
        // activation buffer was checked to hold exactly `n` sequences of its
        // width and each thread touches its own head's slice.
        unsafe { builder.launch(cfg) }?;
        Ok(())
    }
}
