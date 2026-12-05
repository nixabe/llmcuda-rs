//! The routed experts: the router's top-k, the sort of its pairs by
//! expert, the expert products over the sorted chunks, and their sum.

use std::sync::Arc;

use llmcuda_backend::{Backend, DeviceAddress, KernelLaunch, PushArg};

use super::{GqError, GqKernels, MMA_ROWS, Matrix, Q8_1_BLOCK, grid};
use crate::dev::{Cuda, CudaStream};

impl GqKernels {
    #[allow(clippy::too_many_arguments)]
    /// Route `tokens` tokens: softmax over `experts` logits a token, the
    /// `k` most probable, renormalized. Writes `ids` and `weights`, `[tokens][k]`.
    ///
    /// # Safety
    /// `logits` covers `tokens * experts` floats; `ids` and `weights` hold
    /// `tokens * k`.
    pub unsafe fn route(
        &self,
        stream: &Arc<CudaStream>,
        logits: DeviceAddress,
        tokens: usize,
        experts: usize,
        k: usize,
        ids: DeviceAddress,
        weights: DeviceAddress,
    ) -> Result<(), GqError> {
        if experts > 1024 || k == 0 || k > experts {
            return Err(GqError::Shape(format!(
                "route: top-{k} of {experts} experts (at most 1,024)"
            )));
        }
        if tokens == 0 {
            return Ok(());
        }
        let (t, e, k32) = (tokens as i32, experts as i32, k as i32);
        let f = if experts <= 256 {
            &self.route_256
        } else {
            &self.route
        };
        let mut l = Cuda::launch(stream, f);
        l.arg(&logits)
            .arg(&t)
            .arg(&e)
            .arg(&k32)
            .arg(&ids)
            .arg(&weights);
        // SAFETY: six arguments in the kernel's order.
        unsafe { l.launch(grid(tokens.div_ceil(4), 1, 1, 128, 0)) }?;
        Ok(())
    }

    /// Chunks a sort of `pairs` pairs over `experts` experts can produce at
    /// `width`: what the chunk buffer is sized for.
    pub fn max_chunks(pairs: usize, experts: usize, width: usize) -> usize {
        pairs.div_ceil(width) + experts.min(pairs)
    }

    /// The width a pass of `tokens` tokens groups expert pairs by.
    pub fn moe_width(tokens: usize) -> usize {
        if tokens == 1 { 1 } else { 8 }
    }

    /// Group the `pairs` (token, slot) pairs of `ids` by expert into
    /// `sorted` (`pairs` ints), `chunks` (three ints a chunk, at most
    /// [`Self::max_chunks`]) and `nchunks` (one int).
    ///
    /// # Safety
    /// The buffers are as sized above; `ids` holds `pairs` ids each below
    /// `experts`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn sort(
        &self,
        stream: &Arc<CudaStream>,
        ids: DeviceAddress,
        pairs: usize,
        experts: usize,
        width: usize,
        sorted: DeviceAddress,
        chunks: DeviceAddress,
        nchunks: DeviceAddress,
    ) -> Result<(), GqError> {
        let shared = (pairs + 3 * experts) * 4;
        if shared > 64 * 1024 {
            return Err(GqError::Shape(format!(
                "sort: {pairs} pairs over {experts} experts need {shared} bytes of shared memory"
            )));
        }
        let (p, e, w) = (pairs as i32, experts as i32, width as i32);
        let mut l = Cuda::launch(stream, &self.sort);
        l.arg(&ids)
            .arg(&p)
            .arg(&e)
            .arg(&w)
            .arg(&sorted)
            .arg(&chunks)
            .arg(&nchunks);
        // SAFETY: seven arguments in the kernel's order.
        unsafe { l.launch(grid(1, 1, 1, 256, shared)) }?;
        Ok(())
    }

    /// One expert product over the sorted pairs: with `gate` given,
    /// `dst[pair] = silu(gate_e y) * (up_e y)` reading each pair's token's
    /// activations (`per_token` pairs a token); without, `dst[pair] =
    /// up_e y[pair]`, each pair its own activations. `up` is the stack
    /// (`experts` matrices of `rows x cols`, one after another) and `y` the
    /// q8_1 activations, a row every `cols / 32` blocks. `max_chunks` is
    /// the grid's bound (from [`Self::max_chunks`]); the launch reads the
    /// live count from `nchunks`.
    ///
    /// # Safety
    /// Each stack covers `experts` matrices; `y` every row a pair reads;
    /// `dst` `pairs * rows` floats; the sort buffers as [`Self::sort`] left
    /// them.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn experts(
        &self,
        stream: &Arc<CudaStream>,
        gate: Option<&Matrix>,
        up: &Matrix,
        y: DeviceAddress,
        per_token: usize,
        width: usize,
        sorted: DeviceAddress,
        chunks: DeviceAddress,
        nchunks: DeviceAddress,
        max_chunks: usize,
        dst: DeviceAddress,
    ) -> Result<(), GqError> {
        let code = up.ty.quantized().ok_or_else(|| {
            GqError::Format(format!("{} is not a quantized format", up.ty.name()))
        })?;
        if let Some(g) = gate
            && (g.ty != up.ty || g.rows != up.rows || g.cols != up.cols)
        {
            return Err(GqError::Shape(
                "experts: the gate and up stacks differ in format or shape".into(),
            ));
        }
        let table = if gate.is_some() {
            &self.gate_up
        } else {
            &self.down
        };
        let f = table.get(&(code, width)).ok_or_else(|| {
            GqError::Format(format!(
                "the set was not built for {} expert stacks at width {width}",
                up.ty.name()
            ))
        })?;
        let qk = up.ty.block_size();
        let row_bytes = up.row_bytes();
        let expert_bytes = (row_bytes * up.rows) as i64;
        let (rb, ys, pt, nrows, kblocks) = (
            row_bytes as i64,
            (up.cols / Q8_1_BLOCK) as i64,
            per_token as i32,
            up.rows as i32,
            (up.cols / qk) as i32,
        );
        // The kernel's first stack is the one under `silu`.
        let (first, second) = match gate {
            Some(g) => (g.at, up.at),
            None => (up.at, up.at),
        };
        let mut l = Cuda::launch(stream, f);
        l.arg(&first)
            .arg(&second)
            .arg(&expert_bytes)
            .arg(&rb)
            .arg(&y)
            .arg(&ys)
            .arg(&pt)
            .arg(&chunks)
            .arg(&nchunks)
            .arg(&sorted)
            .arg(&dst)
            .arg(&nrows)
            .arg(&kblocks);
        // SAFETY: thirteen arguments in the kernel's order.
        unsafe { l.launch(grid(up.rows, max_chunks, 1, 32, 0)) }?;
        Ok(())
    }

    /// Whether expert stacks of `w`'s format have wave-matrix products in
    /// this set.
    pub fn has_mma_experts(&self, w: &Matrix) -> bool {
        w.ty.quantized()
            .is_some_and(|code| self.mma_down.contains_key(&code))
    }

    /// [`Self::experts`] on the wave matrix multiply, over chunks sorted at
    /// width [`MMA_CHUNK`]: pair `p`'s activations are fp32 row
    /// `p / per_token` of `x`, one every `ldx` floats.
    ///
    /// # Safety
    /// As [`Self::experts`], with `x` fp32.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn experts_mma(
        &self,
        stream: &Arc<CudaStream>,
        gate: Option<&Matrix>,
        up: &Matrix,
        x: DeviceAddress,
        ldx: usize,
        per_token: usize,
        sorted: DeviceAddress,
        chunks: DeviceAddress,
        nchunks: DeviceAddress,
        max_chunks: usize,
        dst: DeviceAddress,
    ) -> Result<(), GqError> {
        let code = up.ty.quantized().unwrap_or(u32::MAX);
        if let Some(g) = gate
            && (g.ty != up.ty || g.rows != up.rows || g.cols != up.cols)
        {
            return Err(GqError::Shape(
                "experts: the gate and up stacks differ in format or shape".into(),
            ));
        }
        let table = if gate.is_some() {
            &self.mma_gate_up
        } else {
            &self.mma_down
        };
        let f = table.get(&code).ok_or_else(|| {
            GqError::Format(format!(
                "the set has no wave-matrix product for {} expert stacks",
                up.ty.name()
            ))
        })?;
        let row_bytes = up.row_bytes();
        let expert_bytes = (row_bytes * up.rows) as i64;
        let (rb, ldx, pt, n, k) = (
            row_bytes as i64,
            ldx as i64,
            per_token as i32,
            up.rows as i32,
            up.cols as i32,
        );
        let (first, second) = match gate {
            Some(g) => (g.at, up.at),
            None => (up.at, up.at),
        };
        let mut l = Cuda::launch(stream, f);
        l.arg(&first)
            .arg(&second)
            .arg(&expert_bytes)
            .arg(&rb)
            .arg(&x)
            .arg(&ldx)
            .arg(&pt)
            .arg(&chunks)
            .arg(&nchunks)
            .arg(&sorted)
            .arg(&dst)
            .arg(&n)
            .arg(&k);
        // SAFETY: thirteen arguments in the kernel's order.
        unsafe { l.launch(grid(up.rows.div_ceil(MMA_ROWS), max_chunks, 1, 128, 0)) }?;
        Ok(())
    }

    /// `out[t] = sum_s weights[t][s] expert[t * k + s] + sigmoid(gate[t])
    /// shared[t]`, `n` wide; `shared` and `gate` may be absent.
    ///
    /// # Safety
    /// `expert` covers `tokens * k * n`, `weights` `tokens * k`, `shared`
    /// and `out` `tokens * n`, `gate` `tokens`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn combine(
        &self,
        stream: &Arc<CudaStream>,
        expert: DeviceAddress,
        weights: DeviceAddress,
        shared: Option<DeviceAddress>,
        gate: Option<DeviceAddress>,
        out: DeviceAddress,
        tokens: usize,
        n: usize,
        k: usize,
    ) -> Result<(), GqError> {
        let null = DeviceAddress::from_raw(0);
        let (shared, gate) = (shared.unwrap_or(null), gate.unwrap_or(null));
        let (t, n32, k32) = (tokens as i32, n as i32, k as i32);
        let mut l = Cuda::launch(stream, &self.combine);
        l.arg(&expert)
            .arg(&weights)
            .arg(&shared)
            .arg(&gate)
            .arg(&out)
            .arg(&t)
            .arg(&n32)
            .arg(&k32);
        // SAFETY: eight arguments in the kernel's order.
        unsafe { l.launch(grid((tokens * n).div_ceil(256), 1, 1, 256, 0)) }?;
        Ok(())
    }
}
