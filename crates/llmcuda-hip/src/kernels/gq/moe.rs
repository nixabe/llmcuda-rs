//! The routed experts: the router's top-k, the sort of its pairs by
//! expert, the expert products over the sorted chunks, and their sum.

use std::sync::Arc;

use llmcuda_backend::{Backend, DeviceAddress, KernelLaunch, PushArg};

use super::{
    GqError, GqKernels, MMA_CHUNK, MMA_ROWS, Matrix, Q8_1_BLOCK, Q8_1_BYTES, Span,
    expert_block_lanes, grid, strided,
};
use crate::dev::{Cuda, CudaStream};

/// A pass's (token, slot) pairs grouped by expert, as [`GqKernels::sort`]
/// leaves them on the device: what the expert products walk.
///
/// A sort makes one, so a product is handed buffers of the extents the
/// sort checked, filled by the sort that was queued ahead of it;
/// [`GqKernels::sorted`] names the buffers an earlier sort filled.
#[derive(Clone, Copy, Debug)]
pub struct Chunks<'a> {
    sorted: DeviceAddress,
    chunks: DeviceAddress,
    count: DeviceAddress,
    pairs: usize,
    experts: usize,
    width: usize,
    buffers: std::marker::PhantomData<&'a ()>,
}

impl Chunks<'_> {
    /// The most chunks the sort can have made: the products' grid.
    fn most(&self) -> usize {
        GqKernels::max_chunks(self.pairs, self.experts, self.width)
    }

    /// The stacks' first address each, once both are known to hold every
    /// expert the sort grouped by; and what one expert takes of a stack.
    fn stacks(
        &self,
        gate: Option<&Matrix<'_>>,
        up: &Matrix<'_>,
    ) -> Result<(DeviceAddress, DeviceAddress, usize), GqError> {
        if let Some(g) = gate
            && (g.ty != up.ty || g.rows != up.rows || g.cols != up.cols)
        {
            return Err(GqError::Shape(
                "experts: the gate and up stacks differ in format or shape".into(),
            ));
        }
        let expert_bytes = up.row_bytes() * up.rows;
        let whole = self.experts * expert_bytes;
        let second = up.at.hold::<u8>("an expert stack", whole)?;
        // The kernel's first stack is the one under `silu`.
        let first = match gate {
            Some(g) => g.at.hold::<u8>("the experts' gate stack", whole)?,
            None => second,
        };
        Ok((first, second, expert_bytes))
    }
}

impl GqKernels {
    #[allow(clippy::too_many_arguments)]
    /// Route `tokens` tokens: softmax over `experts` logits a token, the
    /// `k` most probable, renormalized. Writes `ids` and `weights`, `[tokens][k]`.
    pub fn route(
        &self,
        stream: &Arc<CudaStream>,
        logits: Span<'_>,
        tokens: usize,
        experts: usize,
        k: usize,
        ids: Span<'_>,
        weights: Span<'_>,
    ) -> Result<(), GqError> {
        if experts > 1024 || k == 0 || k > experts {
            return Err(GqError::Shape(format!(
                "route: top-{k} of {experts} experts (at most 1,024)"
            )));
        }
        if tokens == 0 {
            return Ok(());
        }
        let logits = logits.floats("route: the logits", tokens * experts)?;
        let ids = ids.ints("route: the expert ids", tokens * k)?;
        let weights = weights.floats("route: the weights", tokens * k)?;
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
        // SAFETY: six arguments in the kernel's order; a wave a token below
        // `tokens`, reading its `experts` logits and writing its `k` ids
        // and weights: the extents checked above.
        unsafe { l.launch(grid(tokens.div_ceil(4), 1, 1, 128, 0)) }?;
        Ok(())
    }

    /// Chunks a sort of `pairs` pairs over `experts` experts can produce at
    /// `width`: what the chunk buffer is sized for.
    pub fn max_chunks(pairs: usize, experts: usize, width: usize) -> usize {
        pairs.div_ceil(width) + experts.min(pairs)
    }

    /// The width a pass of `tokens` tokens groups expert pairs by: a pair a
    /// chunk for a step and for a window of a few rows, whose pairs seldom
    /// share an expert — a chunk of eight contracts eight columns whatever
    /// it holds (a window of eight rows 27.3 ms a pair a chunk against
    /// 29.3, of four 16.5 against 17.2; `bench_qwen4 --windows`, RX 9070).
    pub fn moe_width(tokens: usize) -> usize {
        if tokens <= 8 { 1 } else { 8 }
    }

    /// Group the `pairs` (token, slot) pairs of `ids` (each id below
    /// `experts`, as [`Self::route`] writes them) by expert, in chunks of at
    /// most `width`: into `sorted` (`pairs` ints), `chunks` (three ints a
    /// chunk, [`Self::max_chunks`] of them) and `nchunks` (one int).
    #[allow(clippy::too_many_arguments)]
    pub fn sort<'a>(
        &self,
        stream: &Arc<CudaStream>,
        ids: Span<'_>,
        pairs: usize,
        experts: usize,
        width: usize,
        sorted: Span<'a>,
        chunks: Span<'a>,
        nchunks: Span<'a>,
    ) -> Result<Chunks<'a>, GqError> {
        let shared = (pairs + 3 * experts) * 4;
        if shared > 64 * 1024 || width == 0 {
            return Err(GqError::Shape(format!(
                "sort: {pairs} pairs over {experts} experts at width {width} \
                 ({shared} bytes of shared memory)"
            )));
        }
        let out = Chunks {
            sorted: sorted.ints("sort: the sorted pairs", pairs)?,
            chunks: chunks.ints(
                "sort: the chunks",
                3 * Self::max_chunks(pairs, experts, width),
            )?,
            count: nchunks.ints("sort: the chunk count", 1)?,
            pairs,
            experts,
            width,
            buffers: std::marker::PhantomData,
        };
        let ids = ids.ints("sort: the expert ids", pairs)?;
        let (p, e, w) = (pairs as i32, experts as i32, width as i32);
        let mut l = Cuda::launch(stream, &self.sort);
        l.arg(&ids)
            .arg(&p)
            .arg(&e)
            .arg(&w)
            .arg(&out.sorted)
            .arg(&out.chunks)
            .arg(&out.count);
        // SAFETY: seven arguments in the kernel's order; one block over the
        // `pairs` ids, writing as many sorted pairs, at most `max_chunks`
        // chunks and the count: the extents checked above.
        unsafe { l.launch(grid(1, 1, 1, 256, shared)) }?;
        Ok(out)
    }

    /// Pairs a block of [`Self::sort_blocks`] places: `GQ_SORT_BLOCK`.
    const SORT_BLOCK: usize = 256;

    /// Pairs from which [`Self::sort_blocks`] is the faster sort: below,
    /// its three launches cost more than the one block's scan.
    pub const SORT_BLOCKS_MIN_PAIRS: usize = 1024;

    /// Ints of scratch [`Self::sort_blocks`] takes for `pairs` pairs over
    /// `experts` experts: a count an expert and block, and a place an
    /// expert.
    pub fn sort_work_len(pairs: usize, experts: usize) -> usize {
        (pairs.div_ceil(Self::SORT_BLOCK) + 1) * experts
    }

    /// [`Self::sort`] for many pairs — a wide pass's, or several passes'
    /// at once — in three launches over blocks of the pairs, with `work`
    /// ([`Self::sort_work_len`] ints) between them: the same `sorted`,
    /// `chunks` and count, element for element, with no bound on `pairs`
    /// from a block's shared memory.
    #[allow(clippy::too_many_arguments)]
    pub fn sort_blocks<'a>(
        &self,
        stream: &Arc<CudaStream>,
        ids: Span<'_>,
        pairs: usize,
        experts: usize,
        width: usize,
        sorted: Span<'a>,
        chunks: Span<'a>,
        nchunks: Span<'a>,
        work: Span<'_>,
    ) -> Result<Chunks<'a>, GqError> {
        if width == 0 || experts == 0 || 3 * experts * 4 > 64 * 1024 {
            return Err(GqError::Shape(format!(
                "sort: {pairs} pairs over {experts} experts at width {width}"
            )));
        }
        let out = Chunks {
            sorted: sorted.ints("sort: the sorted pairs", pairs)?,
            chunks: chunks.ints(
                "sort: the chunks",
                3 * Self::max_chunks(pairs, experts, width),
            )?,
            count: nchunks.ints("sort: the chunk count", 1)?,
            pairs,
            experts,
            width,
            buffers: std::marker::PhantomData,
        };
        let ids = ids.ints("sort: the expert ids", pairs)?;
        let blocks = pairs.div_ceil(Self::SORT_BLOCK);
        let hist = work.ints("sort: the scratch", Self::sort_work_len(pairs, experts))?;
        let estart = work
            .skip::<i32>(blocks * experts)
            .ints("sort: the experts' places", experts)?;
        let (p, e, w, nb) = (pairs as i32, experts as i32, width as i32, blocks as i32);
        let mut l = Cuda::launch(stream, &self.sort_count);
        l.arg(&ids).arg(&p).arg(&e).arg(&hist);
        // SAFETY: four arguments in the kernel's order; block `b` reads its
        // 256 ids below `pairs` and writes its `experts` counts, row `b` of
        // `blocks` rows: the extents checked above.
        unsafe { l.launch(grid(blocks, 1, 1, Self::SORT_BLOCK, 0)) }?;
        let mut l = Cuda::launch(stream, &self.sort_plan);
        l.arg(&hist)
            .arg(&nb)
            .arg(&e)
            .arg(&w)
            .arg(&estart)
            .arg(&out.chunks)
            .arg(&out.count);
        // SAFETY: seven arguments in the kernel's order; one block over the
        // `blocks` rows of counts, writing them back, a place an expert, at
        // most `max_chunks` chunks and the count; three ints an expert of
        // shared memory, checked above.
        unsafe { l.launch(grid(1, 1, 1, 256, 3 * experts * 4)) }?;
        let mut l = Cuda::launch(stream, &self.sort_place);
        l.arg(&ids)
            .arg(&p)
            .arg(&e)
            .arg(&hist)
            .arg(&estart)
            .arg(&out.sorted);
        // SAFETY: six arguments in the kernel's order; block `b` reads its
        // ids, its row of `hist` and the experts' places, and writes each
        // of its pairs to a place below `pairs` (the counts sum to it).
        unsafe { l.launch(grid(blocks, 1, 1, Self::SORT_BLOCK, 0)) }?;
        Ok(out)
    }

    /// The chunks an earlier [`Self::sort`] of the same `pairs`, `experts`
    /// and `width` left in `sorted`, `chunks` and `nchunks`, to walk them
    /// again: the caller's word that those buffers are that sort's still.
    pub fn sorted<'a>(
        &self,
        pairs: usize,
        experts: usize,
        width: usize,
        sorted: Span<'a>,
        chunks: Span<'a>,
        nchunks: Span<'a>,
    ) -> Result<Chunks<'a>, GqError> {
        if width == 0 {
            return Err(GqError::Shape("sorted: chunks of no width".into()));
        }
        Ok(Chunks {
            sorted: sorted.ints("sorted: the sorted pairs", pairs)?,
            chunks: chunks.ints(
                "sorted: the chunks",
                3 * Self::max_chunks(pairs, experts, width),
            )?,
            count: nchunks.ints("sorted: the chunk count", 1)?,
            pairs,
            experts,
            width,
            buffers: std::marker::PhantomData,
        })
    }

    /// One expert product over the sorted pairs: with `gate` given,
    /// `dst[pair] = silu(gate_e y) * (up_e y)` reading each pair's token's
    /// activations (`per_token` pairs a token); without, `dst[pair] =
    /// up_e y[pair]`, each pair its own activations. `up` is the stack
    /// (the sort's `experts` matrices of `rows x cols`, one after another)
    /// and `y` the q8_1 activations, a row every `cols / 32` blocks. `dst`
    /// is `[pairs][rows]`.
    #[allow(clippy::too_many_arguments)]
    pub fn experts(
        &self,
        stream: &Arc<CudaStream>,
        gate: Option<&Matrix<'_>>,
        up: &Matrix<'_>,
        y: Span<'_>,
        per_token: usize,
        chunks: &Chunks<'_>,
        dst: Span<'_>,
    ) -> Result<(), GqError> {
        let code = up.ty.quantized().ok_or_else(|| {
            GqError::Format(format!("{} is not a quantized format", up.ty.name()))
        })?;
        let table = if gate.is_some() {
            &self.gate_up
        } else {
            &self.down
        };
        let f = table.get(&(code, chunks.width)).ok_or_else(|| {
            GqError::Format(format!(
                "the set was not built for {} expert stacks at width {}",
                up.ty.name(),
                chunks.width
            ))
        })?;
        let qk = up.ty.block_size();
        if per_token == 0 || !up.cols.is_multiple_of(qk) || !up.cols.is_multiple_of(Q8_1_BLOCK) {
            return Err(GqError::Shape(format!(
                "experts: rows of {} values, {per_token} pairs a token",
                up.cols
            )));
        }
        let (first, second, expert_bytes) = chunks.stacks(gate, up)?;
        let rows_read = chunks.pairs.div_ceil(per_token);
        let y = y.hold::<u8>(
            "experts: the q8_1 activations",
            rows_read * (up.cols / Q8_1_BLOCK) * Q8_1_BYTES,
        )?;
        let dst = dst.floats("experts: the output", chunks.pairs * up.rows)?;
        let (eb, rb, ys, pt, nrows, kblocks) = (
            expert_bytes as i64,
            up.row_bytes() as i64,
            (up.cols / Q8_1_BLOCK) as i64,
            per_token as i32,
            up.rows as i32,
            (up.cols / qk) as i32,
        );
        // One pair a chunk against rows that leave half a wave or more
        // idle: several rows a wave.
        let lanes = expert_block_lanes(code).map(|lanes| lanes * (up.cols / qk));
        if let Some(g) =
            lanes.filter(|&g| gate.is_none() && per_token == 1 && chunks.width == 1 && g <= 16)
            && let Some(f) = self.down_rows.get(&(code, g))
        {
            let mut l = Cuda::launch(stream, f);
            l.arg(&second)
                .arg(&eb)
                .arg(&rb)
                .arg(&y)
                .arg(&ys)
                .arg(&chunks.chunks)
                .arg(&chunks.count)
                .arg(&chunks.sorted)
                .arg(&dst)
                .arg(&nrows)
                .arg(&kblocks);
            // SAFETY: eleven arguments in the kernel's order. A group of
            // lanes is one row of one chunk below the live count: it reads
            // that row of the chunk's expert and its one pair's
            // activations (`per_token` is one: checked with the
            // activations' extent above) and writes the pair's element of
            // the row, within the extents checked above and by the sort.
            unsafe { l.launch(grid(up.rows.div_ceil(32 / g), chunks.most(), 1, 32, 0)) }?;
            return Ok(());
        }
        let mut l = Cuda::launch(stream, f);
        l.arg(&first)
            .arg(&second)
            .arg(&eb)
            .arg(&rb)
            .arg(&y)
            .arg(&ys)
            .arg(&pt)
            .arg(&chunks.chunks)
            .arg(&chunks.count)
            .arg(&chunks.sorted)
            .arg(&dst)
            .arg(&nrows)
            .arg(&kblocks);
        // SAFETY: thirteen arguments in the kernel's order. A block is one
        // row of one chunk below the live count: it reads that row of the
        // chunk's expert, the activations of the chunk's pairs and writes
        // their element of the row, all within the extents checked above
        // and by the sort.
        unsafe { l.launch(grid(up.rows, chunks.most(), 1, 32, 0)) }?;
        Ok(())
    }

    /// Most slots a cache of experts has ([`Self::cache_admit`]): a block
    /// of the kernel, a thread a slot.
    pub const CACHE_MAX_SLOTS: usize = 256;

    /// Give each of a step's `k` distinct expert `ids` (each below
    /// `experts`) a slot of a cache of `slots` experts — a multiple of 32,
    /// no less than `k` and no more than [`Self::CACHE_MAX_SLOTS`]: the
    /// slot that holds it, or the one least recently used, whose expert it
    /// replaces. `tables` are the cache's: `slot_of` (`experts` ints, -1
    /// for an expert not held), `expert_of` (`slots` ints, -1 for an empty
    /// slot), `stamp` (`slots` ints) and `clock` (one). Writes `slot_ids`
    /// (`k` ints), and the experts to copy in ([`Self::cache_fill`]) into
    /// `copies` (`2 * k` ints) and `ncopy` (one).
    #[allow(clippy::too_many_arguments)]
    pub fn cache_admit(
        &self,
        stream: &Arc<CudaStream>,
        ids: Span<'_>,
        k: usize,
        experts: usize,
        slots: usize,
        tables: [Span<'_>; 4],
        slot_ids: Span<'_>,
        copies: Span<'_>,
        ncopy: Span<'_>,
    ) -> Result<(), GqError> {
        if k == 0 || slots < k || !slots.is_multiple_of(32) || slots > Self::CACHE_MAX_SLOTS {
            return Err(GqError::Shape(format!(
                "an expert cache of {slots} slots for {k} experts a step"
            )));
        }
        let [slot_of, expert_of, stamp, clock] = tables;
        let ids = ids.ints("cache: the expert ids", k)?;
        let slot_of = slot_of.ints("cache: the experts' slots", experts)?;
        let expert_of = expert_of.ints("cache: the slots' experts", slots)?;
        let stamp = stamp.ints("cache: the slots' stamps", slots)?;
        let clock = clock.ints("cache: the clock", 1)?;
        let slot_ids = slot_ids.ints("cache: the ids' slots", k)?;
        let copies = copies.ints("cache: the copies", 2 * k)?;
        let ncopy = ncopy.ints("cache: the copy count", 1)?;
        let (k32, c32) = (k as i32, slots as i32);
        let mut l = Cuda::launch(stream, &self.cache_admit);
        l.arg(&ids)
            .arg(&k32)
            .arg(&slot_of)
            .arg(&expert_of)
            .arg(&stamp)
            .arg(&clock)
            .arg(&c32)
            .arg(&slot_ids)
            .arg(&copies)
            .arg(&ncopy);
        // SAFETY: ten arguments in the kernel's order; one block of a
        // thread a slot, reading the `k` ids and its slot's entries,
        // writing those, the entries of the ids' experts (below `experts`,
        // as the router writes them) and of experts the tables hold, the
        // ids' slots and at most `k` copies: the extents checked above.
        unsafe { l.launch(grid(1, 1, 1, slots, 0)) }?;
        Ok(())
    }

    /// Copy the experts [`Self::cache_admit`] listed in `copies` and
    /// `ncopy` (for `k` ids) from the stack `src` into their slots of
    /// `dst`, a cache of `slots` experts of `src`'s shape.
    #[allow(clippy::too_many_arguments)]
    pub fn cache_fill(
        &self,
        stream: &Arc<CudaStream>,
        src: &Matrix<'_>,
        experts: usize,
        dst: Span<'_>,
        slots: usize,
        k: usize,
        copies: Span<'_>,
        ncopy: Span<'_>,
    ) -> Result<(), GqError> {
        let expert_bytes = src.row_bytes() * src.rows;
        if expert_bytes == 0 || k == 0 {
            return Ok(());
        }
        let from = src
            .at
            .hold::<u8>("cache: an expert stack", experts * expert_bytes)?;
        let to = dst.hold::<u8>("cache: the slots", slots * expert_bytes)?;
        let copies = copies.ints("cache: the copies", 2 * k)?;
        let ncopy = ncopy.ints("cache: the copy count", 1)?;
        let eb = expert_bytes as i64;
        let mut l = Cuda::launch(stream, &self.cache_fill);
        l.arg(&from).arg(&to).arg(&eb).arg(&copies).arg(&ncopy);
        // SAFETY: five arguments in the kernel's order. A block is a run
        // of one listed pair's bytes below `expert_bytes`: read from an
        // expert below `experts` of the stack and written to a slot below
        // `slots`, as the admission wrote the pair: the extents checked
        // above.
        unsafe { l.launch(grid(expert_bytes.div_ceil(64 * 256), k, 1, 256, 0)) }?;
        Ok(())
    }

    /// Whether expert stacks of `w`'s format have wave-matrix products in
    /// this set.
    pub fn has_mma_experts(&self, w: &Matrix<'_>) -> bool {
        w.ty.quantized()
            .is_some_and(|code| self.mma_down.contains_key(&code))
    }

    /// [`Self::experts`] on the wave matrix multiply, over chunks sorted at
    /// width [`MMA_CHUNK`] (a chunk's pairs are contracted sixteen at a
    /// time against one decoding of its rows): pair `p`'s activations are
    /// binary16 row `p / per_token` of `x`, one every `ldx` values
    /// ([`Self::to_half`]'s). With `gate`, `dst` is binary16 too: the
    /// activations the down product reads, which is this product without
    /// `gate`, writing fp32.
    #[allow(clippy::too_many_arguments)]
    pub fn experts_mma(
        &self,
        stream: &Arc<CudaStream>,
        gate: Option<&Matrix<'_>>,
        up: &Matrix<'_>,
        x: Span<'_>,
        ldx: usize,
        per_token: usize,
        chunks: &Chunks<'_>,
        dst: Span<'_>,
    ) -> Result<(), GqError> {
        let code = up.ty.quantized().unwrap_or(u32::MAX);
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
        if chunks.width != MMA_CHUNK || per_token == 0 {
            return Err(GqError::Shape(format!(
                "experts: chunks of {} pairs for the wave-matrix product (it takes {MMA_CHUNK}), \
                 {per_token} pairs a token",
                chunks.width
            )));
        }
        let (first, second, expert_bytes) = chunks.stacks(gate, up)?;
        let rows_read = chunks.pairs.div_ceil(per_token);
        let x = x.hold::<u16>(
            "experts: the binary16 activations",
            strided(rows_read, ldx, up.cols),
        )?;
        let dst = if gate.is_some() {
            dst.hold::<u16>(
                "experts: the binary16 activations out",
                chunks.pairs * up.rows,
            )?
        } else {
            dst.floats("experts: the output", chunks.pairs * up.rows)?
        };
        let (eb, rb, ldx, pt, n, k) = (
            expert_bytes as i64,
            up.row_bytes() as i64,
            ldx as i64,
            per_token as i32,
            up.rows as i32,
            up.cols as i32,
        );
        let mut l = Cuda::launch(stream, f);
        l.arg(&first)
            .arg(&second)
            .arg(&eb)
            .arg(&rb)
            .arg(&x)
            .arg(&ldx)
            .arg(&pt)
            .arg(&chunks.chunks)
            .arg(&chunks.count)
            .arg(&chunks.sorted)
            .arg(&dst)
            .arg(&n)
            .arg(&k);
        // SAFETY: thirteen arguments in the kernel's order; as
        // `Self::experts`, a block 128 rows of one chunk, or 64 of each of
        // the gate and up stacks.
        let rows = if gate.is_some() {
            MMA_ROWS / 2
        } else {
            MMA_ROWS
        };
        unsafe { l.launch(grid(up.rows.div_ceil(rows), chunks.most(), 1, 128, 0)) }?;
        Ok(())
    }

    /// `out[t] = sum_s weights[t][s] expert[t * k + s] + sigmoid(gate[t])
    /// shared[t]`, `n` wide; `shared` and `gate` may be absent.
    #[allow(clippy::too_many_arguments)]
    pub fn combine(
        &self,
        stream: &Arc<CudaStream>,
        expert: Span<'_>,
        weights: Span<'_>,
        shared: Option<Span<'_>>,
        gate: Option<Span<'_>>,
        out: Span<'_>,
        tokens: usize,
        n: usize,
        k: usize,
    ) -> Result<(), GqError> {
        if tokens == 0 || n == 0 {
            return Ok(());
        }
        let null = DeviceAddress::from_raw(0);
        let expert = expert.floats("combine: the experts' outputs", tokens * k * n)?;
        let weights = weights.floats("combine: the weights", tokens * k)?;
        let shared = match shared {
            Some(s) => s.floats("combine: the shared expert's output", tokens * n)?,
            None => null,
        };
        let gate = match gate {
            Some(g) => g.floats("combine: the shared expert's gate", tokens)?,
            None => null,
        };
        let out = out.floats("combine: the output", tokens * n)?;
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
        // SAFETY: eight arguments in the kernel's order; a thread an output
        // element below `tokens * n`, reading its token's `k` weights and
        // experts' elements and the shared expert's, where given: the
        // extents checked above.
        unsafe { l.launch(grid((tokens * n).div_ceil(256), 1, 1, 256, 0)) }?;
        Ok(())
    }
}
