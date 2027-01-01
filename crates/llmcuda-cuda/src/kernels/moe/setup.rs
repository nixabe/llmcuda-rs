//! [`MoeKernels`] buffers, path toggles and the live-token scalar.

use super::*;

impl MoeKernels {
    /// The geometry this instance was compiled for.
    pub fn geometry(&self) -> MoeGeometry {
        self.geometry
    }

    /// Allocate every buffer, once.
    pub fn buffers(&self, stream: &Arc<CudaStream>) -> Result<MoeBuffers, MoeError> {
        self.alloc_buffers(stream, BufferScope::Routed, true)
    }

    /// Allocate only what [`Self::shared_expert`] and
    /// [`Self::shared_expert_mma`] read.
    ///
    /// For the dense `qwen35` FFN, which is the shared expert's computation
    /// at the model's full intermediate width and has no routed half at all.
    /// The routing and dispatch tables come back zero-length and every routed
    /// entry point rejects the result — see [`BufferScope`].
    /// `mma` selects whether the integer tensor-core staging buffers are
    /// allocated. They are four more `max_tokens * intermediate` arrays —
    /// 613 MiB at the dense model's 17,408-wide FFN and a 2,048-token
    /// prefill — and only [`Self::shared_expert_mma`] reads them, so a block
    /// that will not take that path should not pay for them.
    pub fn shared_only_buffers(
        &self,
        stream: &Arc<CudaStream>,
        mma: bool,
    ) -> Result<MoeBuffers, MoeError> {
        self.alloc_buffers(stream, BufferScope::SharedOnly, mma)
    }

    fn alloc_buffers(
        &self,
        stream: &Arc<CudaStream>,
        scope: BufferScope,
        mma: bool,
    ) -> Result<MoeBuffers, MoeError> {
        let g = self.geometry;
        // Sized to zero rather than to one: a length of zero is what makes a
        // routed launch fail loudly if the `require_routed` guard is ever
        // bypassed, where a length of one would index in bounds and be wrong.
        let routed = |n: usize| match scope {
            BufferScope::Routed => n,
            BufferScope::SharedOnly => 0,
        };
        // The tensor-core staging arrays, likewise zero-length when the block
        // will not take that path.
        let staged = |n: usize| if mma { n } else { 0 };
        // A narrow routed pass in a K-quant reads its activations at
        // 24 bits.
        let kq16 = scope == BufferScope::Routed
            && self.kq.is_some()
            && g.max_tokens < super::super::moe_kq::MIN_TOKENS
            && g.hidden.is_multiple_of(256)
            && g.intermediate.is_multiple_of(256);
        let kq_fp16 = scope == BufferScope::Routed
            && mma
            && self.kq.is_some()
            && g.max_tokens >= super::super::moe_kq::MIN_TOKENS;
        Ok(MoeBuffers {
            scope,
            topk_ids: Cuda::alloc_zeros::<i32>(stream, routed(g.max_flat_pairs()))?,
            topk_weights: Cuda::alloc_zeros::<f32>(stream, routed(g.max_flat_pairs()))?,
            sorted_token_ids: Cuda::alloc_zeros::<i32>(stream, routed(g.sorted_capacity()))?,
            expert_ids: Cuda::alloc_zeros::<i32>(stream, routed(g.expert_block_capacity()))?,
            bucket_live: Cuda::alloc_zeros::<i32>(stream, routed(g.expert_block_capacity()))?,
            expert_counts: Cuda::alloc_zeros::<i32>(stream, routed(g.num_experts))?,
            num_tokens_post_pad: Cuda::alloc_zeros::<i32>(stream, routed(1))?,
            valid_tokens: Cuda::alloc_zeros::<i32>(stream, 1)?,
            valid_published: 0,
            inter: Cuda::alloc_zeros::<f32>(stream, routed(g.sorted_capacity() * g.intermediate))?,
            partial: Cuda::alloc_zeros::<f32>(stream, routed(g.max_flat_pairs() * g.hidden))?,
            shared_inter: Cuda::alloc_zeros::<f32>(stream, g.max_tokens * g.intermediate)?,
            kq_x: if kq16 {
                Some(KqActivations::new(stream, g.max_tokens, g.hidden)?)
            } else {
                None
            },
            kq_inter: if kq16 {
                Some(KqActivations::new(
                    stream,
                    g.sorted_capacity(),
                    g.intermediate,
                )?)
            } else {
                None
            },
            xq: Cuda::alloc_zeros::<i8>(stream, staged(g.max_tokens * g.hidden))?,
            xq_scales: Cuda::alloc_zeros::<f32>(stream, staged(g.max_tokens * g.hidden / 32))?,
            xq_sums: Cuda::alloc_zeros::<f32>(stream, staged(g.max_tokens * g.hidden / 32))?,
            iq: Cuda::alloc_zeros::<i8>(stream, routed(g.sorted_capacity() * g.intermediate))?,
            iq_scales: Cuda::alloc_zeros::<f32>(
                stream,
                routed(g.sorted_capacity() * g.intermediate / 32),
            )?,
            iq_sums: Cuda::alloc_zeros::<f32>(
                stream,
                routed(g.sorted_capacity() * g.intermediate / 32),
            )?,
            xh: Cuda::alloc_zeros::<u16>(
                stream,
                if kq_fp16 { g.max_tokens * g.hidden } else { 0 },
            )?,
            input_staged: false,
            ih: Cuda::alloc_zeros::<u16>(
                stream,
                if kq_fp16 {
                    g.sorted_capacity() * g.intermediate
                } else {
                    0
                },
            )?,
            shared_gate_out: Cuda::alloc_zeros::<f32>(
                stream,
                staged(g.max_tokens * g.intermediate),
            )?,
            shared_swiglu: Cuda::alloc_zeros::<f32>(stream, staged(g.max_tokens * g.intermediate))?,
            siq: Cuda::alloc_zeros::<i8>(stream, staged(g.max_tokens * g.intermediate))?,
            siq_scales: Cuda::alloc_zeros::<f32>(
                stream,
                staged(g.max_tokens * g.intermediate / 32),
            )?,
        })
    }

    /// Force the grouped GEMM back onto the fp32 kernel.
    ///
    /// Exists for `tests/moe_differential.rs`, which has to gate both paths:
    /// the fp32 kernel against the host at fp32 tolerance — an invariant worth
    /// keeping tight — and the integer kernel against the same host reference
    /// at the looser bound int8 activations actually permit. Selecting the
    /// path internally would make the tight gate untestable, and loosening the
    /// one tolerance to cover both would stop it catching anything.
    ///
    /// Not reversible: the compiled function stays loaded, but the handle it
    /// needs to quantize activations is dropped.
    pub fn disable_tensor_cores(&mut self) {
        self.mma = None;
    }

    /// Route every format through the `*_community` kernels.
    ///
    /// For differential tests:
    /// the community formats have no tuned instantiation, so a harness that
    /// checks them against Q6_K and Q8_0 as a control is comparing two
    /// different *kernels* against one reference. The control then passes
    /// while covering none of the code under test -- which is the trap
    /// `docs/TESTING.md`'s Controls section is about.
    ///
    /// With this set, the control runs the same kernels as the cases and a
    /// green control means something.
    pub fn force_community(&mut self, on: bool) {
        self.force_community = on;
    }

    /// Pin the routed-expert kernels to the flat decode regime — the direct
    /// `(token, expert)`-pair GEMVs — regardless of this geometry's
    /// `max_tokens`.
    ///
    /// The flat family is the one `moe_differential` proves bit-identical to
    /// the one-token GEMV, which is what makes "a sequence decodes
    /// identically whether batched or alone" a checked property. Above
    /// `MOE_NARROW_DECODE_MAX` the default selection moves to the tiled and
    /// integer-tensor-core paths, which are *not* bit-identical per row —
    /// fine for prefill, wrong for a speculative verify window, whose
    /// per-row argmax must land exactly where plain decode's would. Verify
    /// passes set this at construction; it trades the tile/MMA throughput
    /// for exactness on a shape (a few tokens times a few sequences) where
    /// the flat GEMVs are close to the same cost.
    pub fn set_exact_decode_regime(&mut self, on: bool) {
        self.exact_regime = on;
    }

    /// Whether the grouped GEMM will take the integer tensor-core path for a
    /// Q6_K gate/up pair.
    pub fn tensor_cores_enabled(&self) -> bool {
        self.mma.is_some()
    }

    /// Whether a pass at this geometry runs prefill arithmetic: tensor cores
    /// on, wide enough for them, and not pinned to the exact decode regime.
    ///
    /// This is the condition under which the routed experts stop being
    /// bit-identical with a one-token decode, so it is also the condition
    /// under which a caller's own kernels are free to pick a different
    /// summation order from decode's.
    pub fn prefill_arithmetic(&self) -> bool {
        self.mma.is_some() && !self.exact_regime && self.geometry.max_tokens >= MMA_MIN_TOKENS
    }

    /// Publish this step's token count into the device scalar the kernels
    /// gate on.
    ///
    /// This is a data write, not a shape decision: no allocation happens and
    /// no launch geometry changes, which is what keeps the sequence
    /// capturable.
    /// A repeat with the same count writes nothing. That is not only an
    /// elided copy — forty layers share one `MoeBuffers` — it is what keeps
    /// the write out of a CUDA graph capture. The source is a host slice, and
    /// a copy from pageable host memory is not something a capture may
    /// contain; `Forward::publish_inputs` publishes it once and the repeats
    /// are free, which is what makes the step below it recordable.
    pub fn set_valid_tokens(
        &self,
        stream: &Arc<CudaStream>,
        buffers: &mut MoeBuffers,
        tokens: usize,
    ) -> Result<(), MoeError> {
        if tokens > self.geometry.max_tokens {
            return Err(MoeError::TooManyTokens {
                tokens,
                max_tokens: self.geometry.max_tokens,
            });
        }
        if buffers.valid_published == tokens as i32 {
            return Ok(());
        }
        Cuda::copy_from_host(stream, &[tokens as i32], &mut buffers.valid_tokens, 0)?;
        buffers.valid_published = tokens as i32;
        Ok(())
    }

    /// Whether a batch of this geometry's width, with routed stacks in
    /// `formats` (gate, up, down), runs the flat kernels, which read
    /// `topk_ids` in slot order and no dispatch table. The one rule
    /// [`Self::route_and_dispatch`] and the two expert stages share.
    pub(super) fn reads_flat_slots(&self, formats: [ExpertQuant; 3]) -> bool {
        let [gate, up, down] = formats;
        let g = self.geometry;
        let community =
            self.force_community || gate != up || gate.is_community() || down.is_community();
        g.max_tokens != 1
            && !community
            && (g.max_tokens <= MOE_NARROW_DECODE_MAX || self.exact_regime)
    }

    /// Whether a batch of this geometry's width, with routed stacks in
    /// `formats`, runs the narrow integer community kernels on a dispatch
    /// table their quantizer lays in pair order
    /// ([`MoeKqKernels::quantize_flat`]), so that
    /// [`Self::route_and_dispatch`] builds none past one token. (At one its
    /// launch routes and builds in one, and what it built is laid over.) The
    /// rule that and the expert stage share: both stages on those kernels,
    /// the scratch their gate and up quantize into allocated, and a table of
    /// a block a pair and a slot a token.
    pub(super) fn lays_flat_table(&self, buffers: &MoeBuffers, formats: [ExpertQuant; 3]) -> bool {
        let [gate, up, down] = formats;
        let g = self.geometry;
        let Some(kq) = &self.kq else {
            return false;
        };
        !self.force_community
            && g.max_tokens < super::super::moe_kq::MIN_TOKENS
            && (gate.is_community() || up.is_community())
            && KqFormat::of(gate).is_some_and(|f| kq.lays_flat(f))
            && KqFormat::of(up).is_some_and(|f| kq.lays_flat(f))
            && KqFormat::of(down).is_some_and(KqFormat::has_down_gemv)
            && buffers.kq_x.as_ref().is_some_and(|x| x.width() == g.hidden)
            && (g.max_flat_pairs()..=super::super::moe_kq::FLAT_BLOCKS)
                .contains(&g.expert_block_capacity())
            && g.max_tokens <= g.block_size
    }
}
