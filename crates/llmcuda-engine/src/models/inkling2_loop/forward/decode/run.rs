//! A step from tokens to logits, and taking back a window's rows.

use std::sync::Arc;

use llmcuda_backend::Backend;

use super::super::device::kernels::inkling::{DEC_ROW_POINTERS, DG_BLOCK_ROWS, DecodeWindow};
use super::super::device::viewslice::subslice;
use super::super::device::{Device, Stream};
use super::super::{InklingState, Res, bad};
use super::pack::dense_half;
use super::step::{InklingDecode, Windows};

impl InklingDecode {
    /// Advance every sequence by one token and leave the final normalized
    /// hidden states in [`Self::hidden`].
    pub fn step(
        &mut self,
        stream: &Arc<Stream>,
        states: &mut [&mut InklingState],
        tokens: &[i32],
    ) -> Res {
        if let Some(w) = self.windows.as_mut() {
            w.lens.clear();
        }
        self.run(stream, states, None, tokens)?;
        for state in states.iter_mut() {
            state.position += 1;
        }
        Ok(())
    }

    /// Run `lens[i]` consecutive positions of sequence `i` in one step:
    /// its next token and the tokens drafted after it, `tokens` holding
    /// them sequence by sequence. Every row is computed as a step of its
    /// own would compute it. No sequence advances until [`Self::commit`]
    /// says how many of its rows are kept; keys and values the rows wrote
    /// past that are overwritten before anything reads them.
    pub fn step_windows(
        &mut self,
        stream: &Arc<Stream>,
        states: &mut [&mut InklingState],
        lens: &[usize],
        tokens: &[i32],
    ) -> Res {
        if self.windows.is_none() {
            return Err(bad("this step was not built for windows"));
        }
        if lens.len() != states.len() || lens.contains(&0) {
            return Err(bad("a window holds at least one row of its sequence"));
        }
        self.run(stream, states, Some(lens), tokens)?;
        let w = self.windows.as_mut().expect("checked above");
        w.lens.clear();
        w.lens.extend_from_slice(lens);
        Ok(())
    }

    /// After [`Self::step_windows`]: sequence `i` keeps its first `keep[i]`
    /// rows (at least one) and advances by that many positions.
    pub fn commit(
        &mut self,
        stream: &Arc<Stream>,
        states: &mut [&mut InklingState],
        keep: &[usize],
    ) -> Res {
        let model = self.model.clone();
        let rows = self.rows;
        let Some(w) = self.windows.as_mut() else {
            return Err(bad("this step was not built for windows"));
        };
        if w.lens.is_empty() || keep.len() != w.lens.len() || states.len() != w.lens.len() {
            return Err(bad(
                "commit follows a step of windows, one count a sequence",
            ));
        }
        w.host_keep.fill(0);
        let mut row = 0;
        for (kept, len) in keep.iter().zip(&w.lens) {
            if *kept == 0 || kept > len {
                return Err(bad("a window keeps between one and all of its rows"));
            }
            w.host_keep[row] = *kept as i32;
            row += len;
        }
        Device::copy_from_host(stream, &w.host_keep, &mut w.keep, 0)?;
        model.dec.commit(
            stream,
            &self.ptrs,
            &w.save,
            &w.keep,
            model.kv_width(),
            model.config.hidden_size as usize,
            model.k.conv_taps as usize,
            model.slots(),
            rows,
        )?;
        for (state, kept) in states.iter_mut().zip(keep) {
            state.position += kept;
        }
        w.lens.clear();
        Ok(())
    }

    /// The window arguments of one layer application's kernels, when the
    /// step in flight holds windows.
    pub(super) fn window<'a>(
        windows: Option<&'a Windows>,
        stream: &Arc<Stream>,
        slot: usize,
        rows: usize,
        kv: usize,
    ) -> Option<DecodeWindow<'a>> {
        let w = windows.filter(|w| !w.lens.is_empty())?;
        let plane = (slot * rows * w.width * size_of::<f32>()) as u64;
        Some(DecodeWindow {
            offsets: &w.offsets,
            save: Device::address(&w.save, stream).raw() + plane,
            width: w.width,
            kv,
        })
    }

    /// One step over `self.rows` rows: a row a sequence, or with `lens` that
    /// many consecutive rows of each. Positions are left where they were.
    fn run(
        &mut self,
        stream: &Arc<Stream>,
        states: &mut [&mut InklingState],
        lens: Option<&[usize]>,
        tokens: &[i32],
    ) -> Res {
        let model = self.model.clone();
        let c = &model.config;
        let kc = &model.k;
        let n = c.hidden_size as usize;
        let rows = self.rows;
        let plane = rows * n;
        let total: usize = lens.map_or(states.len(), |lens| lens.iter().sum());
        if tokens.len() != rows || total != rows {
            return Err(bad(format!("the step holds exactly {rows} rows")));
        }
        if tokens.iter().any(|t| *t < 0 || *t as u32 >= c.vocab_size) {
            return Err(bad("a token id is outside the vocabulary"));
        }
        let slots = model.slots();
        let kv_width = model.kv_width();
        let mut row = 0;
        for (index, state) in states.iter().enumerate() {
            let len = lens.map_or(1, |lens| lens[index]);
            if state.position + len > state.capacity {
                return Err(bad("a sequence would outgrow its cache"));
            }
            if len > state.max_pass_rows {
                return Err(bad(
                    "a window is wider than the sequence's ring caches allow",
                ));
            }
            for offset in 0..len {
                self.host_pos[row] = (state.position + offset) as i32;
                if let Some(w) = self.windows.as_mut() {
                    w.host_offsets[row] = offset as i32;
                }
                for (slot, s) in state.slots.iter().enumerate() {
                    // One launch covers every row, so the rows must agree on
                    // where a position lives.
                    if row == 0 {
                        self.rings[slot] = s.ring;
                        self.q8[slot] = s.q8;
                    } else if self.rings[slot] != s.ring || self.q8[slot] != s.q8 {
                        return Err(bad(
                            "sequences in one step were built with different caches",
                        ));
                    }
                    let at = (slot * rows + row) * DEC_ROW_POINTERS;
                    self.host_ptrs[at] = Device::address(&s.k, stream).raw();
                    self.host_ptrs[at + 1] = Device::address(&s.v, stream).raw();
                    self.host_ptrs[at + 2] = Device::address(&s.k_carry, stream).raw();
                    self.host_ptrs[at + 3] = Device::address(&s.v_carry, stream).raw();
                    self.host_ptrs[at + 4] = Device::address(&s.attn_carry, stream).raw();
                    self.host_ptrs[at + 5] = Device::address(&s.ffn_carry, stream).raw();
                    if s.q8 {
                        let stage = (row * kv_width * size_of::<u16>()) as u64;
                        self.host_ptrs_w[at] = Device::address(&self.k_stage, stream).raw() + stage;
                        self.host_ptrs_w[at + 1] =
                            Device::address(&self.v_stage, stream).raw() + stage;
                        self.host_ptrs_w[at + 2..at + 6]
                            .copy_from_slice(&self.host_ptrs[at + 2..at + 6]);
                    }
                }
                row += 1;
            }
        }
        debug_assert_eq!(self.host_ptrs.len(), slots * rows * DEC_ROW_POINTERS);
        // A window's rows read one cache: a full layer walks it once for
        // as many of them as a walk has queries to spare.
        self.host_packs.clear();
        let attention = &c.attention;
        let cap = model.dec.rows_a_pack(
            attention.q_heads as usize,
            attention.kv_heads as usize,
            attention.head_dim as usize,
            model.k.relative_length as usize,
        );
        if let Some(lens) = lens.filter(|lens| cap > 1 && lens.iter().any(|len| *len > 1)) {
            let mut row = 0;
            for (state, &len) in states.iter().zip(lens) {
                let mut at = 0;
                while at < len {
                    let keys =
                        super::super::device::kernels::inkling::InklingDecodeKernels::full_span_keys(
                            state.position + at,
                        );
                    let mut count = 1;
                    while at + count < len
                        && count < cap
                        && super::super::device::kernels::inkling::InklingDecodeKernels::full_span_keys(
                            state.position + at + count,
                        ) == keys
                    {
                        count += 1;
                    }
                    self.host_packs.extend([(row + at) as i32, count as i32]);
                    at += count;
                }
                row += len;
            }
            Device::copy_from_host(stream, &self.host_packs, &mut self.packs, 0)?;
        }
        if let Some(w) = self.windows.as_mut() {
            // Marks the step in flight as one of windows for `layer`.
            w.lens.clear();
            if let Some(lens) = lens {
                w.lens.extend_from_slice(lens);
                Device::copy_from_host(stream, &w.host_offsets, &mut w.offsets, 0)?;
            }
        }
        if let Some(p) = self.profile.as_mut() {
            p.restart(stream)?;
        }
        Device::copy_from_host(stream, &self.host_ptrs, &mut self.ptrs, 0)?;
        if self.q8.iter().any(|q| *q) {
            Device::copy_from_host(stream, &self.host_ptrs_w, &mut self.ptrs_w, 0)?;
        }
        Device::copy_from_host(stream, &self.host_pos, &mut self.d_pos, 0)?;
        Device::copy_from_host(stream, tokens, &mut self.d_tokens, 0)?;
        model.embed(
            stream,
            tokens,
            &self.d_tokens,
            &mut self.embedded,
            &mut self.host_embd,
        )?;
        let eps = f32::from_bits(kc.rms_eps_bits);
        model.ops.rms_norm(
            stream,
            &self.embedded,
            &model.tok_norm,
            &mut self.h,
            rows,
            n,
            eps,
        )?;

        self.mark(stream, "embed")?;
        let layers = c.num_layers as usize;
        let (start, end) = (kc.loop_start as usize, kc.loop_end as usize);
        let mut live = 0usize;
        let mut visit = 0usize;
        for layer in 0..start {
            model.keep_feature(stream, visit, &self.h, self.features.as_deref_mut())?;
            visit += 1;
            self.layer(stream, layer, layer, &mut live, None)?;
        }
        Device::copy_all(stream, &self.h, &mut self.prelude)?;
        let prelude_live = live;
        for layer in start..end {
            model.keep_feature(stream, visit, &self.h, self.features.as_deref_mut())?;
            visit += 1;
            self.layer(stream, layer, layer, &mut live, None)?;
        }
        for pass in 1..kc.loop_count as usize {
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
                Device::copy_all(stream, &*src, &mut *dst)?;
                let mut out = unsafe { subslice(stream, &self.bank, banked * plane, plane) };
                Device::copy_all(stream, &self.h, &mut *out)?;
            }
            Device::copy_all(stream, &self.prelude, &mut self.h)?;
            live = prelude_live;
            // The bank is the pass's whole input, so every layer's messages
            // are known before the first of them runs: one launch.
            model.kernels.mix_groups(
                stream,
                &self.bank,
                &model.loop_msg_queries,
                &mut self.messages,
                n,
                banked + 1,
                4,
                rows,
                end - start,
            )?;
            self.mark(stream, "loop messages")?;
            for layer in start..end {
                let slot = layers + (pass - 1) * (end - start) + (layer - start);
                model.keep_feature(stream, visit, &self.h, self.features.as_deref_mut())?;
                visit += 1;
                self.layer(stream, slot, layer, &mut live, Some(layer - start))?;
            }
        }
        for layer in end..layers {
            model.keep_feature(stream, visit, &self.h, self.features.as_deref_mut())?;
            visit += 1;
            self.layer(stream, layer, layer, &mut live, None)?;
        }

        {
            let mut top = unsafe { subslice(stream, &self.blocks, live * plane, plane) };
            Device::copy_all(stream, &self.h, &mut *top)?;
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
        self.mark(stream, "output mix and norm")?;
        Ok(())
    }

    /// Logits of every row of the last step over the real vocabulary,
    /// soft-capped, into [`Self::head_logits`].
    pub fn logits(&mut self, stream: &Arc<Stream>) -> Res {
        let model = self.model.clone();
        let n = model.config.hidden_size as usize;
        let vocab = model.config.vocab_size as usize;
        let rows = self.rows;
        model
            .hg
            .to_half(stream, &self.final_norm, &mut self.final_h, rows * n)?;
        let whole = vocab.next_multiple_of(DG_BLOCK_ROWS);
        model.dg.dense(
            stream,
            dense_half(&model.head.w),
            &self.final_h,
            &mut self.head_logits,
            vocab,
            n,
            rows,
            vocab,
            rows,
            whole,
            whole,
        )?;
        let cap = f32::from_bits(model.k.softcap_bits);
        if cap != 0.0 {
            model
                .kernels
                .softcap(stream, &mut self.head_logits, rows * vocab, cap)?;
        }
        self.mark(stream, "head")?;
        Ok(())
    }
}
