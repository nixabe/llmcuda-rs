//! A pass from tokens to logits.

use std::sync::Arc;

use llmcuda_backend::Backend;

use super::super::device::viewslice::subslice;
use super::super::device::{Device, Stream};
use super::error::{Res, bad};
use super::pass::{GivenRows, InklingPass, Segment, rows_of};

impl InklingPass {
    /// Run `tokens` (one id a row, segments in order) and leave the final
    /// normalized hidden states in [`Self::hidden`]. Every segment's
    /// position advances by its rows.
    ///
    /// `tap`, when given, receives each layer application's output by cache
    /// slot, read back from the device.
    pub fn run(
        &mut self,
        stream: &Arc<Stream>,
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
        stream: &Arc<Stream>,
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
            Device::copy_from_host(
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
        Device::copy_from_host(stream, tokens, &mut self.d_tokens, 0)?;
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
            Device::copy(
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
                t(slot, Device::download(stream, &pass.h)?);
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
        Device::copy_all(stream, &self.h, &mut self.prelude)?;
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
                    Device::copy_all(stream, &*src, &mut *dst)?;
                    let mut out = unsafe { subslice(stream, &self.bank, banked * plane, plane) };
                    Device::copy_all(stream, &self.h, &mut *out)?;
                }
                Device::copy_all(stream, &self.prelude, &mut self.h)?;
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
        for seg in segments.iter_mut() {
            seg.state.position += seg.rows;
        }
        self.mark(stream, "loop messages, output mix and norm")?;
        Ok(())
    }

    /// Logits of rows `[row0, row0 + count)` of the last pass over the real
    /// vocabulary, soft-capped, into the head of [`Self::head_logits`].
    pub fn logits(&mut self, stream: &Arc<Stream>, row0: usize, count: usize) -> Res {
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
