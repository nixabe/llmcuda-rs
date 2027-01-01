//! The residual streams: mixed before a block, combined after it.

use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream};
use llmcuda_cuda::kernels::qwen4::Streams;
use llmcuda_gguf::GgmlType;

use super::super::{Qwen4Error, err};
use super::model::{Matrix, MixerWeights, Qwen4Model};
use super::pass::{BlockOut, Qwen4Pass, Waypoint};
use crate::models::qwen35moe::block::half::HalfStage;

/// What contracts a mixer's output next, in fp16 at a wide pass's width.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Reader {
    /// A Gated DeltaNet's input projections.
    Gdn,
    /// An attention layer's indexer.
    Attention,
    /// The routed experts.
    Experts,
    /// A head, which reads fp32.
    Head,
}

/// Where [`Qwen4Pass::normalize_streams`] left the normalized rows.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Normed {
    /// In `self.normalized`.
    Rows,
    /// In fp16, where a wide pass's projections read them; in fp32 as the
    /// residual, the norm's weight and `self.inv_rms`.
    InResidual,
}

impl Qwen4Pass {
    /// Add a block's output to every stream of `self.residual`
    /// (`Qwen4Kernels::combine`), or with `defer` leave it to the mixer that
    /// normalizes them next, whose launch does both
    /// (`Qwen4Kernels::combine_norm`). Whatever reads the residual before
    /// that mixer calls [`Self::settle`] first.
    pub(super) fn combine(
        &mut self,
        stream: &Arc<CudaStream>,
        g: Streams,
        which: BlockOut,
        defer: bool,
    ) -> Result<(), Qwen4Error> {
        self.settle(stream, g)?;
        self.pending = Some(which);
        if defer {
            return Ok(());
        }
        self.settle(stream, g)
    }

    /// Apply a deferred [`Self::combine`] now.
    pub(super) fn settle(
        &mut self,
        stream: &Arc<CudaStream>,
        g: Streams,
    ) -> Result<(), Qwen4Error> {
        let Some(which) = self.pending.take() else {
            return Ok(());
        };
        let output: &CudaSlice<f32> = match which {
            BlockOut::Embedding => &self.embedding,
            BlockOut::Gdn => self.gdn.projected().expect("the forward ran"),
            BlockOut::Attention => self.attn_scratch.projected(),
            BlockOut::Ffn => &self.ffn_out,
        };
        let inject = match which {
            BlockOut::Embedding => &self.zero_inject,
            _ => &self.inject,
        };
        self.q4
            .combine(
                stream,
                Streams { rank: 0, ..g },
                &mut self.residual,
                output,
                inject,
                self.rows,
            )
            .map_err(err)
    }

    /// The first launch of [`Self::mix`]: every stream's row of the
    /// residual under its RMS norm and `weight`, into `self.normalized`,
    /// with the combine left to it ([`Self::settle`]'s, in the same launch)
    /// applied to the residual first. With `reads_half`, where everything
    /// that contracts them contracts fp16, a wide pass writes them in fp16
    /// alone, where its projections read them ([`Normed::InResidual`]).
    ///
    /// The residual it leaves is not [`Self::settle`]'s to the last bit: a
    /// wide pass's kernel adds with a fused multiply-add, and that one's
    /// rounds twice.
    pub(super) fn normalize_streams(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &Qwen4Model,
        weight: &CudaSlice<f32>,
        reads_half: bool,
    ) -> Result<Normed, Qwen4Error> {
        let (t, g) = (self.rows, model.streams);
        let wide = g.wide();
        let half_tc = self.gdn.takes_tensor_cores(t) && self.gdn.half_gemm_enabled();
        match self.pending.take() {
            // The block output a combine left to this launch.
            Some(which) => {
                let inject = match which {
                    BlockOut::Embedding => &self.zero_inject,
                    _ => &self.inject,
                };
                let room = self.gdn.half_stage_buf_len() >= t * wide;
                if let (true, true, Some(kernels)) = (half_tc && reads_half, room, &self.wide) {
                    let (output, out_half) = match which {
                        BlockOut::Gdn => self.gdn.projected_and_half_stage_buf_mut(),
                        BlockOut::Embedding => {
                            self.gdn.half_stage_buf_mut().map(|h| (&self.embedding, h))
                        }
                        BlockOut::Attention => self
                            .gdn
                            .half_stage_buf_mut()
                            .map(|h| (self.attn_scratch.projected(), h)),
                        BlockOut::Ffn => self.gdn.half_stage_buf_mut().map(|h| (&self.ffn_out, h)),
                    }
                    .expect("the forward ran and the stage has room");
                    kernels
                        .combine_norm(
                            stream,
                            Streams { rank: 0, ..g },
                            &mut self.residual,
                            output,
                            inject,
                            weight,
                            &mut self.inv_rms,
                            out_half,
                            t,
                            model.eps,
                        )
                        .map_err(err)?;
                    return Ok(Normed::InResidual);
                }
                let output: &CudaSlice<f32> = match which {
                    BlockOut::Embedding => &self.embedding,
                    BlockOut::Gdn => self.gdn.projected().expect("the forward ran"),
                    BlockOut::Attention => self.attn_scratch.projected(),
                    BlockOut::Ffn => &self.ffn_out,
                };
                self.q4
                    .combine_norm(
                        stream,
                        Streams { rank: 0, ..g },
                        &mut self.residual,
                        output,
                        inject,
                        weight,
                        &mut self.normalized,
                        t,
                        model.eps,
                    )
                    .map_err(err)?;
            }
            None => self
                .q4
                .stream_norm(
                    stream,
                    g,
                    &self.residual,
                    weight,
                    &mut self.normalized,
                    t,
                    model.eps,
                )
                .map_err(err)?,
        }
        Ok(Normed::Rows)
    }

    /// One stream mixer: `self.residual` into `self.mixed`, and for a layer's
    /// mixer the injection weights into `self.inject`.
    ///
    /// `fused` lets a narrow pass take the two-launch form, which hands `on`
    /// the norm and nothing after it. `reader` is what contracts the output,
    /// which a wide pass writes in fp16 for it as well.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn mix(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &Qwen4Model,
        w: &MixerWeights,
        layer: usize,
        on: Waypoint<'_>,
        fused: bool,
        reader: Reader,
    ) -> Result<(), Qwen4Error> {
        let (t, g) = (self.rows, model.streams);
        let wide = g.wide();
        let half_tc = self.gdn.takes_tensor_cores(t) && self.gdn.half_gemm_enabled();
        // What an earlier mixer staged and nothing read, had its pass failed.
        self.gdn.set_input_staged(false);
        self.index_staged = false;
        self.moe.unstage_input();
        let reads_half = [Some(&w.down), w.inject.as_ref()]
            .into_iter()
            .flatten()
            .all(|m| match m {
                Matrix::Split(_) => true,
                Matrix::Stored(m) => m.half().is_some(),
            });
        let normed = self.normalize_streams(stream, model, &w.norm, reads_half)?;
        let prestaged_half = normed == Normed::InResidual;
        on("hc_norm", layer, &self.normalized);
        let inject = match &w.inject {
            None => Some(None),
            Some(Matrix::Split(rows)) => Some(Some(rows.matrix())),
            Some(Matrix::Stored(_)) => None,
        };
        if let (true, Some(step), Matrix::Split(down), Some(inject), Some(up)) =
            (fused, &self.step, &w.down, inject, &w.up_split)
        {
            step.mix_down(
                stream,
                g,
                down.matrix(),
                inject,
                &self.normalized,
                &mut self.bottleneck,
                &mut self.inject,
                t,
            )
            .map_err(err)?;
            step.mix_up(
                stream,
                g,
                up.matrix(),
                &self.bottleneck,
                &self.normalized,
                &mut self.mixed,
                t,
            )
            .map_err(err)?;
            return Ok(());
        }
        let inject_bf16 = match &w.inject {
            None => Some(None),
            Some(Matrix::Stored(rows)) if rows.ty == GgmlType::Bf16 => Some(Some(&rows.bytes)),
            _ => None,
        };
        if let (true, Some(step), Matrix::Stored(down), Some(inject)) =
            (fused, &self.step, &w.down, inject_bf16)
            && down.ty == GgmlType::Bf16
            && w.up.ty == GgmlType::Bf16
        {
            step.mix_down_bf16(
                stream,
                g,
                &down.bytes,
                inject,
                &self.normalized,
                &mut self.bottleneck,
                &mut self.inject,
                t,
            )
            .map_err(err)?;
            step.mix_up_bf16(
                stream,
                g,
                &w.up.bytes,
                &self.bottleneck,
                &self.normalized,
                &mut self.mixed,
                t,
            )
            .map_err(err)?;
            return Ok(());
        }
        // The bottleneck and the injection weights contract the same
        // activation: repacked or on the fp16 tensor cores, they share one
        // staging of it.
        match (&w.down, &w.inject) {
            (Matrix::Split(down), Some(Matrix::Split(inject))) => {
                if prestaged_half {
                    self.gdn
                        .project_repacked_prestaged(
                            stream,
                            wide,
                            t,
                            &mut [
                                (&down.q, &down.s, &mut self.bottleneck, g.rank),
                                (&inject.q, &inject.s, &mut self.inject, g.streams),
                            ],
                        )
                        .map_err(err)?;
                } else {
                    self.gdn
                        .project_repacked(
                            stream,
                            &self.normalized,
                            wide,
                            t,
                            &mut [
                                (&down.q, &down.s, &mut self.bottleneck, g.rank),
                                (&inject.q, &inject.s, &mut self.inject, g.streams),
                            ],
                        )
                        .map_err(err)?;
                }
            }
            (Matrix::Stored(down), Some(Matrix::Stored(inject)))
                if half_tc && down.half().is_some() && inject.half().is_some() =>
            {
                let dh = down.half().expect("checked above");
                let ih = inject.half().expect("checked above");
                if prestaged_half {
                    self.gdn
                        .project_half_prestaged(
                            stream,
                            wide,
                            t,
                            &mut [
                                (dh, &mut self.bottleneck, g.rank),
                                (ih, &mut self.inject, g.streams),
                            ],
                        )
                        .map_err(err)?;
                } else {
                    self.gdn
                        .project_half(
                            stream,
                            &self.normalized,
                            wide,
                            t,
                            &mut [
                                (dh, &mut self.bottleneck, g.rank),
                                (ih, &mut self.inject, g.streams),
                            ],
                        )
                        .map_err(err)?;
                }
            }
            (down, inject) => {
                for (matrix, out, rows) in [
                    (Some(down), &mut self.bottleneck, g.rank),
                    (inject.as_ref(), &mut self.inject, g.streams),
                ] {
                    match matrix {
                        None => {}
                        Some(Matrix::Split(m)) => {
                            if prestaged_half {
                                self.gdn
                                    .project_repacked_prestaged(
                                        stream,
                                        wide,
                                        t,
                                        &mut [(&m.q, &m.s, out, rows)],
                                    )
                                    .map_err(err)?;
                            } else {
                                self.gdn
                                    .project_repacked(
                                        stream,
                                        &self.normalized,
                                        wide,
                                        t,
                                        &mut [(&m.q, &m.s, out, rows)],
                                    )
                                    .map_err(err)?;
                            }
                        }
                        Some(Matrix::Stored(m)) if half_tc && m.half().is_some() => {
                            let mh = m.half().expect("checked above");
                            if prestaged_half {
                                self.gdn
                                    .project_half_prestaged(stream, wide, t, &mut [(mh, out, rows)])
                                    .map_err(err)?;
                            } else {
                                self.gdn
                                    .project_half(
                                        stream,
                                        &self.normalized,
                                        wide,
                                        t,
                                        &mut [(mh, out, rows)],
                                    )
                                    .map_err(err)?;
                            }
                        }
                        Some(Matrix::Stored(m)) => self
                            .gdn
                            .project(stream, m.view()?, &self.normalized, out, wide, rows, t)
                            .map_err(err)?,
                    }
                }
            }
        }
        self.q4
            .mix_bottleneck(stream, g, &mut self.bottleneck, t, g.rank)
            .map_err(err)?;
        if w.inject.is_some() {
            // The same `1 / streams` the bottleneck takes, and no SiLU.
            let linear = Streams { rank: 0, ..g };
            self.q4
                .mix_bottleneck(stream, linear, &mut self.inject, t, g.streams)
                .map_err(err)?;
            on("hc_inject", layer, &self.inject);
        }
        match w
            .up_split
            .as_ref()
            .filter(|_| self.gdn.takes_tensor_cores(t))
        {
            Some(up) => self
                .gdn
                .project_repacked(
                    stream,
                    &self.bottleneck,
                    g.rank,
                    t,
                    &mut [(&up.q, &up.s, &mut self.gate, wide)],
                )
                .map_err(err)?,
            None if half_tc && w.up.half().is_some() => self
                .gdn
                .project_half(
                    stream,
                    &self.bottleneck,
                    g.rank,
                    t,
                    &mut [(w.up.half().expect("checked above"), &mut self.gate, wide)],
                )
                .map_err(err)?,
            None => self
                .gdn
                .project(
                    stream,
                    w.up.view()?,
                    &self.bottleneck,
                    &mut self.gate,
                    g.rank,
                    wide,
                    t,
                )
                .map_err(err)?,
        }
        on("hc_gate", layer, &self.gate);
        match &self.wide {
            Some(kernels) if normed == Normed::InResidual => {
                let half = match reader {
                    Reader::Gdn => {
                        self.gdn.set_input_staged(true);
                        self.gdn.half_stage_buf_mut()
                    }
                    Reader::Attention => {
                        let half = self.half.as_mut().and_then(HalfStage::staged_mut);
                        self.index_staged = half.is_some();
                        half
                    }
                    Reader::Experts => self.moe.stage_input(),
                    Reader::Head => None,
                };
                kernels.mix_gate(
                    stream,
                    g,
                    &self.residual,
                    &w.norm,
                    &self.inv_rms,
                    &self.gate,
                    &mut self.mixed,
                    half,
                    t,
                )
            }
            _ => self
                .q4
                .mix_gate(stream, g, &self.normalized, &self.gate, &mut self.mixed, t),
        }
        .map_err(err)?;
        on("hc_mixed", layer, &self.mixed);
        Ok(())
    }
}
