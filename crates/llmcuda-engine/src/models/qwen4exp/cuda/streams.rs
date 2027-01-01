//! The residual streams: mixed before a block, combined after it.

use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream};
use llmcuda_cuda::kernels::qwen4::Streams;
use llmcuda_gguf::GgmlType;

use super::super::{Qwen4Error, err};
use super::model::{Matrix, MixerWeights, Qwen4Model};
use super::pass::{BlockOut, Qwen4Pass, Waypoint};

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
    /// applied to the residual first. Whether it wrote the rows in fp16 too,
    /// where a wide pass's projections read them.
    ///
    /// The residual it leaves is not [`Self::settle`]'s to the last bit: a
    /// wide pass's kernel adds with a fused multiply-add, and that one's
    /// rounds twice.
    pub(super) fn normalize_streams(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &Qwen4Model,
        weight: &CudaSlice<f32>,
    ) -> Result<bool, Qwen4Error> {
        let (t, g) = (self.rows, model.streams);
        let wide = g.wide();
        let half_tc = self.gdn.takes_tensor_cores(t) && self.gdn.half_gemm_enabled();
        let mut staged = false;
        match self.pending.take() {
            // The block output a combine left to this launch.
            Some(which) => {
                let inject = match which {
                    BlockOut::Embedding => &self.zero_inject,
                    _ => &self.inject,
                };
                // When wide prefill will immediately stage `self.normalized` to
                // fp16 for `gdn`'s `HalfStage`, write both fp32 and fp16 in one
                // fused launch.
                if half_tc && self.gdn.half_stage_buf_len() >= t * wide {
                    let (output, out_half): (&CudaSlice<f32>, &mut CudaSlice<u16>) = match which {
                        BlockOut::Gdn => self
                            .gdn
                            .projected_and_half_stage_buf_mut()
                            .expect("the forward ran and half stage is reserved"),
                        BlockOut::Embedding => (
                            &self.embedding,
                            self.gdn.half_stage_buf_mut().expect("checked above"),
                        ),
                        BlockOut::Attention => (
                            self.attn_scratch.projected(),
                            self.gdn.half_stage_buf_mut().expect("checked above"),
                        ),
                        BlockOut::Ffn => (
                            &self.ffn_out,
                            self.gdn.half_stage_buf_mut().expect("checked above"),
                        ),
                    };
                    self.select
                        .combine_norm_f16(
                            stream,
                            Streams { rank: 0, ..g },
                            &mut self.residual,
                            output,
                            inject,
                            weight,
                            &mut self.normalized,
                            out_half,
                            t,
                            model.eps,
                        )
                        .map_err(err)?;
                    staged = true;
                } else {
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
        Ok(staged)
    }

    /// One stream mixer: `self.residual` into `self.mixed`, and for a layer's
    /// mixer the injection weights into `self.inject`.
    ///
    /// `fused` lets a narrow pass take the two-launch form, which hands `on`
    /// the norm and nothing after it.
    pub(super) fn mix(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &Qwen4Model,
        w: &MixerWeights,
        layer: usize,
        on: Waypoint<'_>,
        fused: bool,
    ) -> Result<(), Qwen4Error> {
        let (t, g) = (self.rows, model.streams);
        let wide = g.wide();
        let half_tc = self.gdn.takes_tensor_cores(t) && self.gdn.half_gemm_enabled();
        let prestaged_half = self.normalize_streams(stream, model, &w.norm)?;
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
        self.q4
            .mix_gate(stream, g, &self.normalized, &self.gate, &mut self.mixed, t)
            .map_err(err)?;
        on("hc_mixed", layer, &self.mixed);
        Ok(())
    }
}
