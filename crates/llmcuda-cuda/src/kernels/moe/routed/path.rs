//! Which kernels a routed pass takes: a function of its width, the formats
//! of its three stacks and how the kernels were built, never of the routing.

use super::super::*;

/// The kernel of the gate and up projections.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum FfnPath {
    KqGemv((KqFormat, KqFormat)),
    Kq((KqFormat, KqFormat)),
    Community,
    Gemv,
    /// Both stacks' format, `Q6K` or `Q8_0`.
    Mma(ExpertQuant),
    Flat,
    Tiled,
}

/// The kernel of the down projection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum DownPath {
    KqGemv(KqFormat),
    Kq {
        format: KqFormat,
        /// The gate and up stage left its output quantized, a row a dispatch
        /// slot, in `iq`.
        staged: bool,
        /// And its block sums beside it.
        summed: bool,
    },
    Community,
    Gemv,
    Mma {
        staged: bool,
    },
    Flat,
    Tiled,
}

impl MoeKernels {
    /// The paths of one pass.
    pub(super) fn routed_paths(
        &self,
        gate: ExpertQuant,
        up: ExpertQuant,
        down: ExpertQuant,
    ) -> (FfnPath, DownPath) {
        let g = self.geometry;
        // `dequant_tile_ct` takes the format as a template parameter, so the
        // kernel is chosen by format here instead of a code being passed to a
        // kernel that branches on it. Only the two shipped formats have tuned
        // instantiations; a community format -- or a gate/up pair whose halves
        // disagree, which has no diagonal instantiation -- goes to the
        // `*_community` kernels, which keep a runtime ladder in a body nothing
        // on the shipped path links against.
        let ffn_community = self.force_community || gate != up || gate.is_community();
        let down_community = self.force_community || down.is_community();

        // One token is a GEMV, not a GEMM, and gets its own pair of kernels.
        // See `moe_expert_ffn_gemv` on why the tiled kernel's staging and
        // barriers are pure overhead at this shape.
        let gemv = g.max_tokens == 1;

        // The integer path needs both projections it fuses to be the *same*
        // format, and there is a kernel for each: Q6_K for blocks 0-38 and 40,
        // Q8_0 for block 39. A mixed pair has no kernel and takes the fp32
        // fallback, which no shipping file has ever produced.
        let mma_wide = self.mma.is_some() && g.max_tokens >= MMA_MIN_TOKENS && !self.exact_regime;
        let ffn_mma = match (gate, up) {
            (ExpertQuant::Q6K, ExpertQuant::Q6K) => Some(ExpertQuant::Q6K),
            (ExpertQuant::Q8_0, ExpertQuant::Q8_0) => Some(ExpertQuant::Q8_0),
            _ => None,
        }
        .filter(|_| mma_wide);

        // `1 < N <= MOE_NARROW_DECODE_MAX`: below the integer-tensor-core
        // threshold, where almost every dispatch bucket the batch touches
        // still holds exactly one live token. See `MOE_NARROW_DECODE_MAX`'s
        // own comment.
        // Community kernels write/read bucket order. Flat slot order is valid
        // only when both stages use the flat kernels; Q4_K_M mixes Q4_K
        // gate/up with Q6_K down and otherwise silently reads the wrong slots.
        let narrow = !gemv
            && ffn_mma.is_none()
            && !ffn_community
            && !down_community
            && (g.max_tokens <= MOE_NARROW_DECODE_MAX || self.exact_regime);

        // The community formats' own tensor-core kernels (`moe_kq`), on the
        // terms the tuned integer path runs on: a pass wide enough, and not
        // pinned to decode's arithmetic. Gate and up go together and hand
        // the down projection int8, so they take this path only when the
        // down stack has an integer kernel to receive it; the down
        // projection takes it for a community format, or to follow them.
        let kq_wide = self.kq.is_some()
            && self.mma.is_some()
            && g.max_tokens >= super::super::super::moe_kq::MIN_TOKENS
            && !self.exact_regime
            && !self.force_community;
        let ffn_formats = KqFormat::of(gate).zip(KqFormat::of(up));
        let kq_down_format = KqFormat::of(down).filter(|_| kq_wide);
        let kq_ffn = ffn_formats.filter(|_| {
            kq_wide && ffn_community && (kq_down_format.is_some() || down == ExpertQuant::Q8_0)
        });
        let kq_down = kq_down_format.filter(|_| down_community || kq_ffn.is_some());

        // A narrow pass in a community format: fp32, through kernels that
        // read a row's scales once and its indices as words. They walk an
        // expert's rows once a slot, which is the right trade only while a
        // dispatch block holds a slot or two.
        let kq_narrow = self.kq.is_some()
            && !self.force_community
            && g.max_tokens < super::super::super::moe_kq::MIN_TOKENS;
        let ffn_gemv = ffn_formats
            .filter(|&(fg, fu)| kq_narrow && ffn_community && fg.has_gemv() && fu.has_gemv());
        // The down projection takes them for a community format too, and
        // for Q6_K when it follows them at more than one token: the tuned
        // Q6_K kernel of that shape reads its input in slot order, which
        // these do not write.
        let down_gemv = KqFormat::of(down).filter(|f| {
            kq_narrow
                && f.has_down_gemv()
                && (down_community || (ffn_gemv.is_some() && g.max_tokens > 1))
        });

        let ffn = if let Some(formats) = ffn_gemv {
            FfnPath::KqGemv(formats)
        } else if let Some(formats) = kq_ffn {
            FfnPath::Kq(formats)
        } else if ffn_community {
            FfnPath::Community
        } else if gemv {
            FfnPath::Gemv
        } else if let Some(quant) = ffn_mma {
            FfnPath::Mma(quant)
        } else if narrow {
            FfnPath::Flat
        } else {
            FfnPath::Tiled
        };

        let staged = kq_ffn.is_some() || (self.fused_iq && ffn == FfnPath::Mma(ExpertQuant::Q6K));
        let down = if let Some(format) = down_gemv {
            DownPath::KqGemv(format)
        } else if let Some(format) = kq_down {
            DownPath::Kq {
                format,
                staged,
                summed: kq_ffn.is_some(),
            }
        } else if down_community {
            DownPath::Community
        } else if gemv {
            DownPath::Gemv
        } else if mma_wide && down == ExpertQuant::Q8_0 {
            // Gated on its *own* format: `ffn_down_exps` is Q8_0 where gate/up
            // are Q6_K, so the two halves of the block can legitimately
            // disagree about which arithmetic they use.
            DownPath::Mma { staged }
        } else if narrow {
            // `MMA_MIN_TOKENS` bounds the integer path here the same way it
            // bounds gate and up's, so at N<=4 neither can be taken.
            DownPath::Flat
        } else {
            DownPath::Tiled
        };
        (ffn, down)
    }
}
