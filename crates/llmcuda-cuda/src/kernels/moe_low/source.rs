//! The kernels' source for one shape and its layers' formats.

use std::fmt::Write;

use super::super::moe_kq::{FP16_PRIMS_SRC, INT_PRIMS_SRC};
use super::{LowActivation, LowFormats, LowShape};

/// Warps that share a row group's superblocks in a block of the narrow
/// projections: gate and up's, and down's. `ML_FN_DEAL`, `ML_DN_DEAL`.
pub(super) const FFN_DEAL: usize = 1;
pub(super) const DOWN_DEAL: usize = 2;

/// The names of the kernels a layer runs: narrow and wide, of its gate and
/// up, then of its down.
pub(super) struct Names {
    pub ffn: [String; 2],
    pub down: [String; 2],
}

pub(super) fn names(formats: &LowFormats) -> Names {
    let (gate, up) = (formats.gate.unwrap_or(formats.up).code(), formats.up.code());
    let down = formats.down.code();
    Names {
        ffn: [
            format!("ml_ffn_narrow_{gate}{up}"),
            format!("ml_ffn_wide_{gate}{up}"),
        ],
        down: [
            format!("ml_down_narrow_{down}"),
            format!("ml_down_wide_{down}"),
        ],
    }
}

pub(super) fn source(shape: &LowShape, activation: LowActivation, layers: &[LowFormats]) -> String {
    let (gated, limit) = match activation {
        LowActivation::SwigluClamp { limit } => (1, limit),
        LowActivation::ReluSquared => (0, 0.0),
    };
    let sums = layers
        .iter()
        .flat_map(|l| [l.gate, Some(l.up), Some(l.down)])
        .any(|f| f == Some(super::LowFormat::Q4K));
    let mut src = String::from("\n");
    for (name, value) in [
        ("ML_K", shape.hidden),
        ("ML_FF", shape.intermediate),
        ("ML_OUT", shape.output),
        ("ML_EXPERTS", shape.num_experts),
        ("ML_TOPK", shape.top_k),
        ("ML_GATED", gated),
        ("ML_CLAMPED", usize::from(limit > 0.0)),
        ("ML_SUMS", usize::from(sums)),
        ("ML_FN_DEAL", FFN_DEAL),
        ("ML_DN_DEAL", DOWN_DEAL),
    ] {
        let _ = writeln!(src, "#define {name} {value}");
    }
    let _ = writeln!(src, "#define ML_LIMIT {limit:?}f");
    for part in [
        INT_PRIMS_SRC,
        FP16_PRIMS_SRC,
        include_str!("prelude.cuh"),
        include_str!("decode.cuh"),
        include_str!("narrow.cuh"),
        include_str!("stage.cuh"),
        include_str!("wide.cuh"),
        include_str!("route.cuh"),
    ] {
        src.push_str(part);
    }
    let mut seen = std::collections::BTreeSet::new();
    for layer in layers {
        let names = names(layer);
        let up = layer.up.code();
        let gate = layer.gate.map_or(up, |g| g.code());
        let down = layer.down.code();
        for (macro_name, name, args) in [
            ("ML_FFN_NARROW", &names.ffn[0], format!("{gate}, {up}")),
            ("ML_FFN_WIDE", &names.ffn[1], format!("{gate}, {up}")),
            ("ML_DOWN_NARROW", &names.down[0], down.to_string()),
            ("ML_DOWN_WIDE", &names.down[1], down.to_string()),
        ] {
            if seen.insert(name.clone()) {
                let _ = writeln!(src, "{macro_name}({name}, {args})");
            }
        }
    }
    src
}
