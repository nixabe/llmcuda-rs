//! The kernels' source for one shape and its layers' formats.

use std::fmt::Write;

use super::super::moe_kq::{FP16_PRIMS_SRC, INT_PRIMS_SRC};
use super::{LowActivation, LowFormat, LowFormats, LowShape};

/// Rows of gate and up a block of the narrow path contracts, sixteen a warp.
/// `ML_FN_ROWS`.
pub(super) const FFN_ROWS: usize = 64;
/// Warps that share the superblocks of a block's sixteen rows of its down
/// projection. `ML_DN_WARPS`.
pub(super) const DOWN_WARPS: usize = 2;

/// Threads of a block of the wide path's launch over weights of `a` and `b`:
/// 256 over the sixteens of rows a warp has. Mirrors `ml_sets`, `wide.cuh`,
/// which has why.
pub(super) fn wide_threads(a: LowFormat, b: LowFormat) -> usize {
    if a.has_codebook() && b.has_codebook() {
        128
    } else {
        256
    }
}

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
        .any(|f| f == Some(LowFormat::Q4K));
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
        ("ML_FN_ROWS", FFN_ROWS),
        ("ML_DN_WARPS", DOWN_WARPS),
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
