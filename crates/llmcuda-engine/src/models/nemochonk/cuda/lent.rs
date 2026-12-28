//! What a card has of the other's layers for their narrow passes
//! ([`super::share`]), and what that takes: one list for the loader and for
//! the server's plan.

use core::ops::Range;

use llmcuda_cuda::comm::Wires;
use llmcuda_cuda::kernels::nemo::STACK_BLOCK;
use llmcuda_gguf::{GgmlType, GgufFile, TensorInfo};
use llmcuda_model::{ModelConfig, NemoConfig, NemoFfn};

use super::Res;
use super::dims::Dims;
use super::share::Sharing;

/// The part of a matrix's rows that stay with the card whose it is. More
/// than half: the other card's come by way of two launches and the link.
const OWN: (usize, usize) = (17, 32);
/// The fewest rows of a matrix worth sending for some of.
const LEAST: usize = 1024;

/// Of a matrix's `rows`, the first so many are contracted with by the card
/// that has its layer.
pub(super) fn own(rows: usize) -> usize {
    if rows < LEAST {
        return rows;
    }
    (rows * OWN.0 / OWN.1).next_multiple_of(STACK_BLOCK)
}

/// Whether `rows` rows of a format have a rest to lend: the stacked products
/// read blocks, eight rows of them at a time.
pub(super) fn has_rest(ty: GgmlType, rows: usize) -> bool {
    is_blocks(ty) && rows.is_multiple_of(8) && own(rows) < rows
}

fn is_blocks(ty: GgmlType) -> bool {
    !matches!(ty, GgmlType::F32 | GgmlType::Bf16)
}

/// The projections a mixer begins with, some rows of which are lent.
pub(super) fn projections(attends: bool) -> &'static [&'static str] {
    let all = &["attn_q", "attn_k", "attn_v", "attn_gate"];
    if attends { &all[..3] } else { all }
}

/// A dense block's matrices, some rows of which are lent.
pub(super) const DENSE: [&str; 2] = ["ffn_up", "ffn_down"];
/// The shared expert's, lent whole.
pub(super) const SHARED: [&str; 2] = ["ffn_up_shexp", "ffn_down_shexp"];
pub(super) const HEAD: &str = "output.weight";

/// Rows of a matrix as the file has it.
pub(super) fn rows_of(info: &TensorInfo) -> usize {
    info.dims.get(1).map_or(1, |&rows| rows as usize)
}

/// Device bytes on each of two cards of what it has for the other's passes,
/// their messages' room with it. `layers` are those of each, or `None` where
/// both have half of every one and only the head is one card's.
pub(in crate::models::nemochonk) fn bytes_for(
    file: &GgufFile,
    config: &ModelConfig,
    nemo: &NemoConfig,
    layers: Option<[Range<usize>; 2]>,
) -> Res<[u64; 2]> {
    let rest = |name: &str| {
        let info = file.tensor(name)?;
        let rows = rows_of(info);
        let lent = rows - own(rows);
        has_rest(info.ggml_type, rows).then(|| info.n_bytes * lent as u64 / rows as u64)
    };
    let whole = |name: &str| {
        let info = file.tensor(name)?;
        is_blocks(info.ggml_type).then_some(info.n_bytes)
    };
    let of_layer = |l: usize| -> u64 {
        let name = |s: &str| format!("blk.{l}.{s}.weight");
        let mixer = projections(nemo.is_attention(l as u32)).iter();
        let mixer: u64 = mixer.filter_map(|s| rest(&name(s))).sum();
        let block = match nemo.ffn(l as u32) {
            NemoFfn::None => Some(0),
            NemoFfn::Dense => DENSE.iter().map(|s| rest(&name(s))).sum(),
            NemoFfn::Moe => SHARED.iter().map(|s| whole(&name(s))).sum(),
        };
        mixer + block.unwrap_or(0)
    };
    let wires = Wires::bytes_for(Sharing::words(&Dims::new(config, nemo)?));
    let mut each = wires.map(|bytes| bytes as u64);
    // What a card has is of the other's layers. The head is the second's.
    for (l, card) in layers.into_iter().flat_map(|[a, b]| [(b, 0), (a, 1)]) {
        each[card] += l.map(of_layer).sum::<u64>();
    }
    each[0] += rest(HEAD).unwrap_or(0);
    Ok(each)
}
