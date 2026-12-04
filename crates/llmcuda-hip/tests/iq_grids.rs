//! The IQ codebooks compiled into the ggml-format products
//! (`src/kernels/native/iq_grids.h`) are copies of the ones the CPU
//! reference decodes with (`llmcuda_kernels::iq_grids`). A copy that drifted
//! would decode the same file two ways; this holds each table to its
//! original, entry for entry. Needs no device.

use llmcuda_kernels::iq_grids::{
    IQ1S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID, KSIGNS_IQ2XS,
};

const HEADER: &str = include_str!("../src/kernels/native/iq_grids.h");

/// The entries of the header's table `name`, in order.
fn table(name: &str) -> Vec<u64> {
    let at = HEADER
        .find(&format!("{name}["))
        .unwrap_or_else(|| panic!("the header has no table {name}"));
    let body = HEADER[at..]
        .split_once('{')
        .and_then(|(_, rest)| rest.split_once('}'))
        .map(|(body, _)| body)
        .expect("a braced table");
    body.split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| {
            let hex = s
                .strip_prefix("0x")
                .unwrap_or_else(|| panic!("not an entry: {s}"))
                .trim_end_matches(['u', 'l']);
            u64::from_str_radix(hex, 16).unwrap_or_else(|e| panic!("{s}: {e}"))
        })
        .collect()
}

fn same(name: &str, want: impl IntoIterator<Item = u64>) {
    let got = table(name);
    let want: Vec<u64> = want.into_iter().collect();
    assert_eq!(got.len(), want.len(), "{name}: length");
    for (index, (g, w)) in got.iter().zip(&want).enumerate() {
        assert_eq!(g, w, "{name}: entry {index}");
    }
}

#[test]
fn every_compiled_codebook_is_the_reference_codebook() {
    same("hg_iq2xxs_grid", IQ2XXS_GRID);
    same("hg_iq2xs_grid", IQ2XS_GRID);
    same("hg_iq3xxs_grid", IQ3XXS_GRID.map(u64::from));
    same("hg_iq3s_grid", IQ3S_GRID.map(u64::from));
    same("hg_iq1s_grid", IQ1S_GRID);
    same("hg_ksigns_iq2xs", KSIGNS_IQ2XS.map(u64::from));
}
