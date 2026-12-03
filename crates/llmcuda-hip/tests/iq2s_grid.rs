//! The IQ2_S codebook compiled into the decode GEMM
//! (`src/kernels/native/iq2s_grid.h`) is a copy of the one the CPU reference
//! and the prefill GEMM read (`llmcuda_kernels::iq2s_grid::IQ2S_GRID`). A
//! copy that drifted would decode the same file two ways; this holds the
//! two to each other, entry for entry. Needs no device.

use llmcuda_kernels::iq2s_grid::IQ2S_GRID;

const HEADER: &str = include_str!("../src/kernels/native/iq2s_grid.h");

#[test]
fn the_compiled_codebook_is_the_reference_codebook() {
    let body = HEADER
        .split_once('{')
        .and_then(|(_, rest)| rest.split_once('}'))
        .map(|(body, _)| body)
        .expect("the header holds one braced table");
    let entries: Vec<u64> = body
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| {
            let hex = s
                .strip_prefix("0x")
                .and_then(|s| s.strip_suffix("ull"))
                .unwrap_or_else(|| panic!("not an entry: {s}"));
            u64::from_str_radix(hex, 16).unwrap_or_else(|e| panic!("{s}: {e}"))
        })
        .collect();
    assert_eq!(entries.len(), IQ2S_GRID.len());
    for (index, (got, want)) in entries.iter().zip(IQ2S_GRID.iter()).enumerate() {
        assert_eq!(got, want, "entry {index}");
    }
}
