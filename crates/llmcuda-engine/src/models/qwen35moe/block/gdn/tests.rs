#[test]
fn the_exact_token_ceiling_marks_the_end_of_the_row_tile_4_family() {
    // `SPLIT_PROJ_EXACT_TOKENS` promises that every split tile at or
    // below it keeps the GEMV's row grouping (row tile 4) — the property
    // verify windows rely on for bit-identity with one-token decode —
    // and that the next tile up genuinely abandons it (otherwise the
    // ceiling is stale and verify is chunking more finely than needed).
    for &(tokens, row_tile) in SPLIT_TILES.iter() {
        if tokens as usize <= SPLIT_PROJ_EXACT_TOKENS {
            assert_eq!(
                row_tile, 4,
                "split tile ({tokens}, {row_tile}) inside the exact family must keep row \
                     tile 4",
            );
        }
    }
    let first_past = SPLIT_TILES
        .iter()
        .find(|&&(t, _)| t as usize > SPLIT_PROJ_EXACT_TOKENS)
        .expect("a wider tile exists");
    assert_ne!(
        first_past.1, 4,
        "the first tile past SPLIT_PROJ_EXACT_TOKENS changes the row tile; if it no \
             longer does, raise the ceiling",
    );
}

#[test]
fn the_staged_q6_k_tiles_match_the_kernel() {
    // The launch sizes the grid's rows and the block's shared memory from
    // these; the kernel indexes rows and its stage from the instantiation
    // and the define.
    let src = GDN_BLOCK_SRC
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    for (slot, &tt) in QUANT_TILES.iter().enumerate() {
        let rows = Q6K_STAGED_ROWS[slot];
        assert!(
            src.contains(&format!(
                "GDN_PROJ_Q6K_STAGED(gdn_proj_q6_k_staged_t{tt}, {tt}, {rows})"
            )),
            "gdn_proj_q6_k_staged_t{tt} is not instantiated with {rows} rows a warp",
        );
    }
    assert!(src.contains("#define GDN_Q6K_STAGE_U2 105 "));
    assert_eq!(Q6K_STAGE_BYTES, 105 * 8);
    assert_eq!(Q6K_STAGE_ELEMENTS, 1024);
    // The widest block's stage must fit the 48 KiB a Turing block gets
    // without opting in.
    let widest = PROJ_WARPS as usize * *Q6K_STAGED_ROWS.iter().max().unwrap() as usize;
    assert!(widest * Q6K_STAGE_BYTES <= 48 * 1024);
}

#[test]
fn the_projection_tiles_match_the_kernel() {
    // NVRTC compiles from a string with no access to Rust constants, so
    // the tile width is spelled twice. If they drift, the launch grid
    // stops covering the token axis and the tail tokens are silently never
    // written — finite, plausible, wrong.
    for t in PROJ_TILES {
        assert!(
            GDN_BLOCK_SRC
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ")
                .contains(&format!(
                    "GDN_PROJ_TILED(gdn_proj_q8_0_t{t}, {t}, {})",
                    PROJ_ROWS[PROJ_TILES.iter().position(|&w| w == t).unwrap()],
                )),
            "the kernel must instantiate a {t}-wide tile, because \
                 `proj_tile_for` will try to launch one",
        );
    }
    // Below the widest declared tile, the chooser picks the *smallest*
    // tile that covers `tokens` in one slice — which can be wider than
    // `tokens`, deliberately, to avoid a second slice. `proj_tile_for` is
    // never called below 2 tokens: `project` special-cases `tokens == 1`
    // to the untiled kernel before this chooser is reached.
    for (tokens, want) in [
        (2usize, 2u32),
        (3, 4),
        (4, 4),
        (5, 8),
        (7, 8),
        (8, 8),
        (9, 16),
        (15, 16),
        (16, 16),
    ] {
        let (slot, tile) = proj_tile_for(tokens);
        assert_eq!(tile, PROJ_TILES[slot]);
        assert_eq!(
            tile, want,
            "{tokens} tokens should take the smallest tile that covers it in one slice",
        );
        assert!(
            tile as usize >= tokens,
            "{tokens} tokens chose a {tile}-wide tile that needs a second slice",
        );
    }
    // At and above the widest declared tile, no single tile covers
    // `tokens` any more, and the chooser falls back to the original
    // rule: the widest tile, however many slices that takes. Proven at
    // 128 and 512 tokens in `PROJ_ROWS`'s own sweep.
    for tokens in [17usize, 19, 31, 32, 128, 512] {
        let (slot, tile) = proj_tile_for(tokens);
        assert_eq!(tile, PROJ_TILES[slot]);
        assert_eq!(
            tile, 16,
            "{tokens} tokens is past every single-slice tile and must fall back to the widest",
        );
    }
}

use super::*;

fn geometry() -> GdnGeometry {
    GdnGeometry::from_config(&ModelConfig::qwen3_6_35b_a3b(), 19, 1e-6)
}

#[test]
fn the_geometry_derives_the_real_widths_from_model_config() {
    let g = geometry();
    assert_eq!(g.hidden, 2048);
    assert_eq!(g.head_dim, 128);
    assert_eq!(g.value_heads, 32);
    assert_eq!(g.qk_heads, 16);
    assert_eq!(g.conv_kernel, 4);
    assert_eq!(g.chunk_len, 64);
    // 2 * 16 * 128 + 32 * 128 — the width of `attn_qkv.weight`'s output and
    // of `ssm_conv1d.weight`'s channel count.
    assert_eq!(g.conv_dim(), 8192);
    assert_eq!(g.value_dim(), 4096);
    assert_eq!(g.key_dim(), 2048);
    // The fused stream is two key widths and one value width, which is
    // what makes the slice offsets in `gdn_split_qkv` a partition.
    assert_eq!(g.conv_dim(), 2 * g.key_dim() + g.value_dim());
    // Three carried inputs per channel, and 2 MiB of recurrent state.
    assert_eq!(g.conv_state_len(), 8192 * 3);
    assert_eq!(g.recurrent_state_len(), 32 * 128 * 128);
    assert_eq!(g.recurrent_state_len() * 4, 2 << 20);
}

#[test]
fn the_elementwise_grid_is_capped_so_it_stays_graph_capturable() {
    // A grid derived from `n` would change shape with the batch size and
    // break replay of a captured graph. The loop is grid-stride, so a
    // capped grid is still correct at any length.
    assert_eq!(elementwise_cfg(1).grid_dim.0, 1);
    assert_eq!(elementwise_cfg(256).grid_dim.0, 1);
    assert_eq!(elementwise_cfg(257).grid_dim.0, 2);
    assert_eq!(elementwise_cfg(1 << 30).grid_dim.0, 1024);
}
