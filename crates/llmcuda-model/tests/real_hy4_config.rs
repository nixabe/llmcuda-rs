//! `hy_v4_flash` metadata against the real Hy4.1-flash file.
//!
//! The path defaults to the in-tree model directory and is overridden by
//! `LLMCUDA_HY4_MODEL`. If the file is absent the tests SKIP with a printed
//! message; per `AGENTS.md` a skipped test is not evidence the loader is
//! right.

use std::path::PathBuf;

use llmcuda_gguf::GgufFile;
use llmcuda_model::{FfnConfig, Hy4Config, ModelConfig};

const DEFAULT_PATH: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../models/Hy4.1-flash-GGUF/Hy4.1-flash-IQ3_S-00001-of-00002.gguf"
);

fn open() -> Option<GgufFile> {
    let path = std::env::var_os("LLMCUDA_HY4_MODEL")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(DEFAULT_PATH));
    if !path.exists() {
        println!(
            "SKIPPED: model not found at {}; set LLMCUDA_HY4_MODEL to override",
            path.display()
        );
        return None;
    }
    Some(GgufFile::open(&path).expect("the model parses as GGUF"))
}

#[test]
fn the_file_loads_as_the_published_geometry() {
    let Some(file) = open() else { return };
    let c = ModelConfig::from_gguf(&file).expect("hy_v4_flash metadata");
    assert_eq!(
        (c.num_layers, c.hidden_size, c.vocab_size),
        (42, 3072, 120_832)
    );
    assert_eq!(c.native_context, 1 << 20);
    let FfnConfig::Moe(m) = c.ffn else {
        panic!("a mixture");
    };
    assert_eq!(
        (m.num_experts, m.experts_per_token, m.expert_intermediate),
        (512, 16, 1536)
    );
    let h: &Hy4Config = c.get().unwrap();
    for layer in 0..42 {
        let sparse = layer == 0 || layer % 4 == 1;
        assert_eq!(h.is_sliding(layer), !sparse, "layer {layer}");
        assert_eq!(h.heads(&c, layer), if sparse { 32 } else { 64 });
    }
    assert_eq!((h.q_rank, h.kv_rank, h.latent), (1024, 512, 1536));
    assert_eq!((h.sparse_budget, h.pool, h.sliding_window), (2048, 4, 512));
    assert_eq!((h.streams, h.stream_magnitude()), (4, 2.0));
    assert_eq!((h.expert_clamp(), h.route_scale()), (10.0, 3.998));
    let e = h.engram.as_ref().expect("n-gram embeddings");
    assert_eq!(e.layers, [1, 11, 21, 31]);
    assert_eq!(
        (e.heads(), e.width(), e.table_rows),
        (16, 1536, 660_006_416)
    );
    assert_eq!(e.token_map.len(), 120_832);
    // Every head's range is inside the table, and the ranges follow on.
    let mut next = 0;
    for (&at, &rows) in e.head_offsets.iter().zip(e.head_rows.iter()) {
        assert_eq!(at, next);
        next = at + rows;
    }
    assert_eq!(u64::from(next), e.table_rows);
}
