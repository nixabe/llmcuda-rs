//! `muse-glimmer` metadata against the real `Muse-Glimmer-1.5-30B` file.
//!
//! The path defaults to the in-tree model directory and is overridden by
//! `LLMCUDA_MUSE_MODEL`. If the file is absent the tests SKIP with a printed
//! message; per `AGENTS.md` a skipped test is not evidence the loader is
//! right.

use std::path::PathBuf;

use llmcuda_gguf::{GgmlType, GgufFile};
use llmcuda_model::{FfnConfig, ModelConfig, MuseConfig};

const DEFAULT_PATH: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../models/Muse-Glimmer-1.5-30B-GGUF/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf"
);

fn open() -> Option<GgufFile> {
    let path = std::env::var_os("LLMCUDA_MUSE_MODEL")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(DEFAULT_PATH));
    if !path.exists() {
        println!(
            "SKIPPED: model not found at {}; set LLMCUDA_MUSE_MODEL to override",
            path.display()
        );
        return None;
    }
    Some(GgufFile::open(&path).expect("the model parses as GGUF"))
}

#[test]
fn the_file_loads_as_the_published_geometry() {
    let Some(file) = open() else { return };
    let c = ModelConfig::from_gguf(&file).expect("muse-glimmer metadata");
    assert_eq!(c.architecture, "muse-glimmer");
    assert_eq!(c.num_layers, 52);
    assert_eq!(c.hidden_size, 6656);
    assert_eq!(c.vocab_size, 202_048);
    assert_eq!(c.native_context, 1_048_576);
    assert_eq!(
        (
            c.attention.q_heads,
            c.attention.kv_heads,
            c.attention.head_dim
        ),
        (32, 2, 128)
    );
    assert!(matches!(c.ffn, FfnConfig::Dense(d) if d.intermediate == 19_968));
    let m: MuseConfig = c
        .get::<llmcuda_model::MuseConfig>()
        .copied()
        .expect("muse configuration");
    // [sliding, sliding, sliding, full] repeating, as the model card says.
    for layer in 0..52 {
        assert_eq!(m.is_sliding(layer), layer % 4 != 3, "layer {layer}");
    }
    assert_eq!(m.sliding_window, 2048);
    assert_eq!(m.rope_base(), 500_000.0);
    assert_eq!(m.rms_eps(), 1e-5);
    assert_eq!(m.softcap(), 20.0);
    // 1 / sqrt(26), as the file stores it.
    assert!((m.logit_scale() - 0.196_116_13).abs() < 1e-7);
    assert_eq!(c.kv_cache_bytes_per_token(), 13 * 1024);
}

/// Every matrix the forward reads is in the file at the shape the
/// configuration predicts, and nothing the forward does not read is.
#[test]
fn every_tensor_is_where_the_configuration_puts_it() {
    let Some(file) = open() else { return };
    let c = ModelConfig::from_gguf(&file).unwrap();
    let h = u64::from(c.hidden_size);
    let qd = u64::from(c.attention.q_heads * c.attention.head_dim);
    let kvd = u64::from(c.attention.kv_heads * c.attention.head_dim);
    let ff = u64::from(c.ffn.intermediate());
    let hd = u64::from(c.attention.head_dim);
    let v = u64::from(c.vocab_size);
    let mut expected: Vec<(String, Vec<u64>)> = vec![
        ("token_embd.weight".into(), vec![h, v]),
        ("output.weight".into(), vec![h, v]),
        ("output_norm.weight".into(), vec![h]),
    ];
    for l in 0..c.num_layers {
        let b = |s: &str| format!("blk.{l}.{s}.weight");
        expected.extend([
            (b("attn_norm"), vec![h]),
            (b("attn_q"), vec![h, qd]),
            (b("attn_k"), vec![h, kvd]),
            (b("attn_v"), vec![h, kvd]),
            (b("attn_gate"), vec![h, qd]),
            (b("attn_output"), vec![qd, h]),
            (b("attn_q_norm"), vec![hd]),
            (b("attn_k_norm"), vec![hd]),
            (b("post_attention_norm"), vec![h]),
            (b("ffn_norm"), vec![h]),
            (b("ffn_gate"), vec![h, ff]),
            (b("ffn_up"), vec![h, ff]),
            (b("ffn_down"), vec![ff, h]),
            (b("post_ffw_norm"), vec![h]),
        ]);
    }
    for (name, dims) in &expected {
        let t = file
            .tensor(name)
            .unwrap_or_else(|| panic!("{name} is missing"));
        assert_eq!(&t.dims, dims, "{name}");
        if dims.len() == 1 {
            assert_eq!(t.ggml_type, GgmlType::F32, "{name}");
        }
    }
    assert_eq!(file.tensors().len(), expected.len());
}
