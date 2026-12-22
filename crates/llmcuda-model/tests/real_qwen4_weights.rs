//! Resolve the `qwen4exp` schema against the real Qwen4-35B-A3B file.
//!
//! The counterpart of `real_model_weights.rs` for the architecture that adds
//! hyper-connection streams, an indexed sparse attention and the n-gram hash
//! embedding. [`WeightSchema`] derives every name and dimension from
//! [`ModelConfig`], so resolving with nothing missing and nothing unclaimed is
//! what says the config was read correctly — across both shards, since the
//! n-gram table is alone in the second.
//!
//! If the file is absent the test SKIPS with a printed message. A skipped
//! test is reported as skipped and is not evidence the schema is right.

use std::path::PathBuf;

use llmcuda_gguf::{GgmlType, GgufFile};
use llmcuda_model::config::ModelConfig;
use llmcuda_model::weights::{Role, Section, WeightSchema};

fn open() -> Option<GgufFile> {
    let Some(path) = std::env::var_os("LLMCUDA_QWEN4_MODEL").map(PathBuf::from) else {
        println!("SKIPPED: set LLMCUDA_QWEN4_MODEL to the first shard of a qwen4exp GGUF");
        return None;
    };
    Some(GgufFile::open(&path).expect("qwen4exp model must parse as a (split) GGUF v3"))
}

#[test]
fn the_qwen4_schema_resolves_against_the_real_file_with_nothing_unclaimed() {
    let Some(file) = open() else { return };
    let config = ModelConfig::from_gguf(&file).expect("GGUF geometry");
    assert_eq!(config.architecture, "qwen4exp");
    assert!(
        config.mtp_available(&file),
        "the file carries its MTP block"
    );
    let schema = WeightSchema::with_mtp(&config);

    let directory = match schema.resolve(&file) {
        Ok(d) => d,
        Err(errors) => {
            for e in &errors {
                eprintln!("  {e}");
            }
            panic!("{} tensor(s) did not match the schema", errors.len());
        }
    };
    assert_eq!(
        directory.len(),
        file.n_tensors(),
        "schema resolved {} tensors but the file holds {}",
        directory.len(),
        file.n_tensors(),
    );

    println!(
        "resolved {} tensors in {} shard(s), {:.2} GiB:",
        directory.len(),
        file.n_shards(),
        directory.total_bytes() as f64 / (1 << 30) as f64
    );
    for section in [
        Section::Embedding,
        Section::LmHead,
        Section::Experts,
        Section::Projections,
        Section::Norms,
        Section::Mtp,
        Section::Engram,
    ] {
        println!(
            "  {section:<12?} {:>10.3} GiB  {:>14} params",
            directory.section_bytes(section) as f64 / (1 << 30) as f64,
            directory.section_elements(section),
        );
    }
    for (ty, count, bytes) in directory.type_histogram() {
        println!(
            "  {:<7} {count:>4} tensors {:>9.3} GiB",
            ty.name(),
            bytes as f64 / (1 << 30) as f64
        );
    }
}

#[test]
fn the_qwen4_geometry_is_what_the_model_card_states() {
    let Some(file) = open() else { return };
    let c = ModelConfig::from_gguf(&file).expect("GGUF geometry");
    assert_eq!(
        (c.num_layers, c.hidden_size, c.vocab_size),
        (40, 2048, 248_320)
    );
    assert_eq!((c.pattern_period, c.attention_offset), (4, 3));
    assert_eq!(
        (c.gdn.value_heads, c.gdn.qk_heads, c.gdn.head_dim),
        (32, 16, 128)
    );
    let a = c.attention;
    assert_eq!(
        (a.q_heads, a.kv_heads, a.head_dim, a.rope_dim),
        (16, 2, 256, 64)
    );
    let m = c.moe().expect("routed");
    assert_eq!(
        (m.num_experts, m.experts_per_token, m.expert_intermediate),
        (256, 8, 512)
    );
    assert_eq!(c.native_context, 1_048_576);
    assert!(c.has_mtp);

    let q = c
        .get::<llmcuda_model::Qwen4Config>()
        .copied()
        .expect("qwen4exp additions");
    assert_eq!((q.streams, q.mixer_rank), (4, 256));
    assert_eq!((q.indexer_heads, q.indexer_head_dim), (4, 128));
    assert_eq!((q.sparse_budget, q.sparse_block), (2048, 4));

    let e = q.engram.expect("n-gram embedding");
    assert_eq!(
        (e.layer, e.ngram, e.heads_per_ngram, e.conv_kernel),
        (1, 3, 8, 4)
    );
    assert_eq!((e.heads(), e.row_dim, e.embedding_dim()), (16, 128, 2048));
    assert_eq!(e.conv_history(), 9);
    // The model card's "10,000,000" is per head; sixteen prime-sized ranges.
    assert!(
        e.head_rows[..16]
            .iter()
            .all(|&r| (10_000_000..10_001_000).contains(&r))
    );
    assert!(e.min_rows() <= e.table_rows);
    assert_eq!(e.table_rows, 160_003_584);

    let table = file.tensor(Role::EngramTable.suffix()).expect("table");
    assert_eq!(table.ggml_type, GgmlType::Iq4Nl);
}
