//! `nemochonk` metadata: made-up files with one thing wrong, and the real
//! `NemoChonk-Nano-95B-A7B-Preview` file.
//!
//! The real file's path defaults to the in-tree model directory and is
//! overridden by `LLMCUDA_NEMOCHONK_MODEL`. Without it those tests SKIP with
//! a printed message; per `AGENTS.md` a skipped test is not evidence the
//! loader is right.

use std::path::PathBuf;

use llmcuda_gguf::{GgmlType, GgufFile};
use llmcuda_model::{DeviceBackend, FfnConfig, ModelConfig, NemoConfig, NemoFfn};

const DEFAULT_PATH: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../models/NemoChonk-Nano-95B-A7B-Preview-GGUF/\
     NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf"
);

const ATTENTION: [u32; 8] = [3, 7, 12, 17, 22, 27, 32, 36];
const DENSE: [u32; 4] = [0, 1, 38, 39];
const BARE: [u32; 8] = [2, 6, 11, 16, 21, 26, 31, 35];

#[derive(Clone)]
enum Value {
    Uint(u32),
    Float(f32),
    Bool(bool),
    Text(&'static str),
    Uints(Vec<u32>),
}

/// The published metadata, over `blocks` blocks: the trunk's 40, and the
/// drafter's when there are 41.
fn published(blocks: u32) -> Vec<(String, Value)> {
    use Value::{Bool, Float, Text, Uint, Uints};
    let list = |value: u32, holds: &dyn Fn(u32) -> bool| {
        Uints(
            (0..blocks)
                .map(|i| if holds(i) { value } else { 0 })
                .collect(),
        )
    };
    let moe = |i: u32| i == 40 || !(DENSE.contains(&i) || BARE.contains(&i));
    let mut values = vec![("general.architecture".to_owned(), Text("nemochonk"))];
    for (key, value) in [
        ("block_count", Uint(blocks)),
        ("nextn_predict_layers", Uint(blocks - 40)),
        ("context_length", Uint(1_048_576)),
        ("embedding_length", Uint(3072)),
        ("vocab_size", Uint(262_144)),
        ("feed_forward_length", list(12_288, &|i| DENSE.contains(&i))),
        ("expert_feed_forward_length", list(4096, &moe)),
        ("attention.head_count", Uint(16)),
        (
            "attention.head_count_kv",
            list(1, &|i| i == 40 || ATTENTION.contains(&i)),
        ),
        ("attention.key_length", Uint(256)),
        ("attention.value_length", Uint(256)),
        ("attention.layer_norm_rms_epsilon", Float(1e-5)),
        ("attention.layer_norm_epsilon", Float(1e-6)),
        ("attention.indexer.head_count", Uint(4)),
        ("attention.indexer.key_length", Uint(128)),
        ("attention.indexer.top_k", Uint(2048)),
        ("expert_count", Uint(512)),
        ("expert_used_count", Uint(10)),
        ("expert_shared_count", Uint(1)),
        ("expert_weights_scale", Float(3.16)),
        ("expert_weights_norm", Bool(true)),
        ("expert_gating_func", Uint(2)),
        ("moe_latent_size", Uint(768)),
        ("ssm.conv_kernel", Uint(4)),
        ("ssm.group_count", Uint(24)),
        ("ssm.state_size", Uint(128)),
        ("ssm.time_step_rank", Uint(24)),
        ("ssm.inner_size", Uint(1536)),
        ("router_bias_space", Text("score")),
        ("hyper_connection.count", Uint(3)),
    ] {
        values.push((format!("nemochonk.{key}"), value));
    }
    values
}

fn load(values: &[(String, Value)]) -> Result<ModelConfig, String> {
    fn text(bytes: &mut Vec<u8>, text: &str) {
        bytes.extend((text.len() as u64).to_le_bytes());
        bytes.extend(text.as_bytes());
    }
    let mut bytes = b"GGUF".to_vec();
    bytes.extend(3u32.to_le_bytes());
    bytes.extend(0u64.to_le_bytes());
    bytes.extend((values.len() as u64).to_le_bytes());
    for (key, value) in values {
        text(&mut bytes, key);
        match value {
            Value::Uint(n) => {
                bytes.extend(4u32.to_le_bytes());
                bytes.extend(n.to_le_bytes());
            }
            Value::Float(n) => {
                bytes.extend(6u32.to_le_bytes());
                bytes.extend(n.to_le_bytes());
            }
            Value::Bool(v) => {
                bytes.extend(7u32.to_le_bytes());
                bytes.push(u8::from(*v));
            }
            Value::Text(s) => {
                bytes.extend(8u32.to_le_bytes());
                text(&mut bytes, s);
            }
            Value::Uints(v) => {
                bytes.extend(9u32.to_le_bytes());
                bytes.extend(4u32.to_le_bytes());
                bytes.extend((v.len() as u64).to_le_bytes());
                bytes.extend(v.iter().flat_map(|n| n.to_le_bytes()));
            }
        }
    }
    bytes.resize(bytes.len().next_multiple_of(32), 0);
    ModelConfig::from_gguf(&GgufFile::from_bytes(bytes).unwrap()).map_err(|e| e.to_string())
}

/// What both the made-up metadata and the real file must say.
fn assert_published(c: &ModelConfig) {
    assert_eq!(c.architecture, "nemochonk");
    assert_eq!((c.num_layers, c.hidden_size), (40, 3072));
    assert_eq!((c.vocab_size, c.native_context), (262_144, 1_048_576));
    let a = c.attention;
    assert_eq!(
        (a.q_heads, a.kv_heads, a.head_dim, a.rope_dim),
        (16, 1, 256, 0)
    );
    let g = c.gdn;
    assert_eq!((g.value_heads, g.qk_heads, g.head_dim), (24, 24, 128));
    let moe = c.moe().expect("experts");
    assert_eq!((moe.num_experts, moe.experts_per_token), (512, 10));
    assert_eq!((moe.shared_experts, moe.expert_intermediate), (1, 4096));

    let n: &NemoConfig = c.get().expect("nemochonk settings");
    for layer in 0..40 {
        assert_eq!(n.is_attention(layer), ATTENTION.contains(&layer), "{layer}");
        let ffn = if DENSE.contains(&layer) {
            NemoFfn::Dense
        } else if BARE.contains(&layer) {
            NemoFfn::None
        } else {
            NemoFfn::Moe
        };
        assert_eq!(n.ffn(layer), ffn, "{layer}");
    }
    assert!(matches!(c.ffn_for_layer(0), FfnConfig::Dense(d) if d.intermediate == 12_288));
    assert_eq!((n.streams, n.latent, n.value_dim), (3, 768, 64));
    assert_eq!((n.indexer_heads, n.indexer_head_dim), (4, 128));
    assert_eq!(n.sparse_budget, 2048);
    assert!(!n.bias_on_logits);
    assert_eq!(n.route_scale(), 3.16);
    assert_eq!((n.rms_eps(), n.layer_norm_eps()), (1e-5, 1e-6));
    assert_eq!(n.decay_min(), 0.0);

    assert_eq!((c.num_attention_layers(), c.num_gdn_layers()), (8, 32));
    // One key and one value head of 256 halves, eight layers.
    assert_eq!(c.kv_cache_bytes_per_token(), 8 * 1024);
    // 24 x (128 + 3 x (128 + 64)) channels of three rows, and 24 states of
    // 128 x 64, fp32.
    assert_eq!(n.conv_channels(&g), 16_896);
    assert_eq!(n.state_elements(&g), 196_608);
    assert_eq!(
        c.gdn_state_bytes_per_sequence(),
        32 * 4 * (3 * 16_896 + 196_608)
    );
}

#[test]
fn the_published_metadata_gives_the_published_geometry() {
    let trunk = load(&published(40)).unwrap();
    assert_published(&trunk);
    assert!(!trunk.has_mtp);
    // The drafter's file repeats the trunk's metadata and adds a block.
    let drafter = load(&published(41)).unwrap();
    assert_published(&drafter);
    assert!(drafter.has_mtp);
    assert_eq!(drafter.num_blocks(), 41);
}

#[test]
fn what_the_forward_does_not_compute_is_refused() {
    use Value::{Bool, Float, Text, Uint, Uints};
    for (key, value) in [
        ("block_count", Uint(41)),
        ("attention.head_count_kv", Uints(vec![2; 40])),
        ("attention.head_count_kv", Uint(1)),
        ("attention.value_length", Uint(128)),
        ("feed_forward_length", Uints(vec![12_288; 40])),
        ("expert_feed_forward_length", Uints(vec![0; 40])),
        ("expert_gating_func", Uint(1)),
        ("expert_shared_count", Uint(2)),
        ("expert_used_count", Uint(513)),
        ("expert_weights_norm", Bool(false)),
        ("expert_weights_scale", Float(f32::NAN)),
        ("router_bias_space", Text("probability")),
        ("hyper_connection.count", Uint(4)),
        ("ssm.conv_kernel", Uint(3)),
        ("ssm.time_step_rank", Uint(12)),
        ("ssm.state_size", Uint(64)),
        ("ssm.inner_size", Uint(3072)),
        ("attention.indexer.top_k", Uint(0)),
        ("moe_latent_size", Uint(0)),
    ] {
        let key = format!("nemochonk.{key}");
        let mut values = published(40);
        values.iter_mut().find(|(k, _)| *k == key).unwrap().1 = value;
        assert!(load(&values).is_err(), "{key}");
        values.retain(|(k, _)| *k != key);
        assert!(load(&values).is_err(), "{key} missing");
    }
}

#[test]
fn the_router_bias_and_the_decay_bound_are_read() {
    let mut values = published(40);
    let bias = values
        .iter_mut()
        .find(|(k, _)| k.ends_with("router_bias_space"));
    bias.unwrap().1 = Value::Text("logit");
    values.push(("nemochonk.ssm.decay_min".into(), Value::Float(-9.0)));
    let c = load(&values).unwrap();
    let n: &NemoConfig = c.get().unwrap();
    assert!(n.bias_on_logits);
    assert_eq!(n.decay_min(), -9.0);
}

/// Nothing serves it yet; the engine's registry must agree with this.
#[test]
fn cuda_alone_serves_it() {
    let c = load(&published(40)).unwrap();
    assert!(c.features(DeviceBackend::Cuda).is_some());
    assert_eq!(c.features(DeviceBackend::Hip), None);
}

fn open() -> Option<GgufFile> {
    let path = std::env::var_os("LLMCUDA_NEMOCHONK_MODEL")
        .map_or_else(|| PathBuf::from(DEFAULT_PATH), PathBuf::from);
    if !path.exists() {
        println!(
            "SKIPPED: model not found at {}; set LLMCUDA_NEMOCHONK_MODEL to override",
            path.display()
        );
        return None;
    }
    Some(GgufFile::open(&path).expect("the model parses as GGUF"))
}

#[test]
fn the_file_loads_as_the_published_geometry() {
    let Some(file) = open() else { return };
    assert_published(&ModelConfig::from_gguf(&file).expect("nemochonk metadata"));
}

/// Every tensor the forward reads is in the file at the shape the
/// configuration gives it, and the file has no other.
#[test]
fn every_tensor_is_where_the_configuration_puts_it() {
    let Some(file) = open() else { return };
    let c = ModelConfig::from_gguf(&file).unwrap();
    let n: &NemoConfig = c.get().unwrap();
    let moe = c.moe().unwrap();
    let h = u64::from(c.hidden_size);
    let s = u64::from(n.streams);
    let heads = u64::from(c.gdn.qk_heads);
    let (d, v) = (u64::from(c.gdn.head_dim), u64::from(n.value_dim));
    let steps = u64::from(NemoConfig::STEPS);
    let hd = u64::from(c.attention.head_dim);
    let qd = u64::from(c.attention.q_heads) * hd;
    let (ih, id) = (u64::from(n.indexer_heads), u64::from(n.indexer_head_dim));
    let (l, f) = (u64::from(n.latent), u64::from(moe.expert_intermediate));
    let e = u64::from(moe.num_experts);
    let vocab = u64::from(c.vocab_size);

    let mut expected: Vec<(String, Vec<u64>)> = vec![
        ("token_embd.weight".into(), vec![h, vocab]),
        ("output.weight".into(), vec![h, vocab]),
        ("output_norm.weight".into(), vec![h]),
        ("hc_head_read.weight".into(), vec![s]),
    ];
    for layer in 0..c.num_layers {
        let mut add = |name: &str, dims: &[u64]| {
            expected.push((format!("blk.{layer}.{name}"), dims.to_vec()));
        };
        add("attn_norm.weight", &[h]);
        add("hc_attn_read.weight", &[s]);
        add("hc_attn_write.weight", &[s]);
        add("hc_attn_mix.weight", &[s, s]);
        if n.is_attention(layer) {
            add("attn_q.weight", &[h, qd]);
            add("attn_k.weight", &[h, hd]);
            add("attn_v.weight", &[h, hd]);
            add("attn_output.weight", &[qd, h]);
            add("indexer.q_norm.weight", &[h]);
            add("indexer.q_norm.bias", &[h]);
            add("indexer.k_norm.weight", &[id]);
            add("indexer.k_norm.bias", &[id]);
            add("indexer.attn_q_b.weight", &[h, ih * id]);
            add("indexer.attn_k.weight", &[h, id]);
            add("indexer.proj.weight", &[h, ih]);
        } else {
            add("attn_q.weight", &[h, heads * d]);
            add("attn_k.weight", &[h, steps * heads * d]);
            add("attn_v.weight", &[h, steps * heads * v]);
            add("attn_output.weight", &[heads * v, h]);
            add("attn_gate.weight", &[h, heads * v]);
            let channels = u64::from(n.conv_channels(&c.gdn));
            add("ssm_conv1d.weight", &[4, channels]);
            add("ssm_alpha.weight", &[h, heads]);
            add("ssm_beta.weight", &[h, steps * heads]);
            add("ssm_a.weight", &[heads]);
            add("ssm_dt.bias", &[heads]);
            add("ssm_norm.weight", &[heads * v]);
        }
        if n.ffn(layer) == NemoFfn::None {
            continue;
        }
        add("ffn_norm.weight", &[h]);
        add("hc_ffn_read.weight", &[s]);
        add("hc_ffn_write.weight", &[s]);
        add("hc_ffn_mix.weight", &[s, s]);
        if n.ffn(layer) == NemoFfn::Dense {
            let wide = u64::from(n.dense_intermediate);
            add("ffn_up.weight", &[h, wide]);
            add("ffn_down.weight", &[wide, h]);
            continue;
        }
        add("hc_moe_read.weight", &[s]);
        add("ffn_pre_exp_norm.weight", &[h]);
        add("ffn_gate_inp.weight", &[h, e]);
        add("exp_probs_b.bias", &[e]);
        add("ffn_latent_down.weight", &[h, l]);
        add("ffn_latent_up.weight", &[l, h]);
        add("ffn_routed_norm.weight", &[l]);
        add("ffn_up_exps.weight", &[l, f, e]);
        add("ffn_down_exps.weight", &[f, l, e]);
        add("ffn_up_shexp.weight", &[h, f]);
        add("ffn_down_shexp.weight", &[f, h]);
    }
    for (name, dims) in &expected {
        let tensor = file.tensor(name).unwrap_or_else(|| panic!("no {name}"));
        assert_eq!(&tensor.dims, dims, "{name}");
    }
    assert_eq!(expected.len(), file.tensors().len());

    // The weights a card holds: all but the token embedding.
    let embedding = file.tensor("token_embd.weight").unwrap();
    assert_eq!(embedding.ggml_type, GgmlType::Bf16);
    let bytes: u64 = file.tensors().iter().map(|t| t.n_bytes).sum();
    println!(
        "{bytes} bytes of tensors, {} without the token embedding",
        bytes - embedding.n_bytes
    );
}
