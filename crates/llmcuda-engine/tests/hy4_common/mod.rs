//! Hy4.1-flash's shape without its file, and a stand-in for what its
//! passes leave a drafter.

use llmcuda_kernels::rng::Xorshift64Star as Rng;
use llmcuda_model::config::{AttentionConfig, FfnConfig, MoeConfig};
use llmcuda_model::{EngramStore, Hy4Config, ModelConfig, Settings};

pub const HIDDEN: usize = 3072;
pub const VOCAB: usize = 120_832;

/// The published model's sizes, as its GGUF states them, without the n-gram
/// embedding.
pub fn flash() -> ModelConfig {
    let mut c = ModelConfig::qwen3_6_35b_a3b();
    c.architecture = llmcuda_model::hy4::ARCHITECTURE;
    c.num_layers = 42;
    c.hidden_size = HIDDEN as u32;
    c.vocab_size = VOCAB as u32;
    c.pattern_period = 1;
    c.attention_offset = 0;
    c.attention = AttentionConfig {
        q_heads: 32,
        kv_heads: 1,
        head_dim: 256,
        rope_dim: 64,
    };
    c.ffn = FfnConfig::Moe(MoeConfig {
        num_experts: 512,
        experts_per_token: 16,
        shared_experts: 1,
        expert_intermediate: 1536,
    });
    c.settings = Settings::new(Hy4Config {
        // Sparse at 0, 1, 5, 9, ..., 41.
        sliding_layers: (0..42u32)
            .filter(|l| *l > 1 && l % 4 != 1)
            .fold(0, |m, l| m | 1 << l),
        sliding_window: 512,
        sliding_heads: 64,
        q_rank: 1024,
        kv_rank: 512,
        value_dim: 256,
        rope_base_bits: 1e7f32.to_bits(),
        sliding_rope_base_bits: 1e4f32.to_bits(),
        rope_sections: [12, 10, 10],
        rms_eps_bits: 1e-5f32.to_bits(),
        leading_dense: 1,
        dense_intermediate: 13_824,
        latent: 1536,
        route_scale_bits: 3.998f32.to_bits(),
        expert_clamp_bits: 10f32.to_bits(),
        streams: 4,
        stream_eps_bits: 1e-6f32.to_bits(),
        stream_magnitude_bits: 2f32.to_bits(),
        indexer_heads: 16,
        indexer_dim: 128,
        pool: 4,
        sparse_budget: 2048,
        engram: None,
        engram_store: EngramStore::Mapped(Default::default()),
        serving_pass_rows: Hy4Config::SERVING_PASS_ROWS,
    });
    c
}

/// A Q8_0 row a token of the vocabulary, elements of some 0.05.
pub fn embeddings(rng: &mut Rng) -> Vec<u8> {
    let blocks = VOCAB * HIDDEN / 32;
    let mut out = Vec::with_capacity(blocks * 34);
    for _ in 0..blocks {
        // Binary16 scales between 2^-11 and 2^-10.
        let scale: u16 = 0x1000 + rng.next_u32_below(0x400) as u16;
        out.extend(scale.to_le_bytes());
        for _ in 0..4 {
            // The one code Q8_0 never writes is -128.
            let codes = rng.next_u64().to_le_bytes();
            out.extend(codes.map(|c| if c == 0x80 { 0 } else { c }));
        }
    }
    out
}

/// A row of bf16 a token, elements of some 0.02.
pub fn head(rng: &mut Rng) -> Vec<u8> {
    let mut out = Vec::with_capacity(VOCAB * HIDDEN * 2);
    for _ in 0..VOCAB * HIDDEN / 4 {
        let bits = rng.next_u64();
        for i in 0..4 {
            let part = (bits >> (16 * i)) as u16;
            // Within 0.0157 to 0.0312, of either sign.
            let value = (part & 0x8000) | 0x3c80 | (part & 0x7f);
            out.extend(value.to_le_bytes());
        }
    }
    out
}
