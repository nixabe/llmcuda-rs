use super::*;
use crate::KvCacheType::{F16, Q8_0};

/// Hy4.1-flash's geometry, as its GGUF states it.
pub(crate) fn flash() -> ModelConfig {
    let mut c = ModelConfig::qwen3_6_35b_a3b();
    c.architecture = ARCHITECTURE;
    c.advertised_params = 0;
    c.num_layers = 42;
    c.hidden_size = 3072;
    c.vocab_size = 120_832;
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
        engram: Some(first_two_modules()),
        engram_store: EngramStore::Host,
        serving_pass_rows: Hy4Config::SERVING_PASS_ROWS,
    });
    c
}

/// The file's first two hashing layers, over an identity token map.
fn first_two_modules() -> Hy4Engram {
    Hy4Engram {
        layers: vec![1, 11],
        ngram: 3,
        heads_per_ngram: 8,
        row_dim: 96,
        table_rows: 660_006_416,
        pad_token: 120_002,
        visual_tokens: Arc::new([120_120, 120_124]),
        token_map: (0..120_832).collect(),
        multipliers: Arc::new([
            81_853_575_799_317,
            39_690_085_502_883,
            24_229_915_018_165,
            19_457_948_045_719,
            44_729_556_510_419,
            84_779_352_922_315,
        ]),
        head_offsets: Arc::new([
            0, 10312007, 20624028, 30936067, 41248136, 51560227, 61872348, 72184471, 82496618,
            92808795, 103120982, 113433189, 123745402, 134057631, 144369872, 154682121, 164994380,
            175306657, 185618940, 195931241, 206243584, 216555957, 226868354, 237180763, 247493216,
            257805673, 268118156, 278430663, 288743176, 299055707, 309368250, 319680817,
        ]),
        head_rows: Arc::new([
            10312007, 10312021, 10312039, 10312069, 10312091, 10312121, 10312123, 10312147,
            10312177, 10312187, 10312207, 10312213, 10312229, 10312241, 10312249, 10312259,
            10312277, 10312283, 10312301, 10312343, 10312373, 10312397, 10312409, 10312453,
            10312457, 10312483, 10312507, 10312513, 10312531, 10312543, 10312567, 10312571,
        ]),
    }
}

fn settings(c: &ModelConfig) -> &Hy4Config {
    c.get().unwrap()
}

#[test]
fn one_layer_in_four_is_sparse_and_so_are_the_first_two() {
    let c = flash();
    let h = settings(&c);
    let sparse: Vec<u32> = (0..42).filter(|&l| !h.is_sliding(l)).collect();
    assert_eq!(sparse, [0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41]);
    assert_eq!((c.num_attention_layers(), h.sliding_count(42)), (12, 30));
    assert_eq!((h.heads(&c, 1), h.heads(&c, 2)), (32, 64));
    assert_eq!((h.rope_base(1), h.rope_base(2)), (1e7, 1e4));
    assert!(matches!(c.ffn_for_layer(0), FfnConfig::Dense(d) if d.intermediate == 13_824));
    assert!(c.ffn_for_layer(1).moe().is_some());
}

/// A sparse layer keeps 576 elements a position and a quarter of a
/// 128-wide pool key; a sliding one keeps a ring.
#[test]
fn a_million_positions_take_fourteen_gibibytes() {
    let mut c = flash();
    assert_eq!(c.kv_cache_bytes_per_token(), 12 * (1152 + 64));
    let full = c.kv_cache_bytes_per_token() << 20;
    assert_eq!(full, 14_592 << 20);
    c.kv_cache = KvCacheTypes { k: Q8_0, v: Q8_0 };
    assert_eq!(c.kv_cache_bytes_per_token(), 12 * (612 + 64));
    let h = settings(&c);
    assert_eq!(h.ring_rows(), 512 + 2048);
    assert_eq!(h.sparse_bytes_per_token(&c, F16), 1216);
    // The rings stay binary16.
    assert_eq!(c.gdn_state_bytes_per_sequence(), 30 * 2560 * 1152);
    assert_eq!(h.picked_pools(), 511);
}

/// Against the same hash worked out in Python's unbounded integers, with the
/// file's own constants.
#[test]
fn rows_are_the_reference_hash() {
    let c = flash();
    let e = settings(&c).engram.as_ref().unwrap();
    let mut rows = [0; 16];
    e.rows(0, &[Some(119_999), Some(1234), Some(77)], &mut rows);
    assert_eq!(rows, ROWS_FULL);
    // A window that starts before the sequence is filled with the pad id.
    e.rows(1, &[Some(119_999), Some(1234), None], &mut rows);
    assert_eq!(rows, ROWS_SHORT);
    let mut padded = [0; 16];
    e.rows(1, &[Some(119_999), Some(1234), Some(120_002)], &mut padded);
    assert_eq!(rows, padded);
}

/// The rows of an image's and of a padding token's position do not count. A
/// token after an image hashes what the image stands under, and counts.
#[test]
fn an_image_position_has_no_rows_of_its_own() {
    let c = flash();
    let e = settings(&c).engram.as_ref().unwrap();
    for token in [120_002, 120_120, 120_124, 120_832] {
        assert!(!e.hashes(token), "{token}");
    }
    // Those that open and close it are tokens like any other.
    assert!([5, 120_118, 120_119, 120_121].iter().all(|&t| e.hashes(t)));
    let (mut after, mut pad) = ([0; 16], [0; 16]);
    e.rows(
        0,
        &[Some(120_119), Some(120_120), Some(120_120)],
        &mut after,
    );
    e.rows(0, &[Some(120_119), Some(120_002), Some(120_002)], &mut pad);
    assert_ne!(after, pad);
    assert_eq!(
        (e.module(1), e.module(11), e.module(2)),
        (Some(0), Some(1), None)
    );
}

const ROWS_FULL: [u32; 16] = [
    3435297, 19257747, 20844062, 40185855, 45673855, 55360073, 66754416, 75746670, 88303381,
    98335305, 112186211, 116376015, 132703399, 134869505, 147718738, 157275589,
];

const ROWS_SHORT: [u32; 16] = [
    166271811, 175931689, 193840527, 205421942, 212847330, 218573772, 230990553, 238197373,
    251113591, 268047989, 270124112, 278922183, 294248352, 305554794, 316343161, 329594557,
];
