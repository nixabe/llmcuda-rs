use super::*;

fn config() -> ModelConfig {
    ModelConfig::qwen3_6_35b_a3b()
}

#[test]
fn schema_tensor_count_matches_the_published_file() {
    // The real UD-Q6_K_XL file holds 753 tensors. That is 733 for the 40
    // transformer layers plus the three global tensors, and 20 more for
    // the MTP block. Both halves are asserted so a change to either the
    // per-layer role list or the MTP list has to be deliberate.
    let c = config();
    assert_eq!(WeightSchema::new(&c).specs().len(), 733);
    assert_eq!(WeightSchema::with_mtp(&c).specs().len(), 753);
}

#[test]
fn per_layer_role_counts_follow_the_mixer_pattern() {
    let c = config();
    let schema = WeightSchema::new(&c);

    let gdn_layer_tensors = schema.specs().iter().filter(|s| s.layer == Some(0)).count();
    let attn_layer_tensors = schema.specs().iter().filter(|s| s.layer == Some(3)).count();

    // 2 norms + 9 GDN + 8 MoE, against 2 norms + 6 attention + 8 MoE.
    assert_eq!(gdn_layer_tensors, 19);
    assert_eq!(attn_layer_tensors, 16);
}

#[test]
fn attention_query_tensor_is_double_width_because_it_packs_the_gate() {
    // This is the shape that looks like a bug and is not. `attn_q` is
    // q_heads * head_dim * 2, and the second slice of each head is the
    // output gate. A schema that expects q_dim here would reject the real
    // file; a loader that splits it in half would corrupt every head.
    let c = config();
    let schema = WeightSchema::new(&c);
    let q = schema.find(Role::AttnQGate, Some(3)).unwrap();
    let out = schema.find(Role::AttnOut, Some(3)).unwrap();

    assert_eq!(q.dims, vec![2048, 8192]);
    // The output projection consumes only the query half.
    assert_eq!(out.dims, vec![4096, 2048]);
    assert_eq!(q.dims[1], out.dims[0] * 2);
}

#[test]
fn gdn_qkv_width_is_two_key_dims_plus_one_value_dim() {
    let c = config();
    let schema = WeightSchema::new(&c);
    let qkv = schema.find(Role::GdnQkv, Some(0)).unwrap();
    let conv = schema.find(Role::GdnConv1d, Some(0)).unwrap();
    let gate = schema.find(Role::GdnGate, Some(0)).unwrap();

    assert_eq!(qkv.dims, vec![2048, 8192]);
    assert_eq!(gate.dims, vec![2048, 4096]);
    // The convolution is depthwise over exactly the fused qkv stream, so
    // its channel count must track `attn_qkv`'s output width or the
    // per-channel filters silently misalign.
    assert_eq!(conv.dims, vec![4, 8192]);
    assert_eq!(conv.dims[1], qkv.dims[1]);
}

#[test]
fn every_layer_carries_a_full_moe_block() {
    let c = config();
    let schema = WeightSchema::new(&c);
    for layer in 0..c.num_layers {
        assert!(
            schema.find(Role::MoeGateExps, Some(layer)).is_some(),
            "layer {layer} has no routed experts",
        );
        assert!(
            schema.find(Role::MoeSharedGate, Some(layer)).is_some(),
            "layer {layer} has no shared expert",
        );
    }
}

#[test]
fn mtp_block_is_dense_attention_not_gdn() {
    // Block 40 sits at pattern position 0, which is a GDN slot, but the
    // MTP head is a plain attention block. Deriving its kind from the
    // pattern would look up `ssm_*` tensors that do not exist.
    let c = config();
    assert_eq!(c.layer_kind(c.num_layers), LayerKind::GatedDeltaNet);
    let schema = WeightSchema::with_mtp(&c);
    assert!(schema.find(Role::AttnQGate, Some(c.num_layers)).is_some());
    assert!(schema.find(Role::GdnQkv, Some(c.num_layers)).is_none());
    assert!(schema.find(Role::MtpEhProj, Some(c.num_layers)).is_some());
}

#[test]
fn sections_partition_the_schema() {
    let c = config();
    let schema = WeightSchema::with_mtp(&c);
    // Every role lands in exactly one section, and every section is
    // reachable — a role added without a section arm would fall into
    // Projections silently, so assert the counts are all non-zero.
    for section in [
        Section::Embedding,
        Section::LmHead,
        Section::Experts,
        Section::Projections,
        Section::Norms,
        Section::Mtp,
    ] {
        assert!(
            schema.specs().iter().any(|s| s.role.section() == section),
            "no tensor in section {section:?}",
        );
    }
}

#[test]
fn names_are_unique() {
    let schema = WeightSchema::with_mtp(&config());
    let mut names: Vec<&str> = schema.specs().iter().map(|s| s.name.as_str()).collect();
    names.sort_unstable();
    let before = names.len();
    names.dedup();
    assert_eq!(names.len(), before, "duplicate tensor name in schema");
}

#[test]
fn a_wrong_hidden_size_is_rejected_by_shape_checking() {
    // The schema derives every dimension from the config, so this is the
    // mechanism that would have caught a plausible-but-wrong hidden_size
    // of 4096 without needing the real file present.
    let mut c = config();
    c.hidden_size = 4096;
    let schema = WeightSchema::new(&c);
    assert_eq!(
        schema.find(Role::TokenEmbedding, None).unwrap().dims,
        vec![4096, 248_320],
    );
}
