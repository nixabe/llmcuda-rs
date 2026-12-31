use super::*;

fn target(architecture: &str, hip: bool) -> Target {
    Target {
        architecture: Some(architecture.to_owned()),
        mtp: architecture == "qwen35moe",
        hip: Some(hip),
    }
}

fn refused(target: &Target) -> Vec<String> {
    fields()
        .into_iter()
        .filter(|field| field.incompatible(target).is_some())
        .map(|field| field.id)
        .collect()
}

#[test]
fn nothing_is_incompatible_until_the_model_is_known() {
    assert!(refused(&Target::default()).is_empty());
}

#[test]
fn each_architecture_greys_out_the_others_options() {
    let has = |list: &[String], id: &str| list.iter().any(|x| x == id);
    let qwen36 = refused(&target("qwen35moe", false));
    for id in [
        "engram",
        "engram_table",
        "host_expert_layers",
        "host_expert_cache",
        "host_embeddings",
        "cache_type_swa",
        "mmproj_on_demand",
        "ctx_size_draft",
        "decision_max_tokens",
    ] {
        assert!(has(&qwen36, id), "{id} is not Qwen3.6's");
    }
    for id in ["mmproj", "spec_type", "spec_draft_n_max", "cache_ram"] {
        assert!(!has(&qwen36, id), "{id} is Qwen3.6's");
    }

    let inkling = refused(&target("inkling2_loop", true));
    for id in [
        "engram",
        "host_expert_layers",
        "host_expert_cache",
        "no_jinja",
    ] {
        assert!(has(&inkling, id), "{id} is not Inkling's");
    }
    for id in ["host_embeddings", "cache_type_swa", "mmproj", "spec_dflash"] {
        assert!(!has(&inkling, id), "{id} is Inkling's");
    }

    let qwen4 = refused(&target("qwen4exp", true));
    for id in [
        "mmproj",
        "image_max_tokens",
        "image_cache_ram",
        "mmproj_on_demand",
    ] {
        assert!(!has(&qwen4, id), "{id} is qwen4exp's on HIP");
        let cuda = refused(&target("qwen4exp", false));
        assert!(!has(&cuda, id), "{id} is qwen4exp's on CUDA");
    }
    for id in ["ctx_size_draft", "spec_ngram_n_max", "host_embeddings"] {
        assert!(has(&qwen4, id), "{id} is not qwen4exp's");
    }
    // Its MTP block drafts on either build, and nothing else does.
    for id in ["spec_type", "spec_draft_n_max", "spec_draft_p_min"] {
        assert!(!has(&qwen4, id), "{id} is qwen4exp's on HIP");
        assert!(
            !has(&refused(&target("qwen4exp", false)), id),
            "{id} on CUDA"
        );
    }
    let all = fields();
    let spec = all.iter().find(|f| f.id == "spec_type").expect("a field");
    let on_hip = target("qwen4exp", true);
    assert!(spec.choice_incompatible("ngram", &on_hip).is_some());
    assert!(spec.choice_incompatible("none", &on_hip).is_none());
    for id in [
        "engram",
        "engram_table",
        "host_expert_layers",
        "host_expert_cache",
        "cache_ram",
    ] {
        assert!(!has(&qwen4, id), "{id} is qwen4exp's on HIP");
    }
    // The table, the host experts and what they cache on the device
    // are the HIP build's alone.
    let on_cuda = refused(&target("qwen4exp", false));
    for id in ["engram_table", "host_expert_layers", "host_expert_cache"] {
        assert!(has(&on_cuda, id), "{id} is the HIP build's");
    }
    assert!(!has(&on_cuda, "engram"));
    // So is its DFlash2 drafter: the decoder and its file on HIP, on
    // a build that cannot be told, and not on CUDA.
    let unknown = Target {
        hip: None,
        ..on_hip.clone()
    };
    for takes in [&on_hip, &unknown] {
        assert!(spec.choice_incompatible("spec-dflash", takes).is_none());
        assert!(!has(&refused(takes), "spec_dflash"));
    }
    let cuda = target("qwen4exp", false);
    assert!(spec.choice_incompatible("spec-dflash", &cuda).is_some());
    assert!(has(&on_cuda, "spec_dflash"));
}

#[test]
fn a_choice_can_be_incompatible_on_its_own() {
    let all = fields();
    let field = |id: &str| all.iter().find(|f| f.id == id).expect("a field");
    let (spec, k) = (field("spec_type"), field("cache_type_k"));
    assert!(
        spec.choice_incompatible("draft-mtp", &target("inkling2_loop", true))
            .is_some()
    );
    assert!(
        spec.choice_incompatible("draft-mtp", &target("qwen35moe", false))
            .is_none()
    );
    // Its block is a file of its own, so the model's need not have one.
    let nemochonk = target("nemochonk", false);
    assert!(spec.choice_incompatible("draft-mtp", &nemochonk).is_none());
    assert!(field("spec_dflash").incompatible(&nemochonk).is_none());
    assert!(
        spec.choice_incompatible("ngram", &target("inkling2_loop", true))
            .is_none()
    );
    assert!(
        k.choice_incompatible("q8_0", &target("qwen35moe", false))
            .is_some()
    );
    assert!(
        k.choice_incompatible("q8_0", &target("qwen4exp", false))
            .is_some()
    );
    assert!(
        k.choice_incompatible("q8_0", &target("qwen4exp", true))
            .is_none()
    );
    assert!(
        k.choice_incompatible("f16", &target("qwen35moe", false))
            .is_none()
    );
}

#[test]
fn every_server_flag_has_a_field() {
    let fields = fields();
    let ids: Vec<&str> = fields.iter().map(|f| f.id.as_str()).collect();
    for id in [
        "model",
        "mmproj",
        "spec_type",
        "spec_dflash",
        "port",
        "cache_ram",
    ] {
        assert!(ids.contains(&id), "{id} missing from {ids:?}");
    }
    assert!(!ids.contains(&"help") && !ids.contains(&"version"));
}

#[test]
fn kinds_follow_the_parser() {
    let fields = fields();
    let get = |id: &str| fields.iter().find(|f| f.id == id).unwrap();
    assert_eq!(get("model").kind, Kind::Value { path: true });
    assert_eq!(get("port").kind, Kind::Value { path: false });
    assert_eq!(get("no_reasoning").kind, Kind::Flag);
    match &get("spec_type").kind {
        Kind::Choice(values) => {
            assert!(values.contains(&"spec-dflash".to_owned()));
            assert!(values.contains(&"none".to_owned()));
        }
        other => panic!("spec_type is {other:?}"),
    }
    match &get("cache_type_k").kind {
        Kind::Choice(values) => assert!(values.contains(&"q8_0".to_owned())),
        other => panic!("cache_type_k is {other:?}"),
    }
    assert!(get("api_key").secret);
}

#[test]
fn speculative_fields_follow_the_spec_type() {
    let fields = fields();
    let get = |id: &str| fields.iter().find(|f| f.id == id).unwrap();
    assert!(get("spec_dflash").applies("spec-dflash"));
    assert!(get("spec_dflash").applies("draft-mtp"));
    assert!(!get("spec_dflash").applies("ngram"));
    assert!(get("spec_ngram_map_k4v_size_n").applies("ngram-map-k4v"));
    assert!(!get("spec_ngram_map_k4v_size_n").applies("ngram-map-k"));
    assert!(get("spec_ngram_min").applies("ngram"));
    assert!(!get("spec_ngram_min").applies("ngram-simple"));
    assert!(get("port").applies("none"));
    // Every speculative field but the type itself is tied to a type.
    for field in fields
        .iter()
        .filter(|f| matches!(f.section, Section::Speculative | Section::Drafting))
    {
        assert!(
            field.id == "spec_type" || field.spec_types().is_some(),
            "{} is not tied to a spec type",
            field.id
        );
    }
}

#[test]
fn general_settings_sit_with_the_model_and_tuning_is_advanced() {
    let fields = fields();
    let get = |id: &str| fields.iter().find(|f| f.id == id).unwrap();
    for id in [
        "model",
        "mmproj",
        "total_context",
        "slots_per_worker",
        "cache_type_k",
    ] {
        assert_eq!(get(id).section, Section::Model, "{id}");
    }
    for id in ["cache_ram", "prefill_chunk", "token_budget", "watermark"] {
        assert!(get(id).section.advanced(), "{id}");
    }
    assert!(get("spec_ngram_min").section.advanced());
    assert!(!get("spec_dflash").section.advanced());
    assert_eq!(get("total_context").label, "Context size");
    assert_eq!(get("spec_ngram_min").label, "Ngram size min");
    // The model section opens with the model, in the listed order.
    let model: Vec<&str> = fields
        .iter()
        .filter(|f| f.section == Section::Model)
        .map(|f| f.id.as_str())
        .collect();
    assert_eq!(&model[..4], ["model", "mmproj", "alias", "total_context"]);
    // Nothing is left in "Other" today; a new flag would land there.
    assert!(
        fields.iter().all(|f| f.section != Section::Other),
        "{:?}",
        fields
            .iter()
            .filter(|f| f.section == Section::Other)
            .map(|f| &f.id)
            .collect::<Vec<_>>()
    );
}

#[test]
fn validation_uses_the_servers_parser() {
    assert!(validate(&["--port".into(), "8080".into()]).is_ok());
    let error = validate(&["--port".into(), "eighty".into()]).unwrap_err();
    assert!(error.contains("eighty"), "{error}");
    assert!(validate(&["--spec-type".into(), "bogus".into()]).is_err());
    assert!(validate(&["--cache-ram".into(), "8GiB".into()]).is_ok());
    assert!(validate(&["--cache-ram".into(), "8GG".into()]).is_err());
}
