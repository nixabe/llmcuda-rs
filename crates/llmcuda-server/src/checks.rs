//! The command line held against what the model can be served with.
//!
//! What a model does not take is refused here, by flag, rather than at the
//! first request. Every rule reads the model's [`Features`]; none knows
//! which model it is.

use llmcuda_model::{
    Architecture, DeviceBackend, Features, KvCacheType, KvCacheTypes, ModelConfig, SplitMode,
};
use llmcuda_server::cli::{Args, EngramHome, SpecType};

/// A refusal: the preflight section it belongs to, and why.
#[derive(Debug)]
pub(crate) struct Refusal {
    pub section: &'static str,
    pub why: String,
}

/// What of `args` the model does not take on `backend`, if anything.
pub(crate) fn refusal(
    args: &Args,
    config: &ModelConfig,
    features: &Features,
    backend: DeviceBackend,
) -> Option<Refusal> {
    let name = config.architecture;
    let refuse = |section, why| Some(Refusal { section, why });
    // `flag` is for the models `has` accepts, and this is not one of them.
    let only = &|section: &'static str, flag: &str, what: &str, has: fn(&Features) -> bool| {
        refuse(
            section,
            format!(
                "{flag}: {what}, on {backend}, is for {}; the model is {name}",
                Architecture::listing(backend, has)
            ),
        )
    };

    if features.decisions && args.decision_max_tokens == 0 {
        return refuse("model", "--decision-max-tokens must be positive".to_owned());
    }
    if features.needs_template && args.no_jinja {
        return refuse(
            "model",
            format!("{name}: its chat format is its own template; --no-jinja is unsupported"),
        );
    }
    if args.slots_per_worker > features.max_slots {
        return refuse(
            "model",
            format!(
                "{name}: its decode step advances at most {0} sequences; use -s {0} or fewer",
                features.max_slots
            ),
        );
    }
    if !features.split.take(args.split_mode) {
        let (what, has): (_, fn(&Features) -> bool) = match args.split_mode {
            SplitMode::Layer => ("one model's layers spread over cards", |f| f.split.layer),
            _ => ("one model's every layer spread over cards", |f| {
                f.split.tensor
            }),
        };
        return only(
            "cards",
            &format!("--split-mode {}", args.split_mode),
            what,
            has,
        );
    }
    if args.mmproj.is_some() && !features.images {
        return only("vision", "--mmproj", "image input", |f| f.images);
    }
    if args.mmproj_on_demand && !features.vision_on_demand {
        return only(
            "model",
            "--mmproj-on-demand",
            "a vision tower on the device only while it encodes",
            |f| f.vision_on_demand,
        );
    }
    if args.host_embeddings && !features.host_embeddings {
        return only(
            "model",
            "--host-embeddings",
            "an embedding table in host memory",
            |f| f.host_embeddings,
        );
    }
    if args.engram != EngramHome::Host && !features.ngram_table {
        return only("model", "--engram", "placing the n-gram table", |f| {
            f.ngram_table
        });
    }
    for (flag, given) in [
        ("--engram-preload", args.engram_preload),
        ("--engram-lock", args.engram_lock),
    ] {
        if !given {
            continue;
        }
        if !features.ngram_table {
            let what = "holding a mapped n-gram table in memory";
            return only("model", flag, what, |f| f.ngram_table);
        }
        let instead = match args.engram {
            EngramHome::Mmap | EngramHome::MappedPreload => continue,
            EngramHome::Host => "`host` reads the table at startup into a locked copy of its own",
            EngramHome::Device => "`device` has the table in VRAM",
        };
        return refuse("model", format!("{flag} is for --engram mmap: {instead}"));
    }
    if args.engram_table.is_some() && !features.ngram_table_file {
        return only(
            "model",
            "--engram-table",
            "an n-gram table from a file of its own",
            |f| f.ngram_table_file,
        );
    }
    if args.cache_vram > 0 && !features.vram_checkpoints {
        return only(
            "cache",
            "--cache-vram",
            "checkpoints in the card's memory",
            |f| f.vram_checkpoints,
        );
    }
    drafting(args, features, name, only)
        .or_else(|| experts(args, config, features, only))
        .or_else(|| caches(args, features, name, only))
}

/// How a rule says that a flag is another model's.
type Only<'a> = &'a dyn Fn(&'static str, &str, &str, fn(&Features) -> bool) -> Option<Refusal>;

fn drafting(args: &Args, features: &Features, name: &str, only: Only<'_>) -> Option<Refusal> {
    let drafters = features.drafters;
    let taken = match args.spec_type {
        SpecType::None => true,
        // A file without the block is served without it, with a warning.
        SpecType::DraftMtp => true,
        SpecType::SpecDflash => drafters.trained,
        SpecType::Ngram
        | SpecType::NgramSimple
        | SpecType::NgramMod
        | SpecType::NgramMapK
        | SpecType::NgramMapK4v => drafters.ngram,
    };
    if features.mtp_file && args.spec_type == SpecType::DraftMtp && args.spec_dflash.is_none() {
        return Some(Refusal {
            section: "speculation",
            why: format!(
                "{name}'s MTP block is a file of its own: --spec-type draft-mtp needs \
                 --spec-draft-model <mtp-*.gguf>"
            ),
        });
    }
    if !taken {
        let mut kinds = Vec::new();
        if drafters.mtp {
            kinds.push("its MTP block (--spec-type draft-mtp)");
        }
        if features.mtp_file {
            kinds.push("its MTP block's file (--spec-type draft-mtp --spec-draft-model)");
        }
        if drafters.trained {
            kinds.push("a trained drafter (--spec-type spec-dflash)");
        }
        if drafters.ngram {
            kinds.push("its own n-grams (--spec-type ngram and its kin)");
        }
        return Some(Refusal {
            section: "speculation",
            why: format!("{name} drafts here only with {}", kinds.join(" or ")),
        });
    }
    let trained = matches!(args.spec_type, SpecType::SpecDflash);
    if args.spec_dflash_batched && !(features.batched_drafts && trained) {
        return only(
            "speculation",
            "--spec-draft-batched",
            "verifying drafts together, with --spec-type spec-dflash",
            |f| f.batched_drafts,
        );
    }
    if args.ctx_size_draft > 0 && !(features.draft_context && trained) {
        return only(
            "speculation",
            "--ctx-size-draft",
            "bounding the drafter's context, with --spec-type spec-dflash",
            |f| f.draft_context,
        );
    }
    None
}

fn experts(
    args: &Args,
    config: &ModelConfig,
    features: &Features,
    only: Only<'_>,
) -> Option<Refusal> {
    let layers = args.host_expert_layers;
    if layers == 0 {
        return None;
    }
    let refuse = |why| {
        Some(Refusal {
            section: "model",
            why,
        })
    };
    if !features.host_experts {
        return only(
            "model",
            &format!("--host-expert-layers {layers}"),
            "routed experts in host memory",
            |f| f.host_experts,
        );
    }
    if layers > config.num_layers {
        return refuse(format!(
            "--host-expert-layers {layers}: the model has {} layers",
            config.num_layers
        ));
    }
    let cache = args.host_expert_cache;
    let most = config.moe().map_or(0, |moe| moe.num_experts).min(256);
    if cache != 0 && (!cache.is_multiple_of(32) || cache > most) {
        return refuse(format!(
            "--host-expert-cache {cache}: 0, or a multiple of 32 up to {}",
            most / 32 * 32
        ));
    }
    None
}

fn caches(args: &Args, features: &Features, name: &str, only: Only<'_>) -> Option<Refusal> {
    if args.cache_type_swa != KvCacheType::F16 && !features.ring_q8 {
        return only(
            "cache",
            &format!("--cache-type-swa {}", args.cache_type_swa),
            "a format for sliding-window ring caches",
            |f| f.ring_q8,
        );
    }
    let types = KvCacheTypes {
        k: args.cache_type_k,
        v: args.cache_type_v,
    };
    if features.cache.take(types) {
        return None;
    }
    let flags = format!("--cache-type-k {} --cache-type-v {}", types.k, types.v);
    if features.cache.quantized() {
        return Some(Refusal {
            section: "cache",
            why: format!("{flags}: {name} takes the two together, both f16 or both q8_0"),
        });
    }
    only("cache", &flags, "a q8_0 KV cache", |f| f.cache.quantized())
}

#[cfg(test)]
mod tests {
    use clap::Parser;

    use super::*;

    #[test]
    fn a_split_is_refused_by_a_model_that_has_none() {
        for (architecture, backend) in [
            ("qwen35moe", DeviceBackend::Cuda),
            ("inkling2_loop", DeviceBackend::Hip),
        ] {
            for mode in ["layer", "tensor"] {
                let why = refused(architecture, backend, &["--split-mode", mode]).unwrap();
                assert!(why.contains(mode) && why.contains(architecture), "{why}");
            }
            assert_eq!(
                refused(architecture, backend, &["--split-mode", "none"]),
                None
            );
        }
        // And a mode that a model is not written for by one that has another.
        let nemochonk = |mode| refused("nemochonk", DeviceBackend::Cuda, &["--split-mode", mode]);
        assert_eq!(nemochonk("layer"), None);
        let why = nemochonk("tensor").unwrap();
        assert!(why.contains("hy_v4_flash"), "{why}");
    }

    fn refused(architecture: &str, backend: DeviceBackend, flags: &[&str]) -> Option<String> {
        let features = Architecture::named(architecture)
            .and_then(|a| a.features(backend))
            .expect("runs there");
        let config = ModelConfig {
            architecture: Architecture::named(architecture).unwrap().name,
            ..ModelConfig::default()
        };
        let args = Args::parse_from(flags);
        refusal(&args, &config, &features, backend).map(|r| format!("{}: {}", r.section, r.why))
    }

    #[test]
    fn the_defaults_are_refused_by_no_model() {
        for backend in [DeviceBackend::Cuda, DeviceBackend::Hip] {
            for architecture in &llmcuda_model::ARCHITECTURES {
                if architecture.features(backend).is_some() {
                    assert_eq!(refused(architecture.name, backend, &[]), None);
                }
            }
        }
    }

    #[test]
    fn what_a_model_does_not_take_is_refused_by_its_flag() {
        use DeviceBackend::{Cuda, Hip};
        for (architecture, backend, flags, names) in [
            (
                "qwen35moe",
                Cuda,
                &["--host-embeddings"][..],
                "inkling2_loop",
            ),
            ("qwen35moe", Cuda, &["--mmproj-on-demand"], "muse-glimmer"),
            ("qwen35moe", Cuda, &["--cache-type-k", "q8_0"], "k2-horizon"),
            (
                "qwen35",
                Cuda,
                &["--cache-type-swa", "q8_0"],
                "inkling2_loop",
            ),
            ("qwen35", Cuda, &["--engram", "device"], "qwen4exp"),
            ("qwen35", Cuda, &["--engram-lock"], "qwen4exp"),
            ("qwen4exp", Cuda, &["--engram-lock"], "--engram mmap"),
            (
                "hy_v4_flash",
                Cuda,
                &["--engram", "device", "--engram-preload"],
                "--engram mmap",
            ),
            ("k2-horizon", Cuda, &["--no-jinja"], "its own template"),
            ("inkling2_loop", Cuda, &["-s", "9"], "at most 8"),
            (
                "inkling2_loop",
                Hip,
                &["--cache-type-k", "q8_0"],
                "together",
            ),
            ("qwen35moe", Cuda, &["--cache-vram", "1GiB"], "muse-glimmer"),
            ("qwen4exp", Cuda, &["--spec-type", "ngram"], "MTP"),
            ("qwen4exp", Cuda, &["--host-expert-layers", "2"], "no model"),
            ("qwen4exp", Cuda, &["--engram-table", "x"], "no model"),
            ("muse-glimmer", Hip, &["--mmproj-on-demand"], "qwen4exp"),
            (
                "muse-glimmer",
                Cuda,
                &["--spec-draft-batched"],
                "spec-dflash",
            ),
            (
                "muse-glimmer",
                Cuda,
                &["--ctx-size-draft", "9"],
                "inkling2_loop",
            ),
        ] {
            let why = refused(architecture, backend, flags)
                .unwrap_or_else(|| panic!("{architecture} takes {flags:?}"));
            assert!(why.contains(names), "{architecture} {flags:?}: {why}");
        }
    }

    #[test]
    fn what_a_model_takes_is_not_refused() {
        use DeviceBackend::{Cuda, Hip};
        let q8 = &["--cache-type-k", "q8_0", "--cache-type-v", "q8_0"][..];
        for (architecture, backend, flags) in [
            ("k2-horizon", Cuda, &["--cache-type-k", "q8_0"][..]),
            ("inkling2_loop", Cuda, q8),
            ("qwen4exp", Hip, q8),
            ("muse-glimmer", Hip, q8),
            ("qwen4exp", Hip, &["--spec-type", "spec-dflash"]),
            ("qwen4exp", Hip, &["--host-expert-layers", "2"]),
            ("muse-glimmer", Cuda, &["--mmproj-on-demand"]),
            ("muse-glimmer", Cuda, &["--cache-vram", "12GiB"]),
            (
                "hy_v4_flash",
                Cuda,
                &["--split-mode", "layer", "--cache-vram", "1GiB"],
            ),
            ("qwen4exp", Hip, &["--cache-vram", "1GiB"]),
            ("qwen35", Cuda, &["--spec-type", "ngram-map-k"]),
        ] {
            assert_eq!(refused(architecture, backend, flags), None, "{flags:?}");
        }
    }
}
