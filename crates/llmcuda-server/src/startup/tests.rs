use std::ffi::{OsStr, OsString};

use clap::{CommandFactory, Parser};
use llmcuda_engine::{DEFAULT_SNAPSHOT_SLOTS_PER_WORKER, SnapshotArenaSize, Speculation};
use llmcuda_model::{DeviceBackend, EngramMapping, EngramStore};
use llmcuda_server::cli::{Args, SpecType};
use llmcuda_server::size;

use super::arguments::{
    gate_mtp, read_earlier_env, resolve_speculation, sampling_given, unset_empty_env,
};
use super::launch::sampling_over;
use super::memory::{checkpoints_for, default_arena, host_available_bytes};
use super::model::serving_options;

const MIB: usize = 1024 * 1024;

#[test]
fn a_checkpoint_budget_is_per_worker_and_stops_at_every_boundary() {
    // One slot of 200,000 at a boundary every 2,048: 98 of them.
    let (each, full) = (63 * MIB, 98);
    let gib = |n: u64| n << 30;
    let bought = |ram, workers| checkpoints_for(ram, Some(gib(16)), workers, each, full);
    assert_eq!(bought(Some(gib(2)), 1), 32);
    assert_eq!(bought(Some(gib(2)), 2), 16);
    assert_eq!(
        bought(Some(gib(8)), 1),
        full,
        "no more than there are boundaries"
    );
    assert_eq!(bought(Some(size::FULL_COVERAGE), 3), full);
    assert_eq!(bought(Some(0), 1), 0);
    // No size given: a quarter of what the host can spare, or nothing
    // when that cannot be read.
    assert_eq!(bought(None, 1), 65);
    assert_eq!(checkpoints_for(None, None, 1, each, full), 0);
}

#[test]
fn the_default_arena_floor_is_split_like_a_budget() {
    // inkling2_loop at one slot of 200,000: a state is three intervals.
    let (interval, state) = (64 * MIB, 205_165_568);
    let full = SnapshotArenaSize::covering(98, 1);
    let floor_bytes =
        SnapshotArenaSize::dense(DEFAULT_SNAPSHOT_SLOTS_PER_WORKER).bytes(interval, state);
    for available in [None, Some(floor_bytes)] {
        let arena = default_arena(available, 1, 1, interval, state, full);
        assert_eq!(arena.states, 8);
        assert_eq!(arena.intervals, 72);
        assert!(arena.bytes(interval, state) <= floor_bytes);
    }
    // Enough to spare: full coverage, and no more.
    let arena = default_arena(Some(64 << 30), 1, 1, interval, state, full);
    assert_eq!(arena, full);
}

#[test]
fn the_default_arena_floor_is_unchanged_for_three_qwen_slots() {
    let (interval, state) = (40 * MIB, 65_863_680);
    let full = SnapshotArenaSize::covering(198, 3);
    let arena = default_arena(None, 3, 3, interval, state, full);
    assert_eq!(
        arena,
        SnapshotArenaSize::dense(DEFAULT_SNAPSHOT_SLOTS_PER_WORKER)
    );
}

#[cfg(any(windows, target_os = "linux"))]
#[test]
fn host_memory_is_read() {
    assert!(host_available_bytes().is_some_and(|bytes| bytes > 0));
}

fn args(spec: SpecType) -> Args {
    Args::parse_from([
        "--spec-type",
        match spec {
            SpecType::None => "none",
            SpecType::Ngram => "ngram",
            SpecType::NgramSimple => "ngram-simple",
            SpecType::NgramMod => "ngram-mod",
            SpecType::NgramMapK => "ngram-map-k",
            SpecType::NgramMapK4v => "ngram-map-k4v",
            SpecType::DraftMtp => "draft-mtp",
            SpecType::SpecDflash => "spec-dflash",
        },
    ])
}

#[test]
fn an_empty_variable_reads_as_unset_except_the_api_key() {
    let blank = |name: &OsStr| {
        ["LLMCUDA_MMPROJ", "LLMCUDA_TEMPERATURE", "LLMCUDA_API_KEY"]
            .iter()
            .any(|blanked| name == *blanked)
            .then(OsString::new)
    };
    let command = unset_empty_env(Args::command(), blank);
    let env = |id: &str| {
        command
            .get_arguments()
            .find(|arg| arg.get_id() == id)
            .and_then(|arg| arg.get_env())
            .map(|name| name.to_owned())
    };
    assert_eq!(env("mmproj"), None);
    assert_eq!(env("temperature"), None);
    assert_eq!(env("api_key"), Some("LLMCUDA_API_KEY".into()));
    assert_eq!(env("spec_dflash"), Some("LLMCUDA_SPEC_DRAFT_MODEL".into()));
}

#[test]
fn every_flag_has_the_variable_of_its_name() {
    for arg in Args::command().get_arguments() {
        let long = arg.get_long().expect("every option has a long flag");
        if ["help", "version"].contains(&long) {
            continue;
        }
        let expected = match long {
            "alias" => "LLMCUDA_SERVED_MODEL_NAME".to_owned(),
            _ => format!("LLMCUDA_{}", long.replace('-', "_").to_uppercase()),
        };
        let env = arg.get_env().and_then(|name| name.to_str());
        assert_eq!(env, Some(expected.as_str()), "--{long}");
    }
}

#[test]
fn a_flag_without_a_value_is_switched_by_its_variable() {
    // clap's own reading of the variables needs the process's, so the
    // parsers are asked directly.
    for arg in Args::command().get_arguments() {
        if !matches!(arg.get_action(), clap::ArgAction::SetTrue) {
            continue;
        }
        let read = |value: &str| {
            let parser = arg.get_value_parser().clone();
            let command = clap::Command::new("x").arg(
                clap::Arg::new("v")
                    .long("v")
                    .action(clap::ArgAction::Set)
                    .value_parser(parser),
            );
            let matches = command.try_get_matches_from(["x", "--v", value]).ok()?;
            matches.get_one::<bool>("v").copied()
        };
        for (value, on) in [
            ("1", true),
            ("true", true),
            ("yes", true),
            ("0", false),
            ("off", false),
        ] {
            assert_eq!(read(value), Some(on), "{}={value}", arg.get_id());
        }
    }
}

/// Where the table lives and what is done for it to be in memory are asked
/// for apart, and the switches together or alone.
#[test]
fn the_n_gram_tables_place_and_its_hold_are_asked_for_apart() {
    let store = |flags: &[&str]| {
        let args = Args::parse_from(flags);
        serving_options(&args, DeviceBackend::Cuda, Speculation::None).ngram_table
    };
    let mapped = |preload, lock| EngramStore::Mapped(EngramMapping { preload, lock });
    assert_eq!(store(&[]), EngramStore::Host);
    let mmap = ["--engram", "mmap", "--engram-preload", "--engram-lock"];
    assert_eq!(store(&mmap[..2]), mapped(false, false));
    assert_eq!(store(&mmap[..3]), mapped(true, false));
    assert_eq!(store(&mmap), mapped(true, true));
    assert_eq!(
        store(&["--engram", "mmap", "--engram-lock"]),
        mapped(false, true)
    );
    // What they were called before.
    assert_eq!(store(&["--engram", "mapped"]), mapped(false, false));
    let preload = ["--engram", "mapped-preload", "--engram-lock"];
    assert_eq!(store(&preload[..2]), mapped(true, false));
    assert_eq!(store(&preload), mapped(true, true));
}

#[test]
fn earlier_names_still_work() {
    let args = Args::parse_from([
        "--total-context",
        "8192",
        "--spec-dflash",
        "d.gguf",
        "--spec-dflash-batched",
        "--spec-ngram-min",
        "3",
        "--spec-ngram-max",
        "5",
        "--served-model-name",
        "m",
    ]);
    assert_eq!(args.total_context, 8192);
    assert_eq!(args.spec_dflash, Some("d.gguf".into()));
    assert!(args.spec_dflash_batched);
    assert_eq!((args.spec_ngram_min, args.spec_ngram_max), (3, 5));
    assert_eq!(args.alias.as_deref(), Some("m"));

    let reads = |set: &'static [&str]| {
        let var = |name: &OsStr| set.iter().any(|s| name == *s).then(|| OsString::from("x"));
        let command = read_earlier_env(Args::command(), var);
        let arg = command
            .get_arguments()
            .find(|a| a.get_id() == "spec_dflash");
        arg.and_then(|a| a.get_env()).unwrap().to_owned()
    };
    assert_eq!(reads(&["LLMCUDA_DFLASH"]), "LLMCUDA_DFLASH");
    assert_eq!(reads(&[]), "LLMCUDA_SPEC_DRAFT_MODEL");
    // The name it has now wins.
    let both = &["LLMCUDA_DFLASH", "LLMCUDA_SPEC_DRAFT_MODEL"];
    assert_eq!(reads(both), "LLMCUDA_SPEC_DRAFT_MODEL");
}

#[test]
fn an_inverted_ngram_window_is_refused() {
    let mut inverted = args(SpecType::Ngram);
    inverted.spec_ngram_min = 5;
    inverted.spec_ngram_max = 3;
    assert!(resolve_speculation(&inverted).is_err());

    inverted.spec_ngram_min = 0;
    inverted.spec_ngram_max = 4;
    assert!(resolve_speculation(&inverted).is_err());
}

#[test]
fn an_ngram_window_longer_than_the_context_is_refused() {
    // It could never match, and `NgramConfig` would reject it further
    // down with a message that does not name the flag.
    let mut wide = args(SpecType::Ngram);
    wide.spec_ngram_max = wide.total_context as usize;
    assert!(resolve_speculation(&wide).is_err());
}

#[test]
fn the_ngram_variant_flags_enforce_llama_cpp_ranges() {
    let mut bad = args(SpecType::NgramSimple);
    bad.spec_ngram_simple_size_n = 0;
    assert!(resolve_speculation(&bad).is_err());
    let mut bad = args(SpecType::NgramSimple);
    bad.spec_ngram_simple_size_m = 1025;
    assert!(resolve_speculation(&bad).is_err());
    let mut bad = args(SpecType::NgramMod);
    bad.spec_ngram_mod_n_match = 0;
    assert!(resolve_speculation(&bad).is_err());
    let mut bad = args(SpecType::NgramMod);
    bad.spec_ngram_mod_n_min = 1025;
    assert!(resolve_speculation(&bad).is_err());
    let mut bad = args(SpecType::NgramMod);
    bad.spec_ngram_mod_n_max = 0;
    assert!(resolve_speculation(&bad).is_err());
    let mut bad = args(SpecType::NgramMapK);
    bad.spec_ngram_map_k_min_hits = 0;
    assert!(resolve_speculation(&bad).is_err());
    let mut bad = args(SpecType::NgramMapK4v);
    bad.spec_ngram_map_k4v_size_n = 2000;
    assert!(resolve_speculation(&bad).is_err());
}

#[test]
fn mtp_needs_both_the_cli_flag_and_available_tensors() {
    for available in [false, true] {
        for requested in [false, true] {
            let mut options = args(if requested {
                SpecType::DraftMtp
            } else {
                SpecType::None
            });
            gate_mtp(&mut options, available);
            let (drafts, mode) = resolve_speculation(&options).unwrap();
            if requested && available {
                assert_eq!(mode, Speculation::Mtp);
                assert!(drafts > 0);
            } else {
                assert_eq!(mode, Speculation::None);
                assert_eq!(drafts, 0);
            }
        }
    }
    let mut options = args(SpecType::Ngram);
    gate_mtp(&mut options, false);
    assert_eq!(
        resolve_speculation(&options),
        resolve_speculation(&args(SpecType::Ngram))
    );
}

#[test]
fn draft_mtp_resolves_to_the_mtp_speculation() {
    let (drafts, speculation) =
        resolve_speculation(&args(SpecType::DraftMtp)).expect("draft-mtp serves");
    assert_eq!(speculation, Speculation::Mtp);
    assert_eq!(
        drafts,
        llmcuda_sched::config::DEFAULT_DRAFT_TOKENS_PER_STEP,
        "the draft count must come from --spec-draft-n-max's default",
    );

    let mut zero = args(SpecType::DraftMtp);
    zero.spec_draft_n_max = 0;
    assert!(resolve_speculation(&zero).is_err());
}

/// A flag given wins, whatever its value; else the file; else the flag's
/// own default.
#[test]
fn the_files_sampling_fills_in_for_the_flags_not_given() {
    use clap::FromArgMatches;
    use llmcuda_engine::models::FileSampling;

    let own = FileSampling {
        temperature: Some(0.6),
        min_p: Some(0.005),
        ..FileSampling::default()
    };
    let defaults = |argv: &[&str]| {
        let mut matches = Args::command().get_matches_from(argv);
        let sampling_given = sampling_given(&matches);
        let args = Args::from_arg_matches_mut(&mut matches).unwrap();
        let args = Args {
            sampling_given,
            ..args
        };
        let s = sampling_over(&args, own);
        (s.temperature, s.top_p, s.min_p, s.top_k)
    };
    assert_eq!(defaults(&[]), (0.6, 1.0, 0.005, 0));
    // The flag's default, given.
    assert_eq!(defaults(&["--temperature", "1"]), (1.0, 1.0, 0.005, 0));
    assert_eq!(
        defaults(&["--min-p", "0", "--top-k", "9"]),
        (0.6, 1.0, 0.0, 9)
    );
}

/// A prompt has to get somewhere, whatever is kept for the sessions beside it.
#[test]
fn a_decode_share_leaves_the_prompt_some_of_the_time() {
    let share = |asked: &[&str]| Args::try_parse_from(asked).map(|args| args.decode_share);
    assert_eq!(share(&[]).unwrap(), None, "the model's own");
    assert_eq!(share(&["--decode-share", "0"]).unwrap(), Some(0));
    assert_eq!(share(&["--decode-share", "90"]).unwrap(), Some(90));
    for refused in ["91", "100", "-1", "half"] {
        assert!(share(&["--decode-share", refused]).is_err(), "{refused}");
    }
}
