//! The command line, and what it asks of drafting.

use std::ffi::{OsStr, OsString};
use std::path::Path;

use clap::parser::ValueSource;
use clap::{ArgMatches, CommandFactory, FromArgMatches};
use llmcuda_engine::Speculation;
use llmcuda_server::cli::{Args, SamplingGiven, SpecType};
use tracing::warn;

/// Variables that had another name, `(now, earlier)`.
const EARLIER_ENV: [(&str, &str); 3] = [
    ("LLMCUDA_SPEC_DRAFT_MODEL", "LLMCUDA_DFLASH"),
    ("LLMCUDA_SPEC_DRAFT_BATCHED", "LLMCUDA_DFLASH_BATCHED"),
    ("LLMCUDA_TEMPERATURE", "LLMCUDA_TEMP"),
];

/// Parse the command line, reading an empty `LLMCUDA_*` variable as unset and
/// one by its earlier name as the one it is now.
pub(crate) fn parse_args(argv: Vec<String>) -> Args {
    let var = |name: &OsStr| std::env::var_os(name);
    let command = unset_empty_env(read_earlier_env(Args::command(), var), var);
    let mut matches = command.get_matches_from(argv);
    let sampling_given = sampling_given(&matches);
    let args = Args::from_arg_matches_mut(&mut matches)
        .unwrap_or_else(|e| e.format(&mut Args::command()).exit());
    Args {
        sampling_given,
        ..args
    }
}

/// The sampling flags whose value is not their default's.
pub(super) fn sampling_given(matches: &ArgMatches) -> SamplingGiven {
    let given = |id: &str| {
        let source = matches.value_source(id);
        source.is_some_and(|source| source != ValueSource::DefaultValue)
    };
    SamplingGiven {
        temperature: given("temperature"),
        top_p: given("top_p"),
        min_p: given("min_p"),
        top_k: given("top_k"),
    }
}

/// Attach a flag to its variable's earlier name where only that one is set.
pub(super) fn read_earlier_env(
    command: clap::Command,
    var: impl Fn(&OsStr) -> Option<OsString>,
) -> clap::Command {
    let set = |name: &str| var(OsStr::new(name)).is_some_and(|value| !value.is_empty());
    command.mut_args(|arg| {
        let earlier = EARLIER_ENV
            .iter()
            .find(|(now, earlier)| {
                arg.get_env() == Some(OsStr::new(now)) && !set(now) && set(earlier)
            })
            .map(|&(now, earlier)| {
                warn!("{earlier} is now {now}; the earlier name still works");
                earlier
            });
        match earlier {
            Some(earlier) => arg.env(earlier),
            None => arg,
        }
    })
}

/// Detach every flag whose variable is set but empty from that variable, so
/// the flag falls back to its default. A compose file blanks a variable to
/// switch its feature off (`LLMCUDA_MMPROJ: ""` for a model with no
/// projector), and clap would otherwise take the blank as the flag's value
/// and reject it as an empty path, number or choice.
///
/// `LLMCUDA_API_KEY` keeps its empty value: a key that failed to load must
/// not quietly become "accept every caller".
pub(super) fn unset_empty_env(
    command: clap::Command,
    var: impl Fn(&OsStr) -> Option<OsString>,
) -> clap::Command {
    command.mut_args(|arg| {
        let empty = arg.get_env().is_some_and(|name| {
            name != "LLMCUDA_API_KEY" && var(name).is_some_and(|value| value.is_empty())
        });
        if empty {
            arg.env(None::<&'static str>)
        } else {
            arg
        }
    })
}

/// Rewrite the two-letter shorts clap cannot express (`-pc`, `-sm`) into
/// their long forms before parsing. Both bare and `=value` forms are handled.
pub(crate) fn expand_two_letter_shorts(args: Vec<String>) -> Vec<String> {
    args.into_iter()
        .map(|arg| {
            for (short, long) in [
                ("-pc", "--prefill-chunk"),
                ("-tb", "--token-budget"),
                // llama.cpp's spellings. Without this clap would read `-ctk`
                // as `-c tk`, the total context.
                ("-ctk", "--cache-type-k"),
                ("-ctv", "--cache-type-v"),
                ("-sm", "--split-mode"),
            ] {
                if arg == short {
                    return long.to_owned();
                }
                if let Some(value) = arg.strip_prefix(short)
                    && let Some(value) = value.strip_prefix('=')
                {
                    return format!("{long}={value}");
                }
            }
            arg
        })
        .collect()
}

/// llama.cpp's range for every `--spec-ngram-*` size argument.
fn ngram_size_in_range(value: u32, flag: &str) -> Result<(), String> {
    if value == 0 || value > 1024 {
        return Err(format!(
            "{flag} {value} must be between 1 and 1024 inclusive"
        ));
    }
    Ok(())
}

/// llama.cpp's bound for every `--spec-ngram-*-min-hits` argument.
fn min_hits_at_least_one(value: u32, flag: &str) -> Result<(), String> {
    if value == 0 || value > u32::from(u16::MAX) {
        return Err(format!("{flag} {value} must be between 1 and 65535"));
    }
    Ok(())
}

/// Resolve `--spec-type` and its family into the draft count the scheduler
/// must budget for and the decoder a worker will run.
pub(crate) fn resolve_speculation(args: &Args) -> Result<(u32, Speculation), String> {
    if args.spec_draft_n_min > args.spec_draft_n_max {
        return Err(format!(
            "--spec-draft-n-min {} exceeds --spec-draft-n-max {}: every draft would be dropped",
            args.spec_draft_n_min, args.spec_draft_n_max
        ));
    }
    if !(0.0..1.0).contains(&args.spec_draft_p_min) {
        return Err(format!(
            "--spec-draft-p-min {} must be in [0, 1)",
            args.spec_draft_p_min
        ));
    }
    if !(0.0..=1.0).contains(&args.spec_draft_p_split) {
        return Err(format!(
            "--spec-draft-p-split {} must be in [0, 1]",
            args.spec_draft_p_split
        ));
    }
    match args.spec_type {
        SpecType::None => Ok((0, Speculation::None)),
        SpecType::Ngram => {
            if args.spec_ngram_min == 0 || args.spec_ngram_min > args.spec_ngram_max {
                return Err(format!(
                    "--spec-ngram-size-min {} and --spec-ngram-size-max {} must satisfy 0 < min <= max",
                    args.spec_ngram_min, args.spec_ngram_max
                ));
            }
            if args.spec_ngram_max >= args.total_context as usize {
                return Err(format!(
                    "--spec-ngram-size-max {} must be shorter than the {} token context it \
                     matches within",
                    args.spec_ngram_max, args.total_context
                ));
            }
            Ok((
                args.spec_ngram_n_max,
                Speculation::Ngram {
                    min: args.spec_ngram_min,
                    max: args.spec_ngram_max,
                },
            ))
        }
        SpecType::NgramSimple => {
            ngram_size_in_range(args.spec_ngram_simple_size_n, "--spec-ngram-simple-size-n")?;
            ngram_size_in_range(args.spec_ngram_simple_size_m, "--spec-ngram-simple-size-m")?;
            min_hits_at_least_one(
                args.spec_ngram_simple_min_hits,
                "--spec-ngram-simple-min-hits",
            )?;
            Ok((
                args.spec_ngram_simple_size_m,
                Speculation::NgramSimple {
                    size_n: args.spec_ngram_simple_size_n as usize,
                },
            ))
        }
        SpecType::NgramMod => {
            ngram_size_in_range(args.spec_ngram_mod_n_match, "--spec-ngram-mod-n-match")?;
            // llama.cpp allows 0 for both (and n-min > n-max): n-max 0 simply
            // never drafts, which --spec-type none states outright.
            if args.spec_ngram_mod_n_min > 1024 {
                return Err(format!(
                    "--spec-ngram-mod-n-min {} must be between 0 and 1024 inclusive",
                    args.spec_ngram_mod_n_min
                ));
            }
            if args.spec_ngram_mod_n_max == 0 || args.spec_ngram_mod_n_max > 1024 {
                return Err(format!(
                    "--spec-ngram-mod-n-max {} must be between 1 and 1024 inclusive \
                     (0 drafts nothing; use --spec-type none instead)",
                    args.spec_ngram_mod_n_max
                ));
            }
            Ok((
                args.spec_ngram_mod_n_max,
                Speculation::NgramMod {
                    n_match: args.spec_ngram_mod_n_match as usize,
                    n_min: args.spec_ngram_mod_n_min as usize,
                },
            ))
        }
        SpecType::NgramMapK => {
            ngram_size_in_range(args.spec_ngram_map_k_size_n, "--spec-ngram-map-k-size-n")?;
            ngram_size_in_range(args.spec_ngram_map_k_size_m, "--spec-ngram-map-k-size-m")?;
            min_hits_at_least_one(
                args.spec_ngram_map_k_min_hits,
                "--spec-ngram-map-k-min-hits",
            )?;
            Ok((
                args.spec_ngram_map_k_size_m,
                Speculation::NgramMapK {
                    size_n: args.spec_ngram_map_k_size_n as usize,
                    min_hits: args.spec_ngram_map_k_min_hits as u16,
                },
            ))
        }
        SpecType::NgramMapK4v => {
            ngram_size_in_range(
                args.spec_ngram_map_k4v_size_n,
                "--spec-ngram-map-k4v-size-n",
            )?;
            ngram_size_in_range(
                args.spec_ngram_map_k4v_size_m,
                "--spec-ngram-map-k4v-size-m",
            )?;
            min_hits_at_least_one(
                args.spec_ngram_map_k4v_min_hits,
                "--spec-ngram-map-k4v-min-hits",
            )?;
            Ok((
                args.spec_ngram_map_k4v_size_m,
                Speculation::NgramMapK4v {
                    size_n: args.spec_ngram_map_k4v_size_n as usize,
                    min_hits: args.spec_ngram_map_k4v_min_hits as u16,
                },
            ))
        }
        SpecType::DraftMtp => {
            if args.spec_draft_n_max == 0 {
                return Err(
                    "--spec-draft-n-max 0 asks the draft head to draft nothing; \
                     use --spec-type none instead"
                        .to_owned(),
                );
            }
            // For a model whose block is a file of its own.
            is_file(args.spec_dflash.as_deref())?;
            Ok((args.spec_draft_n_max, Speculation::Mtp))
        }
        SpecType::SpecDflash => {
            if args.spec_draft_n_max == 0 {
                return Err("--spec-draft-n-max 0 asks the drafter to draft nothing; \
                     use --spec-type none instead"
                    .to_owned());
            }
            let Some(path) = &args.spec_dflash else {
                return Err(
                    "--spec-type spec-dflash needs --spec-draft-model <drafter.gguf> \
                     (the trained DFlash checkpoint)"
                        .to_owned(),
                );
            };
            is_file(Some(path))?;
            Ok((args.spec_draft_n_max, Speculation::DFlash))
        }
    }
}

/// That the drafter given is a file, if one is.
fn is_file(drafter: Option<&Path>) -> Result<(), String> {
    match drafter {
        Some(path) if !path.is_file() => Err(format!(
            "--spec-draft-model {} is not a file",
            path.display()
        )),
        _ => Ok(()),
    }
}

/// Resolve the effective CLI mode before scheduler budgets and worker setup.
pub(crate) fn gate_mtp(args: &mut Args, available: bool) {
    if matches!(args.spec_type, SpecType::DraftMtp) && !available {
        warn!(
            "MTP disabled: GGUF does not contain the complete MTP tensor set; using ordinary decode"
        );
        args.spec_type = SpecType::None;
    }
}
