//! Loading the model and serving it.

use std::path::Path;
use std::process::ExitCode;
use std::sync::Arc;

use llmcuda_engine::models::images::ImageInput;
use llmcuda_engine::{ServingConfig, SnapshotArenaSize};
use llmcuda_grammar::Vocab;
use llmcuda_server::cli::Args;
use tokenizers::Tokenizer;
use tracing::{error, warn};

use super::preflight::{Checked, Served};
use crate::tokenizer;

/// How each worker serves.
pub(crate) fn serving(
    args: &Args,
    served: &Served,
    projector: Option<&dyn ImageInput>,
    arena: SnapshotArenaSize,
    vram_checkpoints: usize,
) -> ServingConfig {
    ServingConfig {
        prefill_chunk: args.prefill_chunk,
        snapshot_slots: arena,
        vram_checkpoints,
        speculation: served.speculation,
        dflash_gguf: args.spec_dflash.clone(),
        dflash_batched: args.spec_dflash_batched,
        draft_n_min: args.spec_draft_n_min as usize,
        draft_p_min: args.spec_draft_p_min,
        mmproj: args.mmproj.clone(),
        engram_table: args.engram_table.clone(),
        host_expert_layers: args.host_expert_layers as usize,
        host_expert_cache: if args.host_expert_layers > 0 {
            args.host_expert_cache as usize
        } else {
            0
        },
        // The runtime's encode buffers are sized in pre-merge patches; the
        // serving ceiling is in post-merge tokens.
        max_image_patches: projector.map_or(0, |images| {
            args.image_max_tokens as usize * (images.merge() * images.merge()) as usize
        }),
        decision_max_positions: args.decision_max_tokens as usize,
    }
}

/// The model's tokenizer, and the byte spelling of every token, for
/// grammar-constrained tool calls.
pub(crate) fn vocabulary(model: &Path) -> Checked<(Tokenizer, Arc<Vocab>)> {
    let tokenizer = match tokenizer::from_gguf(model) {
        Ok(tokenizer) => tokenizer,
        Err(failure) => {
            error!("tokenizer        FAIL — {failure}");
            return Err(ExitCode::FAILURE);
        }
    };
    // The byte spelling of every token, for grammar-constrained tool calls.
    // Built once here rather than per request: it is the same table for
    // every caller, and building it walks the whole vocabulary.
    let grammar_vocab = match tokenizer::pieces_from_gguf(model) {
        Ok((pieces, eog)) => Arc::new(Vocab::new(&pieces, &eog)),
        Err(failure) => {
            error!("tool grammar     FAIL — {failure}");
            return Err(ExitCode::FAILURE);
        }
    };
    Ok((tokenizer, grammar_vocab))
}

/// The model's own chat template, unless it is not to be used.
///
/// It renders every prompt, as llama.cpp does by default. Read here, so a
/// template this engine cannot use is known at startup rather than on the
/// first chat request.
///
/// What happens when it cannot be used depends on who asked. `--jinja` on
/// the command line is a requirement, as it is for the architectures this
/// server has no hand-written markup for, and an unusable template fails the
/// process. On the default it is a preference: the hand-written ChatML
/// serves instead, and the reason is said out loud rather than left to be
/// inferred from the output.
pub(crate) fn chat_template(args: &Args, required: bool) -> Checked<Option<String>> {
    if args.no_jinja {
        return Ok(None);
    }
    match tokenizer::chat_template_from_gguf(&args.model) {
        Ok(Some(template)) => Ok(Some(template)),
        Ok(None) if required => {
            let why = if args.jinja {
                "--jinja given"
            } else {
                "this architecture is served only through its own template"
            };
            error!("{why}, but the model file has no `tokenizer.chat_template`");
            Err(ExitCode::FAILURE)
        }
        Ok(None) => {
            warn!(
                "model file has no `tokenizer.chat_template` — rendering prompts with the \
                 built-in ChatML instead (pass --no-jinja to silence this)"
            );
            Ok(None)
        }
        Err(failure) if required => {
            error!("chat template    FAIL — {failure}");
            Err(ExitCode::FAILURE)
        }
        Err(failure) => {
            warn!(
                "could not read `tokenizer.chat_template` ({failure}) — rendering prompts \
                 with the built-in ChatML instead"
            );
            Ok(None)
        }
    }
}
