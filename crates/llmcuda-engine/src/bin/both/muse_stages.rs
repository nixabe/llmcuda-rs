//! `bench_muse`'s device time by stage, on the forward that marks it.

use std::sync::Arc;

use tracing::info;

use super::bench_muse::Result;
use super::on::muse_glimmer::{MuseModel, MusePass, MuseState, Profile};
use super::on::{Context, Stream};

/// `LLMCUDA_BENCH_PROFILE`: the prefill of `prompt` at `depth`, then `tg`
/// steps after it, their device time by stage.
#[allow(clippy::too_many_arguments)]
pub fn profile(
    ctx: &Arc<Context>,
    stream: &Arc<Stream>,
    model: &MuseModel,
    pass: &mut MusePass,
    state: &mut MuseState,
    depth: usize,
    prompt: &[u32],
    tg: usize,
) -> Result<()> {
    let steps = tg.min(16);
    let width = pass.width();
    let passes = prompt.len().div_ceil(width).max(steps);
    *pass.profile() = Some(Profile::new(ctx, 800 * passes + 8)?);
    let report = |what: &str, pass: &mut MusePass, over: usize| -> Result<()> {
        let Some(p) = pass.profile() else {
            return Ok(());
        };
        let mut totals = p.totals()?;
        p.clear();
        totals.sort_by(|a, b| b.1.total_cmp(&a.1));
        let sum: f32 = totals.iter().map(|t| t.1).sum();
        info!(
            "{what}, device ms by stage: {:.3} in all",
            sum / over as f32
        );
        for (label, ms) in totals {
            info!(
                "  {label:<22} {:>9.3}  {:>5.1}%",
                ms / over as f32,
                100.0 * ms / sum
            );
        }
        Ok(())
    };
    assert!(state.assume_position(depth));
    for (i, piece) in prompt.chunks(width).enumerate() {
        let last = (i + 1) * width >= prompt.len();
        pass.prefill(stream, model, state, piece, last, None)?;
    }
    report("prefill", pass, 1)?;
    for step in 0..steps {
        pass.decode(
            stream,
            model,
            &mut [&mut *state],
            &[1000 + 17 * step as u32],
        )?;
        pass.greedy(stream, model, 1)?;
    }
    report("a decode step", pass, steps)?;
    *pass.profile() = None;
    Ok(())
}
