//! What a worker holds of each of its cards' memory, and the most context
//! that fits.

use llmcuda_engine::backends::Card;
use llmcuda_engine::models::VramPlan;
use llmcuda_engine::snapshot_bytes_per_state;
use llmcuda_model::{SplitMode, budget};
use llmcuda_server::size;
use tracing::info;

use super::Side;

/// Whether every card has room for its plan.
pub(super) fn fits(plans: &[VramPlan], cards: &[Card]) -> bool {
    let mut pairs = plans.iter().zip(cards);
    pairs.all(|(plan, card)| plan.budget.headroom_bytes(card.total_memory) >= 0)
}

/// `plan` with the vision tower divided over all of `cards`, which encodes
/// faster, if they have room for it; else with it on the first alone, which
/// leaves the others more.
fn with_vision(
    cards: &[Card],
    plan: impl Fn(usize) -> Result<Vec<VramPlan>, String>,
) -> Result<Vec<VramPlan>, String> {
    if cards.len() > 1 {
        let divided = plan(cards.len())?;
        if fits(&divided, cards) {
            return Ok(divided);
        }
    }
    plan(1)
}

/// The VRAM budget of each of `cards`, which are one worker with `context`
/// positions.
pub(super) fn vram_plan(
    side: &Side,
    cards: &[Card],
    context: u32,
) -> Result<Vec<VramPlan>, String> {
    with_vision(cards, |vision| plan_with(side, cards, context, vision))
}

/// [`vram_plan`] with the vision tower on up to `vision` of the cards.
fn plan_with(
    side: &Side,
    cards: &[Card],
    context: u32,
    vision: usize,
) -> Result<Vec<VramPlan>, String> {
    let mut plans = plan_model(side, cards, side.split(), context, vision)?;
    if side.args.cache_vram > 0 {
        let checkpoints = vram_checkpoints(side, &plans, context);
        if checkpoints == 0 {
            let most = plans.iter().map(|plan| plan.checkpoint_bytes).max();
            return Err(format!(
                "--cache-vram holds no checkpoint: one is {:.2} MiB",
                most.unwrap_or(0) as f64 / (1024.0 * 1024.0)
            ));
        }
        for plan in &mut plans {
            let each = plan.checkpoint_bytes;
            plan.budget.compute_buffer_bytes += checkpoints as u64 * each;
            plan.notes.push(format!(
                "checkpoints      {:.2} GiB on the card — {checkpoints} at {:.2} MiB, of the {} \
                 that cover every slot's context",
                size::gib(checkpoints as u64 * each),
                each as f64 / (1024.0 * 1024.0),
                boundaries(side, context),
            ));
        }
    }
    Ok(plans)
}

/// What the model says each of `cards` would hold of it, split over them by
/// `split`.
pub(super) fn plan_as(
    side: &Side,
    cards: &[Card],
    split: SplitMode,
    context: u32,
) -> Result<Vec<VramPlan>, String> {
    with_vision(cards, |vision| {
        plan_model(side, cards, split, context, vision)
    })
}

/// [`plan_as`] with the vision tower on up to `vision` of the cards.
fn plan_model(
    side: &Side,
    cards: &[Card],
    split: SplitMode,
    context: u32,
    vision: usize,
) -> Result<Vec<VramPlan>, String> {
    let served = &side.served;
    let mut options = served.options.clone();
    options.total_context = context;
    options.split = split;
    let whole = VramPlan {
        budget: budget::vram_budget(
            &served.model,
            u64::from(context),
            side.args.slots_per_worker,
            served.weight_bytes,
        ),
        notes: Vec::new(),
        vision_noted: false,
        vision_cards: vision,
        checkpoint_bytes: snapshot_bytes_per_state(&served.model) as u64,
    };
    let capacities: Vec<u64> = cards.iter().map(|card| card.total_memory).collect();
    let plans = served
        .spec
        .plan_cards(&served.model, &options, &capacities, whole)?;
    if plans.len() == cards.len() {
        Ok(plans)
    } else {
        Err(format!(
            "{} planned {} cards of {}",
            served.model.architecture,
            plans.len(),
            cards.len()
        ))
    }
}

/// Retention boundaries of every slot of a worker with `context` positions.
fn boundaries(side: &Side, context: u32) -> usize {
    let slots = side.args.slots_per_worker.max(1);
    let interval = side.cache.gdn_retention_interval().max(1);
    slots as usize * (context / slots).div_ceil(interval) as usize
}

/// Checkpoints `--cache-vram` buys a worker with `context` positions, whose
/// cards hold what `plans` say: no more than there are places to take one.
///
/// The option is each card's memory. Cards that share a model each keep
/// their part of every checkpoint, so the one with the largest part decides.
pub(super) fn vram_checkpoints(side: &Side, plans: &[VramPlan], context: u32) -> usize {
    let each = plans.iter().map(|plan| plan.checkpoint_bytes).max();
    let bought = side.args.cache_vram / each.unwrap_or(0).max(1);
    usize::try_from(bought)
        .unwrap_or(usize::MAX)
        .min(boundaries(side, context))
}

/// The most context under the one asked for that fits all of `cards`, in
/// whole retention intervals a slot, if any does.
pub(super) fn largest_context(side: &Side, cards: &[Card]) -> Option<(u32, Vec<VramPlan>)> {
    let unit = side
        .cache
        .gdn_retention_interval()
        .max(side.cache.attention_block_size())
        .saturating_mul(side.args.slots_per_worker.max(1));
    let fitting = |units: u32| {
        let plans = vram_plan(side, cards, units * unit).ok()?;
        fits(&plans, cards).then_some((units * unit, plans))
    };
    // `low` fits, `high` does not.
    let (mut low, mut high) = (0, side.args.total_context.div_ceil(unit));
    let mut best = None;
    while high - low > 1 {
        let middle = low + (high - low) / 2;
        match fitting(middle) {
            Some(found) => {
                best = Some(found);
                low = middle;
            }
            None => high = middle,
        }
    }
    best
}

/// Each card's VRAM budget, against its measured memory.
pub(super) fn report(side: &Side, cards: &[Card], plans: &[VramPlan]) {
    for (card, plan) in cards.iter().zip(plans) {
        for note in &plan.notes {
            info!("{note}");
        }
        let of = if cards.len() > 1 {
            format!("{}: ", card.id)
        } else {
            String::new()
        };
        info!(
            "\nvram             {of}{:.2} GiB of {:.2} GiB measured — {:.2} GiB headroom",
            size::gib(plan.budget.total_bytes()),
            size::gib(card.total_memory),
            plan.budget.headroom_bytes(card.total_memory) as f64 / (1024.0 * 1024.0 * 1024.0)
        );
    }
    if plans.iter().any(|plan| plan.vision_noted) {
        // Counted, or said not to be, above.
    } else if side.args.mmproj.is_some() {
        info!("                 (excludes the mmproj vision tower, loaded per worker)");
    } else {
        info!("                 (text-only; excludes the ~1.5 GiB vision encoder)");
    }
}
