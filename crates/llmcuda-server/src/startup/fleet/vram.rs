//! What a worker holds of each of its cards' memory, and the most context
//! that fits.

use llmcuda_engine::backends::Card;
use llmcuda_engine::models::VramPlan;
use llmcuda_engine::snapshot_bytes_per_state;
use llmcuda_model::{SplitMode, budget};
use llmcuda_server::size;
use tracing::info;

use super::Side;

/// What `--cache-vram full` leaves free of a card's memory, for what a plan
/// does not count: an image's activations, and what the driver takes beyond
/// the half GiB it is given. `qwen4exp` with three slots full and images read
/// uses 0.75 GiB more than its plan, `muse-glimmer` 0.8 less.
pub(super) const FULL_LEAVES: u64 = 3 << 29;

/// What a worker holds of its cards' memory.
pub(super) struct Planned {
    /// Of each card, in the order of their ranks.
    pub(super) cards: Vec<VramPlan>,
    /// Checkpoints of its sequences on them, counted in `cards`. Of one the
    /// cards share, each has its part.
    pub(super) checkpoints: usize,
}

/// Whether every card has room for its plan.
pub(super) fn fits(plans: &[VramPlan], cards: &[Card]) -> bool {
    let mut pairs = plans.iter().zip(cards);
    pairs.all(|(plan, card)| plan.budget.headroom_bytes(card.total_memory) >= 0)
}

/// The VRAM budget of each of `cards`, which are one worker with `context`
/// positions.
pub(super) fn vram_plan(side: &Side, cards: &[Card], context: u32) -> Result<Planned, String> {
    let mut plans = plan_as(side, cards, side.split(), context)?;
    let asked = side.args.cache_vram;
    if asked == 0 {
        return Ok(Planned {
            cards: plans,
            checkpoints: 0,
        });
    }
    let full = asked == size::FULL_COVERAGE;
    let checkpoints = vram_checkpoints(side, &plans, cards, context);
    if checkpoints == 0 && !full {
        let most = plans.iter().map(|plan| plan.checkpoint_bytes).max();
        return Err(format!(
            "--cache-vram holds no checkpoint: one is {:.2} MiB",
            most.unwrap_or(0) as f64 / (1024.0 * 1024.0)
        ));
    }
    let all = boundaries(side, context);
    for plan in &mut plans {
        let each = plan.checkpoint_bytes;
        plan.budget.compute_buffer_bytes += checkpoints as u64 * each;
        plan.notes.push(format!(
            "checkpoints      {:.2} GiB on the card — {checkpoints} at {:.2} MiB, of the {all} \
             that cover every slot's context",
            size::gib(checkpoints as u64 * each),
            each as f64 / (1024.0 * 1024.0),
        ));
        if full && checkpoints < all {
            plan.notes.push(format!(
                "                 what there is room for: `--cache-vram full` leaves {:.2} GiB free",
                size::gib(plan.set_aside_bytes + FULL_LEAVES),
            ));
        }
    }
    Ok(Planned {
        cards: plans,
        checkpoints,
    })
}

/// What the model says each of `cards` would hold of it, split over them by
/// `split`.
pub(super) fn plan_as(
    side: &Side,
    cards: &[Card],
    split: SplitMode,
    context: u32,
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
        checkpoint_bytes: snapshot_bytes_per_state(&served.model) as u64,
        set_aside_bytes: 0,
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
/// `cards` hold what `plans` say without any: no more than there are places
/// to take one.
///
/// The option is each card's memory, or with `full` what its plan leaves of
/// it, less what the plan sets aside and [`FULL_LEAVES`]. Cards that share a
/// model each keep their part of every checkpoint, so the one with room for
/// the fewest decides.
fn vram_checkpoints(side: &Side, plans: &[VramPlan], cards: &[Card], context: u32) -> usize {
    let buys = |(plan, card): (&VramPlan, &Card)| {
        let memory = match side.args.cache_vram {
            size::FULL_COVERAGE => card
                .total_memory
                .saturating_sub(plan.budget.total_bytes())
                .saturating_sub(plan.set_aside_bytes + FULL_LEAVES),
            budget => budget,
        };
        memory / plan.checkpoint_bytes.max(1)
    };
    let bought = plans.iter().zip(cards).map(buys).min().unwrap_or(0);
    usize::try_from(bought)
        .unwrap_or(usize::MAX)
        .min(boundaries(side, context))
}

/// The most context under the one asked for that fits all of `cards`, in
/// whole retention intervals a slot, if any does.
pub(super) fn largest_context(side: &Side, cards: &[Card]) -> Option<(u32, Planned)> {
    let unit = side
        .cache
        .gdn_retention_interval()
        .max(side.cache.attention_block_size())
        .saturating_mul(side.args.slots_per_worker.max(1));
    let fitting = |units: u32| {
        let planned = vram_plan(side, cards, units * unit).ok()?;
        fits(&planned.cards, cards).then_some((units * unit, planned))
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
