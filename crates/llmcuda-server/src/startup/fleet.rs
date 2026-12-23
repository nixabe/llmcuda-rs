//! The cards that serve: one worker each, on every backend that runs the
//! model, with the context each has room for.

use std::process::ExitCode;

use llmcuda_cache::config::CacheConfig;
use llmcuda_engine::backends::{self, Card, Fleet};
use llmcuda_engine::models::VramPlan;
use llmcuda_engine::models::images::ImageInput;
use llmcuda_engine::{ServingConfig, WorkerPlan, snapshot_bytes_per_state};
use llmcuda_model::{DeviceBackend, ModelConfig, budget};
use llmcuda_sched::config::SchedulerConfig;
use llmcuda_server::cli::Args;
use llmcuda_server::size;
use tracing::{error, info, warn};

use super::launch;
use super::memory::prefix_arena;
use super::preflight::{self, Checked, Served};
use crate::checks::Refusal;

/// One backend the model is served on. What a model takes, how it is laid
/// out and what its caches hold are a backend's, so each has a reading of
/// the model and the arguments of its own.
pub(crate) struct Side {
    pub(crate) backend: DeviceBackend,
    args: Args,
    pub(crate) served: Served,
    pub(crate) projector: Option<Box<dyn ImageInput>>,
    cache: CacheConfig,
    sched: SchedulerConfig,
    cards: Vec<Card>,
}

/// Every one of `asked` that serves the model `args` ask for as they ask for
/// it, with its cards. One that does not is left out, and said to be, as long
/// as another does.
pub(crate) fn sides(args: &Args, asked: &[DeviceBackend]) -> Checked<Vec<Side>> {
    let mut sides = Vec::with_capacity(asked.len());
    let mut refusals = Vec::new();
    for &backend in asked {
        if asked.len() > 1 {
            info!("\n[{backend}]");
        }
        match side(args.clone(), backend)? {
            Ok(side) => sides.push(side),
            Err(refusal) => refusals.push((backend, refusal)),
        }
    }
    for (backend, Refusal { section, why }) in refusals {
        if sides.is_empty() {
            error!("{section:<16} FAIL — {why}");
        } else {
            warn!("\n{backend} is left out: {why}");
        }
    }
    if sides.is_empty() {
        if asked.len() > 1 {
            error!("\nPreflight failed: no card on this host can serve this model as asked.");
        }
        return Err(ExitCode::FAILURE);
    }
    Ok(sides)
}

/// One backend's side: the inner error leaves it out, the outer fails the
/// preflight whatever the others say.
fn side(mut args: Args, backend: DeviceBackend) -> Checked<Result<Side, Refusal>> {
    let served = match preflight::model(&mut args, backend) {
        Ok(served) => served,
        Err(refusal) => return Ok(Err(refusal)),
    };
    let projector = match preflight::projector(&args, backend, &served) {
        Ok(projector) => projector,
        Err(refusal) => return Ok(Err(refusal)),
    };
    preflight::describe(&served.model);
    let cache = preflight::cache(&served.model)?;
    let sched = preflight::scheduler(&args, &cache, &served)?;
    // The only part that can be skipped, and before the VRAM budget, so
    // headroom is computed against a card's measured memory rather than a
    // hardcoded assumption.
    let cards = match devices(backend)? {
        Ok(cards) => cards,
        Err(refusal) => return Ok(Err(refusal)),
    };
    Ok(Ok(Side {
        backend,
        args,
        served,
        projector,
        cache,
        sched,
        cards,
    }))
}

/// The devices of a backend that can serve.
fn devices(backend: DeviceBackend) -> Checked<Result<Vec<Card>, Refusal>> {
    info!("");
    if !backends::driver_available(backend) {
        warn!("devices          SKIPPED — no {backend} driver on this host");
        warn!("\nPreflight incomplete: host-side configuration is valid, but the");
        info!("device fleet was not checked. This is not a passing preflight.");
        return Err(ExitCode::FAILURE);
    }
    let refuse = |why| {
        Ok(Err(Refusal {
            section: "devices",
            why,
        }))
    };
    let Fleet { cards, left_out } = match backends::cards(backend) {
        Ok(fleet) => fleet,
        Err(why) => return refuse(why),
    };
    if cards.is_empty() {
        return refuse(if left_out.is_empty() {
            format!("no {backend} devices visible")
        } else {
            left_out.join("; ")
        });
    }
    for (index, card) in cards.iter().enumerate() {
        let alike = |other: &&Card| other.name == card.name && other.summary == card.summary;
        if cards[..index].iter().any(|other| alike(&other)) {
            continue;
        }
        info!(
            "{:<16} {} × {} ({})",
            if index == 0 { "devices" } else { "" },
            cards.iter().filter(alike).count(),
            card.name,
            card.summary
        );
    }
    for why in left_out {
        warn!("                 not used — {why}");
    }
    Ok(Ok(cards))
}

/// A card and the context its worker has.
struct Sized<'a> {
    side: &'a Side,
    card: &'a Card,
    context: u32,
}

/// The workers, and what each binds its card with, in one order.
pub(crate) struct Workers {
    pub(crate) plans: Vec<WorkerPlan>,
    pub(crate) serving: Vec<(ModelConfig, ServingConfig)>,
}

/// Size a worker for every card of `sides`.
///
/// Every card takes the context asked for where it fits. One it does not fit
/// takes as much of it as does, beside another that takes it all: a request
/// too long for the smaller goes to the larger. Where no card takes it all
/// the preflight fails, as it does for one card alone.
pub(crate) fn workers(sides: &[Side]) -> Checked<Workers> {
    let cards = || {
        sides
            .iter()
            .flat_map(|side| side.cards.iter().map(move |card| (side, card)))
    };
    let mut plans = Vec::new();
    for (side, card) in cards() {
        let asked = side.args.total_context;
        let plan = match vram_plan(side, asked) {
            Ok(plan) => plan,
            Err(e) => {
                error!("vram             FAIL — {e}");
                return Err(ExitCode::FAILURE);
            }
        };
        let fits = plan.budget.headroom_bytes(card.total_memory) >= 0;
        plans.push((side, card, plan, fits));
    }
    if !plans.iter().any(|(.., fits)| *fits) {
        for (side, card, plan, _) in &plans {
            report(side, card, plan);
        }
        error!("\nPreflight failed: this configuration does not fit in VRAM.");
        return Err(ExitCode::FAILURE);
    }

    let mut sized: Vec<Sized<'_>> = Vec::with_capacity(plans.len());
    let mut told: Vec<(&Side, &Card)> = Vec::new();
    for (side, card, plan, fits) in plans {
        let first = !told.iter().any(|(s, c)| {
            s.backend == side.backend && c.name == card.name && c.total_memory == card.total_memory
        });
        told.push((side, card));
        let asked = side.args.total_context;
        let (context, plan) = if fits {
            (asked, plan)
        } else if let Some(smaller) = largest_context(side, card) {
            smaller
        } else {
            warn!(
                "\n{} ({}) is left out: the model does not fit its {:.2} GiB",
                card.id,
                card.name,
                size::gib(card.total_memory)
            );
            continue;
        };
        if first {
            report(side, card, &plan);
        }
        if context < asked {
            warn!(
                "                 {} has room for a context of {context}, not {asked}: longer \
                 requests go to the other cards",
                card.id
            );
        }
        sized.push(Sized {
            side,
            card,
            context,
        });
    }
    Ok(bind(&sized))
}

/// What each sized card's worker is made with.
fn bind(sized: &[Sized<'_>]) -> Workers {
    let count = sized.len();
    let mut told: Vec<(DeviceBackend, u32)> = Vec::new();
    let mut workers = Workers {
        plans: Vec::with_capacity(count),
        serving: Vec::with_capacity(count),
    };
    for &Sized {
        side,
        card,
        context,
    } in sized
    {
        let Side {
            backend,
            args,
            served,
            cache,
            sched,
            ..
        } = side;
        let first = !told.contains(&(*backend, context));
        let vram_checkpoints = vram_checkpoints(side, context);
        told.push((*backend, context));
        let retention = cache.gdn_retention_interval() as usize;
        let arena = prefix_arena(
            args,
            served,
            context,
            retention,
            count,
            vram_checkpoints,
            first,
        );
        workers.plans.push(WorkerPlan {
            device: card.id,
            card: card.name.clone(),
            cache: cache.clone(),
            sched: *sched,
            attention_blocks: context / cache.attention_block_size(),
            gdn_slots: args.slots_per_worker,
        });
        workers.serving.push((
            served.model.clone(),
            launch::serving(
                args,
                served,
                side.projector.as_deref(),
                arena,
                vram_checkpoints,
            ),
        ));
    }
    workers
}

/// The VRAM budget of a worker with `context` positions.
fn vram_plan(side: &Side, context: u32) -> Result<VramPlan, String> {
    let served = &side.served;
    let mut options = served.options.clone();
    options.total_context = context;
    let mut plan = VramPlan {
        budget: budget::vram_budget(
            &served.model,
            u64::from(context),
            side.args.slots_per_worker,
            served.weight_bytes,
        ),
        notes: Vec::new(),
        vision_noted: false,
    };
    served.spec.plan_vram(&served.model, &options, &mut plan)?;
    if side.args.checkpoint_vram > 0 {
        let checkpoints = vram_checkpoints(side, context);
        let each = snapshot_bytes_per_state(&served.model) as u64;
        if checkpoints == 0 {
            return Err(format!(
                "--checkpoint-vram holds no checkpoint: one is {:.2} MiB",
                each as f64 / (1024.0 * 1024.0)
            ));
        }
        plan.budget.compute_buffer_bytes += checkpoints as u64 * each;
        plan.notes.push(format!(
            "checkpoints      {:.2} GiB on the card — {checkpoints} at {:.2} MiB, of the {} that \
             cover every slot's context",
            size::gib(checkpoints as u64 * each),
            each as f64 / (1024.0 * 1024.0),
            boundaries(side, context),
        ));
    }
    Ok(plan)
}

/// Retention boundaries of every slot of a worker with `context` positions.
fn boundaries(side: &Side, context: u32) -> usize {
    let slots = side.args.slots_per_worker.max(1);
    let interval = side.cache.gdn_retention_interval().max(1);
    slots as usize * (context / slots).div_ceil(interval) as usize
}

/// Checkpoints `--checkpoint-vram` buys on a card with `context` positions:
/// no more than there are places to take one.
fn vram_checkpoints(side: &Side, context: u32) -> usize {
    let each = snapshot_bytes_per_state(&side.served.model).max(1) as u64;
    let bought = side.args.checkpoint_vram / each;
    usize::try_from(bought)
        .unwrap_or(usize::MAX)
        .min(boundaries(side, context))
}

/// The most context under the one asked for that fits `card`, in whole
/// retention intervals a slot, if any does.
fn largest_context(side: &Side, card: &Card) -> Option<(u32, VramPlan)> {
    let unit = side
        .cache
        .gdn_retention_interval()
        .max(side.cache.attention_block_size())
        .saturating_mul(side.args.slots_per_worker.max(1));
    let fitting = |units: u32| {
        let plan = vram_plan(side, units * unit).ok()?;
        (plan.budget.headroom_bytes(card.total_memory) >= 0).then_some((units * unit, plan))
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

/// A card's VRAM budget, against its measured memory.
fn report(side: &Side, card: &Card, plan: &VramPlan) {
    for note in &plan.notes {
        info!("{note}");
    }
    info!(
        "\nvram             {:.2} GiB of {:.2} GiB measured — {:.2} GiB headroom",
        size::gib(plan.budget.total_bytes()),
        size::gib(card.total_memory),
        plan.budget.headroom_bytes(card.total_memory) as f64 / (1024.0 * 1024.0 * 1024.0)
    );
    if plan.vision_noted {
        // Counted, or said not to be, above.
    } else if side.args.mmproj.is_some() {
        info!("                 (excludes the mmproj vision tower, loaded per worker)");
    } else {
        info!("                 (text-only; excludes the ~1.5 GiB vision encoder)");
    }
}

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use clap::Parser;
    use llmcuda_engine::{DeviceId, Speculation, models};
    use llmcuda_model::PrefixReuse;

    use super::super::model::serving_options;
    use super::*;

    const GIB: u64 = 1 << 30;

    /// Qwen3.6 of 29 GiB on cards of `memory` GiB, asked for 393,216
    /// positions in three slots.
    fn on_cards(memory: &[u64]) -> Side {
        let args = Args::parse_from(["-c", "393216", "-s", "3", "--cache-ram", "1GiB"]);
        let backend = DeviceBackend::Cuda;
        let model = ModelConfig::qwen3_6_35b_a3b();
        let served = Served {
            spec: models::find(model.architecture).unwrap(),
            features: model.features(backend).unwrap(),
            options: serving_options(&args, backend, Speculation::None),
            model,
            draft_tokens: 0,
            speculation: Speculation::None,
            weight_bytes: 29 * GIB,
            name: String::new(),
        };
        let cache = preflight::cache(&served.model).unwrap();
        let sched = preflight::scheduler(&args, &cache, &served).unwrap();
        let card = |(ordinal, &gib): (usize, &u64)| Card {
            id: DeviceId::cuda(ordinal),
            name: format!("{gib} GiB"),
            total_memory: gib * GIB,
            summary: String::new(),
        };
        Side {
            backend,
            args,
            served,
            projector: None,
            cache,
            sched,
            cards: memory.iter().enumerate().map(card).collect(),
        }
    }

    fn contexts(memory: &[u64]) -> Option<Vec<(usize, u32)>> {
        let sides = [on_cards(memory)];
        let workers = workers(&sides).ok()?;
        assert_eq!(workers.plans.len(), workers.serving.len());
        let context = |plan: &WorkerPlan| {
            let blocks = plan.attention_blocks * plan.cache.attention_block_size();
            (plan.device.ordinal, blocks)
        };
        Some(workers.plans.iter().map(context).collect())
    }

    #[test]
    fn each_card_takes_the_context_it_has_room_for() {
        assert_eq!(
            contexts(&[48, 48]).unwrap(),
            [(0, 393_216), (1, 393_216)],
            "cards alike are sized alike"
        );
        let sized = contexts(&[36, 48, 24]).unwrap();
        assert_eq!(sized.len(), 2, "the weights alone do not fit the third");
        let (ordinal, context) = sized[0];
        assert_eq!(ordinal, 0);
        assert!((6144..393_216).contains(&context), "{context}");
        assert_eq!(context % 6144, 0, "whole intervals a slot");
        assert_eq!(sized[1], (1, 393_216));
        // It is the most that fits.
        let side = on_cards(&[36]);
        let fits = |context| {
            let plan = vram_plan(&side, context).unwrap();
            plan.budget.headroom_bytes(36 * GIB) >= 0
        };
        assert!(fits(context) && !fits(context + 6144));
    }

    #[test]
    fn checkpoints_on_the_card_count_in_its_budget() {
        let with = |budget| {
            let mut side = on_cards(&[48]);
            side.args.checkpoint_vram = budget;
            side
        };
        let bytes = |side: &Side| {
            vram_plan(side, 393_216)
                .map(|plan| plan.budget.total_bytes())
                .unwrap()
        };
        let none = with(0);
        let each = snapshot_bytes_per_state(&none.served.model) as u64;
        assert_eq!(vram_checkpoints(&none, 393_216), 0);
        // What the budget holds, and no more than there are boundaries.
        let some = with(10 * each + 1);
        assert_eq!(vram_checkpoints(&some, 393_216), 10);
        assert_eq!(bytes(&some), bytes(&none) + 10 * each);
        let all = with(size::FULL_COVERAGE);
        assert_eq!(vram_checkpoints(&all, 393_216), 192);
        assert_eq!(bytes(&all), bytes(&none) + 192 * each);
        // One that holds none is a mistake, not a way to keep none.
        assert!(vram_plan(&with(each - 1), 393_216).is_err());
    }

    #[test]
    fn host_memory_holds_the_checkpoints_the_card_has_no_room_for() {
        let each = snapshot_bytes_per_state(&on_cards(&[48]).served.model) as u64;
        // On the card and in host memory, of the 192 there are places for.
        let kept = |vram, ram| {
            let mut side = on_cards(&[48]);
            side.served.features.reuse = PrefixReuse::Checkpoints;
            side.args.checkpoint_vram = vram;
            side.args.cache_ram = ram;
            let (_, serving) = workers(&[side]).unwrap().serving.remove(0);
            assert_eq!(serving.snapshot_slots.intervals, 0);
            (serving.vram_checkpoints, serving.snapshot_slots.states)
        };
        let full = Some(size::FULL_COVERAGE);
        assert_eq!(kept(10 * each, full), (10, 182));
        assert_eq!(kept(10 * each, Some(20 * each)), (10, 20));
        assert_eq!(kept(10 * each, Some(0)), (10, 0));
        assert_eq!(kept(0, full), (0, 192));
        // Host memory is used beside the card's only if asked for.
        assert_eq!(kept(10 * each, None), (10, 0));
    }

    #[test]
    fn a_context_no_card_holds_fails_the_preflight() {
        assert!(contexts(&[36, 24]).is_none());
    }
}
