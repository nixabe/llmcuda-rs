//! The cards that serve: one worker each, or one for as many as share a copy
//! of the model, on every backend that runs it, with the context each has
//! room for.

mod vram;

use std::process::ExitCode;

use llmcuda_cache::config::CacheConfig;
use llmcuda_engine::backends::{self, Card, Fleet};
use llmcuda_engine::models::VramPlan;
use llmcuda_engine::models::images::ImageInput;
use llmcuda_engine::{Devices, ServingConfig, WorkerPlan};
use llmcuda_model::split::MAX_CARDS;
use llmcuda_model::{DeviceBackend, ModelConfig, SplitMode};
use llmcuda_sched::config::SchedulerConfig;
use llmcuda_server::cli::Args;
use llmcuda_server::size;
use tracing::{error, info, warn};

use self::vram::{fits, largest_context, plan_as, report, vram_checkpoints, vram_plan};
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
    /// Cards that share a copy of the model.
    per_copy: usize,
}

impl Side {
    /// The cards of each worker, in the order of its ranks.
    fn copies(&self) -> impl Iterator<Item = &[Card]> {
        self.cards.chunks_exact(self.per_copy)
    }

    /// How the model lies on the cards of one worker.
    fn split(&self) -> SplitMode {
        if self.per_copy > 1 {
            self.args.split_mode
        } else {
            SplitMode::None
        }
    }
}

/// How many of `cards` cards share a copy of the model.
fn cards_per_copy(args: &Args, cards: usize, backend: DeviceBackend) -> Result<usize, String> {
    if !args.split_mode.is_split() {
        return Ok(1);
    }
    let asked = args.split_cards.unwrap_or(cards.min(MAX_CARDS));
    if asked > MAX_CARDS {
        return Err(format!(
            "--split-cards {asked}: at most {MAX_CARDS} cards share a copy of the model"
        ));
    }
    if asked > cards {
        return Err(format!(
            "--split-cards {asked}: {backend} has {cards} to serve on"
        ));
    }
    Ok(asked)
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
    let per_copy = match cards_per_copy(&args, cards.len(), backend) {
        Ok(per_copy) => per_copy,
        Err(why) => {
            return Ok(Err(Refusal {
                section: "cards",
                why,
            }));
        }
    };
    if args.split_mode.is_split() {
        report_split(args.split_mode, &cards, per_copy);
    }
    Ok(Ok(Side {
        backend,
        args,
        served,
        projector,
        cache,
        sched,
        cards,
        per_copy,
    }))
}

/// Which cards share a copy of the model.
fn report_split(split: SplitMode, cards: &[Card], per_copy: usize) {
    if per_copy == 1 {
        warn!("                 --split-mode {split}: with one card a copy, each holds it whole");
        return;
    }
    info!(
        "                 {} of the model, split by {split} over {per_copy} cards{}",
        match cards.len() / per_copy {
            1 => "one copy".to_owned(),
            copies => format!("{copies} copies"),
        },
        if cards.len() > per_copy { " each" } else { "" }
    );
    for card in &cards[cards.len() / per_copy * per_copy..] {
        warn!(
            "                 not used — {} ({}): too few cards are left for another copy",
            card.id, card.name
        );
    }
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

/// A worker's cards, the context it has and what each card holds of it.
struct Sized<'a> {
    side: &'a Side,
    cards: &'a [Card],
    context: u32,
    plans: Vec<VramPlan>,
}

/// `card 1`, or `cards 1 and 2`, by what the backend calls them.
fn names(cards: &[Card]) -> String {
    let ids: Vec<String> = cards.iter().map(|card| card.id.to_string()).collect();
    ids.join(" and ")
}

/// The workers, and what each binds its card with, in one order.
pub(crate) struct Workers {
    pub(crate) plans: Vec<WorkerPlan>,
    pub(crate) serving: Vec<(ModelConfig, ServingConfig)>,
}

/// Size a worker for every card of `sides`, or for all that share a copy of
/// the model.
///
/// Every worker takes the context asked for where it fits. One it does not
/// fit takes as much of it as does, beside another that takes it all: a
/// request too long for the smaller goes to the larger. Where none takes it
/// all the preflight fails, as it does for one card alone. Cards that share
/// a copy have one context, which the fullest of them decides.
pub(crate) fn workers(sides: &[Side]) -> Checked<Workers> {
    let copies = || {
        sides
            .iter()
            .flat_map(|side| side.copies().map(move |cards| (side, cards)))
    };
    let mut planned = Vec::new();
    for (side, cards) in copies() {
        let asked = side.args.total_context;
        let plans = match vram_plan(side, cards, asked) {
            Ok(plans) => plans,
            Err(e) => {
                error!("vram             FAIL — {e}");
                return Err(ExitCode::FAILURE);
            }
        };
        let fits = fits(&plans, cards);
        planned.push((side, cards, plans, fits));
    }
    if !planned.iter().any(|(.., fits)| *fits) {
        for (side, cards, plans, _) in &planned {
            report(side, cards, plans);
        }
        error!("\nPreflight failed: this configuration does not fit in VRAM.");
        for side in sides {
            if let Some(advice) = split_that_fits(side) {
                error!("{advice}");
            }
        }
        return Err(ExitCode::FAILURE);
    }

    let mut sized: Vec<Sized<'_>> = Vec::with_capacity(planned.len());
    let mut told: Vec<(&Side, &[Card])> = Vec::new();
    for (side, cards, plans, fits) in planned {
        let first = !told.iter().any(|(s, others)| {
            let mut pairs = others.iter().zip(cards);
            s.backend == side.backend
                && pairs.all(|(o, c)| c.name == o.name && c.total_memory == o.total_memory)
        });
        told.push((side, cards));
        let asked = side.args.total_context;
        let (context, plans) = if fits {
            (asked, plans)
        } else if let Some(smaller) = largest_context(side, cards) {
            smaller
        } else {
            let memory: Vec<String> = cards
                .iter()
                .map(|card| format!("{:.2} GiB", size::gib(card.total_memory)))
                .collect();
            warn!(
                "\n{} ({}) is left out: the model does not fit its {}",
                names(cards),
                cards[0].name,
                memory.join(" and ")
            );
            continue;
        };
        if first {
            report(side, cards, &plans);
        }
        if context < asked {
            warn!(
                "                 {} has room for a context of {context}, not {asked}: longer \
                 requests go to the other cards",
                names(cards)
            );
        }
        sized.push(Sized {
            side,
            cards,
            context,
            plans,
        });
    }
    Ok(bind(&sized))
}

/// Where the model fits no card whole, the ways of splitting it over all of
/// a backend's cards that would hold it as asked for.
fn split_that_fits(side: &Side) -> Option<String> {
    let cards = &side.cards[..side.cards.len().min(MAX_CARDS)];
    if side.split().is_split() || cards.len() < 2 {
        return None;
    }
    let holds = |&split: &SplitMode| {
        split.is_split()
            && side.served.features.split.take(split)
            && plan_as(side, cards, split, side.args.total_context)
                .is_ok_and(|plans| fits(&plans, cards))
    };
    let ways: Vec<String> = SplitMode::ALL
        .iter()
        .filter(|split| holds(split))
        .map(|split| format!("--split-mode {split}"))
        .collect();
    (!ways.is_empty()).then(|| {
        format!(
            "It would fit as one copy over the {} cards of {}: {}.",
            cards.len(),
            side.backend,
            ways.join(" or ")
        )
    })
}

/// What each worker is made with.
fn bind(sized: &[Sized<'_>]) -> Workers {
    let count = sized.len();
    let mut told: Vec<(DeviceBackend, u32)> = Vec::new();
    let mut workers = Workers {
        plans: Vec::with_capacity(count),
        serving: Vec::with_capacity(count),
    };
    for Sized {
        side,
        cards,
        context,
        plans,
    } in sized
    {
        let context = *context;
        let Side {
            backend,
            args,
            served,
            cache,
            sched,
            ..
        } = side;
        let first = !told.contains(&(*backend, context));
        let vram_checkpoints = vram_checkpoints(side, plans, context);
        // In host memory each card's part of a checkpoint is a copy of its own.
        let each: u64 = plans.iter().map(|plan| plan.checkpoint_bytes).sum();
        told.push((*backend, context));
        let retention = cache.gdn_retention_interval() as usize;
        let arena = prefix_arena(
            args,
            served,
            context,
            retention,
            count,
            (vram_checkpoints, each as usize),
            first,
        );
        workers.plans.push(WorkerPlan {
            devices: Devices::sharing(
                *backend,
                cards.iter().map(|card| card.id.ordinal),
                side.split(),
            ),
            card: cards[0].name.clone(),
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
                plans.first().map_or(1, |plan| plan.vision_cards),
            ),
        ));
    }
    workers
}

#[cfg(all(test, feature = "cuda"))]
mod tests;
