//! The cards that serve: one worker each, or one for as many as share a copy
//! of the model, on every backend that runs it, with the context each has
//! room for.

use std::process::ExitCode;

use llmcuda_cache::config::CacheConfig;
use llmcuda_engine::backends::{self, Card, Fleet};
use llmcuda_engine::models::VramPlan;
use llmcuda_engine::models::images::ImageInput;
use llmcuda_engine::{Devices, ServingConfig, WorkerPlan, snapshot_bytes_per_state};
use llmcuda_model::split::MAX_CARDS;
use llmcuda_model::{DeviceBackend, ModelConfig, SplitMode, budget};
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

/// Whether every card has room for its plan.
fn fits(plans: &[VramPlan], cards: &[Card]) -> bool {
    let mut pairs = plans.iter().zip(cards);
    pairs.all(|(plan, card)| plan.budget.headroom_bytes(card.total_memory) >= 0)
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
            ),
        ));
    }
    workers
}

/// The VRAM budget of each of `cards`, which are one worker with `context`
/// positions.
fn vram_plan(side: &Side, cards: &[Card], context: u32) -> Result<Vec<VramPlan>, String> {
    let mut plans = plan_as(side, cards, side.split(), context)?;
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
fn plan_as(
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
fn vram_checkpoints(side: &Side, plans: &[VramPlan], context: u32) -> usize {
    let each = plans.iter().map(|plan| plan.checkpoint_bytes).max();
    let bought = side.args.cache_vram / each.unwrap_or(0).max(1);
    usize::try_from(bought)
        .unwrap_or(usize::MAX)
        .min(boundaries(side, context))
}

/// The most context under the one asked for that fits all of `cards`, in
/// whole retention intervals a slot, if any does.
fn largest_context(side: &Side, cards: &[Card]) -> Option<(u32, Vec<VramPlan>)> {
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
fn report(side: &Side, cards: &[Card], plans: &[VramPlan]) {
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
            per_copy: 1,
        }
    }

    fn contexts(memory: &[u64]) -> Option<Vec<(usize, u32)>> {
        let sides = [on_cards(memory)];
        let workers = workers(&sides).ok()?;
        assert_eq!(workers.plans.len(), workers.serving.len());
        let context = |plan: &WorkerPlan| {
            let blocks = plan.attention_blocks * plan.cache.attention_block_size();
            (plan.devices.first().ordinal, blocks)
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
            let plans = vram_plan(&side, &side.cards, context).unwrap();
            plans[0].budget.headroom_bytes(36 * GIB) >= 0
        };
        assert!(fits(context) && !fits(context + 6144));
    }

    #[test]
    fn checkpoints_on_the_card_count_in_its_budget() {
        let with = |budget| {
            let mut side = on_cards(&[48]);
            side.args.cache_vram = budget;
            side
        };
        let bytes = |side: &Side| {
            vram_plan(side, &side.cards, 393_216)
                .map(|plans| plans[0].budget.total_bytes())
                .unwrap()
        };
        let vram_checkpoints = |side: &Side, context| {
            let plans = plan_as(side, &side.cards, SplitMode::None, context).unwrap();
            vram_checkpoints(side, &plans, context)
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
        let mistaken = with(each - 1);
        assert!(vram_plan(&mistaken, &mistaken.cards, 393_216).is_err());
    }

    #[test]
    fn host_memory_holds_the_checkpoints_the_card_has_no_room_for() {
        let each = snapshot_bytes_per_state(&on_cards(&[48]).served.model) as u64;
        // On the card and in host memory, of the 192 there are places for.
        let kept = |vram, ram| {
            let mut side = on_cards(&[48]);
            side.served.features.reuse = PrefixReuse::Checkpoints;
            side.args.cache_vram = vram;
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

    /// A model that can be split, of as many equal layers as there are GiB of
    /// weights, whose last card has the head beside them.
    struct Splits;

    impl models::ModelSpec for Splits {
        fn architecture(&self) -> &'static str {
            "splits"
        }

        fn weight_bytes(
            &self,
            _backend: DeviceBackend,
            _path: &std::path::Path,
            _file: &llmcuda_gguf::GgufFile,
            _config: &ModelConfig,
        ) -> Result<u64, String> {
            unreachable!("given by the test")
        }

        fn plan_cards(
            &self,
            _config: &ModelConfig,
            options: &models::ServingOptions,
            capacities: &[u64],
            whole: VramPlan,
        ) -> Result<Vec<VramPlan>, String> {
            assert_eq!(options.split.is_split(), capacities.len() > 1);
            let cards = capacities.len() as u64;
            let layers = whole.budget.weights_bytes / GIB;
            let mut plans = vec![whole; capacities.len()];
            for (card, plan) in (0u64..).zip(&mut plans) {
                let head = if card + 1 == cards { GIB } else { 0 };
                plan.budget.weights_bytes = layers / cards * GIB + head;
                // Every card has a part of each layer, and all of its cache.
                if options.split != SplitMode::Tensor {
                    plan.budget.kv_pool_bytes /= cards;
                    // The first has three times the last's of a checkpoint.
                    if cards == 2 {
                        plan.checkpoint_bytes = plan.checkpoint_bytes / 4 * (3 - 2 * card);
                    }
                }
            }
            Ok(plans)
        }

        fn image_input(
            &self,
            _backend: DeviceBackend,
            _file: &llmcuda_gguf::GgufFile,
            _config: &ModelConfig,
        ) -> Result<Box<dyn ImageInput>, String> {
            Err("none".to_owned())
        }
    }

    /// A model of `weights` GiB that can be split, on cards of `memory` GiB,
    /// shared by `split` over `cards`, or all of them.
    fn splitting(weights: u64, memory: &[u64], split: SplitMode, cards: Option<usize>) -> Side {
        let mut side = on_cards(memory);
        side.served.spec = &Splits;
        side.served.features.split = llmcuda_model::SplitModes::BOTH;
        side.served.weight_bytes = weights * GIB;
        side.args.split_mode = split;
        side.args.split_cards = cards;
        side.per_copy = cards_per_copy(&side.args, memory.len(), side.backend).unwrap();
        side
    }

    /// The cards of each worker and its context, by what was planned.
    fn split_workers(side: Side) -> Option<Vec<(Vec<usize>, SplitMode, u32)>> {
        let workers = workers(&[side]).ok()?;
        let each = workers.plans.iter().map(|plan| {
            let context = plan.attention_blocks * plan.cache.attention_block_size();
            (
                plan.devices.ordinals().to_vec(),
                plan.devices.split(),
                context,
            )
        });
        Some(each.collect())
    }

    #[test]
    fn a_split_is_one_worker_for_as_many_cards_as_share_a_copy() {
        use SplitMode::{Layer, None as Whole, Tensor};
        const ALL: u32 = 393_216;
        // 60 GiB, which no card of 48 holds.
        let on = |memory: &[u64], split, cards| split_workers(splitting(60, memory, split, cards));
        assert_eq!(on(&[48, 48], Whole, None), None);
        assert_eq!(
            on(&[48, 48], Layer, None).unwrap(),
            [(vec![0, 1], Layer, ALL)]
        );
        assert_eq!(
            on(&[48; 3], Tensor, None).unwrap(),
            [(vec![0, 1, 2], Tensor, ALL)]
        );
        assert_eq!(
            on(&[48; 4], Tensor, Some(2)).unwrap(),
            [(vec![0, 1], Tensor, ALL), (vec![2, 3], Tensor, ALL)]
        );
        // The fifth is too few for a third copy.
        assert_eq!(on(&[48; 5], Layer, Some(2)).unwrap().len(), 2);
        // A model that fits one card, with a card a copy, is not split.
        let whole = split_workers(splitting(20, &[48, 48], Layer, Some(1))).unwrap();
        assert_eq!(whole, [(vec![0], Whole, ALL), (vec![1], Whole, ALL)]);
    }

    #[test]
    fn cards_that_share_a_model_each_hold_their_part_of_a_checkpoint() {
        use SplitMode::{Layer, None as Whole, Tensor};
        const ALL: u32 = 393_216;
        let whole = snapshot_bytes_per_state(&on_cards(&[48]).served.model) as u64;
        let with = |split, vram, ram| {
            let mut side = splitting(20, &[48, 48], split, None);
            side.served.features.reuse = PrefixReuse::Checkpoints;
            side.args.cache_vram = vram;
            side.args.cache_ram = ram;
            side
        };
        let added = |split| {
            let bytes = |vram| {
                let side = with(split, vram, None);
                let plans = vram_plan(&side, side.copies().next().unwrap(), ALL).unwrap();
                plans.into_iter().map(|plan| plan.budget.total_bytes())
            };
            let pairs = bytes(9 * whole).zip(bytes(0));
            pairs.map(|(some, none)| some - none).collect::<Vec<_>>()
        };
        // Three quarters of one are on the first card, so its memory for
        // nine holds twelve; the other has a quarter of as many.
        assert_eq!(added(Layer), [9 * whole, 3 * whole]);
        assert_eq!(added(Tensor), [9 * whole; 2]);
        assert_eq!(added(Whole), [9 * whole]);

        // On the cards and in host memory.
        let kept = |split, ram| {
            let side = with(split, 9 * whole, ram);
            let (_, serving) = workers(&[side]).unwrap().serving.remove(0);
            (serving.vram_checkpoints, serving.snapshot_slots.states)
        };
        assert_eq!(kept(Layer, None), (12, 0));
        assert_eq!(kept(Layer, Some(20 * whole)), (12, 20));
        // Every card of a tensor split has a copy of its own to keep.
        assert_eq!(kept(Tensor, Some(20 * whole)), (9, 10));
    }

    /// The last card has the head, so it is what decides.
    #[test]
    fn the_fullest_card_decides_the_context_of_all() {
        let contexts = |memory: &[u64]| {
            let side = splitting(60, memory, SplitMode::Tensor, Some(2));
            split_workers(side)
                .unwrap()
                .into_iter()
                .map(|w| w.2)
                .collect::<Vec<_>>()
        };
        let sized = contexts(&[48, 36, 48, 48]);
        assert!(sized[0] < 393_216 && sized[0] % 6144 == 0, "{sized:?}");
        assert_eq!(sized[1], 393_216);
        // It is the most the 36 GiB card holds, whichever place it has.
        let side = splitting(60, &[48, 36], SplitMode::Tensor, None);
        let holds = |context| {
            fits(
                &vram_plan(&side, &side.cards, context).unwrap(),
                &side.cards,
            )
        };
        assert!(holds(sized[0]) && !holds(sized[0] + 6144));
        assert!(
            contexts(&[36, 48, 48, 48])[0] > sized[0],
            "it has no head there"
        );
    }

    #[test]
    fn a_model_too_large_for_a_card_says_how_it_would_fit() {
        let advice = |weights, memory: &[u64]| {
            split_that_fits(&splitting(weights, memory, SplitMode::None, None))
        };
        let both = advice(60, &[48, 48]).unwrap();
        assert!(
            both.contains("--split-mode layer or --split-mode tensor"),
            "{both}"
        );
        // Where every card has the whole cache, there is room for less.
        let layer = advice(80, &[48, 48]).unwrap();
        assert!(
            layer.contains("--split-mode layer") && !layer.contains("tensor"),
            "{layer}"
        );
        assert_eq!(advice(200, &[48, 48]), None);
        assert_eq!(advice(60, &[48]), None);
        // A model that cannot be split is not said to be.
        assert_eq!(split_that_fits(&on_cards(&[24, 24])), None);
    }

    #[test]
    fn a_share_is_of_the_cards_there_are() {
        let per_copy = |flags: &[&str], cards| {
            cards_per_copy(&Args::parse_from(flags), cards, DeviceBackend::Cuda)
        };
        let split = "--split-mode=tensor";
        assert_eq!(per_copy(&[], 3), Ok(1));
        assert_eq!(per_copy(&[split], 3), Ok(3));
        assert_eq!(per_copy(&[split], 20), Ok(MAX_CARDS));
        assert_eq!(per_copy(&[split, "--split-cards", "2"], 3), Ok(2));
        assert!(per_copy(&[split, "--split-cards", "4"], 3).is_err());
        assert!(per_copy(&[split, "--split-cards", "9"], 20).is_err());
    }
}
