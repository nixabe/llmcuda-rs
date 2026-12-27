use clap::Parser;
use llmcuda_engine::models::VramPlan;
use llmcuda_engine::{DeviceId, Speculation, models, snapshot_bytes_per_state};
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
        let planned = vram_plan(&side, &side.cards, context).unwrap();
        planned.cards[0].budget.headroom_bytes(36 * GIB) >= 0
    };
    assert!(fits(context) && !fits(context + 6144));
}

/// Checkpoints on the card and what all it holds comes to, with `budget` for
/// them on a card of `memory` bytes.
fn with_cache_vram(budget: u64, memory: u64) -> Result<(usize, u64), String> {
    let mut side = on_cards(&[48]);
    side.args.cache_vram = budget;
    side.cards[0].total_memory = memory;
    let planned = vram_plan(&side, &side.cards, 393_216)?;
    Ok((planned.checkpoints, planned.cards[0].budget.total_bytes()))
}

#[test]
fn checkpoints_on_the_card_count_in_its_budget() {
    let each = snapshot_bytes_per_state(&on_cards(&[48]).served.model) as u64;
    let with = |budget| with_cache_vram(budget, 48 * GIB);
    let (none, alone) = with(0).unwrap();
    assert_eq!(none, 0);
    // What the budget holds, and no more than there are boundaries.
    assert_eq!(with(10 * each + 1).unwrap(), (10, alone + 10 * each));
    assert_eq!(with(500 * each).unwrap(), (192, alone + 192 * each));
    // One that holds none is a mistake, not a way to keep none.
    assert!(with(each - 1).is_err());
}

#[test]
fn full_is_the_checkpoints_a_card_has_room_for() {
    let each = snapshot_bytes_per_state(&on_cards(&[48]).served.model) as u64;
    let (_, alone) = with_cache_vram(0, 48 * GIB).unwrap();
    // On a card with room for `spare` bytes of them beside what stays free.
    let full = |spare| {
        let memory = alone + vram::FULL_LEAVES + spare;
        with_cache_vram(size::FULL_COVERAGE, memory).unwrap()
    };
    assert_eq!(full(500 * each), (192, alone + 192 * each));
    assert_eq!(full(192 * each), (192, alone + 192 * each));
    assert_eq!(full(192 * each - 1), (191, alone + 191 * each));
    assert_eq!(full(10 * each), (10, alone + 10 * each));
    // Room for none is no reason to refuse the model.
    assert_eq!(full(each - 1), (0, alone));
    let tight = with_cache_vram(size::FULL_COVERAGE, alone).unwrap();
    assert_eq!(tight, (0, alone));
}

/// The checkpoints are what gives way, not the context.
#[test]
fn full_takes_nothing_from_the_context() {
    let sized = |memory: &[u64], vram| {
        let mut side = on_cards(memory);
        side.served.features.reuse = PrefixReuse::Checkpoints;
        side.args.cache_vram = vram;
        side.args.cache_ram = Some(size::FULL_COVERAGE);
        let workers = workers(&[side]).ok()?;
        let each = workers.plans.iter().zip(&workers.serving);
        let each = each.map(|(plan, (_, serving))| {
            let context = plan.attention_blocks * plan.cache.attention_block_size();
            let boundaries = context.div_ceil(2048) as usize;
            let on_card = serving.vram_checkpoints;
            assert_eq!(serving.snapshot_slots.states, boundaries - on_card);
            (context, on_card)
        });
        Some(each.collect::<Vec<_>>())
    };
    let full = size::FULL_COVERAGE;
    // Asked for in bytes, all of them are more than this card holds.
    let each = snapshot_bytes_per_state(&on_cards(&[48]).served.model) as u64;
    assert_eq!(sized(&[42], 192 * each), None);
    let some = sized(&[42], full).unwrap()[0];
    assert_eq!(some.0, 393_216);
    assert!((1..192).contains(&some.1), "{some:?}");
    // A card with room for part of the context keeps as much of it.
    let (without, with) = (sized(&[36, 48], 0), sized(&[36, 48], full));
    let contexts = |sized: &[(u32, usize)]| sized.iter().map(|w| w.0).collect::<Vec<_>>();
    assert_eq!(contexts(&with.unwrap()), contexts(&without.unwrap()));
    // One that does not hold the model is refused as it was.
    assert_eq!(sized(&[24], full), None);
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
            plan.set_aside_bytes = u64::from(options.vision_on_demand) * GIB;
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
            let planned = vram_plan(&side, side.copies().next().unwrap(), ALL).unwrap();
            let cards = planned.cards.into_iter();
            cards.map(|plan| plan.budget.total_bytes())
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

    // Of what the cards have left, by the one with room for the fewest.
    let mut side = with(Layer, size::FULL_COVERAGE, None);
    let alone = plan_as(&side, &side.cards, Layer, ALL).unwrap();
    for (card, (plan, holds)) in side.cards.iter_mut().zip(alone.iter().zip([100, 150])) {
        card.total_memory =
            plan.budget.total_bytes() + vram::FULL_LEAVES + holds * plan.checkpoint_bytes;
    }
    let planned = vram_plan(&side, &side.cards, ALL).unwrap();
    assert_eq!(planned.checkpoints, 100);
    let headroom = |i: usize| {
        planned.cards[i]
            .budget
            .headroom_bytes(side.cards[i].total_memory)
    };
    assert_eq!(headroom(0), vram::FULL_LEAVES as i64);
    assert!(headroom(1) > headroom(0));
    // Nor of what a request needs free for a time.
    let part = planned.cards[0].checkpoint_bytes;
    side.served.options.vision_on_demand = true;
    let planned = vram_plan(&side, &side.cards, ALL).unwrap();
    assert_eq!(planned.checkpoints as u64, 100 - GIB.div_ceil(part));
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
            &vram_plan(&side, &side.cards, context).unwrap().cards,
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
