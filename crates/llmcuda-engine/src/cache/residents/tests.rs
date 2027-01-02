use super::*;

/// What a sequence holds after passing every boundary up to
/// `boundaries`, with `buffers` checkpoints to its name.
fn held(buffers: usize, boundaries: usize) -> Vec<usize> {
    let mut positions: Vec<usize> = Vec::new();
    for at in 1..=boundaries {
        if positions.len() == buffers {
            let index = thinned(positions.iter().copied(), at).expect("has some");
            positions.remove(index);
        }
        positions.push(at);
    }
    positions
}

#[test]
fn a_sequence_with_buffers_to_spare_keeps_every_boundary() {
    assert_eq!(held(8, 5), vec![1, 2, 3, 4, 5]);
    assert_eq!(thinned(std::iter::empty(), 1), None);
}

#[test]
fn thinning_keeps_the_newest_and_spreads_the_rest() {
    for (buffers, boundaries) in [(1, 9), (4, 40), (8, 100), (16, 98), (130, 98)] {
        let positions = held(buffers, boundaries);
        assert_eq!(positions.len(), buffers.min(boundaries));
        assert_eq!(positions.last(), Some(&boundaries), "the newest is kept");
        assert!(positions.is_sorted(), "{positions:?}");
        // No stretch of the sequence is further from a checkpoint than
        // four times what an even spread would leave.
        let even = boundaries.div_ceil(buffers);
        let widest = std::iter::once(0)
            .chain(positions.iter().copied())
            .zip(positions.iter().copied())
            .map(|(before, at)| at - before)
            .max()
            .unwrap();
        assert!(
            widest <= 4 * even,
            "{buffers} buffers over {boundaries}: {positions:?}"
        );
    }
}

fn text(tokens: &[i32]) -> (&[i32], &[ImagePlacement]) {
    (tokens, &[])
}

/// The checkpoint and position `prompt` resumes `held` at, with
/// checkpoints at 20, 40, 60 and 80.
fn at(
    held: (&[i32], &[ImagePlacement]),
    prompt: (&[i32], &[ImagePlacement]),
    in_place: Option<usize>,
) -> Option<(Option<usize>, usize)> {
    resume_point(held, prompt, [20, 40, 60, 80].into_iter(), in_place)
        .map(|p| (p.checkpoint, p.position))
}

#[test]
fn a_request_resumes_at_the_last_checkpoint_inside_what_it_shares() {
    let held: Vec<i32> = (0..100).collect();
    let at = |prompt: &[i32]| at(text(&held), text(prompt), None);
    // A longer prompt that begins the same: the last checkpoint.
    let longer: Vec<i32> = (0..150).collect();
    assert_eq!(at(&longer), Some((Some(3), 80)));
    // One that parts ways at 50: the checkpoint at 40.
    let mut parted = longer.clone();
    parted[50] = -1;
    assert_eq!(at(&parted), Some((Some(1), 40)));
    // One that differs before the first checkpoint: nowhere.
    parted[19] = -1;
    assert_eq!(at(&parted), None);
    // A prompt that ends on a checkpoint still runs its last token.
    assert_eq!(at(&held[..60]), Some((Some(1), 40)));
    assert_eq!(at(&held[..61]), Some((Some(2), 60)));
    assert_eq!(at(&[]), None);
}

#[test]
fn a_state_that_goes_back_in_place_resumes_where_the_prompts_part() {
    let held: Vec<i32> = (0..100).collect();
    let at = |prompt: &[i32], slack: usize| at(text(&held), text(prompt), Some(slack));
    // A longer prompt that repeats the held tokens whole: in place, at
    // the end, while the state covers it.
    let longer: Vec<i32> = (0..150).collect();
    assert_eq!(at(&longer, 30), Some((None, 100)));
    // Parted at 50: in place only if the state reaches back that far.
    let mut parted = longer.clone();
    parted[50] = -1;
    assert_eq!(at(&parted, 30), Some((Some(1), 40)));
    assert_eq!(at(&parted, 60), Some((None, 50)));
    // Differs before everything kept, out of the state's reach.
    parted[19] = -1;
    assert_eq!(at(&parted, 30), None);
    // The prompt's last token is always run.
    assert_eq!(at(&held[..60], 0), Some((Some(1), 40)));
    assert_eq!(at(&held[..61], 0), Some((Some(2), 60)));
    assert_eq!(at(&[], 1000), None);
}

fn image(start: usize, content_hash: u64) -> ImagePlacement {
    ImagePlacement {
        start,
        grid_h: 4,
        grid_w: 4,
        content_hash,
    }
}

#[test]
fn two_prompts_share_nothing_past_an_image_they_do_not_both_hold() {
    // An image is one token repeated, whatever the picture.
    let tokens: Vec<i32> = (0..100)
        .map(|i| if (30..46).contains(&i) { 7 } else { i })
        .collect();
    let at = |held: &[ImagePlacement], new: &[ImagePlacement], in_place| {
        at((&tokens, held), (&tokens, new), in_place)
    };
    let last = Some((Some(3), 80));
    // The same picture in the same place: as far as the tokens go.
    assert_eq!(at(&[image(30, 1)], &[image(30, 1)], None), last);
    // Another picture there, or none: up to where it starts.
    let before = Some((Some(0), 20));
    assert_eq!(at(&[image(30, 1)], &[image(30, 2)], None), before);
    assert_eq!(at(&[image(30, 1)], &[], None), before);
    assert_eq!(at(&[], &[image(30, 1)], None), before);
    assert_eq!(
        at(&[image(30, 1)], &[image(30, 2)], Some(80)),
        Some((None, 30))
    );
    // A second picture that differs: past the first, short of it.
    let second = |hash| [image(30, 1), image(70, hash)];
    assert_eq!(at(&second(5), &second(6), None), Some((Some(2), 60)));
    // An image before the first checkpoint: nowhere.
    assert_eq!(at(&[image(10, 1)], &[image(10, 2)], None), None);
}

/// A checkpoint that records where it was saved.
#[derive(Debug, Default, Clone, PartialEq)]
struct Mark(usize);

impl Saved for Mark {
    fn position(&self) -> usize {
        self.0
    }
}

/// A state that is its position alone, on so many cards.
struct Counter<const CARDS: usize = 1> {
    at: usize,
    broken: bool,
    /// The least it goes back to in place.
    from: usize,
    /// Positions it is made for.
    made: usize,
}

impl<const CARDS: usize> SequenceSave for Counter<CARDS> {
    type With<'a> = ();
    type Saved = Mark;
    type Error = ();

    fn position(&self) -> usize {
        self.at
    }

    fn max_seq(&self) -> usize {
        self.made
    }

    fn save(&self, (): (), into: &mut Mark) -> Result<(), ()> {
        into.0 = self.at;
        Ok(())
    }

    fn restore(&mut self, (): (), from: &Mark) -> Result<(), ()> {
        self.at = from.0;
        if self.broken { Err(()) } else { Ok(()) }
    }

    fn go_back(&mut self, (): (), position: usize) -> Result<(), ()> {
        if position < self.from {
            return Err(());
        }
        self.at = position;
        Ok(())
    }
}

fn store<D>(width: usize, buffers: usize, in_place: Option<usize>) -> Residents<Counter, D> {
    store_over(width, buffers, in_place)
}

/// [`store`], of sequences that are on `CARDS` cards.
fn store_over<const CARDS: usize, D>(
    width: usize,
    buffers: usize,
    in_place: Option<usize>,
) -> Residents<Counter<CARDS>, D> {
    Residents::new(
        Retention {
            interval: 10,
            width,
            ceiling: 100,
            in_place,
            snapshots: false,
        },
        vec![Mark(0); buffers],
    )
}

/// Run a sequence of `len` tokens of `token` through `store`, room made
/// for it first and its boundaries saved, and keep it.
fn run(store: &mut Residents<Counter>, live: usize, token: i32, len: usize) {
    store.make_room(live);
    let mut own = store.no_checkpoints();
    let mut state = Counter {
        at: 0,
        broken: token < 0,
        from: 0,
        made: 100,
    };
    for at in 1..=len {
        state.at = at;
        store.checkpoint(&state, (), &mut own).unwrap();
    }
    store.keep(live, state, vec![token; len], Vec::new(), own, None);
}

fn prompt(tokens: &[i32]) -> Prompt<'_> {
    Prompt {
        tokens,
        images: &[],
        blocks: &[],
    }
}

fn position(store: &Residents<Counter>, token: i32) -> Option<usize> {
    store
        .find(prompt(&[token; 90]), 90)
        .map(|found| found.position)
}

#[test]
fn the_oldest_sequence_gives_way_and_its_buffers_come_back() {
    let mut store = store(2, 8, None);
    run(&mut store, 0, 1, 35);
    run(&mut store, 0, 2, 45);
    assert_eq!(
        (position(&store, 1), position(&store, 2)),
        (Some(30), Some(40))
    );
    run(&mut store, 0, 3, 25);
    assert_eq!((position(&store, 1), position(&store, 2)), (None, Some(40)));
    assert_eq!(position(&store, 3), Some(20));
    // Every buffer is held once: 4 + 2 kept, the rest spare.
    assert_eq!(store.spare.len(), 2);
    // Live sequences count against the width: with two, nothing fits.
    run(&mut store, 2, 4, 25);
    assert_eq!(position(&store, 4), None);
    assert_eq!(store.spare.len(), 8);
}

#[test]
fn taking_a_sequence_over_returns_what_lies_past_the_resume() {
    let mut store = store(2, 8, None);
    run(&mut store, 0, 1, 45);
    let mut tokens = vec![1; 90];
    tokens[25] = 9;
    let asked = Held {
        matched: 25,
        resume: 20,
    };
    let index = store.index();
    assert_eq!(index.held(prompt(&tokens), 90), asked);
    let found = store.find(prompt(&tokens), 90).expect("shares 25");
    let Ok(resident) = store.take(found, ()) else {
        panic!("restored without an error");
    };
    assert_eq!(resident.state.at, 20);
    assert_eq!(resident.checkpoints, [Mark(10), Mark(20)]);
    assert_eq!(store.spare.len(), 6);
    // Too short for the request: not found at all.
    run(&mut store, 0, 1, 45);
    assert_eq!(index.held(prompt(&tokens), 101), Held::default());
}

/// A drafter's context is a sequence's share of the card as its caches are:
/// there are never more of them than the width, and one that gives way is
/// gone before the sequence it makes room for has its own.
#[test]
fn a_drafter_context_is_taken_over_and_dropped_with_its_sequence() {
    let mut store = store(2, 0, Some(50));
    let context = Arc::new(());
    let contexts = || Arc::strong_count(&context) - 1;
    for token in [1, 2] {
        let state = Counter {
            at: 45,
            broken: false,
            from: 0,
            made: 100,
        };
        let drafter = Some(Arc::clone(&context));
        store.keep(0, state, vec![token; 45], Vec::new(), Vec::new(), drafter);
    }
    assert_eq!(contexts(), 2);
    let found = store.find(prompt(&[1; 60]), 60).expect("shares 45");
    let Ok(resident) = store.take(found, ()) else {
        panic!("went back without an error");
    };
    assert!(resident.drafter.is_some(), "resumed without its context");
    assert_eq!(contexts(), 2);
    // The one resumed is live. A new sequence beside it takes the other's
    // place.
    assert!(store.make_room(1));
    assert_eq!(contexts(), 1);
}

#[test]
fn a_state_that_cannot_be_restored_is_dropped_and_its_buffers_kept() {
    let mut store = store(2, 8, None);
    run(&mut store, 0, -5, 45);
    let tokens = [-5; 90];
    let found = store.find(prompt(&tokens), 90).expect("shares it all");
    assert!(store.take(found, ()).is_err());
    assert!(store.find(prompt(&tokens), 90).is_none());
    assert_eq!(store.spare.len(), 8);
}

#[test]
fn a_state_that_does_not_go_back_in_place_resumes_a_checkpoint_before() {
    // Forty-five tokens in, it is thought to go back anywhere and goes no
    // further than to `from`.
    let kept = |from: usize, buffers: usize| {
        let mut store = store::<()>(1, buffers, Some(50));
        let mut own = store.no_checkpoints();
        let mut state = Counter {
            at: 0,
            broken: false,
            from,
            made: 100,
        };
        for at in 1..=45 {
            state.at = at;
            store.checkpoint(&state, (), &mut own).unwrap();
        }
        store.keep(0, state, vec![1; 45], Vec::new(), own, None);
        store
    };
    let mut asked = vec![1; 90];
    asked[37] = 9;
    let near = |store: &mut Residents<Counter, ()>| {
        let found = store.find(prompt(&asked), 90).expect("shares 37");
        assert_eq!(found.position, 37);
        store.take_near(found, ()).ok()
    };
    let mut store = kept(30, 8);
    assert_eq!(near(&mut store).expect("goes back").state.at, 37);
    let mut store = kept(40, 8);
    let resident = near(&mut store).expect("has a checkpoint");
    assert_eq!(resident.state.at, 30);
    assert_eq!(resident.checkpoints, [Mark(10), Mark(20), Mark(30)]);
    assert_eq!(store.spare.len(), 5);
    // With no checkpoint there is nothing to resume.
    assert!(near(&mut kept(40, 0)).is_none());
}

#[test]
fn a_sequence_nothing_could_resume_is_not_kept() {
    let mut short = store(2, 8, None);
    run(&mut short, 0, 1, 5);
    assert!(short.kept.is_empty());
    // One that goes back in place needs no checkpoint.
    let mut rings = store(2, 0, Some(50));
    run(&mut rings, 0, 1, 5);
    assert_eq!(position(&rings, 1), Some(5));
    assert_eq!(
        rings.before_boundary(3, 64),
        64,
        "no buffers, no boundaries"
    );
    assert_eq!(short.before_boundary(13, 64), 7);
    assert_eq!((rings.capacity(7), short.capacity(7)), (7, 100));
}

/// Ten bytes a position and a hundred besides.
impl Footprint for Counter {
    fn per_position(&self, _: usize) -> usize {
        10
    }

    fn besides(&self, _: usize) -> usize {
        100
    }
}

/// Eight layers that attend over three cards, three, two and three, and one
/// more of the others on the second.
impl Footprint for Counter<3> {
    fn devices(&self) -> usize {
        3
    }

    fn per_position(&self, card: usize) -> usize {
        [30, 20, 30][card]
    }

    fn besides(&self, card: usize) -> usize {
        [50, 60, 50][card]
    }
}

/// A drafter's context of fifty.
impl Footprint for Arc<()> {
    fn per_position(&self, _: usize) -> usize {
        0
    }

    fn besides(&self, _: usize) -> usize {
        50
    }
}

/// `width` slots of a hundred positions, and an ended sequence made for each
/// of `made`, the first ended first, of tokens that say which it is.
fn ended(width: usize, made: &[usize]) -> Residents<Counter> {
    ended_over(width, made)
}

fn ended_over<const CARDS: usize>(width: usize, made: &[usize]) -> Residents<Counter<CARDS>> {
    let mut store = store_over(width, 0, Some(50));
    for (token, &made) in made.iter().enumerate() {
        let state = Counter {
            at: 45,
            broken: false,
            from: 0,
            made,
        };
        let tokens = vec![token as i32 + 1; 45];
        store.keep(0, state, tokens, Vec::new(), Vec::new(), None);
    }
    store
}

/// Make room in `store` for one made for `positions` beside those `live`,
/// with `free` bytes on the device: whether there is, which of the ended are
/// left, and how much was asked for.
fn room(
    store: &mut Residents<Counter>,
    positions: usize,
    live: &[usize],
    free: usize,
) -> (Result<(), NoRoom>, Vec<i32>, Vec<usize>) {
    let (made, left, asked) = room_over(store, positions, live, [free]);
    (
        made,
        left,
        asked.into_iter().map(|(_, bytes)| bytes).collect(),
    )
}

/// [`room`] with so many bytes `free` on each card, and which was asked for how
/// many.
#[allow(clippy::type_complexity)]
fn room_over<const CARDS: usize>(
    store: &mut Residents<Counter<CARDS>>,
    positions: usize,
    live: &[usize],
    free: [usize; CARDS],
) -> (Result<(), NoRoom>, Vec<i32>, Vec<(usize, usize)>)
where
    Counter<CARDS>: Footprint,
{
    let mut asked = Vec::new();
    let made = store.make_room_for(positions, 0, live.iter().copied(), |card, bytes| {
        asked.push((card, bytes));
        bytes <= free[card]
    });
    let mut left: Vec<i32> = store.kept.iter().map(|r| r.name.tokens[0]).collect();
    left.sort_unstable();
    (made, left, asked)
}

#[test]
fn a_request_there_is_no_room_for_costs_nobody_what_is_kept() {
    // One runs and one ended, on two slots, and a request for two and a half
    // shares: 2,600 bytes, of which the ended one gives back 1,100.
    let ask = |free| room(&mut ended(2, &[100]), 250, &[100], free);
    assert_eq!(ask(1499), (Err(NoRoom), vec![1], vec![1500]));
    assert_eq!(ask(1500), (Ok(()), vec![], vec![1500]));
    // With four slots none has to go for the number, so it is asked first
    // whether there is room as it is.
    let (made, left, asked) = room(&mut ended(4, &[100, 100, 100]), 500, &[], 1000);
    assert_eq!((made, left), (Err(NoRoom), vec![1, 2, 3]));
    assert_eq!(asked, [5100, 4000, 2900, 1800]);
}

/// A card with fewer of the layers that attend needs less for a sequence, and
/// gets less back of one that goes.
#[test]
fn each_card_is_asked_for_what_it_has_of_a_sequence() {
    // A share beside a long one that runs: nobody has to go for it, though the
    // second card has less than the others need.
    let ask = |free| room_over(&mut ended_over::<3>(4, &[100]), 100, &[200], free);
    let (made, left, asked) = ask([3050, 2060, 3050]);
    assert_eq!((made, left), (Ok(()), vec![1]));
    assert_eq!(asked, [(0, 3050), (1, 2060), (2, 3050)]);
    // Two shares, of which the one that ended gives back its own on each.
    let ask = |free| room_over(&mut ended_over::<3>(4, &[100]), 200, &[100], free);
    let (made, left, asked) = ask([3000, 2000, 3000]);
    assert_eq!((made, left), (Ok(()), vec![]));
    assert_eq!(asked, [(0, 6050), (0, 3000), (1, 2000), (2, 3000)]);
    // One card that is short is enough, and then nobody goes.
    for free in [[2999, 2000, 3000], [3000, 1999, 3000], [3000, 2000, 2999]] {
        let (made, left, _) = ask(free);
        assert_eq!((made, left), (Err(NoRoom), vec![1]), "{free:?}");
    }
    // What is given back is enough on every card: none is asked.
    let (made, left, asked) = room_over(&mut ended_over::<3>(2, &[200]), 150, &[100], [0, 0, 0]);
    assert_eq!((made, left, asked), (Ok(()), vec![], vec![]));
}

#[test]
fn as_many_go_as_a_long_request_needs_and_the_oldest_first() {
    let left = |free| room(&mut ended(4, &[100, 100, 100]), 250, &[], free).1;
    assert_eq!(left(2600), [1, 2, 3]);
    assert_eq!(left(1500), [2, 3]);
    assert_eq!(left(400), [3]);
    // Three give back 3,300, which is more than it takes.
    assert!(left(0).is_empty());
}

#[test]
fn a_long_sequence_that_is_kept_or_runs_is_reckoned_with() {
    // Two slots, one ended that was made for two shares: a free slot and no
    // room for a share, until it goes.
    let (made, left, _) = room(&mut ended(2, &[200]), 100, &[], 300);
    assert_eq!((made, left), (Ok(()), vec![]));
    // The same while it runs, and one of a share ended.
    let (made, left, _) = room(&mut ended(3, &[100]), 100, &[200], 300);
    assert_eq!((made, left), (Ok(()), vec![]));
}

/// Where every sequence is of a slot's share there is room by the plan, and
/// the device is not asked.
#[test]
fn a_share_takes_the_place_of_a_share_unasked() {
    let (made, left, asked) = room(&mut ended(2, &[100, 100]), 100, &[], 0);
    assert_eq!((made, left, asked), (Ok(()), vec![2], vec![]));
    let (made, left, asked) = room(&mut ended(3, &[100]), 100, &[100], 0);
    assert_eq!((made, left, asked), (Ok(()), vec![1], vec![]));
    // Nobody ended: nothing to lose by trying.
    assert_eq!(
        room(&mut ended(2, &[]), 500, &[], 0),
        (Ok(()), vec![], vec![])
    );
}

/// The device is planned for a share each, and not for a sequence beside one
/// that has more, whether that runs or has ended.
#[test]
fn a_sequence_is_planned_for_while_every_one_has_its_share() {
    let planned = |kept: &[usize], positions, live: &[usize]| {
        ended(4, kept).planned(positions, live.iter().copied())
    };
    assert!(planned(&[], 100, &[]) && planned(&[100], 100, &[40, 100]));
    assert!(!planned(&[], 101, &[]));
    assert!(!planned(&[], 100, &[101]));
    assert!(!planned(&[100, 101], 100, &[]));
}

#[test]
fn a_drafter_context_counts_on_both_sides() {
    let mut store: Residents<Counter, Arc<()>> = store(2, 0, Some(50));
    let state = Counter {
        at: 45,
        broken: false,
        from: 0,
        made: 100,
    };
    let drafter = Some(Arc::new(()));
    store.keep(0, state, vec![1; 45], Vec::new(), Vec::new(), drafter);
    let mut asked = Vec::new();
    let made = store.make_room_for(150, 0, [100].into_iter(), |_, bytes| {
        asked.push(bytes);
        true
    });
    assert_eq!((made, asked), (Ok(()), vec![500]));
}

/// A request's images are on the device beside its sequence, and none that
/// ended goes where there is room for the one and not for both.
#[test]
fn what_a_request_takes_beside_its_sequence_is_asked_for_with_it() {
    let ask = |made: &[usize], positions, beside, free| {
        let (mut store, mut asked) = (ended(2, made), Vec::new());
        let made = store.make_room_for(positions, beside, [100].into_iter(), |_, bytes| {
            asked.push(bytes);
            bytes <= free
        });
        (made, store.kept.len(), asked)
    };
    // Two and a half shares, of which the ended one gives back 1,100.
    assert_eq!(ask(&[100], 250, 0, 1500), (Ok(()), 0, vec![1500]));
    assert_eq!(ask(&[100], 250, 1, 1500), (Err(NoRoom), 1, vec![1501]));
    assert_eq!(ask(&[100], 250, 1, 1501), (Ok(()), 0, vec![1501]));
    // The ended one gives back 500 more than the sequence takes, and what is
    // beside it may have those as well: no more than that is asked for.
    assert_eq!(ask(&[200], 150, 500, 0), (Ok(()), 0, vec![]));
    assert_eq!(ask(&[200], 150, 600, 99), (Err(NoRoom), 1, vec![100]));
    // A sum that overflows usize is refused without asking or evicting.
    assert_eq!(
        ask(&[100], 250, usize::MAX - 2599, usize::MAX),
        (Err(NoRoom), 1, vec![])
    );
    assert_eq!(
        ask(&[100], 250, usize::MAX - 2600, usize::MAX),
        (Ok(()), 0, vec![usize::MAX - 1100])
    );
}
