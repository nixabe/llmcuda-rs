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

/// A state that is its position alone.
struct Counter {
    at: usize,
    broken: bool,
    /// The least it goes back to in place.
    from: usize,
}

impl SequenceSave for Counter {
    type With<'a> = ();
    type Saved = Mark;
    type Error = ();

    fn position(&self) -> usize {
        self.at
    }

    fn max_seq(&self) -> usize {
        100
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
