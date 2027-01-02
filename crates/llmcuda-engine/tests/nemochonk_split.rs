//! `nemochonk` over two cards against the same layers on one, to the bit.
//!
//! A card runs its layers over whatever streams it is handed, so where they
//! are divided changes no value: not of a prompt's passes, nor of narrow ones
//! over several sequences, nor what is left when drafts are taken back or a
//! sequence is saved and restored. The model's first layers are enough to
//! show it, with the head after the last of them, and one card holds those.
//!
//! Half of every layer on each card does change them, for sums are added in
//! another order: those of the whole model are held to a layer split's by
//! their direction, and to their own where a pass is run again, or shared.
//!
//! With the MTP block's file there too, it drafts the same. Needs two cards
//! and the model; SKIPS without, the drafts without the block. The tests take
//! turns.
mod crowded;
#[allow(dead_code)]
mod nemochonk_common;

use core::ops::Range;
use std::sync::Arc;

use cudarc::driver::CudaStream;
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_engine::cache::buffer::Home;
use llmcuda_engine::models::nemochonk::cuda::{NemoCards, NemoMtp, NemoSave, NemoSequence};
use llmcuda_engine::models::nemochonk::{self, Takes};
use llmcuda_gguf::GgufFile;
use llmcuda_model::{KvCacheType, ModelConfig, NemoConfig, SplitMode};

/// Attention, a dense block, mixers alone and routed experts.
const LAYERS: usize = 10;
/// So many of them end with one that attends.
const ATTENDS: usize = 8;
const WIDTH: usize = 512;
/// Past the positions an attention row reads.
const PROMPT: usize = 2500;
const CAPACITY: usize = PROMPT + 40;

fn tokens(seed: usize, len: usize) -> Vec<u32> {
    (0..len)
        .map(|i| 1000 + ((seed * 104_729 + i * 7919) % 100_000) as u32)
        .collect()
}

/// Whether `got` is `want` to the bit, and all of it numbers: `==` takes one
/// zero for the other, and an infinity for what a pass should make.
fn same(got: &[f32], want: &[f32]) -> bool {
    let bits = |(got, want): (&f32, &f32)| got.is_finite() && got.to_bits() == want.to_bits();
    got.len() == want.len() && got.iter().zip(want).all(bits)
}

/// [`same`], of every row.
fn same_rows(got: &[Vec<f32>], want: &[Vec<f32>]) -> bool {
    got.len() == want.len() && got.iter().zip(want).all(|(got, want)| same(got, want))
}

/// Drafts, how likely each is by its bits.
fn bits(drafts: &[(u32, f32)]) -> Vec<(u32, u32)> {
    let mut likely = drafts.iter().map(|&(_, likely)| likely);
    assert!(likely.all(f32::is_finite));
    drafts
        .iter()
        .map(|&(t, likely)| (t, likely.to_bits()))
        .collect()
}

struct Rig {
    cards: NemoCards,
    mtp: Option<NemoMtp>,
    /// Every row of logits so far, and what was drafted.
    logits: Vec<Vec<f32>>,
    drafts: Vec<(u32, f32)>,
}

impl Rig {
    fn new(streams: &[Arc<CudaStream>], file: &GgufFile, ranges: &[Range<usize>]) -> Self {
        let cards = NemoCards::load(streams, file, ranges, WIDTH, CAPACITY, true);
        Self::of(cards.expect("the layers load"))
    }

    fn of(cards: NemoCards) -> Self {
        let block = nemochonk_common::mtp().map(|path| GgufFile::open(path).expect("it parses"));
        let mtp = block.map(|block| cards.load_mtp(&block).expect("the block loads"));
        Self {
            cards,
            mtp,
            logits: Vec::new(),
            drafts: Vec::new(),
        }
    }

    fn keep(&mut self, rows: usize) {
        for row in 0..rows {
            let mut logits = vec![0.0; self.cards.vocab()];
            self.cards.logits(row, &mut logits).unwrap();
            self.logits.push(logits);
        }
    }

    /// `prompt` from the start in passes, the block behind.
    fn enter(&mut self, prompt: &[u32]) -> NemoSequence {
        let drafted = self.mtp.is_some();
        let made = self.cards.sequence(CAPACITY, KvCacheType::F16, drafted);
        let mut sequence = made.unwrap();
        for piece in prompt.chunks(WIDTH) {
            self.cards.run(&mut sequence, piece, 1, None).unwrap();
            self.keep(1);
            if let Some(mtp) = &self.mtp {
                (self.cards.follow(mtp, &mut sequence, piece.len())).unwrap();
            }
        }
        sequence
    }

    /// Leave the first `stand` of the last pass's `rows` from `from` on.
    fn stand(&mut self, sequence: &mut NemoSequence, from: usize, rows: usize, stand: usize) {
        if self.mtp.is_some() {
            self.cards.note(sequence, from, stand).unwrap();
        }
        self.cards.stand(sequence, from, rows, stand).unwrap();
    }

    fn everything(&mut self) {
        let mut a = self.enter(&tokens(1, PROMPT));
        let mut b = self.enter(&tokens(2, 33));
        let mut c = self.enter(&tokens(4, 300));
        let next = tokens(3, 33);
        if let Some(mtp) = &self.mtp {
            let mut drafted = Vec::new();
            let more = |so_far: &[(u32, f32)]| so_far.len() < 3;
            (self
                .cards
                .draft(mtp, &mut a, &next[..1], more, &mut drafted))
            .unwrap();
            self.drafts.extend(drafted);
        }
        // Four rows, of which two stand, and the row after those.
        self.cards.verify(&mut [&mut a], &[4], &next[..4]).unwrap();
        self.keep(4);
        self.stand(&mut a, 0, 4, 2);
        for home in [Home::Host, Home::Device] {
            let mut save = NemoSave::new(&self.cards, home, self.mtp.is_some()).unwrap();
            a.save(&self.cards, &mut save).unwrap();
            for _ in 0..2 {
                self.cards.run(&mut a, &next[4..5], 1, None).unwrap();
                self.keep(1);
                a.restore(&self.cards, &save).unwrap();
                assert_eq!(a.position(), PROMPT + 2);
            }
        }
        // Both together, a row each and then two, of which one stands.
        (self.cards.run_together(&mut [&mut a, &mut b], &next[5..7])).unwrap();
        self.keep(2);
        self.stand(&mut a, 0, 1, 1);
        self.stand(&mut b, 1, 1, 1);
        (self
            .cards
            .verify(&mut [&mut a, &mut b], &[2, 2], &next[7..11]))
        .unwrap();
        self.keep(4);
        self.stand(&mut a, 0, 2, 1);
        self.stand(&mut b, 2, 2, 2);
        if let Some(mtp) = &self.mtp {
            // Of each the tokens after the rows it has not read, and one new.
            let of_b = [next[6], next[9], next[10], next[11]];
            let of_a = [next[1], next[5], next[7], next[12]];
            self.cards.catch_up(mtp, &mut a, &of_a[..2]).unwrap();
            self.cards.catch_up(mtp, &mut b, &of_b[..2]).unwrap();
            let states = &mut [&mut a, &mut b];
            let both = self
                .cards
                .draft_together(mtp, states, &[&of_a[2..], &of_b[2..]]);
            self.drafts.extend(both.unwrap());
        }
        let last = &next[13..15];
        (self.cards.run_together(&mut [&mut b, &mut a], last)).unwrap();
        self.keep(2);
        self.stand(&mut b, 0, 1, 1);
        self.stand(&mut a, 1, 1, 1);
        // Three, of two rows each, of which one or two stand; and then a
        // token drafted for all of them, from one row or two of each.
        let mut states = [&mut a, &mut b, &mut c];
        let six = &next[15..21];
        self.cards.verify(&mut states, &[2; 3], six).unwrap();
        self.keep(6);
        for (i, (state, stand)) in states.iter_mut().zip([2, 1, 2]).enumerate() {
            self.stand(state, 2 * i, 2, stand);
        }
        if let Some(mtp) = &self.mtp {
            // The block has read all but the last row or two of each.
            let of = |i: usize| next[21 + 4 * i..].iter().copied();
            let mut tokens: Vec<Vec<u32>> = Vec::new();
            for (i, (state, left)) in states.iter_mut().zip([2, 1, 2]).enumerate() {
                let unread: Vec<u32> = of(i).cycle().take(state.unread()).collect();
                let (read, rest) = unread.split_at(unread.len() - left);
                self.cards.catch_up(mtp, state, read).unwrap();
                tokens.push(rest.to_vec());
            }
            let tokens: Vec<&[u32]> = tokens.iter().map(|t| &t[..]).collect();
            let drafted = self.cards.draft_together(mtp, &mut states, &tokens);
            self.drafts.extend(drafted.unwrap());
        }
        // And six dealt otherwise, whose next rows say what stood.
        let dealt = [(0, 3, 2), (3, 1, 1), (4, 2, 1)];
        self.cards.verify(&mut states, &[3, 1, 2], six).unwrap();
        self.keep(6);
        for (state, (from, rows, stand)) in states.iter_mut().zip(dealt) {
            self.stand(state, from, rows, stand);
        }
        self.cards.run_together(&mut states, &next[..3]).unwrap();
        self.keep(3);
    }
}

/// Two cards and the model, or a `SKIPPED` line.
fn there() -> Option<(GgufFile, [Arc<CudaStream>; 2])> {
    let file = nemochonk_common::model()?;
    let there = match Cuda::available() {
        true => Cuda::device_count().expect("the driver counts its devices"),
        false => 0,
    };
    if there < 2 {
        println!("SKIPPED: two cards, and {there} are visible");
        return None;
    }
    let open = |ordinal| Cuda::default_stream(&Cuda::open(ordinal).expect("the device opens"));
    Some((file, [open(0), open(1)]))
}

/// The rows of [`Rig::everything`] that are one pass run again, from what was
/// saved before it.
const AGAIN: Range<usize> = {
    let before = PROMPT.div_ceil(WIDTH) + 1 + 1 + 4;
    before..before + 4
};

/// The rows of logits that a [`Rig`] left, and its drafts.
type Written = (Vec<Vec<f32>>, Vec<(u32, f32)>);

/// Everything over the layers `ranges`, one card's after another's.
fn by_layer(streams: &[Arc<CudaStream>], file: &GgufFile, ranges: &[Range<usize>]) -> Written {
    let mut rig = Rig::new(streams, file, ranges);
    rig.everything();
    (rig.logits, rig.drafts)
}

/// The logits of a prompt's last rows, a pass of many and one of two, behind
/// `pieces` of it that are read whole or for their caches alone.
fn behind(cards: &mut NemoCards, pieces: &[usize], whole: bool) -> Vec<Vec<f32>> {
    let prompt = tokens(1, PROMPT);
    let mut sequence = (cards.sequence(CAPACITY, KvCacheType::F16, false)).unwrap();
    let mut rest = &prompt[..];
    for &rows in pieces {
        let (piece, after) = rest.split_at(rows);
        match whole {
            true => cards.run(&mut sequence, piece, 0, None),
            false => cards.read(&mut sequence, piece),
        }
        .unwrap();
        rest = after;
    }
    let (many, two) = rest.split_at(rest.len() - 2);
    let mut ends = Vec::new();
    for piece in [many, two] {
        cards.run(&mut sequence, piece, 1, None).unwrap();
        let mut logits = vec![0.0; cards.vocab()];
        cards.logits(0, &mut logits).unwrap();
        assert!(logits.iter().all(|v| v.is_finite()));
        ends.push(logits);
    }
    ends
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let dot = |a: &[f32], b: &[f32]| -> f64 {
        let each = a.iter().zip(b).map(|(&a, &b)| f64::from(a) * f64::from(b));
        each.sum()
    };
    dot(a, b) / (dot(a, a) * dot(b, b)).sqrt()
}

#[test]
fn halves_of_the_layers_are_one_model_whoever_makes_the_head() {
    let _cards = nemochonk_common::alone();
    let Some((file, streams)) = there() else {
        return;
    };
    let layers = ModelConfig::from_gguf(&file).expect("it parses").num_layers as usize;
    let (want, _) = by_layer(&streams, &file, &[0..layers / 2, layers / 2..layers]);
    let mut alone: Option<Written> = None;
    for shared in [false, true] {
        let cards = NemoCards::load_halves(&streams, &file, WIDTH, CAPACITY, true);
        let mut rig = Rig::of(cards.expect("the halves load"));
        if shared && !rig.cards.share(&file).expect("the other's rows load") {
            println!("SKIPPED: a shared head, for the cards meet in host memory");
            continue;
        }
        rig.everything();
        assert!(rig.logits.iter().flatten().all(|v| v.is_finite()));
        assert_eq!(rig.logits.len(), want.len());
        let near = rig.logits.iter().zip(&want).map(|(a, b)| cosine(a, b));
        let near = near.fold(1.0, f64::min);
        println!("shared {shared}: a layer split's logits at {near:.7} or better");
        // On these tokens, which are nobody's text, a layer split's own logits
        // come out at 0.9984 with the prompt cut into other pieces.
        assert!(near > 0.995, "a layer split's logits at {near}");
        for row in &rig.logits[AGAIN] {
            assert!(same(row, &rig.logits[AGAIN.start]), "a pass run again");
        }
        if let Some((logits, drafts)) = &alone {
            for (row, (got, want)) in rig.logits.iter().zip(logits).enumerate() {
                assert!(same(got, want), "a shared head's row {row}");
            }
            assert_eq!(bits(&rig.drafts), bits(drafts));
        }
        println!(
            "shared {shared}: {} rows of logits and {} drafts",
            rig.logits.len(),
            rig.drafts.len()
        );
        alone = Some((rig.logits, rig.drafts));
    }
}

/// Streams of `rows` rows that are nobody's.
fn noise(rows: usize, hidden: usize) -> Vec<f32> {
    let noise = |i: usize| ((i * 7919 + i / 977) % 2003) as f32 / 1001.0 - 1.0;
    (0..3 * rows * hidden).map(noise).collect()
}

/// Whether what a layer made, `got`, is `want` but for the order its products
/// were summed in.
fn is_near(got: &[f32], want: &[f32], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}");
    let most = want.iter().fold(0f32, |most, v| most.max(v.abs()));
    let off = want.iter().zip(got).map(|(a, b)| (a - b).abs());
    let off = off.fold(0.0, f32::max) / most;
    let near = cosine(want, got);
    println!("{what}: {off:.2e} of the largest, cosine {near:.8}");
    assert!(off < 1e-3 && near > 0.999_999, "{what}");
}

/// Two cards that divide a long pass's rows too do the same with them: a
/// layer of each kind over the same streams, and the logits of a prompt and of
/// the rows after it, which read what its passes left in the states.
///
/// What a card then contracts for its own rows alone, the experts' way back
/// from the latent space, the library sums in another order, so the bits are
/// not the same.
#[test]
fn a_pass_whose_rows_are_divided_is_the_same_pass() {
    const WIDE: usize = 2048;
    let _cards = nemochonk_common::alone();
    let Some((file, streams)) = there() else {
        return;
    };
    let cards = NemoCards::load_halves(&streams, &file, WIDE, CAPACITY, true);
    let mut cards = cards.expect("the halves load");
    let hidden = cards.config().hidden_size as usize;
    for rows in [2048, 1100, 1025, 777, 301] {
        let input = noise(rows, hidden);
        // A dense block, routed experts behind either mixer, a mixer alone.
        for l in 0..LAYERS {
            let mut after = |divide: bool| {
                cards.divide_rows(divide);
                let made = cards.sequence(CAPACITY, KvCacheType::F16, false);
                (cards.layer_from(&mut made.unwrap(), l, &input, 5, None)).unwrap()
            };
            let (want, got) = (after(false), after(true));
            is_near(&got, &want, &format!("{rows} rows, layer {l}"));
        }
    }
    let prompt = tokens(1, PROMPT);
    let ends = |cards: &mut NemoCards, divide: bool| {
        cards.divide_rows(divide);
        let mut sequence = (cards.sequence(CAPACITY, KvCacheType::F16, false)).unwrap();
        let mut ends = Vec::new();
        let (long, short) = prompt.split_at(PROMPT - 3);
        for piece in long.chunks(WIDE).chain(short.chunks(1)) {
            cards.run(&mut sequence, piece, 1, None).unwrap();
            let mut logits = vec![0.0; cards.vocab()];
            cards.logits(0, &mut logits).unwrap();
            ends.push(logits);
        }
        ends
    };
    let (want, got) = (ends(&mut cards, false), ends(&mut cards, true));
    for (row, (want, got)) in want.iter().zip(&got).enumerate() {
        let near = cosine(want, got);
        println!("logits {row}: cosine {near:.7}");
        assert!(near > 0.995, "logits {row} at {near}");
    }
    // Pieces the cards divide, one too short for the library, a narrow one.
    for divide in [false, true] {
        cards.divide_rows(divide);
        let [want, got] = [true, false].map(|whole| behind(&mut cards, &[WIDE, 300, 5], whole));
        assert!(
            same_rows(&got, &want),
            "read for the caches, divided {divide}"
        );
    }
    // A matrix kept in binary16 is the one a pass makes of it: some of them,
    // and then all.
    for room in [1 << 30, usize::MAX] {
        let taken = cards.keep_halves(&[room; 2]).unwrap();
        println!("{taken:?} bytes of matrices in binary16");
        assert!(taken.iter().all(|&taken| 0 < taken && taken <= room));
        assert!(
            same_rows(&ends(&mut cards, true), &got),
            "with matrices kept"
        );
    }
    assert_eq!(cards.keep_halves(&[usize::MAX; 2]).unwrap(), [0, 0]);
    for (cache, drafted) in [(KvCacheType::F16, true), (KvCacheType::Q8_0, false)] {
        let made = cards.sequence(CAPACITY, cache, drafted).unwrap();
        let said: usize = cards.sequence_bytes(CAPACITY, cache, drafted).iter().sum();
        assert_eq!(said, made.bytes(), "a sequence's bytes");
    }
}

/// Passes of `passes` rows over two cards with half of every layer each, which
/// have room for passes of up to `width`: each layer makes of the streams what
/// it does in two shorter passes, and a prompt's logits are those too.
///
/// The second card's own rows begin in the middle of a pass and are computed up
/// to a whole tile, and the cards gather as many rows of each other's where the
/// first has one more. A pass as long as there is room for has nothing behind
/// it that would take the rest. A card keeps an attention's matrices in binary16
/// if it has the rows to read them there, and with what is kept the logits are
/// the same bits.
fn the_widest_passes(width: usize, passes: &[usize]) {
    const FIRST: usize = 400;
    let _cards = nemochonk_common::alone();
    let Some((file, streams)) = there() else {
        return;
    };
    let cards = NemoCards::load_halves(&streams, &file, width, CAPACITY, false);
    let mut cards = cards.expect("the halves load");
    let hidden = cards.config().hidden_size as usize;
    for &rows in passes {
        let input = noise(rows, hidden);
        for l in 0..LAYERS {
            let mut after = |pieces: &[usize]| {
                let made = cards.sequence(CAPACITY, KvCacheType::F16, false);
                let (mut sequence, mut at) = (made.unwrap(), 0);
                let mut after = Vec::with_capacity(input.len());
                for &rows in pieces {
                    let some = &input[3 * at * hidden..3 * (at + rows) * hidden];
                    after.extend((cards.layer_from(&mut sequence, l, some, 5 + at, None)).unwrap());
                    at += rows;
                }
                after
            };
            let (want, got) = (after(&[FIRST, rows - FIRST]), after(&[rows]));
            is_near(&got, &want, &format!("{rows} rows of {width}, layer {l}"));
        }
        let whole = behind(&mut cards, &[rows, rows], false);
        let pieces = behind(
            &mut cards,
            &[FIRST, rows - FIRST, FIRST, rows - FIRST],
            false,
        );
        for (row, (got, want)) in whole.iter().zip(&pieces).enumerate() {
            let near = cosine(got, want);
            println!("{rows} rows of {width}, logits {row}: cosine {near:.7}");
            assert!(near > 0.995, "logits {row} at {near}");
        }
        let kept = cards.keep_halves(&[usize::MAX; 2]).unwrap();
        println!("{kept:?} bytes kept for passes of {width} rows");
        let attends = [width.div_ceil(2), width / 2].map(|own| own >= 512);
        assert!(kept[0] > 0 && kept[1] > 0);
        assert_eq!(kept[0] > kept[1], attends == [true, false], "{kept:?}");
        let again = behind(&mut cards, &[rows, rows], false);
        assert!(same_rows(&again, &whole), "with matrices kept");
        assert_eq!(cards.drop_halves(&[usize::MAX; 2]).unwrap(), kept);
    }
}

/// Under the 1,024 from which the cards divide a pass's streams, and odd.
#[test]
fn the_widest_pass_of_1023_rows_is_its_pieces() {
    the_widest_passes(1023, &[1023]);
}

/// Over them: one the cards cannot divide, for it is odd, and one they do.
#[test]
fn the_widest_passes_of_1087_rows_are_their_pieces() {
    the_widest_passes(1087, &[1087, 1086]);
}

/// What a sequence takes of each of `cards` is what a server plans for it and
/// what the serving test reckons with. One card that had the whole model, which
/// may not be here, would have the caches of them all and every state.
fn takes_what_is_planned(cards: &NemoCards, file: &GgufFile, split: SplitMode) {
    let config = cards.config();
    let plan =
        |split, of: &[u64]| nemochonk::sequence_takes(file, config, split, 0, of).expect("a plan");
    let takes = plan(split, &[48 << 30; 2]);
    let made = cards.sequence_bytes(CAPACITY, KvCacheType::F16, false);
    let planned = |t: &Takes| CAPACITY as u64 * t.position + t.states;
    let planned: Vec<usize> = takes.iter().map(|t| planned(t) as usize).collect();
    assert_eq!(made, planned, "{split:?}");
    let alone = plan(SplitMode::None, &[1 << 40]);
    let states: u64 = takes.iter().map(|t| t.states).sum();
    let caches = takes.iter().map(|t| t.position);
    let position = match split {
        SplitMode::Tensor => caches.max().expect("a card"),
        _ => caches.sum(),
    };
    assert_eq!(alone, [Takes { position, states }]);
    println!("{split:?}: {takes:?}, and on one card {alone:?}");
}

/// What is kept goes for a sequence that the cards have room for then, and not
/// for one that they have not: with either card some MiB short of its part, all
/// that both keep stays, and with some MiB more the sequence can be made, for
/// which only that card gave up its own.
fn they_go_for_what_fits(cards: &mut NemoCards, streams: &[Arc<CudaStream>; 2]) {
    /// What a sequence takes beside its bytes, and how near to that is asked.
    const ROUNDING: usize = 64 << 20;
    const NEAR: usize = 16 << 20;
    let (cache, kept) = (KvCacheType::F16, cards.kept_bytes());
    // More than a card keeps, so that what it keeps is not enough alone.
    let each = cards.sequence_bytes(1 << 20, cache, false)[0] >> 20;
    let capacity = (kept[0].max(kept[1]) + (1 << 30)) / each;
    let wanted = cards.sequence_bytes(capacity, cache, false);
    for card in [0, 1] {
        let stream = Cuda::new_stream(Cuda::stream_device(&streams[card])).unwrap();
        for (enough, more) in [(false, ROUNDING - NEAR), (true, ROUNDING + NEAR)] {
            let others = crowded::all_but(&stream, wanted[card] + more - kept[card]);
            let made_way = cards.make_way(capacity, cache, false).unwrap();
            assert_eq!(made_way, enough, "card {card}, {more} bytes beside");
            let mut left = kept.clone();
            if enough {
                let made = cards.sequence(capacity, cache, false);
                made.expect("the cards said that they have room");
                left[card] = 0;
            }
            assert_eq!(cards.kept_bytes(), left, "card {card}, enough {enough}");
            drop(others);
        }
        Cuda::synchronize(&stream).unwrap();
        cards.synchronize().unwrap();
        cards.keep_halves(&[usize::MAX; 2]).unwrap();
        assert_eq!(cards.kept_bytes(), kept, "kept again");
    }
    println!("{wanted:?} bytes of a sequence: {kept:?} go only if they are enough");
}

/// Matrices that are kept in binary16 make way while the passes that read them
/// are still under way on both cards, which wait for each other: some of one
/// card's, some of the other's, and then all. What a prompt goes on with is the
/// same bits, and what went is the cards' again to give out.
#[test]
fn matrices_that_make_way_change_no_bit() {
    const WIDE: usize = 2048;
    const SOME: usize = 1 << 30;
    let _cards = nemochonk_common::alone();
    let Some((file, streams)) = there() else {
        return;
    };
    let layers = ModelConfig::from_gguf(&file).expect("it parses").num_layers as usize;
    // Three passes through the library, one that is too short for it, and a
    // token by itself.
    let prompt = tokens(1, 3 * WIDE + 301);
    let free = |card: usize| {
        let device = Cuda::stream_device(&streams[card]);
        Cuda::synchronize_device(device).unwrap();
        Cuda::memory_info(device).unwrap().free as usize
    };
    for halves in [false, true] {
        let cards = match halves {
            true => NemoCards::load_halves(&streams, &file, WIDE, prompt.len(), false),
            false => {
                let ranges = [0..layers / 2, layers / 2..layers];
                NemoCards::load(&streams, &file, &ranges, WIDE, prompt.len(), false)
            }
        };
        let mut cards = cards.expect("the model loads");
        let split = if halves {
            SplitMode::Tensor
        } else {
            SplitMode::Layer
        };
        takes_what_is_planned(&cards, &file, split);
        // The logits of the prompt's last rows, and what went of each card's
        // matrices behind its first two passes, of which nobody waits for one.
        let read = |cards: &mut NemoCards, bytes: [usize; 2]| {
            let made = cards.sequence(prompt.len(), KvCacheType::F16, false);
            let mut sequence = made.unwrap();
            let (first, rest) = prompt.split_at(2 * WIDE);
            for piece in first.chunks(WIDE) {
                cards.read(&mut sequence, piece).unwrap();
            }
            let gone = cards.drop_halves(&bytes).unwrap();
            let (many, one) = rest.split_at(rest.len() - 1);
            let rows = many.chunks(WIDE).chain([one]).map(|piece| {
                cards.run(&mut sequence, piece, 1, None).unwrap();
                let mut logits = vec![0.0; cards.vocab()];
                cards.logits(0, &mut logits).unwrap();
                logits
            });
            (rows.collect::<Vec<_>>(), gone)
        };
        let (want, gone) = read(&mut cards, [usize::MAX; 2]);
        assert_eq!(gone, [0, 0], "nothing is kept yet");
        let all = cards.keep_halves(&[usize::MAX; 2]).unwrap();
        assert!(all.iter().all(|&kept| kept > 2 * SOME), "{all:?} kept");
        assert_eq!(cards.kept_bytes(), all);
        they_go_for_what_fits(&mut cards, &streams);
        for bytes in [[0, 0], [1, 0], [0, SOME], [SOME, 1], [usize::MAX; 2]] {
            let (before, had) = (cards.kept_bytes(), [0, 1].map(free));
            let (got, gone) = read(&mut cards, bytes);
            assert!(same_rows(&got, &want), "halves {halves}, {gone:?} dropped");
            let left = cards.kept_bytes();
            for card in [0, 1] {
                assert!(gone[card] >= bytes[card].min(before[card]), "{gone:?}");
                assert_eq!(gone[card] > 0, bytes[card] > 0, "{gone:?} of {bytes:?}");
                assert_eq!(left[card], before[card] - gone[card]);
                // But for what the allocator holds on to, to give out itself.
                let back = free(card).saturating_sub(had[card]);
                assert!(back.abs_diff(gone[card]) < 256 << 20, "{back} of {gone:?}");
            }
            println!("halves {halves}: {gone:?} bytes went, {left:?} are left, the same bits");
        }
        assert_eq!(cards.kept_bytes(), [0, 0]);
    }
}

/// Nothing is kept for passes that are too narrow for the library, which alone
/// reads it.
#[test]
fn matrices_are_kept_for_passes_that_read_them() {
    let _cards = nemochonk_common::alone();
    let Some((file, streams)) = there() else {
        return;
    };
    let one = core::slice::from_ref(&(0..LAYERS));
    for (width, reads) in [(WIDTH / 2, false), (WIDTH - 1, false), (WIDTH, true)] {
        let cards = NemoCards::load(&streams[..1], &file, one, width, CAPACITY, false);
        let cards = cards.expect("the layers load");
        let kept = cards.keep_halves(&[usize::MAX]).unwrap();
        println!("{kept:?} bytes kept for passes of {width} rows");
        assert_eq!(kept[0] > 0, reads, "{width} rows");
    }
}

/// What the rows after a piece of a prompt read of it is all there when the
/// piece ends with the last layer's caches: where that layer attends and where
/// it is recurrent, on one card and behind another.
#[test]
fn a_piece_read_for_its_caches_leaves_the_same() {
    let _cards = nemochonk_common::alone();
    let Some((file, streams)) = there() else {
        return;
    };
    let config = ModelConfig::from_gguf(&file).expect("it parses");
    let nemo: &NemoConfig = config.get().expect("a nemochonk configuration");
    let last = [ATTENDS, LAYERS].map(|end| nemo.is_attention(end as u32 - 1));
    assert_eq!(last, [true, false], "a layer of either kind at the end");
    // From one cut to the next on a card.
    for cuts in [&[0, ATTENDS][..], &[0, LAYERS], &[0, 3, ATTENDS]] {
        let ranges: Vec<_> = cuts.windows(2).map(|cut| cut[0]..cut[1]).collect();
        let on = &streams[..ranges.len()];
        let cards = NemoCards::load(on, &file, &ranges, WIDTH, CAPACITY, false);
        let mut cards = cards.expect("the layers load");
        let pieces = [WIDTH, WIDTH, WIDTH, 300, 5, WIDTH];
        let [want, got] = [true, false].map(|whole| behind(&mut cards, &pieces, whole));
        assert!(same_rows(&got, &want), "layers {ranges:?}");
        println!("layers {ranges:?}: the same logits");
    }
}

/// Every row of a wide pass's logits and of narrow ones', in page-locked
/// memory and in the caller's own, with errors in between.
fn read_both_ways(cards: &mut NemoCards) -> Vec<Vec<f32>> {
    const ROWS: usize = 6;
    let prompt = tokens(1, WIDTH + 4 * ROWS);
    let mut sequence = (cards.sequence(CAPACITY, KvCacheType::F16, false)).unwrap();
    let mut room = cards.host_row().unwrap();
    let mut own = vec![0.0; cards.vocab()];
    let mut seen: Vec<Vec<f32>> = Vec::new();
    let (wide, narrow) = prompt.split_at(WIDTH);
    for piece in core::iter::once(wide).chain(narrow.chunks(ROWS)) {
        cards.run(&mut sequence, piece, ROWS, None).unwrap();
        for row in [5, 5, 2, 1, 4, 3, 0] {
            cards.logits(row, &mut own).unwrap();
            let there = cards.logits_on_host(row, &mut room).unwrap();
            assert!(same(there, &own), "row {row} of {}", piece.len());
            // As a grammar does, that leaves out what it does not allow.
            there.fill(f32::NEG_INFINITY);
            seen.push(own.clone());
        }
        // None of these is a row, and none is in the way of the next.
        assert!(cards.logits_on_host(ROWS, &mut room).is_err());
        assert!(cards.logits_on_host(usize::MAX, &mut room).is_err());
        assert!(cards.logits(ROWS, &mut own).is_err());
        let short = own.len() - 1;
        assert!(cards.logits(0, &mut own[..short]).is_err());
        let there = cards.logits_on_host(0, &mut room).unwrap();
        assert!(same(there, &seen[seen.len() - 1]), "a row after errors");
    }
    // Shrinking from six rows to one invalidates rows 1..6; a cache-only pass
    // invalidates row 0 as well.
    let one = tokens(2, 1);
    cards.run(&mut sequence, &one, 1, None).unwrap();
    cards.logits(0, &mut own).unwrap();
    let there = cards.logits_on_host(0, &mut room).unwrap();
    assert!(same(there, &own), "row 0 after one-row pass");
    assert!(cards.logits(1, &mut own).is_err());
    assert!(cards.logits_on_host(1, &mut room).is_err());
    assert!(cards.greedy(2).is_err());
    let unread = tokens(3, WIDTH);
    cards.read(&mut sequence, &unread).unwrap();
    // Invalid readbacks right after an async cache-only pass must fail without
    // halting or resetting the cards' in-flight work.
    assert!(cards.logits(0, &mut own).is_err());
    assert!(cards.logits_on_host(0, &mut room).is_err());
    assert!(cards.greedy(1).is_err());
    let next = tokens(4, 1);
    cards.run(&mut sequence, &next, 1, None).unwrap();
    cards.logits(0, &mut own).unwrap();
    let after = own.clone();
    let there = cards.logits_on_host(0, &mut room).unwrap();
    assert!(
        same(there, &after),
        "decode after rejected cache-only reads"
    );

    // An uninterrupted control sequence over the exact same tokens must match
    // bit for bit.
    let mut control = (cards.sequence(CAPACITY, KvCacheType::F16, false)).unwrap();
    for piece in core::iter::once(wide).chain(narrow.chunks(ROWS)) {
        cards.run(&mut control, piece, ROWS, None).unwrap();
    }
    cards.run(&mut control, &one, 1, None).unwrap();
    cards.read(&mut control, &unread).unwrap();
    cards.run(&mut control, &next, 1, None).unwrap();
    cards.logits(0, &mut own).unwrap();
    assert!(
        same(&after, &own),
        "rejected readbacks must not disturb an in-flight cache-only pass"
    );
    seen
}

/// A row of logits is the same in page-locked memory as in the caller's own,
/// whichever row it is and however often its room has been used. A row that is
/// not there is an error, and the cards go on.
#[test]
fn logits_in_page_locked_memory_are_the_ones_on_the_card() {
    let _cards = nemochonk_common::alone();
    let Some((file, streams)) = there() else {
        return;
    };
    for halves in [false, true] {
        let cards = match halves {
            true => NemoCards::load_halves(&streams, &file, WIDTH, CAPACITY, false),
            false => {
                let first = core::slice::from_ref(&(0..LAYERS));
                NemoCards::load(&streams[..1], &file, first, WIDTH, CAPACITY, false)
            }
        };
        let mut cards = cards.expect("the model loads");
        let shared = halves && cards.share(&file).expect("the other's rows load");
        let seen = read_both_ways(&mut cards);
        // Not one row over and over: 5 twice, and then others.
        assert!(same(&seen[0], &seen[1]) && !same(&seen[1], &seen[2]));
        assert!(!same(&seen[0], &seen[7]), "another pass's");
        println!(
            "halves {halves}, shared {shared}: {} rows the same",
            seen.len()
        );
    }
}

#[test]
fn where_the_layers_are_divided_changes_no_bit() {
    let _cards = nemochonk_common::alone();
    let Some((file, streams)) = there() else {
        return;
    };
    let one = core::slice::from_ref(&(0..LAYERS));
    let (want, drafts) = by_layer(&streams[..1], &file, one);
    // No attention before the first cut; one of the two after the second.
    for (cut, shared) in [(3, false), (7, false), (7, true), (3, true)] {
        let mut split = Rig::new(&streams, &file, &[0..cut, cut..LAYERS]);
        if shared && !split.cards.share(&file).expect("the other's rows load") {
            println!("SKIPPED: shared passes, for the cards meet in host memory");
            continue;
        }
        split.everything();
        for (row, (got, want)) in split.logits.iter().zip(&want).enumerate() {
            assert!(same(got, want), "cut at {cut}, shared {shared}: row {row}");
        }
        assert_eq!(split.logits.len(), want.len());
        assert_eq!(
            bits(&split.drafts),
            bits(&drafts),
            "cut at {cut}, shared {shared}"
        );
        println!(
            "cut at {cut}, shared {shared}: {} rows of logits and {} drafts the same",
            want.len(),
            drafts.len()
        );
    }
}
