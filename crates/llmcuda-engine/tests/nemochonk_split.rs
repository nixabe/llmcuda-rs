//! `nemochonk` over two cards against the same layers on one, to the bit.
//!
//! A card runs its layers over whatever streams it is handed, so where they
//! are divided changes no value: not of a prompt's passes, nor of narrow ones
//! over several sequences, nor what is left when drafts are taken back or a
//! sequence is saved and restored. The model's first layers are enough to
//! show it, with the head after the last of them, and one card holds those.
//!
//! With the MTP block's file there too, it drafts the same. Needs two cards
//! and the model; SKIPS without, the drafts without the block.
#[allow(dead_code)]
mod nemochonk_common;

use core::ops::Range;
use std::sync::Arc;

use cudarc::driver::CudaStream;
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_engine::cache::buffer::Home;
use llmcuda_engine::models::nemochonk::cuda::{NemoCards, NemoMtp, NemoSave, NemoSequence};
use llmcuda_gguf::GgufFile;
use llmcuda_model::KvCacheType;

/// Attention, a dense block, mixers alone and routed experts.
const LAYERS: usize = 10;
const WIDTH: usize = 512;
/// Past the positions an attention row reads.
const PROMPT: usize = 2500;
const CAPACITY: usize = PROMPT + 40;

fn tokens(seed: usize, len: usize) -> Vec<u32> {
    (0..len)
        .map(|i| 1000 + ((seed * 104_729 + i * 7919) % 100_000) as u32)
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
        let cards = cards.expect("the layers load");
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
        let next = tokens(3, 16);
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
    }
}

#[test]
fn where_the_layers_are_divided_changes_no_bit() {
    let Some(file) = nemochonk_common::model() else {
        return;
    };
    let there = match Cuda::available() {
        true => Cuda::device_count().expect("the driver counts its devices"),
        false => 0,
    };
    if there < 2 {
        println!("SKIPPED: two cards, and {there} are visible");
        return;
    }
    let open = |ordinal| Cuda::default_stream(&Cuda::open(ordinal).expect("the device opens"));
    let streams = [open(0), open(1)];
    let mut whole = Rig::new(&streams[..1], &file, core::slice::from_ref(&(0..LAYERS)));
    whole.everything();
    let (want, drafts) = (whole.logits, whole.drafts);
    drop(whole.cards);
    drop(whole.mtp);
    // No attention before the first cut; one of the two after the second.
    for cut in [3, 7] {
        let mut split = Rig::new(&streams, &file, &[0..cut, cut..LAYERS]);
        split.everything();
        for (row, (got, want)) in split.logits.iter().zip(&want).enumerate() {
            assert!(want.iter().all(|v| v.is_finite()));
            assert!(got == want, "cut at {cut}: row {row} of the logits");
        }
        assert_eq!(split.logits.len(), want.len());
        assert_eq!(split.drafts, drafts, "cut at {cut}");
        println!(
            "cut at {cut}: {} rows of logits and {} drafts the same",
            want.len(),
            drafts.len()
        );
    }
}
