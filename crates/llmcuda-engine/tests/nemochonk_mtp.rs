//! `nemochonk`'s MTP block, which drafts, and the passes that verify what it
//! drafts.
//!
//! A drafted text has to be the text written without drafts, so what is held
//! to the bit is the trunk: a row of a pass of up to four has the logits it
//! has alone, wherever the pass lies, and after a pass whose last rows are
//! taken back the sequence is where it was. The same holds where the rows are
//! those of several sequences, which come and go, and what the block drafts
//! for one of them after is what it would have without the others. What the block drafts can only
//! be good or bad. It is held to its CPU reference and to how much of the
//! model's own text it foresees.
//!
//! One test, because it loads the model. Needs a device, the model, the
//! block's file and the long capture's text (`docs/ORACLE.md`); skips
//! without, and says so.
#[allow(dead_code)]
mod nemochonk_common;

use std::sync::Arc;

use cudarc::driver::CudaStream;
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_cuda::device::driver_available;
use llmcuda_engine::cache::buffer::Home;
use llmcuda_engine::models::nemochonk::NemoError;
use llmcuda_engine::models::nemochonk::cuda::{
    NemoCheckpoint, NemoModel, NemoMtp, NemoPass, NemoState,
};
use llmcuda_gguf::GgufFile;
use llmcuda_kernels::compare::compare;
use llmcuda_kernels::nemochonk::forward::mtp_hidden_states;
use llmcuda_model::KvCacheType;
use nemochonk_common::FileWeights;

const CAPACITY: usize = 2600;
/// Greedy tokens decoded where the bits are compared.
const TOKENS: usize = 90;

/// [`NemoPass::follow`], or [`NemoPass::follow_through`].
type Follow = fn(
    &mut NemoPass,
    &Arc<CudaStream>,
    &NemoModel,
    &NemoMtp,
    &mut NemoState,
    usize,
) -> Result<(), NemoError>;

struct Rig {
    stream: Arc<CudaStream>,
    model: NemoModel,
    mtp: NemoMtp,
    pass: NemoPass,
    state: NemoState,
}

impl Rig {
    fn new_state(&self, cache: KvCacheType) -> NemoState {
        NemoState::new(&self.stream, &self.model, CAPACITY, cache)
            .and_then(|state| state.drafted(&self.stream, &self.model))
            .expect("a sequence")
    }

    fn new(file: &GgufFile, block: &GgufFile) -> Self {
        let ctx = Cuda::open(0).expect("device 0 opens");
        let stream = Cuda::default_stream(&ctx);
        let model = NemoModel::load(&ctx, &stream, file).expect("the model loads");
        let mtp = NemoMtp::load(&ctx, &stream, block, &model).expect("the block loads");
        let pass = NemoPass::new(&stream, &model, 2048, CAPACITY)
            .and_then(|pass| pass.with_drafts(&stream, &model))
            .expect("scratch");
        let state = NemoState::new(&stream, &model, CAPACITY, KvCacheType::Q8_0)
            .and_then(|state| state.drafted(&stream, &model))
            .expect("a sequence");
        Self {
            stream,
            model,
            mtp,
            pass,
            state,
        }
    }

    /// Read `prompt` in passes of `piece`, the block behind the trunk, and
    /// give the token after it.
    fn enter(&mut self, prompt: &[u32], piece: usize) -> u32 {
        self.enter_with(prompt, piece, NemoPass::follow)
    }

    fn enter_with(&mut self, prompt: &[u32], piece: usize, follow: Follow) -> u32 {
        let (stream, model, state) = (&self.stream, &self.model, &mut self.state);
        state.reset(stream).unwrap();
        let mut next = 0;
        for tokens in prompt.chunks(piece) {
            self.pass
                .run(stream, model, state, tokens, 1, None)
                .unwrap();
            next = self.pass.greedy(stream, model, 1).unwrap()[0] as u32;
            let rows = tokens.len();
            follow(&mut self.pass, stream, model, &self.mtp, state, rows).unwrap();
        }
        next
    }

    fn logits(&self, rows: usize) -> Vec<f32> {
        let mut logits = vec![0.0; rows * self.model.vocab()];
        Cuda::copy_to_host(
            &self.stream,
            &self.pass.logits(&self.stream),
            0,
            &mut logits,
        )
        .unwrap();
        logits
    }

    fn checkpoint(&self) -> NemoCheckpoint {
        let mut at = NemoCheckpoint::new(&self.stream, &self.model, Home::Device, true).unwrap();
        self.state.save(&self.stream, &mut at).unwrap();
        at
    }

    /// Up to three tokens after `text`, whose last the state has not read.
    fn draft(&mut self, text: &[u32]) -> Vec<(u32, f32)> {
        let unread = &text[self.state.position() + 1 - self.state.unread()..];
        let mut drafted = Vec::new();
        let more = |so_far: &[(u32, f32)]| so_far.len() < 3;
        self.pass
            .draft(
                &self.stream,
                &self.model,
                &self.mtp,
                &mut self.state,
                unread,
                more,
                &mut drafted,
            )
            .unwrap();
        drafted
    }

    /// The block's rows of a prompt against its reference's, from the trunk
    /// rows the device made.
    fn the_block_matches_its_reference(&mut self, block: &GgufFile, prompt: &[u32]) {
        let n = self.model.config().hidden_size as usize;
        self.state.reset(&self.stream).unwrap();
        let (stream, model, state) = (&self.stream, &self.model, &mut self.state);
        self.pass
            .run(stream, model, state, prompt, 0, None)
            .unwrap();
        let trunk = Cuda::download(stream, &self.pass.hidden(stream)).unwrap();
        self.pass
            .follow_through(stream, model, &self.mtp, state, prompt.len())
            .unwrap();
        // The last row waits for its token.
        let rows = prompt.len() - 1;
        let got = Cuda::download(stream, &self.pass.hidden(stream)).unwrap();
        let mut embedded = Vec::new();
        for &token in &prompt[1..] {
            model.embedding(token, &mut embedded);
        }
        let weights = FileWeights::new(block);
        let (config, trunk) = (model.config(), &trunk[..rows * n]);
        let want = mtp_hidden_states(config, &weights, &embedded, trunk, &mut |_, _, _| {});
        let r = compare(&got[..rows * n], &want);
        println!(
            "the block over {rows} rows: max_abs {:.3e} cos {:.7}",
            r.max_abs_error, r.cosine_similarity
        );
        assert!(r.cosine_similarity > 0.9995, "{}", r.cosine_similarity);
    }

    /// A greedy text after `prompt` a row at a time, and then in passes of
    /// one to four rows, the last of which are wrong now and then: every row
    /// that stands has its bits.
    fn a_row_of_a_window_has_the_bits_it_has_alone(&mut self, prompt: &[u32]) {
        let mut text = prompt.to_vec();
        text.push(self.enter(prompt, 2048));
        let entered = self.checkpoint();
        let mut alone = Vec::new();
        for _ in 0..TOKENS {
            let (stream, model, state) = (&self.stream, &self.model, &mut self.state);
            let last = &text[text.len() - 1..];
            self.pass.run(stream, model, state, last, 1, None).unwrap();
            text.push(self.pass.greedy(stream, model, 1).unwrap()[0] as u32);
            alone.push(self.logits(1));
        }
        self.state.restore(&self.stream, &entered).unwrap();
        let (mut at, mut step) = (0, 0);
        while at + 4 < TOKENS {
            let rows = 1 + step % 4;
            let right = 1 + step / 4 % rows;
            let mut window = text[prompt.len() + at..][..rows].to_vec();
            for token in &mut window[right..] {
                *token = 1000 + 7 * step as u32;
            }
            self.catch_up(&text[..prompt.len() + at + 1]);
            let (stream, model, state) = (&self.stream, &self.model, &mut self.state);
            self.pass.verify(stream, model, state, &window).unwrap();
            let logits = self.logits(rows);
            for (r, row) in logits.chunks(self.model.vocab()).take(right).enumerate() {
                let same = row.iter().zip(&alone[at + r]);
                let same = same.filter(|(a, b)| a.to_bits() == b.to_bits()).count();
                let place = prompt.len() + at;
                assert_eq!(same, row.len(), "row {r} of {rows} from position {place}");
            }
            let state = &mut self.state;
            self.pass.note(&self.stream, state, 0, right).unwrap();
            self.pass
                .stand(&self.stream, state, 0, rows, right)
                .unwrap();
            assert_eq!(state.position(), prompt.len() + at + right);
            at += right;
            step += 1;
        }
        println!(
            "from {}: {at} rows in {step} passes, the bits they have alone",
            prompt.len()
        );
    }

    /// Greedy texts after `prompts` by themselves, and then in passes of a
    /// row each while others join them and leave: the bits of every row, and
    /// what is drafted after the last, are the ones without company.
    fn a_row_among_sequences_has_the_bits_it_has_alone(
        &mut self,
        prompts: &[&[u32]],
        cache: KvCacheType,
    ) {
        const STEPS: usize = 36;
        let vocab = self.model.vocab();
        let mut texts = Vec::new();
        let mut alone = Vec::new();
        let mut states = Vec::new();
        for prompt in prompts {
            self.state = self.new_state(cache);
            let mut text = prompt.to_vec();
            text.push(self.enter(prompt, 2048));
            let mut rows = Vec::new();
            for _ in 0..STEPS {
                self.catch_up(&text);
                let (stream, model, state) = (&self.stream, &self.model, &mut self.state);
                let last = &text[text.len() - 1..];
                self.pass.run(stream, model, state, last, 1, None).unwrap();
                text.push(self.pass.greedy(stream, model, 1).unwrap()[0] as u32);
                rows.push(self.logits(1));
                let state = &mut self.state;
                self.pass.note(&self.stream, state, 0, 1).unwrap();
            }
            let drafted = self.draft(&text);
            alone.push((rows, drafted));
            texts.push(text);
            self.state = self.new_state(cache);
            self.enter(prompt, 2048);
            let entered = self.new_state(cache);
            states.push(core::mem::replace(&mut self.state, entered));
        }
        // The steps each has taken. The last joins late, and the second takes
        // turns off, so that the rows are of other sequences now and then.
        let mut done = vec![0; prompts.len()];
        let (mut step, mut passes) = (0, 0);
        while done.iter().any(|&d| d < STEPS) {
            let mut on: Vec<usize> = (0..prompts.len())
                .filter(|&i| done[i] < STEPS && (i + 1 < prompts.len() || step >= 5))
                .filter(|&i| i != 1 || step % 3 != 2)
                .collect();
            step += 1;
            let shift = step % on.len().max(1);
            on.rotate_left(shift);
            on.truncate(NemoPass::TOGETHER);
            if on.is_empty() {
                continue;
            }
            for &i in &on {
                core::mem::swap(&mut self.state, &mut states[i]);
                self.catch_up(&texts[i][..prompts[i].len() + done[i] + 1]);
                core::mem::swap(&mut self.state, &mut states[i]);
            }
            let tokens: Vec<u32> = on
                .iter()
                .map(|&i| texts[i][prompts[i].len() + done[i]])
                .collect();
            let mut each: Vec<Option<&mut NemoState>> = states.iter_mut().map(Some).collect();
            let mut each: Vec<&mut NemoState> =
                on.iter().map(|&i| each[i].take().expect("once")).collect();
            let (stream, model) = (&self.stream, &self.model);
            self.pass
                .run_together(stream, model, &mut each, &tokens)
                .unwrap();
            for (row, state) in each.iter_mut().enumerate() {
                self.pass.note(stream, state, row, 1).unwrap();
            }
            let logits = self.logits(on.len());
            for (row, &i) in logits.chunks(vocab).zip(&on) {
                let same = row.iter().zip(&alone[i].0[done[i]]);
                let same = same.filter(|(a, b)| a.to_bits() == b.to_bits()).count();
                let at = prompts[i].len() + done[i];
                assert_eq!(same, vocab, "position {at} beside {on:?}, {cache:?}");
                done[i] += 1;
            }
            passes += 1;
        }
        for (i, state) in states.into_iter().enumerate() {
            self.state = state;
            assert_eq!(
                self.draft(&texts[i]),
                alone[i].1,
                "drafts of {i}, {cache:?}"
            );
        }
        println!(
            "{} sequences from {:?}, {cache:?}: {} rows in {passes} passes, the bits they \
             have alone",
            prompts.len(),
            prompts.iter().map(|p| p.len()).collect::<Vec<_>>(),
            STEPS * prompts.len(),
        );
    }

    /// Two greedy texts by themselves, and then in passes of one to three rows
    /// of each, the last of which are wrong now and then, after one pass of
    /// the block drafted for both: the drafts are those of each alone, and
    /// every row that stands has the bits it has alone.
    fn two_sequences_draft_and_verify_in_one_pass(
        &mut self,
        prompts: [&[u32]; 2],
        cache: KvCacheType,
    ) {
        const WINDOWS: [[usize; 2]; 7] = [[2, 2], [1, 2], [2, 1], [1, 1], [3, 1], [2, 2], [1, 3]];
        let mut texts = Vec::new();
        let mut alone = Vec::new();
        let mut states = Vec::new();
        for prompt in prompts {
            self.state = self.new_state(cache);
            let mut text = prompt.to_vec();
            text.push(self.enter(prompt, 2048));
            let entered = self.checkpoint();
            let mut rows = Vec::new();
            for _ in 0..TOKENS {
                let (stream, model, state) = (&self.stream, &self.model, &mut self.state);
                let last = &text[text.len() - 1..];
                self.pass.run(stream, model, state, last, 1, None).unwrap();
                text.push(self.pass.greedy(stream, model, 1).unwrap()[0] as u32);
                rows.push(self.logits(1));
            }
            self.state.restore(&self.stream, &entered).unwrap();
            let next = self.new_state(cache);
            states.push(core::mem::replace(&mut self.state, next));
            texts.push(text);
            alone.push(rows);
        }
        let vocab = self.model.vocab();
        let (mut at, mut step) = ([0; 2], 0);
        while at.iter().all(|&at| at + 4 < TOKENS) {
            let rows = WINDOWS[step % WINDOWS.len()];
            let right = [1 + step % rows[0], 1 + step / 2 % rows[1]];
            let upto = |i: usize| prompts[i].len() + at[i] + 1;
            // Each by itself first, and back.
            let mut own = Vec::new();
            for i in 0..2 {
                core::mem::swap(&mut self.state, &mut states[i]);
                let before = self.checkpoint();
                own.push(self.draft(&texts[i][..upto(i)])[0]);
                self.state.restore(&self.stream, &before).unwrap();
                core::mem::swap(&mut self.state, &mut states[i]);
            }
            // Three rows stood of one now and then: the block reads all but
            // its last before.
            for i in 0..2 {
                let (stream, model) = (&self.stream, &self.model);
                let unread = states[i].unread();
                if unread > 2 {
                    let unread = &texts[i][upto(i) - unread..upto(i) - 1];
                    self.pass
                        .catch_up(stream, model, &self.mtp, &mut states[i], unread)
                        .unwrap();
                    assert_eq!(states[i].unread(), 1);
                }
            }
            let unread = [0, 1].map(|i| &texts[i][upto(i) - states[i].unread()..upto(i)]);
            let [first, second] = &mut states[..] else {
                unreachable!()
            };
            let (stream, model) = (&self.stream, &self.model);
            let both = &mut [first, second];
            let drafted = self
                .pass
                .draft_together(stream, model, &self.mtp, both, &unread)
                .unwrap();
            assert_eq!(drafted[..], own, "drafted together at {at:?}, {cache:?}");

            let mut windows = Vec::new();
            for i in 0..2 {
                let from = prompts[i].len() + at[i];
                windows.extend_from_slice(&texts[i][from..][..right[i]]);
                windows.extend((right[i]..rows[i]).map(|r| 1000 + (7 * step + r) as u32));
            }
            self.pass
                .verify_together(stream, model, both, &rows, &windows)
                .unwrap();
            let logits = self.logits(rows[0] + rows[1]);
            let mut from = 0;
            for i in 0..2 {
                let own = logits[from * vocab..].chunks(vocab).take(right[i]);
                for (r, row) in own.enumerate() {
                    let same = row.iter().zip(&alone[i][at[i] + r]);
                    let same = same.filter(|(a, b)| a.to_bits() == b.to_bits()).count();
                    let place = prompts[i].len() + at[i];
                    assert_eq!(same, vocab, "row {r} of {rows:?} at {place}, {cache:?}");
                }
                let (stream, state) = (&self.stream, &mut states[i]);
                self.pass.note(stream, state, from, right[i]).unwrap();
                self.pass
                    .stand(stream, state, from, rows[i], right[i])
                    .unwrap();
                from += rows[i];
                at[i] += right[i];
                assert_eq!(states[i].position(), prompts[i].len() + at[i]);
            }
            step += 1;
        }
        println!(
            "two sequences from {:?}, {cache:?}: {at:?} rows in {step} passes, drafted for \
             together, the bits and the drafts they have alone",
            prompts.map(<[u32]>::len),
        );
    }

    /// Take the block over `text`'s rows it has not read, if a step might
    /// leave it more than are kept.
    fn catch_up(&mut self, text: &[u32]) {
        let (stream, model, state) = (&self.stream, &self.model, &mut self.state);
        if state.unread() > NemoPass::UNREAD {
            let unread = &text[state.position() + 1 - state.unread()..];
            self.pass
                .catch_up(stream, model, &self.mtp, state, unread)
                .unwrap();
        }
    }

    /// The block takes from a prompt what its later rows read, and no more:
    /// the same drafts, and as sure of them, as when it is taken through.
    fn a_prompt_is_read_as_far_as_it_is_wanted(&mut self, prompt: &[u32], piece: usize) {
        let mut text = prompt.to_vec();
        text.push(self.enter(prompt, piece));
        let drafted = self.draft(&text);
        let next = self.enter_with(prompt, piece, NemoPass::follow_through);
        assert_eq!(next, text[prompt.len()]);
        assert_eq!(self.draft(&text), drafted, "in passes of {piece}");
        println!("read for its cache or through, the block drafts {drafted:?}");
    }

    /// The same drafts from a checkpoint as from where it was taken.
    fn a_checkpoint_holds_what_the_block_has_not_read(&mut self, prompt: &[u32]) {
        let mut text = prompt.to_vec();
        text.push(self.enter(prompt, 700));
        // Some of the trunk's rows unread.
        for _ in 0..5 {
            let (stream, model, state) = (&self.stream, &self.model, &mut self.state);
            let last = &text[text.len() - 1..];
            self.pass.run(stream, model, state, last, 1, None).unwrap();
            text.push(self.pass.greedy(stream, model, 1).unwrap()[0] as u32);
            self.pass.note(stream, state, 0, 1).unwrap();
        }
        assert_eq!(self.state.unread(), 6);
        let at = self.checkpoint();
        let drafted = self.draft(&text);
        // Elsewhere, and back.
        self.enter(&prompt[..40], 40);
        self.enter(prompt, 700);
        self.state.restore(&self.stream, &at).unwrap();
        assert_eq!(self.draft(&text), drafted);
        println!("a checkpoint with 6 rows unread drafts the same: {drafted:?}");
    }

    /// Of a greedy text after `prompt`, how many tokens of three drafted at
    /// each place are the text's.
    fn foreseen(&mut self, prompt: &[u32]) -> f64 {
        let mut text = prompt.to_vec();
        text.push(self.enter(prompt, 2048));
        let mut drafts = Vec::new();
        for _ in 0..TOKENS {
            drafts.push(self.draft(&text));
            let (stream, model, state) = (&self.stream, &self.model, &mut self.state);
            let last = &text[text.len() - 1..];
            self.pass.run(stream, model, state, last, 1, None).unwrap();
            text.push(self.pass.greedy(stream, model, 1).unwrap()[0] as u32);
            self.pass.note(stream, state, 0, 1).unwrap();
        }
        let text = &text[prompt.len() + 1..];
        let kept = |(at, drafted): (usize, &Vec<(u32, f32)>)| {
            let right = drafted.iter().zip(&text[at..]);
            right.take_while(|(d, t)| d.0 == **t).count()
        };
        let known = TOKENS - 2;
        let all: usize = drafts[..known].iter().enumerate().map(kept).sum();
        all as f64 / known as f64
    }
}

#[test]
fn drafts_are_good_and_leave_no_trace() {
    let (Some(file), Some(block), Some(golden)) = (
        nemochonk_common::model(),
        nemochonk_common::mtp(),
        nemochonk_common::long(),
    ) else {
        return;
    };
    if !driver_available() {
        println!("SKIPPED: no CUDA driver on this host");
        return;
    }
    let block = GgufFile::open(&block).expect("the block's file parses");
    let mut rig = Rig::new(&file, &block);
    let text: Vec<u32> = golden.tokens().iter().map(|&t| t as u32).collect();
    rig.the_block_matches_its_reference(&block, &text[..24]);
    // Over the first splits of a row's keys, and over the position from which
    // a row chooses what it reads.
    for prompt in [40, 1000, 2000] {
        rig.a_row_of_a_window_has_the_bits_it_has_alone(&text[..prompt]);
    }
    // One that every pass reads whole, one that comes to the budget and one
    // past it, and a fourth and a fifth.
    let prompts = [
        &text[..40],
        &text[..2100],
        &text[..2040],
        &text[..700],
        &text[..1300],
    ];
    for cache in [KvCacheType::Q8_0, KvCacheType::F16] {
        rig.a_row_among_sequences_has_the_bits_it_has_alone(&prompts, cache);
        rig.two_sequences_draft_and_verify_in_one_pass([&text[..40], &text[..2020]], cache);
    }
    rig.state = rig.new_state(KvCacheType::Q8_0);
    rig.a_checkpoint_holds_what_the_block_has_not_read(&text[..1500]);
    // In wide passes, and with one of a few rows at the end.
    for (prompt, piece) in [(1500, 700), (2403, 800)] {
        rig.a_prompt_is_read_as_far_as_it_is_wanted(&text[..prompt], piece);
    }
    let foreseen = [40, 1000, 2000].map(|prompt| rig.foreseen(&text[..prompt]));
    println!("of three tokens drafted the text's were {foreseen:.2?}");
    assert!(foreseen.iter().sum::<f64>() > 3.0, "{foreseen:?}");
}
