//! A draft, launch by launch.

use cudarc::driver::CudaSlice;
use llmcuda_backend::{Backend, Collective};
use llmcuda_cuda::Cuda;
use llmcuda_cuda::comm::Rank;
use llmcuda_cuda::kernels::hy4::{self, LayerWeights, Pass, PassView, Segment};
use llmcuda_cuda::kernels::hy4_dfly::{BLOCK, Corrected, Correction, Opening, Source, Turned};
use llmcuda_cuda::kernels::hy4_trunk::{Activations, Input, Join, Run};
use llmcuda_cuda::kernels::lm_head::{HeadFormat, HeadTensor};

use super::super::{Res, err};
use super::{Drafter, Job, Target};

/// fp32 alone, for the products of a few rows.
fn full(to: &mut CudaSlice<f32>) -> Activations<'_> {
    Activations {
        full: Some(to),
        half: None,
    }
}

impl Drafter {
    /// Submit a draft: [`Self::drafted`] has its tokens once the stream gets
    /// there. Every card of the target's calls it with the same job.
    pub fn draft(&mut self, rank: &Rank, target: &Target<'_>, job: &Job<'_>) -> Res<()> {
        let rows = job.tokens;
        let most = self.config.max_draft_tokens() as usize;
        if !(1..=most).contains(&rows)
            || job.kept >= BLOCK
            || job.latents.len() != self.layers.len()
        {
            return Err(err(format!("a draft of {rows} tokens, of {most} at most")));
        }
        self.enter(rank, target, job)?;
        self.open(rank, target, job)?;
        for layer in 0..self.layers.len() {
            self.attention(rank, target, layer, job)?;
            self.feed_forward(rank, target, layer, rows)?;
        }
        self.choose(rank, target, job)
    }

    /// What the block is, and the target's rows it reads.
    fn enter(&mut self, rank: &Rank, target: &Target<'_>, job: &Job<'_>) -> Res<()> {
        let (s, stream, rows) = (&mut self.s, &rank.stream, job.tokens);
        if s.resident != job.sequence {
            let mut table = [0u64; BLOCK];
            let table = &mut table[..job.latents.len()];
            for (to, at) in table.iter_mut().zip(job.latents) {
                *to = at.raw();
            }
            Cuda::copy_from_host(stream, table, &mut s.latents, 0).map_err(err)?;
            s.resident = job.sequence;
        }
        let mut positions = [0i32; 3 * BLOCK];
        for (row, planes) in positions.as_chunks_mut::<3>().0.iter_mut().enumerate() {
            planes.fill((job.source + 1 + row) as i32);
        }
        let positions = &positions[..3 * rows];
        Cuda::copy_from_host(stream, positions, &mut s.positions, 0).map_err(err)?;
        let attention = target.attention;
        attention
            .turns(stream, &s.positions, &mut s.turns, &mut s.unread, rows)
            .map_err(err)?;
        let source = source(job, &s.latents, &self.kept.picks, rank);
        Cuda::copy_from_host(stream, own(&source, rows).table(), &mut s.table, 0).map_err(err)?;
        self.kernels
            .gather(stream, &source, &mut s.keys)
            .map_err(err)
    }

    /// The block's input.
    fn open(&mut self, rank: &Rank, target: &Target<'_>, job: &Job<'_>) -> Res<()> {
        let (s, stream, rows) = (&mut self.s, &rank.stream, job.tokens);
        let (n, eps) = (self.config.hidden_size as usize, self.config.rms_eps);
        let f = &self.fusion;
        let hidden = Cuda::address(&self.kept.hidden, stream).element::<f32>(job.kept * n);
        let opening = Opening {
            table: &self.table,
            last: job.last,
            mask: self.config.mask_token,
            hidden,
            embed_norm: &f.embed_norm,
            hidden_norm: &f.hidden_norm,
        };
        self.kernels
            .open(stream, &opening, &mut s.x, &mut s.joined, n, rows, eps)
            .map_err(err)?;
        let mut run = [Run::new(&f.project, &mut s.out)];
        target
            .trunk
            .gemv(stream, Input::Rows(&s.joined), &mut run, 1)
            .map_err(err)?;
        let next = Turned {
            norm: &self.layers[0].attn_norm,
            input: &mut s.input,
        };
        self.kernels
            .fuse(stream, &mut s.x, &s.out, &f.gates, next, n, rows, eps)
            .map_err(err)
    }

    fn attention(
        &mut self,
        rank: &Rank,
        target: &Target<'_>,
        layer: usize,
        job: &Job<'_>,
    ) -> Res<()> {
        let (s, stream, rows) = (&mut self.s, &rank.stream, job.tokens);
        let (trunk, eps) = (target.trunk, self.config.rms_eps);
        let w = &self.layers[layer];
        let mut runs = [
            Run::new(&w.q_a, &mut s.q_a),
            Run::new(&w.kv_a, &mut s.kv),
            Run::new(&w.gate, &mut s.gate),
        ];
        trunk
            .gemv(stream, Input::Rows(&s.input), &mut runs, rows)
            .map_err(err)?;
        let q_rank = self.config.q_rank as usize;
        trunk
            .norm(
                stream,
                &s.q_a,
                &w.q_a_norm,
                full(&mut s.q_r),
                q_rank,
                rows,
                eps,
            )
            .map_err(err)?;
        let mut run = [Run::new(&w.q_b, &mut s.wide)];
        trunk
            .gemv(stream, Input::Rows(&s.q_r), &mut run, rows)
            .map_err(err)?;

        let source = source(job, &s.latents, &self.kept.picks, rank);
        let pass = own(&source, rows);
        let view = PassView::new(&pass, &s.table, &s.turns, &s.unread);
        let own_rows = s.keys.own_rows(stream, layer);
        target
            .attention
            .append(stream, &view, &s.turns, &own_rows, &s.kv, &w.kv_norm, eps)
            .map_err(err)?;
        let weights = LayerWeights {
            k_b: &w.k_b,
            v_b: &w.v_b,
            sinks: &w.sinks,
            kv_norm: &w.kv_norm,
            eps,
        };
        self.kernels
            .attend(
                stream,
                target.attention,
                &weights,
                &s.keys,
                layer,
                source.reads(),
                &s.wide,
                &s.turns,
                rows,
                &mut s.attend,
                &mut s.attended,
            )
            .map_err(err)?;
        let read = rows * w.gate.rows;
        trunk
            .gate(stream, &s.attended, &s.gate, full(&mut s.y), read)
            .map_err(err)?;
        let mut run = [Run::new(&w.out, &mut s.out)];
        trunk
            .gemv(stream, Input::Rows(&s.y), &mut run, rows)
            .map_err(err)?;
        self.add(rank, layer, true, rows)
    }

    fn feed_forward(
        &mut self,
        rank: &Rank,
        target: &Target<'_>,
        layer: usize,
        rows: usize,
    ) -> Res<()> {
        let (s, stream, trunk) = (&mut self.s, &rank.stream, target.trunk);
        let w = &self.layers[layer];
        let mut run = [Run::new(&w.gate_up, &mut s.wide)];
        trunk
            .gemv(stream, Input::Rows(&s.input), &mut run, rows)
            .map_err(err)?;
        let shape = Join {
            hidden: w.gate_up.rows / 2,
            latent: 0,
            stride: w.down.k,
        };
        trunk
            .join(stream, &s.wide, None, full(&mut s.y), shape, rows)
            .map_err(err)?;
        let mut run = [Run::new(&w.down, &mut s.out)];
        trunk
            .gemv(stream, Input::Rows(&s.y), &mut run, rows)
            .map_err(err)?;
        self.add(rank, layer, false, rows)
    }

    /// Add a sublayer's output to the rows, whole where the cards each have
    /// a part of it, and norm them into the next.
    fn add(&mut self, rank: &Rank, layer: usize, attention: bool, rows: usize) -> Res<()> {
        let (s, n) = (&mut self.s, self.config.hidden_size as usize);
        if self.share.is_partial() {
            rank.comm.all_reduce_sum(&mut s.out, 0, rows * n)?;
        }
        let w = &self.layers[layer];
        let (post, norm) = match (attention, self.layers.get(layer + 1)) {
            (true, _) => (Some(&w.post_norm), &w.ffn_norm),
            (false, Some(next)) => (None, &next.attn_norm),
            (false, None) => (None, &self.output_norm),
        };
        let next = Turned {
            norm,
            input: &mut s.input,
        };
        let eps = self.config.rms_eps;
        self.kernels
            .add(&rank.stream, &mut s.x, &s.out, post, next, n, rows, eps)
            .map_err(err)
    }

    /// The tokens, from the rows behind the final norm.
    fn choose(&mut self, rank: &Rank, target: &Target<'_>, job: &Job<'_>) -> Res<()> {
        let (s, stream, rows) = (&mut self.s, &rank.stream, job.tokens);
        let (n, eps) = (self.config.hidden_size as usize, self.config.rms_eps);
        let (trunk, kernels, c) = (target.trunk, &self.kernels, &self.chain);
        let head = HeadTensor {
            bytes: target.output,
            format: HeadFormat::Bf16,
        };
        target
            .head
            .forward(stream, head, &s.input, rows, &mut s.logits)
            .map_err(err)?;
        trunk
            .norm(
                stream,
                &s.input,
                &c.hidden_norm,
                full(&mut s.out),
                n,
                rows,
                eps,
            )
            .map_err(err)?;
        let mut run = [Run::new(&c.of_row, &mut s.of_rows)];
        trunk
            .gemv(stream, Input::Rows(&s.out), &mut run, rows)
            .map_err(err)?;

        let cards = s.pick.bests.len() / 2;
        let w = Correction {
            down: &c.down,
            scale: &c.scale,
            out: &c.out,
            first: c.first,
            cards,
            confidence: &c.confidence,
            bias: c.bias,
            embed_norm: &c.embed_norm,
        };
        let (table, before, pick) = (&self.table, &mut s.before, &mut s.pick);
        kernels
            .begin(stream, &w, table, job.last, before, n, eps, pick)
            .map_err(err)?;
        // A card of a layer split searches the vocabulary alone.
        let own = if cards > 1 { rank.comm.rank() } else { 0 };
        for slot in 0..rows {
            let mut run = [Run::new(&c.of_token, &mut s.of_token)];
            trunk
                .gemv(stream, Input::Rows(&*before), &mut run, 1)
                .map_err(err)?;
            let corrected = Corrected {
                of_rows: &s.of_rows,
                of_token: &s.of_token,
                width: self.config.correction_ffn as usize,
            };
            kernels
                .low(stream, &w, &corrected, slot, pick)
                .map_err(err)?;
            kernels
                .pick(stream, &w, &s.logits, slot, own, pick)
                .map_err(err)?;
            if cards > 1 {
                rank.comm.all_gather(&mut pick.bests, 0, 2)?;
            }
            kernels
                .next(stream, &w, table, &s.input, slot, before, n, eps, pick)
                .map_err(err)?;
        }
        Ok(())
    }
}

/// The target's row a draft goes on from.
fn source(job: &Job<'_>, latents: &CudaSlice<u64>, picks: &CudaSlice<i32>, rank: &Rank) -> Source {
    let stream = &rank.stream;
    Source {
        position: job.source,
        latents: Cuda::address(latents, stream),
        format: job.format,
        picks: Cuda::address(picks, stream).element::<i32>(job.kept * hy4::PICKS),
        picks_stride: BLOCK * hy4::PICKS,
    }
}

/// The block's rows, as rows of a layer's keys: behind the target's.
fn own(source: &Source, rows: usize) -> Pass {
    Pass::new(&[Segment {
        sequence: 0,
        start: source.reads() as u32,
        rows: rows as u32,
    }])
}
