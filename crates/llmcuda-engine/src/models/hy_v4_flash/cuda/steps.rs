//! The steps of a pass on one card, a block of a layer at a time.

use cudarc::driver::CudaSlice;
use llmcuda_backend::{Backend, Collective};
use llmcuda_cuda::Cuda;
use llmcuda_cuda::comm::{Joint, Rank};
use llmcuda_cuda::kernels::hy4::{
    IndexerInputs, IndexerWeights, LayerCaches, LayerWeights as AttentionWeights, Pass, PassView,
};
use llmcuda_cuda::kernels::hy4_trunk::{
    Activations, EngramOperands, GEMV_MAX_ROWS, Gate, Input, Join, Output, Read, Run, SPREAD_ROWS,
    Write,
};
use llmcuda_cuda::kernels::lm_head::{HeadFormat, HeadTensor};
use llmcuda_cuda::kernels::moe_low::LowStacks;
use llmcuda_model::Hy4Config;
use smallvec::{SmallVec, smallvec};

use super::forward::{Seen, Tap};
use super::kernels::Kernels;
use super::scratch::Scratch;
use super::weights::{AttnWeights, EngramWeights, FfnWeights, HeadWeights};
use super::{Res, err};

/// A block's output waiting to be written to the streams: what it is
/// normalized by.
pub(super) type Owed<'a> = Option<&'a CudaSlice<f32>>;

/// What the steps of a pass share.
pub(super) struct Card<'a> {
    pub rank: &'a Rank,
    pub hy: &'a Hy4Config,
    pub kernels: &'a Kernels,
    pub s: &'a mut Scratch,
    pub hidden: usize,
    pub rows: usize,
    pub eps: f32,
    /// Whether a block's output is a part of it, to be summed.
    pub partial: bool,
    /// Whether the last block's still is.
    pub apart: bool,
    pub tap: Option<&'a Tap<'a>>,
}

impl Card<'_> {
    /// Show the tap, if there is one, a buffer of the pass's.
    pub fn seen(
        &self,
        name: &str,
        layer: usize,
        buffer: impl Fn(&Scratch) -> &CudaSlice<f32>,
        width: usize,
    ) {
        if let Some(tap) = self.tap {
            tap(Seen {
                rank: self.rank.comm.rank(),
                stream: &self.rank.stream,
                name,
                layer,
                buffer: buffer(self.s),
                elements: self.rows * width,
            });
        }
    }

    /// Write the output of the layer before `layer` to the streams, with
    /// nothing read from them yet.
    pub fn end(&mut self, owed: Owed<'_>, layer: usize) -> Res<()> {
        let written = owed.is_some();
        self.sum()?;
        self.turn(owed, None)?;
        if written {
            let width = self.hy.streams as usize * self.hidden;
            self.seen("l_out", layer - 1, |s| &s.streams, width);
        }
        Ok(())
    }

    /// Write the last block's output to the streams, and read the next
    /// block's input from them.
    pub fn turn(&mut self, owed: Owed<'_>, next: Option<(&Gate, &CudaSlice<f32>)>) -> Res<()> {
        if owed.is_none() && next.is_none() {
            return Ok(());
        }
        let joint = self.joint(next.is_some())?;
        let s = &mut *self.s;
        let [current, following] = &mut s.gates;
        let reads = next.is_some();
        self.kernels
            .trunk
            .turn(
                &self.rank.stream,
                &mut s.streams,
                owed.map(|norm| Write {
                    output: output(&mut s.out, joint),
                    norm,
                    weights: current,
                }),
                next.map(|(gate, norm)| Read {
                    gate,
                    norm,
                    input: s.x.to(self.rows),
                    weights: Some(following),
                    gate_eps: self.hy.stream_eps(),
                    magnitude: self.hy.stream_magnitude(),
                }),
                self.hidden,
                self.rows,
                self.eps,
                &mut s.turn,
            )
            .map_err(err)?;
        if reads {
            s.gates.swap(0, 1);
        }
        Ok(())
    }

    /// The last write, and the head's read.
    pub fn head_turn(&mut self, owed: Owed<'_>, head: &HeadWeights) -> Res<()> {
        let joint = self.joint(true)?;
        let s = &mut *self.s;
        self.kernels
            .trunk
            .turn(
                &self.rank.stream,
                &mut s.streams,
                owed.map(|norm| Write {
                    output: output(&mut s.out, joint),
                    norm,
                    weights: &s.gates[0],
                }),
                Some(Read {
                    gate: &head.gate,
                    norm: &head.norm,
                    input: Activations {
                        full: Some(&mut s.x.full),
                        half: None,
                    },
                    weights: None,
                    gate_eps: self.hy.stream_eps(),
                    magnitude: self.hy.stream_magnitude(),
                }),
                self.hidden,
                self.rows,
                self.eps,
                &mut s.turn,
            )
            .map_err(err)
    }

    /// The logits of the pass's last `outputs` rows.
    pub fn logits(&mut self, head: &HeadWeights, outputs: usize) -> Res<()> {
        let (s, stream) = (&mut *self.s, &self.rank.stream);
        let from = (self.rows - outputs) * self.hidden;
        let len = outputs * self.hidden;
        Cuda::copy(stream, &s.x.full, from, &mut s.outputs, 0, len).map_err(err)?;
        let kernels = self.kernels.head.as_ref();
        kernels
            .expect("made with the head's weights")
            .forward(
                stream,
                HeadTensor {
                    bytes: &head.output,
                    format: HeadFormat::Bf16,
                },
                &s.outputs,
                outputs,
                &mut s.vocabulary,
            )
            .map_err(err)
    }

    /// Add the n-gram embedding to the streams.
    pub fn engram(&mut self, w: &EngramWeights, layer: usize) -> Res<()> {
        let engram = self.hy.engram.as_ref().expect("a layer has its weights");
        let (s, stream) = (&mut *self.s, &self.rank.stream);
        let (trunk, eps) = (&self.kernels.trunk, Hy4Config::ENGRAM_EPS);
        trunk
            .engram_rows(
                stream,
                &s.engram[w.module],
                &s.live,
                &w.row_norm,
                s.y.to(self.rows),
                engram.heads(),
                engram.row_dim as usize,
                self.rows,
                eps,
            )
            .map_err(err)?;
        self.kernels.multiply(
            stream,
            &s.y,
            &mut [Run::new(&w.key_value, &mut s.wide)],
            &mut s.products,
            self.rows,
        )?;
        trunk
            .engram_add(
                stream,
                &mut s.streams,
                &s.wide,
                EngramOperands {
                    bias: &w.bias,
                    gate: &w.gate,
                    value_scale: &w.value_scale,
                    stream_scale: &w.stream_scale,
                },
                &s.live,
                None,
                self.hidden,
                self.rows,
                eps,
            )
            .map_err(err)?;
        let width = self.hy.streams as usize * self.hidden;
        self.seen("engram_out", layer, |s| &s.streams, width);
        Ok(())
    }

    /// An attention block, from its input to its output.
    pub fn attention(
        &mut self,
        w: &AttnWeights,
        pass: &Pass,
        caches: &LayerCaches,
        layer: usize,
    ) -> Res<()> {
        let (s, stream, rows) = (&mut *self.s, &self.rank.stream, self.rows);
        let (kernels, trunk) = (self.kernels, &self.kernels.trunk);
        // A narrow pass's attention reads next to nothing, and the output
        // gate's product is a third of what its layer reads.
        let beside = rows <= GEMV_MAX_ROWS;
        {
            let mut runs: SmallVec<[Run<'_>; 4]> =
                smallvec![Run::new(&w.q_a, &mut s.q_a), Run::new(&w.kv_a, &mut s.kv),];
            if !beside {
                runs.push(Run::new(&w.gate, &mut s.gate));
            }
            if let Some(ix) = &w.indexer {
                runs.push(Run::new(&ix.k, &mut s.index_keys));
            }
            kernels.multiply(stream, &s.x, &mut runs, &mut s.products, rows)?;
        }
        {
            let mut runs: SmallVec<[Run<'_>; 4]> = smallvec![Run::new(&w.q_b, &mut s.wide)];
            if let Some(ix) = &w.indexer {
                runs.push(Run::new(&ix.q_b, &mut s.index_queries));
            }
            let (weight, eps) = (&w.q_a_norm, self.eps);
            if rows == 1 {
                let x = Input::Normed {
                    x: &s.q_a,
                    weight,
                    eps,
                };
                trunk.gemv(stream, x, &mut runs, rows).map_err(err)?;
            } else {
                let to = s.q_r.to(rows);
                let rank = self.hy.q_rank as usize;
                trunk
                    .norm(stream, &s.q_a, weight, to, rank, rows, eps)
                    .map_err(err)?;
                kernels.multiply(stream, &s.q_r, &mut runs, &mut s.products, rows)?;
            }
        }

        if beside {
            // Behind the queries' products: beside them it would take from
            // them what they stream by, and attention waits for them.
            let (x, products) = (&s.x, &mut s.products);
            let mut gate = [Run::new(&w.gate, &mut s.gate)];
            let work = |to: &_| kernels.multiply(to, x, &mut gate, products, rows);
            kernels.beside.run(stream, work)?;
        }

        let view = PassView::new(pass, &s.table, &s.sparse_turns, &s.window_turns);
        let weights = AttentionWeights {
            k_b: &w.k_b,
            v_b: &w.v_b,
            sinks: &w.sinks,
            kv_norm: &w.kv_norm,
            eps: self.eps,
        };
        let attention = &kernels.attention;
        let (q, kv, out) = (&s.wide, &s.kv, &mut s.attended);
        match &w.indexer {
            None => attention.window_layer(stream, &view, caches, &weights, q, kv, &mut s.hy, out),
            Some(ix) => {
                let heads = self.hy.indexer_heads as usize;
                kernels.multiply_floats(
                    stream,
                    &ix.head_weights,
                    &s.x,
                    &mut s.index_weights,
                    &mut s.products,
                    (heads, self.hidden),
                    rows,
                )?;
                attention.sparse_layer(
                    stream,
                    &view,
                    caches,
                    &weights,
                    &IndexerWeights {
                        tensors: &ix.keys,
                        eps: self.eps,
                    },
                    q,
                    kv,
                    &IndexerInputs {
                        keys: &s.index_keys,
                        queries: &s.index_queries,
                        weights: &s.index_weights,
                        among: self.partial.then_some(&self.rank.comm),
                    },
                    &mut s.hy,
                    out,
                )
            }
        }
        .map_err(err)?;
        let width = w.gate.rows;
        self.seen("attn_kqv", layer, |s| &s.attended, width);

        let s = &mut *self.s;
        let to = s.y.to(rows);
        if beside {
            kernels.beside.join(stream)?;
        }
        trunk
            .gate(stream, &s.attended, &s.gate, to, rows * width)
            .map_err(err)?;
        let out = Run::new(&w.out, &mut s.out);
        self.apart = kernels.finish(self.rank, &s.y, out, &mut s.products, rows, self.partial)?;
        self.seen_output("attn_out_raw", layer)?;
        Ok(())
    }

    /// A feed-forward block, from its input to its output.
    pub fn feed_forward(&mut self, w: &FfnWeights, layer: usize) -> Res<()> {
        let (s, stream, rows) = (&mut *self.s, &self.rank.stream, self.rows);
        let (kernels, trunk) = (self.kernels, &self.kernels.trunk);
        {
            let mut runs: SmallVec<[Run<'_>; 2]> = smallvec![Run::new(&w.gate_up, &mut s.wide)];
            if let Some(r) = &w.routed {
                runs.push(Run::new(&r.into_latent, &mut s.latent));
            }
            kernels.multiply(stream, &s.x, &mut runs, &mut s.products, rows)?;
        }
        let latent = match &w.routed {
            None => 0,
            Some(r) => {
                let experts = kernels.experts.shape();
                let (n, k) = (experts.num_experts, experts.top_k);
                kernels.multiply_floats(
                    stream,
                    &r.router,
                    &s.x,
                    &mut s.logits,
                    &mut s.products,
                    (n, self.hidden),
                    rows,
                )?;
                trunk
                    .route(
                        stream,
                        &s.logits,
                        &r.bias,
                        &mut s.ids,
                        &mut s.route,
                        n,
                        k,
                        self.hy.route_scale(),
                        rows,
                    )
                    .map_err(err)?;
                let stacks = LowStacks {
                    formats: r.formats,
                    gate: Some(&r.gate),
                    up: &r.up,
                    down: &r.down,
                };
                kernels
                    .experts
                    .forward(
                        stream,
                        &mut s.low,
                        &s.latent,
                        &s.ids,
                        &s.route,
                        &stacks,
                        &mut s.routed,
                        rows,
                    )
                    .map_err(err)?;
                experts.output
            }
        };
        let mut out = Run::new(&w.down, &mut s.out);
        self.apart = self.partial;
        if rows == 1 && w.routed.is_some() {
            let x = Input::Joined {
                gate_up: &s.wide,
                routed: &s.routed,
                hidden: w.width,
                latent,
            };
            let done = trunk.gemv(stream, x, core::slice::from_mut(&mut out), rows);
            done.map_err(err)?;
        } else {
            let shape = Join {
                hidden: w.width,
                latent,
                stride: w.down.k,
            };
            let routed = w.routed.is_some().then_some(&s.routed);
            trunk
                .join(stream, &s.wide, routed, s.y.to(rows), shape, rows)
                .map_err(err)?;
            self.apart =
                kernels.finish(self.rank, &s.y, out, &mut s.products, rows, self.partial)?;
        }
        self.seen_output("ffn_out_raw", layer)?;
        Ok(())
    }

    /// Show the tap, if there is one, a block's output, which it needs whole.
    fn seen_output(&mut self, name: &str, layer: usize) -> Res<()> {
        if self.tap.is_some() {
            self.sum()?;
            self.seen(name, layer, |s| &s.out, self.hidden);
        }
        Ok(())
    }

    /// Make the last block's output whole on every card that has a part of
    /// it, unless it is.
    fn sum(&mut self) -> Res<()> {
        if std::mem::take(&mut self.apart) {
            let (comm, out) = (&self.rank.comm, &mut self.s.out);
            let len = self.rows * self.hidden;
            // A wide pass's products were of rows in binary16.
            match self.rows > GEMV_MAX_ROWS {
                true => comm.all_reduce_sum_half(out, 0, len)?,
                false => comm.all_reduce_sum(out, 0, len)?,
            }
        }
        Ok(())
    }

    /// What the next turn sums the output with if it is still in parts. A
    /// turn that cannot has it summed here.
    fn joint(&mut self, reads: bool) -> Res<Option<Joint>> {
        if self.apart && reads && self.rows <= SPREAD_ROWS {
            self.apart = false;
            return Ok(self.rank.comm.joint()?);
        }
        self.sum()?;
        Ok(None)
    }
}

/// A block's output as a turn takes it.
fn output(out: &mut CudaSlice<f32>, joint: Option<Joint>) -> Output<'_> {
    match joint {
        Some(joint) => Output::Part(out, joint),
        None => Output::Whole(out),
    }
}
