//! A narrow pass over a model that two cards have some layers each of, both
//! at work on it.
//!
//! The cards of a layer split take turns at a pass ([`super::cards`]). Of a
//! prompt each has a piece at a time; of a narrow pass there is the one, and
//! while a card has it the other is idle. What the pass takes its time for is
//! reading weights. So each card has a copy of some of the other's dense
//! matrices ([`super::lent`]), its [`Aide`], and contracts with them while the
//! card whose layer it is goes on with the rest:
//!
//! - of a mixer's projections, a dense block's two matrices and the head it
//!   has the last rows, and the card with the layer the first ([`super::lent::own`]);
//! - beside a layer's routed experts it does all of the shared one.
//!
//! The rows go back and forth inside the kernels that make and read them
//! ([`Wires`]). A product's row is the same sum on either card and in either
//! launch, so a pass has the same bits shared or not, and is shared whenever
//! the other card is free. Wide passes, the caches, the states and what is
//! saved of them know nothing of it.

use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream};
use llmcuda_backend::Backend;
use llmcuda_cuda::comm::{Message, WireIn, WireOut, Wires};
use llmcuda_cuda::kernels::muse::Act22;
use llmcuda_cuda::kernels::nemo::{
    DELTA_KEY, DELTA_STEPS, DELTA_VALUE, GEMV_MAX_ROWS, STACK_RUNS, TakenRun, WiredRun,
};
use llmcuda_cuda::{CommPath, Cuda};
use llmcuda_gguf::GgufFile;
use llmcuda_model::NemoFfn;
use smallvec::SmallVec;

use super::dims::Dims;
use super::layer::Then;
use super::lent;
use super::load::{Loader, Upload};
use super::model::NemoModel;
use super::weights::{Matrix, narrow};
use super::{Res, err};

/// What a card has of one of the other's layers.
struct Part {
    /// The last rows of the mixer's projections: queries, keys, values and
    /// the gate.
    mixer: SmallVec<[Option<Matrix>; 4]>,
    block: Block,
}

enum Block {
    None,
    /// The shared expert.
    Whole([Matrix; 2]),
    /// The last rows of a dense block's matrices.
    Rest([Matrix; 2]),
}

/// What a card has of the other's layers, and works in for their passes.
pub(super) struct Aide {
    parts: Vec<Part>,
    /// The last rows of the head, if the other has it.
    head: Option<Matrix>,
    x: Act22,
    up: CudaSlice<f32>,
    inner: Act22,
}

impl Aide {
    /// What the card of `stream` does for passes over `model`, the other
    /// card's part of the one in `file`: of its head, and of its `layers`.
    pub(super) fn load(
        stream: &Arc<CudaStream>,
        file: &GgufFile,
        model: &NemoModel,
        layers: bool,
    ) -> Res<Self> {
        let (c, nemo) = (&model.config, &model.nemo);
        let dims = Dims::new(c, nemo)?;
        let n = dims.hidden;
        let mut loader = Loader {
            file,
            stream,
            to: &mut Upload,
            alone: false,
            half: None,
        };
        let head = match &model.head {
            Some(_) => loader.rest(lent::HEAD)?,
            None => None,
        };
        let mut part = |l: usize| -> Res<Part> {
            let name = |s: &str| format!("blk.{l}.{s}.weight");
            let mixer = lent::projections(nemo.is_attention(l as u32)).iter();
            let mixer = mixer.map(|s| loader.rest(&name(s)));
            let mixer = mixer.collect::<Res<_>>()?;
            let block = match nemo.ffn(l as u32) {
                NemoFfn::None => Block::None,
                NemoFfn::Dense => {
                    let [up, down] = lent::DENSE.map(|s| loader.rest(&name(s)));
                    let both = up?.zip(down?);
                    both.map_or(Block::None, |(up, down)| Block::Rest([up, down]))
                }
                NemoFfn::Moe => {
                    let [up, down] = lent::SHARED.map(name);
                    let up = loader.matrix(&up, dims.shared, n)?;
                    let down = loader.matrix(&down, n, dims.shared)?;
                    match up.is_blocks() && down.is_blocks() {
                        true => Block::Whole([up, down]),
                        false => Block::None,
                    }
                }
            };
            Ok(Part { mixer, block })
        };
        let count = if layers { model.layers.len() } else { 0 };
        let layers = model.first..model.first + count;
        let parts = layers.map(&mut part).collect::<Res<_>>()?;
        let widest = GEMV_MAX_ROWS * dims.dense.max(dims.shared);
        Ok(Self {
            parts,
            head,
            x: Act22::new(stream, GEMV_MAX_ROWS * n).map_err(err)?,
            up: Cuda::alloc_zeros::<f32>(stream, widest).map_err(err)?,
            inner: Act22::new(stream, widest).map_err(err)?,
        })
    }
}

/// What the two cards of a model have for passes they share.
pub(super) struct Sharing {
    /// Each card's for the other.
    aides: [Aide; 2],
    /// An end a card.
    wires: Wires,
}

impl Sharing {
    /// For the two `cards` of the model in `file`, if they reach each other's
    /// memory: by way of the host's a word takes longer than it saves.
    pub(super) fn load(
        file: &GgufFile,
        cards: [(&Arc<CudaStream>, &NemoModel); 2],
    ) -> Res<Option<Self>> {
        let [(first, model), (second, _)] = cards;
        let dims = Dims::new(&model.config, &model.nemo)?;
        let words = Self::words(&dims);
        let wires = Wires::new([first, second], words, CommPath::Auto).map_err(err)?;
        if !wires.is_direct() {
            return Ok(None);
        }
        // Cards that divide every layer have the head alone to share.
        let layers = model.half.is_none();
        let aide = |card: usize| Aide::load(cards[card].0, file, cards[1 - card].1, layers);
        let aides = std::thread::scope(|threads| -> Res<_> {
            let second = threads.spawn(|| aide(1));
            let first = aide(0)?;
            Ok([first, second.join().expect("a loader does not panic")?])
        })?;
        Ok(Some(Self { aides, wires }))
    }

    /// Words of the longest message to each card. The head is the second's,
    /// and takes the rest of its rows there.
    pub(super) fn words(dims: &Dims) -> [usize; 2] {
        let (n, h) = (dims.hidden, dims.heads);
        let recurrent = h * (DELTA_KEY + DELTA_VALUE) * (1 + DELTA_STEPS);
        let widest = recurrent.max(n).max(dims.dense);
        [widest, widest.max(dims.vocab)].map(|words| words * GEMV_MAX_ROWS)
    }

    /// The other card's help for a pass of card `card`, whose own stream and
    /// kernels it has at `other`.
    pub(super) fn aid<'a>(
        &'a mut self,
        card: usize,
        other: (&'a Arc<CudaStream>, &'a NemoModel),
        rows: usize,
    ) -> Aid<'a> {
        Aid {
            stream: other.0,
            model: other.1,
            aide: &mut self.aides[1 - card],
            wires: &self.wires,
            end: 1 - card,
            rows,
            layer: 0,
            products: None,
            output: None,
        }
    }

    /// Whether every message has come so far.
    pub(super) fn check(&self) -> Res<()> {
        self.wires.check().map_err(err)
    }

    /// Have what waits give up, now and until [`Self::reset`].
    pub(super) fn halt(&self) {
        self.wires.halt();
    }

    /// Let go of what waits for messages that are not to come.
    pub(super) fn reset(&self) -> Res<()> {
        self.wires.reset().map_err(err)
    }
}

/// The other card, at work on a pass of this one.
///
/// What it is asked for is launched there, after this card's launch that
/// sends what it reads and before the one here that waits for what it makes.
pub(super) struct Aid<'a> {
    stream: &'a Arc<CudaStream>,
    model: &'a NemoModel,
    aide: &'a mut Aide,
    wires: &'a Wires,
    /// Its end of them.
    end: usize,
    rows: usize,
    /// Which of this card's layers the pass is at.
    layer: usize,
    /// What is on its way here: the rest of the next products, and the next
    /// block's output.
    products: Option<WireIn>,
    output: Option<WireIn>,
}

impl Aid<'_> {
    /// A message to the other card, and one from it.
    pub(super) fn there(&self, words: usize) -> Message {
        self.wires.next(self.end, words)
    }

    fn back(&self, words: usize) -> Message {
        self.wires.next(1 - self.end, words)
    }

    /// The rest of the products that this card is to begin with.
    pub(super) fn products(&mut self) -> Option<WireIn> {
        self.products.take()
    }

    /// The output of the block that this card did not run.
    pub(super) fn output(&mut self) -> Option<WireIn> {
        self.output.take()
    }

    /// The pass is through with a layer.
    pub(super) fn go_on(&mut self) {
        self.layer += 1;
    }

    /// Whether the other card reads what `then` does, and whether this one
    /// still has to.
    pub(super) fn reads(&self, then: &Then<'_>) -> (bool, bool) {
        let part = self.aide.parts.get(self.layer);
        match (then, part) {
            (Then::Layer(_), Some(part)) => (part.mixer.iter().any(Option::is_some), true),
            (Then::Block(_), Some(part)) => match part.block {
                Block::None => (false, true),
                Block::Whole(_) => (true, false),
                Block::Rest(_) => (true, true),
            },
            _ => (false, true),
        }
    }

    /// Have the other card begin with what follows, `then`, whose rows are in
    /// `x`: as far as it gets by itself.
    pub(super) fn begin(&mut self, then: &Then<'_>, x: WireIn) -> Res<()> {
        self.take(x, self.rows)?;
        match then {
            Then::Layer(_) => self.mixer(),
            Then::Block(_) => self.whole_block(),
            Then::Caches(_) | Then::Head(_) | Then::Leave => Ok(()),
        }
    }

    fn take(&mut self, x: WireIn, rows: usize) -> Res<()> {
        let k = &self.model.nemo_kernels;
        let n = self.model.hidden();
        // SAFETY: a message to this card, of the rows a pass's step leaves.
        unsafe { k.take_planes(self.stream, x, &mut self.aide.x, rows, n) }.map_err(err)
    }

    fn mixer(&mut self) -> Res<()> {
        let part = &self.aide.parts[self.layer];
        let rest = part.mixer.iter().flatten();
        let words = self.rows * rest.clone().map(|m| m.rows).sum::<usize>();
        let back = self.back(words);
        let mut runs: SmallVec<[Rest<'_>; STACK_RUNS]> = SmallVec::new();
        let mut at = 0;
        for w in rest {
            runs.push(Rest {
                w,
                out: None,
                to: back.leave.past(at),
            });
            at += self.rows * w.rows;
        }
        self.stack(&self.aide.x, &runs, &[], self.rows)?;
        self.products = Some(back.take);
        Ok(())
    }

    /// The shared expert.
    fn whole_block(&mut self) -> Res<()> {
        let Block::Whole([up, down]) = &self.aide.parts[self.layer].block else {
            return Ok(());
        };
        let (stream, model, rows) = (self.stream, self.model, self.rows);
        narrow(stream, model, up, &self.aide.x, &mut self.aide.up, rows)?;
        let inner = Some(&mut self.aide.inner);
        (model.nemo_kernels)
            .activate(stream, &self.aide.up, None, None, inner, rows, up.rows)
            .map_err(err)?;
        let back = self.back(rows * down.rows);
        let run = Rest {
            w: down,
            out: None,
            to: back.leave,
        };
        self.stack(&self.aide.inner, &[run], &[], rows)?;
        self.output = Some(back.take);
        Ok(())
    }

    /// Whether the other card does all of the block here but its experts.
    pub(super) fn has_block(&self) -> bool {
        self.is(|block| matches!(block, Block::Whole(_)))
    }

    /// Whether the other card does some rows of a dense block here.
    pub(super) fn has_rest(&self) -> bool {
        self.is(|block| matches!(block, Block::Rest(_)))
    }

    fn is(&self, what: impl Fn(&Block) -> bool) -> bool {
        let part = self.aide.parts.get(self.layer);
        part.is_some_and(|part| what(&part.block))
    }

    /// The rest of a dense block's up projection, the other card's own rows
    /// of which are in `own`: where its products are.
    pub(super) fn dense_up(&mut self, own: WireIn, count: usize) -> Res<WireIn> {
        let Block::Rest([up, _]) = &self.aide.parts[self.layer].block else {
            return Err(err("no part of a dense block"));
        };
        let back = self.back(self.rows * up.rows);
        let (at, all) = (
            Cuda::address(&self.aide.up, self.stream).raw(),
            count + up.rows,
        );
        let run = Rest {
            w: up,
            out: Some((at + (count * size_of::<f32>()) as u64, all)),
            to: back.leave,
        };
        let taken = TakenRun {
            from: own,
            rows: count,
            out: at,
            apart: all,
        };
        self.stack(&self.aide.x, &[run], &[taken], self.rows)?;
        Ok(back.take)
    }

    /// The rest of its down projection, of `width` activations.
    pub(super) fn dense_down(&mut self, width: usize) -> Res<WireIn> {
        let Block::Rest([_, down]) = &self.aide.parts[self.layer].block else {
            return Err(err("no part of a dense block"));
        };
        let inner = Some(&mut self.aide.inner);
        (self.model.nemo_kernels)
            .activate(
                self.stream,
                &self.aide.up,
                None,
                None,
                inner,
                self.rows,
                width,
            )
            .map_err(err)?;
        let back = self.back(self.rows * down.rows);
        let run = Rest {
            w: down,
            out: None,
            to: back.leave,
        };
        self.stack(&self.aide.inner, &[run], &[], self.rows)?;
        Ok(back.take)
    }

    /// Whether the other card has some rows of the head.
    pub(super) fn has_head(&self) -> bool {
        self.aide.head.is_some()
    }

    /// The rest of the head's products with the `rows` rows in `x`.
    pub(super) fn head(&mut self, x: WireIn, rows: usize) -> Res<WireIn> {
        self.take(x, rows)?;
        let head = self.aide.head.as_ref();
        let head = head.ok_or_else(|| err("no part of the head"))?;
        let back = self.back(rows * head.rows);
        let run = Rest {
            w: head,
            out: None,
            to: back.leave,
        };
        self.stack(&self.aide.x, &[run], &[], rows)?;
        Ok(back.take)
    }

    /// The products of `runs` with `rows` rows in `planes`.
    fn stack(&self, planes: &Act22, runs: &[Rest<'_>], taken: &[TakenRun], rows: usize) -> Res<()> {
        let k = runs[0].w.k;
        let runs = runs.iter().map(|run| {
            let (out, apart) = run.out.unwrap_or((0, run.w.rows));
            WiredRun {
                w: run.w.format.in_stack(self.model),
                rows: run.w.rows,
                some: run.w.rows,
                out,
                apart,
                to: run.to,
            }
        });
        let runs: SmallVec<[_; STACK_RUNS]> = runs.collect();
        let k_ = &self.model.nemo_kernels;
        // SAFETY: what is written here is in `aide.up`, which has a row's
        // whole width for the most rows a pass has; the messages are to and
        // from this card, as long as their runs.
        unsafe { k_.stack_wired(self.stream, planes, None, &runs, taken, rows, k) }.map_err(err)
    }
}

/// A matrix the other card contracts with whole, itself the rest of one.
struct Rest<'a> {
    w: &'a Matrix,
    /// Where the products are wanted there: an address, and the floats
    /// between two rows.
    out: Option<(u64, usize)>,
    to: WireOut,
}
