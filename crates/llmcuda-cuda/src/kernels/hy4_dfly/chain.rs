//! From the block's rows to its tokens, one after another.

use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream};
use llmcuda_backend::{Backend, DeviceAddress, KernelLaunch, PushArg};

use super::{BLOCK, DflyKernels, MAX_HIDDEN, RANK, ROW_THREADS, grid, need};
use crate::backend::Cuda;
use crate::kernels::hy4::Hy4Error;

/// Parts the vocabulary is searched in. Mirrors `DF_PARTS`.
const PARTS: usize = 256;

/// Rows of [`RANK`] elements in Q8_0, the codes and the scales apart.
pub struct QuantRows {
    quants: CudaSlice<i8>,
    scales: CudaSlice<u16>,
    rows: usize,
}

impl QuantRows {
    /// Upload rows of raw Q8_0 blocks: a card that searches a part of the
    /// vocabulary has its rows alone.
    pub fn upload(stream: &Arc<CudaStream>, q8_0: &[u8]) -> Result<Self, Hy4Error> {
        let (blocks, rest) = q8_0.as_chunks::<34>();
        if !rest.is_empty() || !blocks.len().is_multiple_of(RANK / 32) {
            return Err(Hy4Error::Shape("whole rows of the correction"));
        }
        let scales: Vec<u16> = blocks
            .iter()
            .map(|b| u16::from_le_bytes([b[0], b[1]]))
            .collect();
        let quants: Vec<i8> = blocks
            .iter()
            .flat_map(|b| b[2..].iter().map(|&q| q as i8))
            .collect();
        Ok(Self {
            quants: Cuda::upload(stream, &quants)?,
            scales: Cuda::upload(stream, &scales)?,
            rows: blocks.len() / (RANK / 32),
        })
    }

    /// Tokens it has a row for.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Device bytes it holds.
    pub fn bytes(&self) -> usize {
        self.quants.len() + self.scales.len() * 2
    }
}

/// The weights of the correction and the confidence that are read here; its
/// two products over a row and an embedding are the trunk's.
pub struct Correction<'a> {
    /// `[RANK][width]`, `[slots]`
    pub down: &'a CudaSlice<f32>,
    pub scale: &'a CudaSlice<f32>,
    /// This card's tokens' rows of the last product, the first of them, and
    /// how many cards share the vocabulary.
    pub out: &'a QuantRows,
    pub first: usize,
    pub cards: usize,
    /// `[n + RANK]`, over a row and the bottleneck.
    pub confidence: &'a CudaSlice<f32>,
    pub bias: f32,
    /// `[n]`, the norm of the embedding of the token before.
    pub embed_norm: &'a CudaSlice<f32>,
}

/// One row's token and the probability that the target agrees with it, given
/// that it did so far.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Drafted {
    pub token: u32,
    pub confidence: f32,
}

impl Drafted {
    /// A row of what [`DflyKernels::next`] leaves.
    pub fn from_raw(raw: [i32; 2]) -> Self {
        Self {
            token: raw[0] as u32,
            confidence: f32::from_bits(raw[1] as u32),
        }
    }
}

/// Where the tokens are searched, and what the search leaves.
pub struct PickScratch {
    values: CudaSlice<f32>,
    tokens: CudaSlice<i32>,
    low: CudaSlice<f32>,
    /// `[cards][2]`: each card's best logit's bits and its token. A card
    /// writes its own; the others' are gathered between
    /// [`DflyKernels::pick`] and [`DflyKernels::next`].
    pub bests: CudaSlice<i32>,
    /// `[BLOCK][2]`, [`Drafted::from_raw`] of each.
    pub drafted: CudaSlice<i32>,
    cards: usize,
}

impl PickScratch {
    /// For a vocabulary that `cards` share.
    pub fn new(stream: &Arc<CudaStream>, cards: usize) -> Result<Self, Hy4Error> {
        Ok(Self {
            values: Cuda::alloc_zeros(stream, PARTS)?,
            tokens: Cuda::alloc_zeros(stream, PARTS)?,
            low: Cuda::alloc_zeros(stream, RANK)?,
            bests: Cuda::alloc_zeros(stream, cards * 2)?,
            drafted: Cuda::alloc_zeros(stream, BLOCK * 2)?,
            cards,
        })
    }

    /// The bottleneck of the last row, for a test to look at.
    pub fn low(&self) -> &CudaSlice<f32> {
        &self.low
    }
}

/// What a row's correction is made from: the two products over the row,
/// `[2][width]`, at row `slot` of a `[rows][2][width]`, and those over the
/// embedding before it.
pub struct Corrected<'a> {
    pub of_rows: &'a CudaSlice<f32>,
    pub of_token: &'a CudaSlice<f32>,
    pub width: usize,
}

impl DflyKernels {
    /// Row `slot`'s bottleneck.
    pub fn low(
        &self,
        stream: &Arc<CudaStream>,
        w: &Correction,
        c: &Corrected,
        slot: usize,
        scratch: &mut PickScratch,
    ) -> Result<(), Hy4Error> {
        if !c.width.is_multiple_of(128) || slot >= BLOCK {
            return Err(Hy4Error::Shape("a correction's width and row"));
        }
        need("correction down", w.down.len(), RANK * c.width)?;
        need("correction scales", w.scale.len(), slot + 1)?;
        need("correction rows", c.of_rows.len(), (slot + 1) * 2 * c.width)?;
        need("correction token", c.of_token.len(), 2 * c.width)?;
        let row = row_of(stream, c.of_rows, slot * 2 * c.width);
        let (slot, width) = (slot as i32, c.width as i32);
        let mut l = Cuda::launch(stream, &self.low);
        l.arg(&row)
            .arg(c.of_token)
            .arg(w.down)
            .arg(w.scale)
            .arg(&mut scratch.low)
            .arg(&slot)
            .arg(&width);
        // SAFETY: a warp a row of the bottleneck, inside the lengths checked
        // above.
        unsafe { l.launch(grid(RANK / 8, 1, 256)) }?;
        Ok(())
    }

    /// This card's best token for row `slot`, as rank `rank`'s of the
    /// scratch's `bests`: of `logits`, `[rows][tokens]`, each with its row
    /// of the last product times the bottleneck added.
    pub fn pick(
        &self,
        stream: &Arc<CudaStream>,
        w: &Correction,
        logits: &CudaSlice<f32>,
        slot: usize,
        rank: usize,
        scratch: &mut PickScratch,
    ) -> Result<(), Hy4Error> {
        let tokens = w.out.rows;
        need("draft logits", logits.len(), (slot + 1) * tokens)?;
        if rank >= scratch.cards {
            return Err(Hy4Error::Shape("a card past the vocabulary's"));
        }
        let row = row_of(stream, logits, slot * tokens);
        let tokens_i = tokens as i32;
        let mut l = Cuda::launch(stream, &self.pick_parts);
        l.arg(&row)
            .arg(&w.out.quants)
            .arg(&w.out.scales)
            .arg(&scratch.low)
            .arg(&mut scratch.values)
            .arg(&mut scratch.tokens)
            .arg(&tokens_i);
        // SAFETY: a block a part, whose threads leave out tokens past the
        // last.
        unsafe { l.launch(grid(PARTS, 1, 256)) }?;
        let own = Cuda::address(&scratch.bests, stream).element::<i32>(rank * 2);
        let first = w.first as i32;
        let mut l = Cuda::launch(stream, &self.pick);
        l.arg(&scratch.values)
            .arg(&scratch.tokens)
            .arg(&own)
            .arg(&first);
        // SAFETY: a warp over the parts; the pair is within `bests`.
        unsafe { l.launch(grid(1, 1, 32)) }?;
        Ok(())
    }

    /// The first token before a row: `last`'s normed embedding, `[n]`.
    #[allow(clippy::too_many_arguments)]
    pub fn begin(
        &self,
        stream: &Arc<CudaStream>,
        w: &Correction,
        table: &CudaSlice<u8>,
        last: u32,
        before: &mut CudaSlice<f32>,
        n: usize,
        eps: f32,
        scratch: &mut PickScratch,
    ) -> Result<(), Hy4Error> {
        if last as usize >= table.len() / (n / 32 * 34) {
            return Err(Hy4Error::Shape("a token past the embedding table"));
        }
        let none = DeviceAddress::from_raw(0);
        self.follow(
            stream,
            w,
            table,
            Some(last),
            none,
            0,
            before,
            n,
            eps,
            scratch,
        )
    }

    /// Row `slot`'s token: the best of the cards' `bests`, into `drafted`
    /// with its confidence, and its normed embedding into `before`.
    ///
    /// `hidden` is `[rows][n]`, behind the drafter's final norm.
    #[allow(clippy::too_many_arguments)]
    pub fn next(
        &self,
        stream: &Arc<CudaStream>,
        w: &Correction,
        table: &CudaSlice<u8>,
        hidden: &CudaSlice<f32>,
        slot: usize,
        before: &mut CudaSlice<f32>,
        n: usize,
        eps: f32,
        scratch: &mut PickScratch,
    ) -> Result<(), Hy4Error> {
        need("draft hidden states", hidden.len(), (slot + 1) * n)?;
        let row = row_of(stream, hidden, slot * n);
        self.follow(stream, w, table, None, row, slot, before, n, eps, scratch)
    }

    #[allow(clippy::too_many_arguments)]
    fn follow(
        &self,
        stream: &Arc<CudaStream>,
        w: &Correction,
        table: &CudaSlice<u8>,
        last: Option<u32>,
        row: DeviceAddress,
        slot: usize,
        before: &mut CudaSlice<f32>,
        n: usize,
        eps: f32,
        scratch: &mut PickScratch,
    ) -> Result<(), Hy4Error> {
        if !(32..=MAX_HIDDEN).contains(&n) || !n.is_multiple_of(32) || slot >= BLOCK {
            return Err(Hy4Error::Shape("a drafted row"));
        }
        if w.cards != scratch.cards || table.len() / (n / 32 * 34) < w.first + w.out.rows {
            return Err(Hy4Error::Shape("a vocabulary its embeddings do not cover"));
        }
        need("correction token norm", w.embed_norm.len(), n)?;
        need("confidence", w.confidence.len(), n + RANK)?;
        need("normed embedding", before.len(), n)?;
        let cards = if last.is_some() { 0 } else { w.cards as i32 };
        let (last, slot, n_i) = (last.unwrap_or(0) as i32, slot as i32, n as i32);
        let mut l = Cuda::launch(stream, &self.next);
        l.arg(&scratch.bests)
            .arg(table)
            .arg(w.embed_norm)
            .arg(&row)
            .arg(&scratch.low)
            .arg(w.confidence)
            .arg(before)
            .arg(&mut scratch.drafted)
            .arg(&cards)
            .arg(&last)
            .arg(&slot)
            .arg(&n_i)
            .arg(&w.bias)
            .arg(&eps);
        // SAFETY: one block, inside the lengths checked above; a token is
        // one of a card's rows of the correction, which the table covers.
        unsafe { l.launch(grid(1, 1, ROW_THREADS)) }?;
        Ok(())
    }
}

/// Where element `at` of `x` is.
fn row_of(stream: &Arc<CudaStream>, x: &CudaSlice<f32>, at: usize) -> DeviceAddress {
    Cuda::address(x, stream).element::<f32>(at)
}
