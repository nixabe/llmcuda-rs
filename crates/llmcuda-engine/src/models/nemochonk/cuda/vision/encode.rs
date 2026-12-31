//! An image through the tower.
//!
//! A block is two steps, the attention's and the feed-forward's, and what a
//! step adds to the residual stream comes from its last product. One card
//! adds that in the product. Of two each has a part of the sum, from its half
//! of the heads or the columns: it makes its part a run of rows at a time,
//! and its copy engine sends one to the other card while the next is computed
//! ([`Comm::send_run`]). Then both add the two parts up, and the next step's
//! norm adds that to the stream.
//!
//! One thread gives both cards their work, and loading a kernel, which the
//! library does as shapes come, holds it until all that card was given is
//! done. So a card is given nothing that waits for the other before the other
//! has been given what sends it: first both send, then both take.
//!
//! A part goes in binary16. The feed-forward's is in units of 64, as its
//! activation is, for the last blocks' go past that.

use core::ops::Range;

use half::f16;
use half::slice::HalfFloatSliceExt;
use llmcuda_backend::Backend;
use llmcuda_cuda::comm::RUNS_AHEAD;
use llmcuda_cuda::{Comm, Cuda};
use llmcuda_kernels::vision::PreprocessedImage;
use smallvec::SmallVec;

use super::super::{Res, err};
use super::side::{Step, Work};
use super::{NemoVision, Place, Side};

/// Fewest rows to a run of a sum, of an image that has them: a narrow product
/// loses more than its overlap with a copy saves.
const RUN_ROWS: usize = 512;

/// Have every card do `step`, one after the other.
fn each<T>(
    sides: &mut [Side],
    places: &[Place<'_>],
    mut step: impl FnMut(usize, &mut Side, &Place<'_>) -> Res<T>,
) -> Res<SmallVec<[T; 2]>> {
    let cards = sides.iter_mut().zip(places).enumerate();
    let done = cards.map(|(card, (side, place))| {
        // The library's calls go to whichever context is the thread's.
        side.stream.context().bind_to_thread().map_err(err)?;
        step(card, side, place)
    });
    done.collect()
}

/// The runs a sum of `n` rows of `h` goes in, as many together as may be sent
/// before one is taken.
fn runs(comm: &Comm, n: usize, h: usize) -> Res<Vec<SmallVec<[Range<usize>; 4]>>> {
    // Whole cells, which are whole sixteens of bytes too.
    let most = comm.run_room() / h / 4 * 4;
    if most == 0 {
        return Err(err("two cards with no room for a run between them"));
    }
    let ahead = RUNS_AHEAD as usize;
    let rows = n
        .div_ceil(ahead)
        .max(RUN_ROWS)
        .next_multiple_of(4)
        .min(most);
    let all: Vec<_> = (0..n).step_by(rows).map(|i| i..n.min(i + rows)).collect();
    Ok(all
        .chunks(ahead)
        .map(|some| some.iter().cloned().collect())
        .collect())
}

impl NemoVision {
    /// Whether `image` is one that [`Self::encode`] takes.
    pub(in crate::models::nemochonk::cuda) fn takes(&self, image: &PreprocessedImage) -> Res<()> {
        let (gw, gh) = (image.grid_w as usize, image.grid_h as usize);
        let (n, elems) = (gw * gh, self.cfg.patch_elems() as usize);
        if n == 0 || gw % 2 + gh % 2 != 0 || image.patches.len() != n * elems {
            return Err(err(format!("an image of {gw} x {gh} patches")));
        }
        let most = self.parts.patches;
        if n > most {
            return Err(err(format!("{n} patches in a tower for {most}")));
        }
        Ok(())
    }

    /// The rows of `image`, `[cells][projection]` in raster order, worked out
    /// in `places`, one a card; or with `blocks` the residual stream after
    /// that many of them, `[patches][hidden]` in raster order.
    ///
    /// On an error a card may be left waiting for the other: whoever joined
    /// them has to part them.
    pub(in crate::models::nemochonk::cuda) fn encode(
        &mut self,
        places: &[Place<'_>],
        image: &PreprocessedImage,
        blocks: Option<usize>,
    ) -> Res<Vec<f32>> {
        self.takes(image)?;
        let Self {
            cfg,
            sides,
            parts,
            scratch_bytes,
            staged,
        } = self;
        let (h, elems) = (cfg.hidden_size as usize, cfg.patch_elems() as usize);
        let (gw, n) = (
            image.grid_w as usize,
            (image.grid_w * image.grid_h) as usize,
        );
        let fits = |place: &Place<'_>| place.scratch.bytes() >= *scratch_bytes;
        if places.len() != sides.len() || !places.iter().all(fits) {
            let (cards, places) = (sides.len(), places.len());
            return Err(err(format!("a tower on {cards} cards in {places} places")));
        }
        let batches = match (&places[0].comm, places.len()) {
            (_, 1) => Vec::new(),
            (Some(comm), _) => runs(comm, n, h)?,
            (None, _) => return Err(err("a tower on two cards with nothing between them")),
        };
        // The raster index of each device row.
        let order = move |row: usize| {
            let (cell, across) = (row / 4, gw / 2);
            let (y, x) = (2 * (cell / across), 2 * (cell % across));
            (y + row / 2 % 2) * gw + x + row % 2
        };
        staged.resize(n * elems, f16::ZERO);
        for (row, half) in staged.chunks_exact_mut(elems).enumerate() {
            half.convert_from_f32_slice(&image.patches[order(row) * elems..][..elems]);
        }

        let work = Work {
            cfg,
            parts,
            n,
            grid_w: gw,
        };
        each(sides, places, |_, side, place| {
            side.enter(&work, place, staged)
        })?;
        // Of two cards, what the sum that is still to be added is in units of.
        let mut unit = None;
        for l in 0..blocks.unwrap_or(cfg.num_layers as usize) {
            for step in [Step::Attend, Step::FeedForward] {
                let last = each(sides, places, |_, side, place| {
                    side.make(&work, place, step, l, unit)
                })?;
                if let ([side], [last]) = (&mut sides[..], &last[..]) {
                    side.add(&work, &places[0], step, *last)?;
                    continue;
                }
                for some in &batches {
                    each(sides, places, |card, side, place| {
                        side.send(&work, place, last[card], some)
                    })?;
                    each(sides, places, |_, side, place| {
                        side.take(&work, place, some)
                    })?;
                }
                unit = Some(step.unit());
            }
        }
        let tapped = blocks.is_some();
        let made = each(&mut sides[..1], places, |_, side, place| {
            side.leave(&work, place, unit, tapped)
        })?;
        // What the others still do is in memory that is not theirs to keep.
        for side in &sides[1..] {
            Cuda::synchronize(&side.stream).map_err(err)?;
        }
        let made = made.into_iter().next().unwrap_or_default();
        if !tapped {
            return Ok(made);
        }
        let mut raster = vec![0.0; n * h];
        for (row, values) in made.chunks_exact(h).enumerate() {
            raster[order(row) * h..][..h].copy_from_slice(values);
        }
        Ok(raster)
    }
}
