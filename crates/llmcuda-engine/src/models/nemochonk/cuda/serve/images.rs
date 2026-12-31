//! A request's images: through the tower before admission, then in place of
//! their placeholders' embeddings as the prompt is read.

use std::sync::Arc;

use smallvec::SmallVec;

use super::super::Given;
use super::super::NemoCards;
use super::super::vision::NemoVision;
use crate::image::SequenceImage;
use crate::serving::runtime::RuntimeError;

/// One image's rows.
///
/// In the prompt each row of the grid is followed by a token of its own,
/// `[IMG_BREAK]` or after the last `[IMG_END]`, which keeps its embedding.
struct Encoded {
    /// The prompt position of its first token.
    start: usize,
    /// Tokens of the image in one row of its grid.
    columns: usize,
    /// `[grid rows * columns][hidden]`.
    rows: Arc<[f32]>,
}

/// The rows of `image`, worked out over what the last pass left in its
/// scratch.
pub(super) fn encode(
    tower: &mut NemoVision,
    cards: &NemoCards,
    image: &SequenceImage,
) -> Result<Arc<[f32]>, RuntimeError> {
    let (at, grid) = (&image.placement, &image.image);
    if (at.grid_h, at.grid_w) != (grid.grid_h / 2, grid.grid_w / 2 + 1) || image.video {
        return Err(RuntimeError::ImagePlacement(format!(
            "{} rows of {} tokens for {} x {} patches",
            at.grid_h, at.grid_w, grid.grid_w, grid.grid_h
        )));
    }
    // The tower is on the card its rows enter by.
    let card = cards.first();
    let (stream, kernels) = (&card.stream, &card.model.muse_kernels);
    let rows = tower.encode(stream, kernels, card.pass.scratch(), grid);
    let rows = rows.map_err(|why| RuntimeError::Vision(why.to_string()))?;
    Ok(rows.into())
}

/// The images a sequence's prefill has still to read, in prompt order.
#[derive(Default)]
pub(super) struct ImageRows {
    images: SmallVec<[Encoded; 2]>,
}

impl ImageRows {
    /// The rows of those of `images` that a prefill from `prefilled` reads,
    /// encoded where they were not before.
    pub(super) fn read(
        tower: &mut NemoVision,
        cards: &NemoCards,
        images: &[SequenceImage],
        prefilled: usize,
    ) -> Result<Self, RuntimeError> {
        let needed = images.iter().filter(|i| i.is_read_from(prefilled));
        let encoded = needed.map(|image| {
            let rows = match &image.rows {
                Some(rows) => Arc::clone(rows),
                None => encode(tower, cards, image)?,
            };
            Ok::<_, RuntimeError>(Encoded {
                start: image.placement.start,
                columns: image.placement.grid_w as usize - 1,
                rows,
            })
        });
        Ok(Self {
            images: encoded.collect::<Result<_, _>>()?,
        })
    }

    /// What of them `len` tokens from prompt position `from` hold.
    pub(super) fn within(
        &self,
        from: usize,
        len: usize,
        hidden: usize,
    ) -> SmallVec<[Given<'_>; 8]> {
        let mut given = SmallVec::new();
        for image in &self.images {
            let grid = image.rows.chunks_exact(image.columns * hidden);
            for (r, row) in grid.enumerate() {
                let start = image.start + r * (image.columns + 1);
                let (lo, hi) = (start.max(from), (start + image.columns).min(from + len));
                if lo < hi {
                    given.push(Given {
                        at: lo - from,
                        rows: &row[(lo - start) * hidden..(hi - start) * hidden],
                    });
                }
            }
        }
        given
    }

    /// Forget those wholly before prompt position `end`.
    pub(super) fn keep_from(&mut self, end: usize, hidden: usize) {
        self.images.retain(|image| {
            let grid_rows = image.rows.len() / (image.columns * hidden);
            image.start + grid_rows * (image.columns + 1) > end
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_piece_takes_the_rows_its_tokens_stand_for() {
        // Two grid rows of three tokens from position 10: 10..13, a break at
        // 13, 14..17 and the end at 17. Rows of two values.
        let mut rows = ImageRows {
            images: SmallVec::from_iter([Encoded {
                start: 10,
                columns: 3,
                rows: (0..12).map(|v| v as f32).collect(),
            }]),
        };
        let given = |rows: &ImageRows, from, len| -> Vec<(usize, Vec<f32>)> {
            let all = rows.within(from, len, 2);
            all.iter().map(|g| (g.at, g.rows.to_vec())).collect()
        };
        let whole = [
            (10, vec![0., 1., 2., 3., 4., 5.]),
            (14, vec![6., 7., 8., 9., 10., 11.]),
        ];
        assert_eq!(given(&rows, 0, 32), whole);
        // From inside the first row to inside the second.
        let cut = [(0, vec![4., 5.]), (2, vec![6., 7.])];
        assert_eq!(given(&rows, 12, 3), cut);
        assert_eq!(given(&rows, 13, 1), []);
        rows.keep_from(17, 2);
        assert_eq!(rows.images.len(), 1);
        rows.keep_from(18, 2);
        assert!(rows.images.is_empty());
    }
}
