//! A sequence's images, as its passes read them.
//!
//! A row of an image is a position of the sequence like any other to the
//! caches: what a sliding layer reads back to and what the indexer's pools
//! are cut by count it as one. It differs in three things. Its embedding is
//! the tower's. It has a rotary time, a row and a column of its own, and
//! what follows the image goes on from the larger of its two edges and not
//! from its length ([`fill_mrope_triples`]). And it has no n-gram, though
//! those after it hash the token it stands under
//! ([`Hy4Engram::hashes`](llmcuda_model::Hy4Engram::hashes)).
//!
//! That is the publisher's own reading, in SGLang's
//! `models/hunyuan_v4_flash.py` and `multimodal/processors/hy_v4_vl.py`.
//! llama.cpp's window is of rotary time, so that an image counts as one
//! position of it, and its n-grams have the padding token in an image's
//! place.

use std::ops::Range;
use std::sync::Arc;

use crate::image::{ImagePlacement, fill_mrope_triples, rope_delta_at};

/// Where a sequence's images are, and their rows until they are read.
#[derive(Debug, Default)]
pub struct HyImages {
    places: Vec<ImagePlacement>,
    /// `[tokens][hidden]` of each, a newline's at the end of each line; none
    /// for one that was read, or was in the caches already.
    rows: Vec<Arc<[f32]>>,
}

/// Consecutive rows of an image, for consecutive rows of a pass.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Overlap<'a> {
    /// Which of the pass's rows they are.
    pub at: usize,
    /// `[count][hidden]`.
    pub rows: &'a [f32],
}

impl HyImages {
    /// The images of a prompt, ascending, each with its rows or none.
    pub fn new(images: Vec<(ImagePlacement, Arc<[f32]>)>) -> Self {
        let (places, rows) = images.into_iter().unzip();
        Self { places, rows }
    }

    /// Where they are.
    pub fn places(&self) -> &[ImagePlacement] {
        &self.places
    }

    /// The rotary time of the token at `position`, which is no image's.
    pub fn time(&self, position: usize) -> i32 {
        position as i32 + rope_delta_at(&self.places, position)
    }

    /// Append the time, row and column of each of `positions` to `out`.
    pub fn turns(&self, positions: Range<usize>, out: &mut Vec<i32>) {
        if self.places.is_empty() {
            out.extend(positions.flat_map(|at| [at as i32; 3]));
            return;
        }
        let mut triples = Vec::new();
        fill_mrope_triples(&self.places, positions.start, positions.len(), &mut triples);
        out.append(&mut triples);
    }

    /// What of the images is at `positions`, with rows of `hidden`. `None`
    /// where a row is wanted that is not here.
    pub fn overlaps(
        &self,
        positions: &Range<usize>,
        hidden: usize,
    ) -> impl Iterator<Item = Option<Overlap<'_>>> {
        let held = self.places.iter().zip(&self.rows);
        held.filter_map(move |(place, rows)| {
            let first = place.start.max(positions.start);
            let end = place.end().min(positions.end);
            (first < end).then(|| {
                let rows = rows.get((first - place.start) * hidden..(end - place.start) * hidden);
                rows.map(|rows| Overlap {
                    at: first - positions.start,
                    rows,
                })
            })
        })
    }

    /// Give up the rows of the images wholly before `position`.
    pub fn read(&mut self, position: usize) {
        for (place, rows) in self.places.iter().zip(&mut self.rows) {
            if place.end() <= position && !rows.is_empty() {
                *rows = Arc::from([]);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn image(start: usize, grid_h: u32, grid_w: u32) -> ImagePlacement {
        ImagePlacement {
            start,
            grid_h,
            grid_w,
            content_hash: 1,
        }
    }

    /// Two images of two lines of three cells and of one of one, whose rows
    /// have their number twice.
    fn two() -> HyImages {
        let rows = |n: usize| (0..n).flat_map(|i| [i as f32; 2]).collect();
        HyImages::new(vec![(image(4, 2, 4), rows(8)), (image(15, 1, 2), rows(2))])
    }

    /// The positions of the publisher's `get_hy_v4_vl_mrope_positions`,
    /// worked out by hand.
    #[test]
    fn an_image_has_lines_and_columns_and_its_longer_edge_passes() {
        let images = two();
        let mut turns = vec![9];
        images.turns(2..19, &mut turns);
        let want: Vec<[i32; 3]> = [
            // Two tokens, then lines of three cells and a newline.
            [2; 3],
            [3; 3],
            [4, 4, 4],
            [4, 4, 5],
            [4, 4, 6],
            [4, 4, 7],
            [4, 5, 4],
            [4, 5, 5],
            [4, 5, 6],
            [4, 5, 7],
            // Four on from the image's start, for its four columns.
            [8; 3],
            [9; 3],
            [10; 3],
            [11, 11, 11],
            [11, 11, 12],
            [13; 3],
            [14; 3],
        ]
        .to_vec();
        assert_eq!(turns[0], 9);
        assert_eq!(turns[1..].as_chunks::<3>().0, want);
        assert_eq!(
            (images.time(2), images.time(12), images.time(17)),
            (2, 8, 13)
        );
        // Text alone is its positions.
        let mut text = Vec::new();
        HyImages::default().turns(5..7, &mut text);
        assert_eq!(text, [5, 5, 5, 6, 6, 6]);
    }

    #[test]
    fn a_pass_reads_its_part_of_an_image() {
        let mut images = two();
        let of = |images: &HyImages, positions: Range<usize>| -> Option<Vec<(usize, Vec<f32>)>> {
            let overlaps = images.overlaps(&positions, 2);
            overlaps
                .map(|o| o.map(|o| (o.at, o.rows.to_vec())))
                .collect()
        };
        assert_eq!(of(&images, 0..4), Some(vec![]));
        // The end of the first, from its sixth row, and all of the second.
        let first = vec![6.0, 6.0, 7.0, 7.0];
        let second = vec![0.0, 0.0, 1.0, 1.0];
        assert_eq!(of(&images, 10..20), Some(vec![(0, first), (5, second)]));
        assert_eq!(of(&images, 5..6), Some(vec![(0, vec![1.0, 1.0])]));
        // Read, the first has no rows, and is still where it was.
        images.read(14);
        assert_eq!(of(&images, 5..6), None);
        assert_eq!(of(&images, 12..20).map(|o| o.len()), Some(1));
        assert_eq!(images.time(12), 8);
    }
}
