//! What a model reads of an image or a video: how one is sized, cut into
//! patches and spelled in a prompt.

use core::fmt::Debug;

pub use llmcuda_kernels::vision::PreprocessedImage;

/// The tokens an image renders as.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImageMarkup {
    /// The one that is expanded into the image's rows.
    pub pad: &'static str,
    /// What else the vocabulary must hold.
    pub around: &'static [&'static str],
    /// The two that the expansion puts before and after the rows, for a
    /// template that renders the pad alone.
    pub wrap: Option<(&'static str, &'static str)>,
    /// The two that end a row of the image's grid: every row but the last,
    /// and the last. They are the last column of [`ImageInput::token_grid`].
    pub row_ends: Option<(&'static str, &'static str)>,
}

/// The tokens a video expands into: `around`, and between them for each pair
/// of frames its [stamp](VideoInput::stamp), `wrap`, and between those its
/// rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VideoMarkup {
    /// What the template renders a video as.
    pub pad: &'static str,
    /// The two that the template puts before and after it and that are not
    /// in the expansion.
    pub dropped: Option<(&'static str, &'static str)>,
    /// What goes before the first pair and after the last.
    pub around: Option<(&'static str, &'static str)>,
    /// What goes before and after each pair's rows.
    pub wrap: Option<(&'static str, &'static str)>,
    /// The one that each row stands in for.
    pub row: &'static str,
    /// What else the vocabulary must hold.
    pub stamps: &'static [&'static str],
}

/// A model's image input, by the projector that was loaded for it.
pub trait ImageInput: Debug + Send + Sync {
    fn markup(&self) -> ImageMarkup;

    /// Patches along one edge of the cell that becomes one token.
    fn merge(&self) -> u32;

    /// The rows and columns of tokens that a `grid_h × grid_w` patch grid
    /// is in a prompt: its cells, and what a model reads besides them.
    fn token_grid(&self, grid_h: u32, grid_w: u32) -> (u32, u32) {
        (grid_h / self.merge(), grid_w / self.merge())
    }

    /// Size and cut an image of interleaved RGB8 into at most `max_tokens`
    /// cells' patches.
    fn preprocess(
        &self,
        rgb: &[u8],
        width: u32,
        height: u32,
        max_tokens: u32,
    ) -> Result<PreprocessedImage, String>;

    /// The tokens [`Self::preprocess`] would give.
    fn tokens(&self, width: u32, height: u32, max_tokens: u32) -> Result<usize, String>;

    /// As [`Self::preprocess`], sized as the reference processor of a
    /// decision model does.
    fn preprocess_for_decision(
        &self,
        _rgb: &[u8],
        _width: u32,
        _height: u32,
        _max_tokens: u32,
    ) -> Result<PreprocessedImage, String> {
        Err("this projector is not a decision model's".to_owned())
    }

    /// The same projector's video input, if it is served here.
    fn video(&self) -> Option<&dyn VideoInput> {
        None
    }
}

/// A model's video input: a clip as pairs of frames.
pub trait VideoInput: Debug + Send + Sync {
    fn markup(&self) -> VideoMarkup;

    /// The source frames that are looked at of a clip of `frames` at `fps`
    /// a second, in order, two a pair. One may be there more than once.
    fn sample(&self, frames: u32, fps: f64) -> Vec<u32>;

    /// The text before the rows of pair `pair`, whose frames are at these
    /// seconds of the clip.
    fn stamp(&self, pair: usize, at: [f64; 2]) -> String;

    /// The size that [`Self::preprocess_pair`] is to be given the frames in,
    /// `(width, height)`: of a clip of `frames` sampled ones, shown at
    /// `width × height`, with at most `max_tokens` tokens a pair where the
    /// model has no bound of its own.
    fn frame_size(
        &self,
        frames: usize,
        width: u32,
        height: u32,
        max_tokens: u32,
    ) -> Result<(u32, u32), String>;

    /// Patches along one edge of the cell of a pair that becomes one token.
    fn merge(&self) -> u32;

    /// Tokens of one pair's rows, of frames of that size.
    fn pair_tokens(&self, width: u32, height: u32) -> usize;

    /// Cut two frames of interleaved RGB8.
    fn preprocess_pair(
        &self,
        first: &[u8],
        second: &[u8],
        width: u32,
        height: u32,
    ) -> Result<PreprocessedImage, String>;
}
