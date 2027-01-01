//! Which of a pass's logits its last run made, the same for both forwards.

use super::{Qwen4Error, err};

/// What a pass's last run left of logits to be read. A run that makes none,
/// or fails, leaves none: the buffers still hold an earlier one's.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(super) enum Left {
    #[default]
    Nothing,
    /// One row, of the run's last position.
    Last,
    /// This many, of a window's positions or of a batched step's sequences.
    Rows(usize),
}

impl Left {
    /// Whether there is the one row.
    pub(super) fn last(self) -> Result<(), Qwen4Error> {
        match self {
            Self::Last => Ok(()),
            _ => Err(err(format!(
                "no last position's logits to read: the pass's last run left {self:?}"
            ))),
        }
    }

    /// Whether there are `rows` rows.
    pub(super) fn rows(self, rows: usize) -> Result<(), Qwen4Error> {
        match self {
            Self::Rows(left) if left == rows => Ok(()),
            _ => Err(err(format!(
                "no {rows} rows of logits to read: the pass's last run left {self:?}"
            ))),
        }
    }
}

/// Whether `floats` of logits are `rows` rows of a model of `vocab` tokens,
/// as a pass's are of the model it was made for. Another model's run would
/// leave the end of an earlier one's in them, or write past them.
#[cfg(any(feature = "hip", test))]
pub(super) fn made_for(floats: usize, rows: usize, vocab: u32) -> Result<(), Qwen4Error> {
    if rows.checked_mul(vocab as usize) == Some(floats) {
        return Ok(());
    }
    Err(err(format!(
        "{floats} logits are not {rows} rows of {vocab}: this pass was made for another model"
    )))
}

#[cfg(test)]
mod tests {
    use super::{Left, made_for};

    #[test]
    fn only_the_models_own_vocabulary_fills_a_row() {
        assert!(made_for(248_320, 1, 248_320).is_ok());
        assert!(made_for(4 * 248_320, 4, 248_320).is_ok());
        for vocab in [0, 248_319, 248_321, 2 * 248_320, u32::MAX] {
            assert!(made_for(248_320, 1, vocab).is_err(), "{vocab}");
            assert!(made_for(4 * 248_320, 4, vocab).is_err(), "{vocab}");
        }
        assert!(made_for(0, usize::MAX, 2).is_err());
    }

    #[test]
    fn only_what_the_last_run_left_is_read() {
        assert!(Left::default().last().is_err());
        assert!(Left::default().rows(1).is_err());
        assert!(Left::Last.last().is_ok());
        assert!(Left::Last.rows(1).is_err());
        assert!(Left::Rows(3).rows(3).is_ok());
        assert!(Left::Rows(3).rows(2).is_err());
        assert!(Left::Rows(3).rows(4).is_err());
        assert!(Left::Rows(1).last().is_err());
    }
}
