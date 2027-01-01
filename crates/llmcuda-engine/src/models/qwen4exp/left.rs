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

#[cfg(test)]
mod tests {
    use super::Left;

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
