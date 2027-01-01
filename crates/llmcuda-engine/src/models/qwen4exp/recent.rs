//! The tokens a sequence's n-gram window looks back on, the same for both
//! forwards.

/// Room for the last `keep` tokens, which [`advance`] stays inside of.
pub(super) fn room(keep: usize) -> Vec<u32> {
    Vec::with_capacity(keep)
}

/// Move `recent`, a sequence's last tokens oldest first, past `tokens`: the
/// last `keep` of the two together are left. Nothing is appended that is
/// dropped again, so what was given [`room`] does not grow.
pub(super) fn advance(recent: &mut Vec<u32>, tokens: &[u32], keep: usize) {
    let tokens = &tokens[tokens.len().saturating_sub(keep)..];
    let drop = (recent.len() + tokens.len()).saturating_sub(keep);
    recent.drain(..drop.min(recent.len()));
    recent.extend_from_slice(tokens);
}

#[cfg(test)]
mod tests {
    use super::{advance, room};

    #[test]
    fn the_last_tokens_are_kept_where_they_were() {
        for keep in [0usize, 1, 2, 7] {
            let mut recent = room(keep);
            let (capacity, at) = (recent.capacity(), recent.as_ptr());
            let mut all: Vec<u32> = Vec::new();
            // Steps, pieces shorter and longer than the window, and a
            // prompt's.
            for n in [1usize, 1, 2, 0, 3, 1, 2048, 1, 6, 7, 8, 64, 1] {
                let tokens: Vec<u32> = (0..n).map(|i| (all.len() + i) as u32).collect();
                all.extend(&tokens);
                advance(&mut recent, &tokens, keep);
                assert_eq!(recent, all[all.len().saturating_sub(keep)..], "{keep}");
            }
            assert_eq!((recent.capacity(), recent.as_ptr()), (capacity, at));
        }
    }
}
