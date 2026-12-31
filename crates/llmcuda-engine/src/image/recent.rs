//! What was used last, up to a budget of bytes.
//!
//! A conversation sends its pictures again with every turn, and a request
//! that finds no kept sequence reads them all again. What was worked out of a
//! picture is therefore kept by what the picture is: its pixels where a
//! request is read, its rows where it is encoded.

use std::collections::HashMap;
use std::hash::Hash;

use rustc_hash::FxBuildHasher;

struct Kept<V> {
    value: V,
    bytes: usize,
    used: u64,
}

/// Values by key, the one not used the longest going first when they come to
/// more than the budget.
pub struct Recent<K, V> {
    budget: usize,
    held: usize,
    clock: u64,
    kept: HashMap<K, Kept<V>, FxBuildHasher>,
}

impl<K: Hash + Eq + Clone, V: Clone> Recent<K, V> {
    /// Keep up to `budget` bytes; none, with zero.
    pub fn new(budget: usize) -> Self {
        Self {
            budget,
            held: 0,
            clock: 0,
            kept: HashMap::default(),
        }
    }

    /// The value of `key`, which is then the one used last.
    pub fn get(&mut self, key: &K) -> Option<V> {
        self.clock += 1;
        let kept = self.kept.get_mut(key)?;
        kept.used = self.clock;
        Some(kept.value.clone())
    }

    /// Keep `value`, of `bytes`, in place of what `key` had. One larger than
    /// the whole budget is not kept, and nothing gives way to it.
    pub fn keep(&mut self, key: K, value: V, bytes: usize) {
        if let Some(before) = self.kept.remove(&key) {
            self.held -= before.bytes;
        }
        if bytes > self.budget {
            return;
        }
        while self.held + bytes > self.budget {
            // A walk over all of them: there are as many as pictures fit the
            // budget, and one comes with a picture just worked out.
            let oldest = self.kept.iter().min_by_key(|(_, kept)| kept.used);
            let oldest = oldest.map(|(key, _)| key.clone()).expect("some are held");
            let gone = self.kept.remove(&oldest).expect("it was just found");
            self.held -= gone.bytes;
        }
        self.clock += 1;
        self.held += bytes;
        let used = self.clock;
        self.kept.insert(key, Kept { value, bytes, used });
    }

    /// Bytes of what is kept.
    pub fn bytes(&self) -> usize {
        self.held
    }
}

impl<K, V> core::fmt::Debug for Recent<K, V> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Recent")
            .field("budget", &self.budget)
            .field("held", &self.held)
            .field("kept", &self.kept.len())
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_one_not_used_the_longest_gives_way() {
        let mut recent = Recent::new(30);
        for (key, value) in [(1, "a"), (2, "b"), (3, "c")] {
            recent.keep(key, value, 10);
        }
        assert_eq!(recent.get(&1), Some("a"));
        recent.keep(4, "d", 10);
        assert_eq!(recent.get(&2), None, "used the longest ago");
        assert_eq!(recent.get(&1), Some("a"), "used since it was kept");
        assert_eq!((recent.get(&3), recent.get(&4)), (Some("c"), Some("d")));
        assert_eq!(recent.bytes(), 30);
    }

    #[test]
    fn as_many_give_way_as_a_larger_one_needs() {
        let mut recent = Recent::new(30);
        for key in 0..3 {
            recent.keep(key, key, 10);
        }
        recent.keep(9, 9, 15);
        assert_eq!((recent.get(&0), recent.get(&1)), (None, None));
        assert_eq!((recent.get(&2), recent.get(&9)), (Some(2), Some(9)));
        assert_eq!(recent.bytes(), 25);
    }

    #[test]
    fn a_key_kept_again_counts_once() {
        let mut recent = Recent::new(30);
        recent.keep(1, "a", 20);
        recent.keep(1, "b", 25);
        assert_eq!((recent.get(&1), recent.bytes()), (Some("b"), 25));
    }

    #[test]
    fn one_over_the_budget_moves_nothing_out() {
        let mut recent = Recent::new(30);
        recent.keep(1, "a", 20);
        recent.keep(2, "b", 31);
        assert_eq!((recent.get(&1), recent.get(&2)), (Some("a"), None));
        let mut none = Recent::new(0);
        none.keep(1, "a", 1);
        assert_eq!(none.get(&1), None);
    }
}
