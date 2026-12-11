//! A cache of routed experts, for a layer whose stacks are not on the
//! device: which experts its slots hold, and which slot a step's experts
//! take.
//!
//! The experts a step selects repeat: on text, about four in ten of a
//! layer's eight were among the step before's, and a cache of 32 of 256
//! holds 56–81% of them (`docs/TOOLCHAIN.md`). The slots are reused least
//! recently used first, the lowest slot of equals, so that the tables are a
//! function of the steps and a device kernel can be held to this.

/// Which experts a cache's slots hold.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpertCache {
    /// An expert's slot, or -1.
    pub slot_of: Vec<i32>,
    /// A slot's expert, or -1.
    pub expert_of: Vec<i32>,
    /// The step a slot was last used in.
    pub stamp: Vec<i32>,
    /// The last step.
    pub clock: i32,
}

impl ExpertCache {
    /// An empty cache of `slots` slots for a layer of `experts` experts.
    pub fn new(experts: usize, slots: usize) -> Self {
        Self {
            slot_of: vec![-1; experts],
            expert_of: vec![-1; slots],
            stamp: vec![0; slots],
            clock: 0,
        }
    }

    /// Give each of a step's distinct expert `ids` a slot: the one that
    /// holds it, or the slot least recently used (the lowest of equals)
    /// among those none of the step's ids has, whose expert it replaces.
    /// Returns the ids' slots and, for those not held before, the
    /// `(slot, expert)` pairs to copy in, in the ids' order.
    ///
    /// # Panics
    ///
    /// With more ids than slots, or an id that is no expert.
    pub fn admit(&mut self, ids: &[i32]) -> (Vec<i32>, Vec<(i32, i32)>) {
        assert!(ids.len() <= self.expert_of.len(), "a slot an id");
        self.clock += 1;
        let now = self.clock;
        let mut slots = vec![-1i32; ids.len()];
        for (slot, &id) in slots.iter_mut().zip(ids) {
            *slot = self.slot_of[id as usize];
            if *slot >= 0 {
                self.stamp[*slot as usize] = now;
            }
        }
        let mut copies = Vec::new();
        for (slot, &id) in slots.iter_mut().zip(ids) {
            if *slot >= 0 {
                continue;
            }
            let victim = (0..self.expert_of.len())
                .filter(|&s| self.stamp[s] != now)
                .min_by_key(|&s| (self.stamp[s], s))
                .expect("more slots than ids");
            let old = self.expert_of[victim];
            if old >= 0 {
                self.slot_of[old as usize] = -1;
            }
            self.expert_of[victim] = id;
            self.slot_of[id as usize] = victim as i32;
            self.stamp[victim] = now;
            *slot = victim as i32;
            copies.push((victim as i32, id));
        }
        (slots, copies)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_held_expert_keeps_its_slot_and_the_oldest_slot_is_reused() {
        let mut cache = ExpertCache::new(16, 4);
        assert_eq!(cache.admit(&[3, 5]), (vec![0, 1], vec![(0, 3), (1, 5)]));
        assert_eq!(cache.admit(&[5, 7]), (vec![1, 2], vec![(2, 7)]));
        // Slot 3 was never used, then slot 0 is the oldest; 5 is held.
        assert_eq!(
            cache.admit(&[9, 5, 11]),
            (vec![3, 1, 0], vec![(3, 9), (0, 11)])
        );
        assert_eq!(cache.slot_of[3], -1);
        assert_eq!(cache.expert_of, vec![11, 5, 7, 9]);
        // Every slot but 2 was used last step.
        assert_eq!(cache.admit(&[3]), (vec![2], vec![(2, 3)]));
        assert_eq!(cache.slot_of[7], -1);
    }

    #[test]
    fn a_step_of_as_many_ids_as_slots_replaces_only_what_it_does_not_hold() {
        let mut cache = ExpertCache::new(8, 3);
        cache.admit(&[0, 1, 2]);
        let (slots, copies) = cache.admit(&[2, 4, 0]);
        assert_eq!(slots, vec![2, 1, 0]);
        assert_eq!(copies, vec![(1, 4)]);
    }
}
