#![no_std]
extern crate alloc;

mod hnsw;

pub use self::hnsw::*;

use ahash::RandomState;
use alloc::{vec, vec::Vec};
use hashbrown::HashSet;
use space::Neighbor;

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

/// Use a dense bitset up to 65,536 nodes (8 KiB) so visited checks avoid
/// hashing and stay L1-resident; fall back to `HashSet` on larger graphs so
/// memory remains O(visited) even for one-shot `Knn::knn` queries.
const BITSET_MAX_NODES: usize = 65_536;

#[derive(Clone, Debug)]
enum VisitedSet {
    Bitset(Vec<u64>),
    Hash(HashSet<usize, RandomState>),
}

impl VisitedSet {
    fn new() -> Self {
        Self::Bitset(Vec::new())
    }

    #[inline]
    fn prepare(&mut self, num_nodes: usize) {
        if num_nodes <= BITSET_MAX_NODES {
            let needed_words = (num_nodes + 63) >> 6;
            match self {
                Self::Bitset(words) => {
                    words.clear();
                    words.resize(needed_words, 0);
                }
                Self::Hash(_) => {
                    *self = Self::Bitset(vec![0u64; needed_words]);
                }
            }
        } else {
            match self {
                Self::Hash(set) => set.clear(),
                Self::Bitset(_) => {
                    *self = Self::Hash(HashSet::with_hasher(RandomState::with_seeds(0, 0, 0, 0)));
                }
            }
        }
    }

    #[inline]
    fn clear(&mut self) {
        match self {
            Self::Bitset(words) => words.fill(0),
            Self::Hash(set) => set.clear(),
        }
    }

    #[inline]
    fn insert(&mut self, key: usize) -> bool {
        match self {
            Self::Bitset(words) => {
                let word_idx = key >> 6;
                let bit = 1u64 << (key & 63);
                let w = &mut words[word_idx];
                if (*w & bit) != 0 {
                    return false;
                }
                *w |= bit;
                true
            }
            Self::Hash(set) => set.insert(key),
        }
    }
}

#[derive(Copy, Clone, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct Params {
    ef_construction: usize,
}

impl Params {
    pub fn new() -> Self {
        Default::default()
    }

    /// This is refered to as `efConstruction` in the paper. This is equivalent to the `ef` parameter passed
    /// to `nearest`, but it is the `ef` used when inserting elements. The higher this is, the more likely the
    /// nearest neighbors in each graph level will be correct, leading to a higher recall rate and speed when
    /// calling `nearest`. This parameter greatly affects the speed of insertion into the HNSW.
    ///
    /// This parameter is probably the only one that in important to tweak.
    ///
    /// Defaults to `400` (overkill for most tasks, but only lower after profiling).
    pub fn ef_construction(mut self, ef_construction: usize) -> Self {
        self.ef_construction = ef_construction;
        self
    }
}

impl Default for Params {
    fn default() -> Self {
        Self {
            ef_construction: 400,
        }
    }
}

/// Contains all the state used when searching the HNSW
#[derive(Clone, Debug)]
pub struct Searcher<Metric> {
    candidates: Vec<Neighbor<Metric>>,
    nearest: Vec<Neighbor<Metric>>,
    seen: VisitedSet,
}

impl<Metric> Searcher<Metric> {
    pub fn new() -> Self {
        Default::default()
    }

    fn prepare(&mut self, num_nodes: usize) {
        self.candidates.clear();
        self.nearest.clear();
        self.seen.prepare(num_nodes);
    }
}

impl<Metric> Default for Searcher<Metric> {
    fn default() -> Self {
        Self {
            candidates: vec![],
            nearest: vec![],
            seen: VisitedSet::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{VisitedSet, BITSET_MAX_NODES};

    #[test]
    fn visited_set_bitset_and_hash_transitions() {
        let mut seen = VisitedSet::new();

        // Bitset path: boundary word indices (0, 63, 64, 127) and clear().
        seen.prepare(128);
        assert!(seen.insert(0));
        assert!(!seen.insert(0));
        assert!(seen.insert(63));
        assert!(!seen.insert(63));
        assert!(seen.insert(64));
        assert!(!seen.insert(64));
        assert!(seen.insert(127));
        assert!(!seen.insert(127));

        seen.clear();
        assert!(seen.insert(0));
        assert!(seen.insert(63));
        assert!(seen.insert(64));
        assert!(seen.insert(127));

        // Exact threshold (BITSET_MAX_NODES stays in bitset mode).
        seen.prepare(BITSET_MAX_NODES);
        assert!(matches!(seen, VisitedSet::Bitset(_)));
        assert!(seen.insert(BITSET_MAX_NODES - 1));
        assert!(!seen.insert(BITSET_MAX_NODES - 1));
        seen.clear();
        assert!(seen.insert(BITSET_MAX_NODES - 1));

        // Above threshold switches to HashSet fallback.
        seen.prepare(BITSET_MAX_NODES + 1);
        assert!(matches!(seen, VisitedSet::Hash(_)));
        assert!(seen.insert(BITSET_MAX_NODES));
        assert!(!seen.insert(BITSET_MAX_NODES));
        assert!(seen.insert(1_000_000));
        assert!(!seen.insert(1_000_000));
        seen.clear();
        assert!(seen.insert(BITSET_MAX_NODES));

        // Shrinking back below threshold returns to a clean bitset.
        seen.prepare(64);
        assert!(matches!(seen, VisitedSet::Bitset(_)));
        assert!(seen.insert(0));
        assert!(seen.insert(63));
        seen.prepare(16);
        assert!(seen.insert(0));
        assert!(seen.insert(15));
    }
}
