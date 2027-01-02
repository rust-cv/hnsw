use core::slice::Iter;

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};
use smallvec::SmallVec;

pub enum Layer<T> {
    Zero,
    NonZero(T),
}

pub struct NeighborIter<'a> {
    iter: Iter<'a, usize>,
}

impl<'a> Iterator for NeighborIter<'a> {
    type Item = usize;

    #[inline]
    fn next(&mut self) -> Option<usize> {
        let &n = self.iter.next()?;
        if n == !0 {
            self.iter = [].iter();
            None
        } else {
            Some(n)
        }
    }
}

pub trait HasNeighbors<'a, 'b> {
    type NeighborIter: Iterator<Item = usize> + 'a;

    fn get_neighbors(&'b self) -> Self::NeighborIter;
}

/// A node in the zero layer
#[derive(Clone, Debug)]
pub struct NeighborNodes<const N: usize> {
    /// The neighbors of this node.
    pub neighbors: [usize; N],
}

impl<'a, 'b: 'a, const N: usize> HasNeighbors<'a, 'b> for NeighborNodes<N> {
    type NeighborIter = NeighborIter<'a>;

    #[inline]
    fn get_neighbors(&'b self) -> Self::NeighborIter {
        NeighborIter {
            iter: self.neighbors.iter(),
        }
    }
}

/// A node in any other layer other than the zero layer
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize), serde(bound = ""))]
pub struct Node<const N: usize> {
    /// The node in the zero layer this refers to.
    pub zero_node: usize,
    /// The node in the layer below this one that this node corresponds to.
    pub next_node: usize,
    /// The neighbors in the graph of this node.
    pub neighbors: NeighborNodes<N>,
}

impl<'a, 'b: 'a, const N: usize> HasNeighbors<'a, 'b> for Node<N> {
    type NeighborIter = NeighborIter<'a>;

    #[inline]
    fn get_neighbors(&'b self) -> Self::NeighborIter {
        self.neighbors.get_neighbors()
    }
}

/// The inbound nodes that are pointing to this node.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize), serde(bound = ""))]
pub struct InboundNodes<const N: usize> {
    pub neighbors: SmallVec<[usize; N]>,
}

#[cfg(test)]
mod tests {
    use super::{HasNeighbors, NeighborNodes};
    use alloc::vec::Vec;

    #[test]
    fn neighbor_iter_stops_at_sentinel_and_stays_fused() {
        let partial = NeighborNodes {
            neighbors: [3, 7, !0, 99],
        };
        let mut iter = partial.get_neighbors();
        assert_eq!(iter.next(), Some(3));
        assert_eq!(iter.next(), Some(7));
        assert_eq!(iter.next(), None);
        assert_eq!(iter.next(), None);

        let empty = NeighborNodes {
            neighbors: [!0, !0, !0, !0],
        };
        assert!(empty.get_neighbors().collect::<Vec<_>>().is_empty());

        let full = NeighborNodes {
            neighbors: [10, 20, 30, 40],
        };
        assert_eq!(full.get_neighbors().collect::<Vec<_>>(), [10, 20, 30, 40]);
    }
}
