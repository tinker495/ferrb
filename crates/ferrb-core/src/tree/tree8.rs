use std::marker::PhantomData;

use super::PriorityTree;

const FANOUT: usize = 8;

/// Eight children in one cache line, so refreshing a parent touches a single line per level.
#[repr(align(64))]
#[derive(Clone, Copy, Debug)]
struct Node8([f64; FANOUT]);

pub trait Reduce: Send + Sync {
    /// Value of an inactive leaf.
    const IDENTITY: f64;
    fn reduce(children: &[f64; FANOUT]) -> f64;
}

#[derive(Debug)]
pub struct Sum;

impl Reduce for Sum {
    const IDENTITY: f64 = 0.0;

    fn reduce([a, b, c, d, e, f, g, h]: &[f64; FANOUT]) -> f64 {
        ((a + e) + (c + g)) + ((b + f) + (d + h))
    }
}

#[derive(Debug)]
pub struct Min;

impl Reduce for Min {
    const IDENTITY: f64 = f64::INFINITY;

    fn reduce([a, b, c, d, e, f, g, h]: &[f64; FANOUT]) -> f64 {
        // Unlike `f64::min`, a plain comparison compiles to one vector instruction.
        let min = |x: f64, y: f64| if x < y { x } else { y };
        min(min(min(*a, *e), min(*c, *g)), min(min(*b, *f), min(*d, *h)))
    }
}

/// 8-ary tree that always recomputes a parent from its children. Propagating deltas instead
/// would accumulate rounding error over the life of a buffer.
#[derive(Debug)]
pub struct Tree8<R> {
    /// Levels back to back: leaves first, root node last.
    nodes: Vec<Node8>,
    /// First node of each level, leaves first.
    levels: Vec<usize>,
    root: f64,
    capacity: usize,
    /// Scratch of `set_many`: nodes to refresh on the current level.
    touched: Vec<usize>,
    reduce: PhantomData<R>,
}

pub type SumTree8 = Tree8<Sum>;
pub type MinTree8 = Tree8<Min>;

impl<R: Reduce> Tree8<R> {
    pub fn new(capacity: usize) -> Self {
        assert!(capacity > 0, "a tree needs at least one leaf");
        let mut levels = Vec::new();
        let mut total = 0;
        let mut width = capacity;
        loop {
            width = width.div_ceil(FANOUT);
            levels.push(total);
            total += width;
            if width == 1 {
                break;
            }
        }
        Self {
            nodes: vec![Node8([R::IDENTITY; FANOUT]); total],
            levels,
            root: R::IDENTITY,
            capacity,
            touched: Vec::new(),
            reduce: PhantomData,
        }
    }
}

impl<R: Reduce> PriorityTree for Tree8<R> {
    fn capacity(&self) -> usize {
        self.capacity
    }

    fn get(&self, leaf: usize) -> f64 {
        debug_assert!(
            leaf < self.capacity,
            "leaf {leaf} outside 0..{}",
            self.capacity
        );
        self.nodes[leaf / FANOUT].0[leaf % FANOUT]
    }

    fn set(&mut self, leaf: usize, value: f64) {
        debug_assert!(
            leaf < self.capacity,
            "leaf {leaf} outside 0..{}",
            self.capacity
        );
        let mut index = leaf;
        let mut value = value;
        for &level in &self.levels {
            let children = &mut self.nodes[level + index / FANOUT].0;
            children[index % FANOUT] = value;
            value = R::reduce(children);
            index /= FANOUT;
        }
        self.root = value;
    }

    fn set_many(&mut self, writes: &[(u32, f64)]) {
        if writes.is_empty() {
            return;
        }
        self.touched.clear();
        for &(leaf, value) in writes {
            let leaf = leaf as usize;
            debug_assert!(
                leaf < self.capacity,
                "leaf {leaf} outside 0..{}",
                self.capacity
            );
            self.nodes[leaf / FANOUT].0[leaf % FANOUT] = value;
            if self.touched.last() != Some(&(leaf / FANOUT)) {
                self.touched.push(leaf / FANOUT);
            }
        }
        for (depth, &level) in self.levels.iter().enumerate() {
            let Some(&parents) = self.levels.get(depth + 1) else {
                self.root = R::reduce(&self.nodes[level].0);
                return;
            };
            let mut kept = 0;
            for next in 0..self.touched.len() {
                let node = self.touched[next];
                let parent = node / FANOUT;
                self.nodes[parents + parent].0[node % FANOUT] =
                    R::reduce(&self.nodes[level + node].0);
                if kept == 0 || self.touched[kept - 1] != parent {
                    self.touched[kept] = parent;
                    kept += 1;
                }
            }
            self.touched.truncate(kept);
        }
    }

    fn root(&self) -> f64 {
        self.root
    }
}

impl SumTree8 {
    /// Leaf that owns position `query` of the cumulative mass, for `query` in `0.0..root()`.
    /// Never returns an empty leaf, even when rounding pushes `query` past the mass of a node.
    pub fn sample_prefix(&self, query: f64) -> usize {
        debug_assert!(
            self.root > 0.0 && query >= 0.0,
            "query {query} of mass {}",
            self.root
        );
        let mut query = query;
        let mut index = 0;
        for &level in self.levels.iter().rev() {
            // A linear scan beats branch-free searches here: stratified queries arrive in order,
            // so its branches predict well.
            let mut last_nonzero = 0;
            let mut chosen = None;
            for (child, &mass) in self.nodes[level + index].0.iter().enumerate() {
                // `query` never goes negative, so a child it falls inside of has mass.
                if query < mass {
                    chosen = Some(child);
                    break;
                }
                if mass > 0.0 {
                    last_nonzero = child;
                }
                query -= mass;
            }
            let child = chosen.unwrap_or_else(|| {
                // Past the end: an infinite query stays on the last non-empty leaf below.
                query = f64::INFINITY;
                last_nonzero
            });
            index = index * FANOUT + child;
        }
        index
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::StreamRng;

    /// Neumaier summation. Adding a million leaves naively already errs by more than 1e-9.
    fn exact_sum(values: impl Iterator<Item = f64>) -> f64 {
        let (mut sum, mut compensation) = (0.0f64, 0.0f64);
        for value in values {
            let next = sum + value;
            compensation += if sum.abs() >= value.abs() {
                (sum - next) + value
            } else {
                (value - next) + sum
            };
            sum = next;
        }
        sum + compensation
    }

    fn leaves<R: Reduce>(tree: &Tree8<R>) -> impl Iterator<Item = f64> {
        (0..tree.capacity()).map(|leaf| tree.get(leaf))
    }

    #[test]
    fn nodes_are_cache_lines() {
        assert_eq!(size_of::<Node8>(), 64);
        assert_eq!(align_of::<Node8>(), 64);
        let tree = SumTree8::new(1000);
        assert_eq!(tree.nodes.as_ptr() as usize % 64, 0);
    }

    #[test]
    fn a_million_updates_do_not_drift() {
        const CAPACITY: usize = 1_000_000;
        let mut rng = StreamRng::new(5);
        let mut tree = SumTree8::new(CAPACITY);
        for _ in 0..1_000_000 {
            tree.set(rng.below(CAPACITY as u64) as usize, rng.unit());
        }
        let error = (tree.root() - exact_sum(leaves(&tree))).abs();
        println!(
            "drift after 1e6 updates: {error:e} on a total of {}",
            tree.root()
        );
        assert!(error < 1e-9, "drift {error:e}");
    }

    #[test]
    fn no_history_survives_in_the_tree() {
        const CAPACITY: usize = 100_000;
        let mut rng = StreamRng::new(11);
        let (mut sum, mut min) = (SumTree8::new(CAPACITY), MinTree8::new(CAPACITY));
        for step in 0..1_000_000 {
            let leaf = rng.below(CAPACITY as u64) as usize;
            // Nine orders of magnitude and deactivations, where delta propagation would drift.
            let value = rng.unit() * [1e-6, 1.0, 1e3][step % 3];
            let active = step % 7 != 0;
            sum.set(leaf, if active { value } else { 0.0 });
            min.set(leaf, if active { value } else { f64::INFINITY });
        }
        let writes: Vec<_> = leaves(&sum)
            .enumerate()
            .map(|(leaf, value)| (leaf as u32, value))
            .collect();
        let mut rebuilt = SumTree8::new(CAPACITY);
        rebuilt.set_many(&writes);
        assert_eq!(rebuilt.root().to_bits(), sum.root().to_bits());
        assert_eq!(min.root(), leaves(&min).fold(f64::INFINITY, f64::min));
    }

    #[test]
    fn set_many_matches_individual_sets() {
        let mut rng = StreamRng::new(3);
        for capacity in [1, 7, 8, 9, 64, 65, 513, 5000] {
            let (mut one_by_one, mut batched) = (SumTree8::new(capacity), SumTree8::new(capacity));
            for _ in 0..50 {
                // Few distinct leaves, so a batch often writes the same one twice.
                let writes: Vec<_> = (0..rng.below(40))
                    .map(|_| (rng.below(capacity as u64) as u32, rng.unit()))
                    .collect();
                for &(leaf, value) in &writes {
                    one_by_one.set(leaf as usize, value);
                }
                batched.set_many(&writes);
                assert_eq!(one_by_one.root().to_bits(), batched.root().to_bits());
                assert!(leaves(&one_by_one).eq(leaves(&batched)));
            }
        }
    }

    #[test]
    fn empty_leaves_are_never_sampled() {
        let mut rng = StreamRng::new(17);
        for capacity in [1, 8, 100, 4096] {
            let mut tree = SumTree8::new(capacity);
            for leaf in 0..capacity {
                // Values without an exact binary form make prefix subtraction round.
                if leaf == capacity / 2 || rng.below(4) == 0 {
                    tree.set(leaf, 0.1 + rng.unit() * 1e-3);
                }
            }
            let edges = [
                0.0,
                tree.root().next_down(),
                tree.root(),
                tree.root() * (1.0 + 1e-12),
            ];
            let draws: Vec<_> = (0..200_000).map(|_| rng.unit() * tree.root()).collect();
            for query in edges.into_iter().chain(draws) {
                assert!(
                    tree.get(tree.sample_prefix(query)) > 0.0,
                    "empty leaf for {query}"
                );
            }
        }
    }

    #[test]
    fn sampling_follows_the_priorities() {
        let priorities = [0.0, 1.0, 0.0, 2.0, 5.0, 0.0, 0.0, 0.5, 0.0, 1.5];
        let mut tree = SumTree8::new(priorities.len());
        for (leaf, &priority) in priorities.iter().enumerate() {
            tree.set(leaf, priority);
        }
        let mut rng = StreamRng::new(23);
        let mut counts = [0u32; 10];
        const DRAWS: u32 = 200_000;
        for _ in 0..DRAWS {
            counts[tree.sample_prefix(rng.unit() * tree.root())] += 1;
        }
        for (count, priority) in counts.iter().zip(priorities) {
            let frequency = f64::from(*count) / f64::from(DRAWS);
            assert!((frequency - priority / 10.0).abs() < 0.005, "{counts:?}");
        }
    }
}
