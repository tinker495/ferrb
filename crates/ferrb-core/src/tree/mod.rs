//! Reduction trees over per-slot priorities.

mod tree8;

pub use tree8::{MinTree8, SumTree8};

pub trait PriorityTree: Send + Sync {
    fn capacity(&self) -> usize;
    fn get(&self, leaf: usize) -> f64;
    fn set(&mut self, leaf: usize, value: f64);
    /// Applies `writes` in order, so the last write to a leaf wins, and refreshes each ancestor
    /// once per run of neighbouring leaves.
    fn set_many(&mut self, writes: impl IntoIterator<Item = (u32, f64)>);
    /// Reduction over every leaf.
    fn root(&self) -> f64;
}
