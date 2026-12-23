//! Splits a batch over the shards.

use std::fmt::Debug;

use crate::rng::StreamRng;
use crate::shard::ShardSummary;

pub trait ShardRouter: Debug + Send + Sync {
    /// Samples each shard contributes to a batch. Only shards with something to sample
    /// contribute; at least one must have something.
    fn allocate_counts(
        &self,
        summaries: &[ShardSummary],
        batch_size: usize,
        rng: &mut StreamRng,
    ) -> Vec<usize>;
}

/// Every ready slot is equally likely.
#[derive(Debug)]
pub struct UniformRouter;

/// Every ready slot is drawn in proportion to its priority.
#[derive(Debug)]
pub struct PrioritizedRouter;

impl ShardRouter for UniformRouter {
    fn allocate_counts(
        &self,
        summaries: &[ShardSummary],
        batch_size: usize,
        rng: &mut StreamRng,
    ) -> Vec<usize> {
        let masses: Vec<_> = summaries.iter().map(|s| s.ready_count as f64).collect();
        systematic_counts(&masses, batch_size, rng)
    }
}

impl ShardRouter for PrioritizedRouter {
    fn allocate_counts(
        &self,
        summaries: &[ShardSummary],
        batch_size: usize,
        rng: &mut StreamRng,
    ) -> Vec<usize> {
        let masses: Vec<_> = summaries.iter().map(|s| s.total_priority).collect();
        systematic_counts(&masses, batch_size, rng)
    }
}

/// Systematic resampling: `batch_size` evenly spaced points with one shared random offset. Each
/// count is its exact share rounded up or down, and equals that share on average.
fn systematic_counts(masses: &[f64], batch_size: usize, rng: &mut StreamRng) -> Vec<usize> {
    let total: f64 = masses.iter().sum();
    let last = masses
        .iter()
        .rposition(|&mass| mass > 0.0)
        .expect("a batch needs a shard with something to sample");
    let offset = rng.unit();
    let (mut cumulative, mut assigned) = (0.0, 0);
    masses
        .iter()
        .enumerate()
        .map(|(shard, &mass)| {
            cumulative += mass;
            let points = if shard < last {
                let share = cumulative / total * batch_size as f64;
                ((share - offset).ceil().max(0.0) as usize).clamp(assigned, batch_size)
            } else {
                // Rounding must neither lose a point nor hand one to an empty shard.
                batch_size
            };
            let count = points - assigned;
            assigned = points;
            count
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_are_exact_shares_on_average() {
        let mut rng = StreamRng::new(2);
        let masses = [0.0, 0.1, 3.0, 0.0, 1.3, 0.6, 0.0];
        let mut totals = [0usize; 7];
        const ROUNDS: usize = 40_000;
        for _ in 0..ROUNDS {
            let counts = systematic_counts(&masses, 7, &mut rng);
            assert_eq!(counts.iter().sum::<usize>(), 7);
            for ((&count, &mass), total) in counts.iter().zip(&masses).zip(&mut totals) {
                let share = mass / 5.0 * 7.0;
                assert!(
                    (share.floor()..=share.ceil()).contains(&(count as f64)),
                    "{counts:?}"
                );
                *total += count;
            }
        }
        for (total, mass) in totals.iter().zip(masses) {
            let average = *total as f64 / ROUNDS as f64;
            assert!((average - mass / 5.0 * 7.0).abs() < 0.01, "{totals:?}");
        }
    }
}
