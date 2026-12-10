//! Predict implementation.

use std::collections::HashMap;

use ndarray::{ArrayView, Dimension};
use rustc_hash::FxBuildHasher;
use smallvec::SmallVec;

use crate::{Error, OneOrTwoDimensions, Pelt};

/// Implementation of predict with state.
pub struct PredictImpl {
    /// Pelt data.
    pelt: Pelt,
    /// List of indices we can accept
    admissible: Vec<usize>,
    /// All subproblems.
    subproblems: Vec<Partition>,
}

impl PredictImpl {
    /// Setup the structures.
    pub(crate) fn new(pelt: Pelt) -> Self {
        // List of indices we can accept
        let admissible = Vec::with_capacity(pelt.jump);

        // Pre-allocate it outside of the loop
        let subproblems = Vec::with_capacity(pelt.jump);

        Self {
            pelt,
            admissible,
            subproblems,
        }
    }

    /// Run the calculation loop.
    pub(crate) fn predict<D>(
        &mut self,
        signal: &ArrayView<f64, D>,
        penalty: f64,
    ) -> Result<Vec<usize>, Error>
    where
        D: OneOrTwoDimensions + Dimension,
        D::PrecalculationOutput: Sync,
    {
        // Length as the rows
        let len = D::len_or_nrows(signal);

        // `partitions[t]` stores the optimal partition of `signal[0..t]`
        // Pre-allocate at least the number of partitions, it will still grow somewhat
        let mut partitions =
            HashMap::with_capacity_and_hasher(signal.len() / self.pelt.jump, FxBuildHasher);
        partitions.insert(0, Partition::default());

        // Precalculate the cost function
        let cost = D::precalculate(self.pelt.segment_cost_function, signal);

        // Find the initial changepoint indices
        for breakpoint in self.proposed_indices(len) {
            // Add points from 0 to the current breakpoint as admissible
            let new_admission_point = (breakpoint.saturating_sub(self.pelt.minimum_segment_length)
                / self.pelt.jump)
                * self.pelt.jump;
            self.admissible.push(new_admission_point);

            // Reset subproblems
            self.subproblems.clear();

            // Split admissible into sub problems based on a heuristic
            // The heuristic determines whether the overhead of starting the threads is worth it
            #[cfg(feature = "rayon")]
            if self
                .pelt
                .segment_cost_function
                .should_use_threading(self.admissible.len())
            {
                // Use all available threads
                self.par_split_into_subproblems(&partitions, &cost, breakpoint, signal, penalty)?;
            } else {
                // Keep using a single thread
                self.split_into_subproblems(&partitions, &cost, breakpoint, signal, penalty)?;
            }

            // Split admissible into sub problems
            #[cfg(not(feature = "rayon"))]
            self.split_into_subproblems(&partitions, &cost, breakpoint, signal, penalty)?;

            // Find the optimal partition with the lowest loss
            let min_subproblem = self
                .subproblems
                .iter()
                .min_by(|left, right| {
                    left.loss_and_penalty_sum()
                        .total_cmp(&right.loss_and_penalty_sum())
                })
                .ok_or(Error::NotEnoughPoints)?;

            // Assign optimal partition to the map
            partitions.insert(breakpoint, min_subproblem.clone());

            // Threshold loss to filter each partition
            let loss_current_part = min_subproblem.loss_and_penalty_sum().algebraic_add(penalty);

            // We apply a zip to the subproblems manually
            self.admissible.resize(self.subproblems.len(), 0);

            // Filter the admissible array
            let mut index = 0;
            self.admissible.retain(|_admissible| {
                // Drain and zip the subproblems
                let subproblem = &self.subproblems[index];
                index += 1;

                subproblem.loss_and_penalty_sum() < loss_current_part
            });
        }

        // Get the best partition
        let best_part = partitions.remove(&len).ok_or(Error::NoSegmentsFound)?;

        // Extract the indices
        let mut indices = best_part.ranges;

        // Sort indices
        indices.sort_unstable();

        Ok(indices.to_vec())
    }

    /// Calculate the proposed changepoint indices.
    #[inline]
    fn proposed_indices(&self, signal_len: usize) -> impl Iterator<Item = usize> + use<> {
        // Skip the minimum length to the next jump
        let start = self
            .pelt
            .minimum_segment_length
            // If it's zero nothing will be skipped
            .saturating_sub(1)
            // Also skip to the next jump position
            .next_multiple_of(self.pelt.jump)
            // Should never be allowed to be lower than the minimum segment length
            .max(self.pelt.minimum_segment_length);

        (start..signal_len)
            // Take a index every "jump" items
            .step_by(self.pelt.jump)
            // Add the last item
            .chain(std::iter::once(signal_len))
    }

    /// Split admissible into sub problems based on the breakpoint.
    #[inline]
    fn split_into_subproblems<D>(
        &mut self,
        partitions: &HashMap<usize, Partition, FxBuildHasher>,
        cost: &D::PrecalculationOutput,
        breakpoint: usize,
        signal: &ArrayView<f64, D>,
        penalty: f64,
    ) -> Result<(), Error>
    where
        D: OneOrTwoDimensions + Dimension,
    {
        // We store the result but calculate everything even if it fails, so we can use extend
        let mut result = Ok(());

        let iter = self.admissible.iter().filter_map(|admissible_start| {
            // Ignore cases where there's no partitions yet
            // This can happen if minimum segment length is bigger than jump
            let Some(partition) = partitions.get(admissible_start) else {
                std::hint::cold_path();

                return None;
            };

            // Handle invalid case for too short segments
            if breakpoint.saturating_sub(*admissible_start) < self.pelt.minimum_segment_length {
                std::hint::cold_path();

                // Store the error
                result = Err(Error::NotEnoughPoints);

                // We have to return something
                return None;
            }

            // Calculate loss function for the admissible range
            let loss = D::loss(cost, signal, *admissible_start..breakpoint);

            // Update with the right partition
            let mut new_partition = partition.clone();
            new_partition.push(breakpoint, loss, penalty);

            Some(new_partition)
        });
        self.subproblems.extend(iter);

        result
    }

    /// Split admissible into sub problems based on the breakpoint, spread across threads.
    #[cfg(feature = "rayon")]
    #[inline]
    fn par_split_into_subproblems<D>(
        &mut self,
        partitions: &HashMap<usize, Partition, FxBuildHasher>,
        cost: &D::PrecalculationOutput,
        breakpoint: usize,
        signal: &ArrayView<f64, D>,
        penalty: f64,
    ) -> Result<(), Error>
    where
        D: OneOrTwoDimensions + Dimension,
        D::PrecalculationOutput: Sync,
    {
        use rayon::iter::{
            IntoParallelRefIterator as _, ParallelExtend as _, ParallelIterator as _,
        };
        use std::sync::atomic::{AtomicU8, Ordering};

        // We store the result but calculate everything even if it fails, so we can use extend
        // The error, zero if there is none and otherwise the error as a number
        // Works because all enum variants are unit
        let error = AtomicU8::new(0);

        let iter = self.admissible.par_iter().filter_map(|admissible_start| {
            // Ignore cases where there's no partitions yet
            // This can happen if minimum segment length is bigger than jump
            let Some(partition) = partitions.get(admissible_start) else {
                std::hint::cold_path();

                return None;
            };

            // Handle invalid case for too short segments
            if breakpoint.saturating_sub(*admissible_start) < self.pelt.minimum_segment_length {
                std::hint::cold_path();

                // Store the error
                error.store(Error::NotEnoughPoints.into_error_u8(), Ordering::Relaxed);

                return None;
            }

            // Calculate loss function for the admissible range
            let loss = D::loss(cost, signal, *admissible_start..breakpoint);

            // Update with the right partition
            let mut new_partition = partition.clone();
            new_partition.push(breakpoint, loss, penalty);

            Some(new_partition)
        });
        self.subproblems.par_extend(iter);

        // Handle the error case
        Error::try_from_u8(error.into_inner())
    }
}

/// A single partition.
#[derive(Clone)]
struct Partition {
    /// End of ranges it applies to.
    ranges: SmallVec<usize, 8>,
    /// Sum of all loss and penalty values.
    loss_and_penalty_sum: f64,
}

impl Partition {
    /// Push a new value.
    #[inline]
    pub fn push(&mut self, range: usize, loss: f64, penalty: f64) {
        self.ranges.push(range);

        self.loss_and_penalty_sum = self
            .loss_and_penalty_sum
            .algebraic_add(loss)
            .algebraic_add(penalty);
    }

    /// Get the sum of the loss and penalty.
    #[inline]
    pub const fn loss_and_penalty_sum(&self) -> f64 {
        self.loss_and_penalty_sum
    }
}

impl Default for Partition {
    #[inline]
    fn default() -> Self {
        Self {
            ranges: SmallVec::new(),
            loss_and_penalty_sum: 0.0,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZero;

    use super::*;

    /// Ensure the proposed indices algorithm is correct.
    #[test]
    fn proposed_indices() {
        assert_eq!(
            PredictImpl::new(
                Pelt::new()
                    .with_jump(NonZero::new(5).expect("Invalid number"))
                    .with_minimum_segment_length(NonZero::new(2).expect("Invalid number"))
            )
            .proposed_indices(20)
            .collect::<Vec<_>>(),
            vec![5, 10, 15, 20]
        );

        assert_eq!(
            PredictImpl::new(
                Pelt::new()
                    .with_jump(NonZero::new(5).expect("Invalid number"))
                    .with_minimum_segment_length(NonZero::new(8).expect("Invalid number"))
            )
            .proposed_indices(20)
            .collect::<Vec<_>>(),
            vec![10, 15, 20]
        );

        assert_eq!(
            PredictImpl::new(
                Pelt::new()
                    .with_jump(NonZero::new(5).expect("Invalid number"))
                    .with_minimum_segment_length(NonZero::new(8).expect("Invalid number"))
            )
            .proposed_indices(20)
            .collect::<Vec<_>>(),
            vec![10, 15, 20]
        );

        // Value should start from minimum segment length
        assert_eq!(
            PredictImpl::new(
                Pelt::new()
                    .with_jump(NonZero::new(1).expect("Invalid number"))
                    .with_minimum_segment_length(NonZero::new(2).expect("Invalid number"))
            )
            .proposed_indices(10)
            .collect::<Vec<_>>(),
            (2..=10).collect::<Vec<_>>()
        );
    }
}
