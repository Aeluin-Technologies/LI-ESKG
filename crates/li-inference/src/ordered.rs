//! An order-dependent partition law for dense, small observation panels.
//!
//! Each observation chooses exactly one earlier occurrence or starts a
//! block. Choices are conditionally independent given the *whole* frozen
//! matrix. This is a different modeling assumption from the constrained
//! energy in [crate::partitions]. It allows exact pair queries without
//! enumerating Bell(n) partitions. It cannot impose hard exclusions.
//! The caller owns authorization, data order, calibration, dependency
//! tracking and any decision. There is no materialization operation.

#![deny(missing_docs, unsafe_code)]

use crate::finite::SolveError;

/// A normalized categorical distribution per occurrence. Each final entry
/// denotes an innovation. No raw fields or external entity keys are stored.
pub struct Law {
    rows: Vec<Vec<f64>>,
}

impl Law {
    /// Set row j to the positive odds of each predecessor 0..j relative
    /// to starting a new block. Include an explicit residual weight for
    /// each unobserved comparison. The first row is empty.
    ///
    /// # Errors
    /// Rejects dimensions outside 1..=512, unaligned rows and weights
    /// outside 1e-10..=1e5. The range keeps innovation mass representable.
    pub fn new(mut rows: Vec<Vec<f64>>) -> Result<Self, SolveError> {
        if !(1..=512).contains(&rows.len()) {
            return Err(SolveError::Budget);
        }
        for (i, row) in rows.iter_mut().enumerate() {
            if row.len() != i || row.iter().any(|w| !(1e-10..=1e5).contains(w))
            {
                return Err(SolveError::Invalid);
            }
            row.push(1.0);
            let sum = row.iter().sum::<f64>();
            for value in row {
                *value /= sum;
            }
        }
        Ok(Self { rows })
    }

    /// Reuse is limited to the exact normalized prefix in the same authorized
    /// order. The caller must separately authenticate occurrence identities.
    pub fn preserves_prefix(&self, previous: &Self) -> bool {
        self.rows.len() > previous.rows.len() &&
            self.rows.starts_with(&previous.rows)
    }

    pub(crate) fn roster_len(&self) -> usize {
        self.rows.len()
    }

    pub(crate) fn conditional(
        &self,
        prefix: &[usize],
        blocks: usize,
        label: usize,
    ) -> Result<f64, SolveError> {
        let row = self.rows.get(prefix.len()).ok_or(SolveError::Invalid)?;
        let (&start, previous) =
            row.split_last().ok_or(SolveError::Invalid)?;
        let probability = if label == blocks {
            start
        } else {
            previous
                .iter()
                .zip(prefix)
                .filter_map(|(p, &l)| (l == label).then_some(*p))
                .sum()
        };
        Ok(probability.ln())
    }

    /// Natural log probability of exactly one canonical partition. For
    /// each repeated label sum all eligible parent choices in that block
    /// before taking the log. A block's first occurrence must innovate.
    ///
    /// # Errors
    /// Rejects length mismatches and noncanonical restricted growth labels.
    pub fn log_mass(&self, labels: &[usize]) -> Result<f64, SolveError> {
        if labels.len() != self.rows.len() {
            return Err(SolveError::Invalid);
        }
        let mut blocks = 0;
        let mut log_mass = 0.0;
        for (i, &label) in labels.iter().enumerate() {
            if label > blocks {
                return Err(SolveError::Invalid);
            }
            log_mass += self.conditional(
                labels.get(..i).ok_or(SolveError::Invalid)?,
                blocks,
                label,
            )?;
            blocks += usize::from(label == blocks);
        }
        Ok(log_mass)
    }

    /// One deterministic example by sequential conditional mode. Ties
    /// favor the earlier block. This need not maximize complete joint mass.
    ///
    /// # Errors
    /// An inconsistent internal block assignment fails closed.
    pub fn greedy(&self) -> Result<Vec<usize>, SolveError> {
        let mut labels: Vec<usize> = Vec::with_capacity(self.rows.len());
        let mut weights = Vec::<f64>::new();
        for row in &self.rows {
            let (&start, previous) =
                row.split_last().ok_or(SolveError::Invalid)?;
            weights.fill(0.0);
            for (p, &label) in previous.iter().zip(&labels) {
                *weights.get_mut(label).ok_or(SolveError::Invalid)? += p;
            }
            let mut selected = weights.len();
            let mut best = start;
            for (k, &p) in weights.iter().enumerate().rev() {
                if p >= best {
                    selected = k;
                    best = p;
                }
            }
            if selected == weights.len() {
                weights.push(0.0);
            }
            labels.push(selected);
        }
        Ok(labels)
    }

    /// Every (i, j, P[i and j share a block]) with i < j, sorted by
    /// j then i. Conditioning on j's choice reduces a pair query to the
    /// previous square. The diagonal is one. Cost is cubic in the panel
    /// length with quadratic scratch. Never return a partial result.
    ///
    /// # Errors
    /// Rejects stale authority and any nonrepresentable probability.
    pub fn marginals(
        &self,
        live: impl Fn() -> bool,
    ) -> Result<Vec<(usize, usize, f64)>, SolveError> {
        let n = self.rows.len();
        let mut result = Vec::with_capacity(n * (n - 1) / 2);
        let mut matrix: Vec<Vec<f64>> = Vec::with_capacity(n);
        for (j, row) in self.rows.iter().enumerate() {
            if !live() {
                return Err(SolveError::Cancelled);
            }
            let mut column = Vec::with_capacity(n);
            for (i, values) in matrix.iter_mut().enumerate() {
                let p = row
                    .iter()
                    .zip(values.iter())
                    .map(|(w, q)| w * q)
                    .sum::<f64>();
                if !(0.0 < p && p < 1.0) {
                    return Err(SolveError::Numeric);
                }
                values.push(p);
                column.push(p);
                result.push((i, j, p));
            }
            column.push(1.0);
            matrix.push(column);
        }
        if !live() {
            return Err(SolveError::Cancelled);
        }
        Ok(result)
    }
}
