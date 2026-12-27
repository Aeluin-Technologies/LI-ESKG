//! Evaluation over the same eligible unordered-pair universe for every panel.

use super::{
    BTreeMap, BTreeSet, CandidateGraph, Cost, Declaration, Pair, ProviderId,
};
use crate::admission::AdmissionError;

/// Counts for one retrieval strategy or their deduplicated union.
pub struct Support {
    /// Unordered pairs available before blocking.
    possible: usize,
    /// Direct pairs selected for downstream comparison.
    candidates: usize,
    /// Known positive pairs in the supplied eligible universe.
    positives: usize,
    /// Direct positive pairs retrieved.
    hits: usize,
    /// Number of distinct neighbors in sealed row order.
    degree: Vec<usize>,
}

impl Support {
    fn new(rows: usize, positives: usize) -> Self {
        Self {
            possible: rows * (rows - 1) / 2,
            candidates: 0,
            positives,
            hits: 0,
            degree: vec![0; rows],
        }
    }

    fn record(
        &mut self,
        (i, j): Pair,
        hit: bool,
    ) -> Result<(), AdmissionError> {
        self.candidates += 1;
        self.hits += usize::from(hit);
        for endpoint in [i, j] {
            *self
                .degree
                .get_mut(endpoint)
                .ok_or(AdmissionError::Projection)? += 1;
        }
        Ok(())
    }

    /// Eligible pair count before selection.
    pub fn possible(&self) -> usize {
        self.possible
    }

    /// Distinct selected direct pairs.
    pub fn candidates(&self) -> usize {
        self.candidates
    }

    /// Known positive pairs selected directly.
    pub fn hits(&self) -> usize {
        self.hits
    }

    /// Known positive pairs before selection.
    pub fn positives(&self) -> usize {
        self.positives
    }

    /// Distinct direct neighbors per observation, including zeros.
    pub fn degree(&self) -> &[usize] {
        &self.degree
    }

    /// Number of known positives lost before inference.
    pub fn false_negatives(&self) -> usize {
        self.positives - self.hits
    }

    /// Positive coverage. Undefined without labeled positives.
    pub fn recall(&self) -> Option<f64> {
        if self.positives == 0 {
            None
        } else {
            Some(self.hits as f64 / self.positives as f64)
        }
    }

    /// Fraction of possible pairs omitted. Undefined for a singleton.
    pub fn reduction(&self) -> Option<f64> {
        (self.possible != 0).then(|| {
            (self.possible - self.candidates) as f64 / self.possible as f64
        })
    }
}

/// Per-provider evaluation including leave-one-out contributions.
pub struct Strategy<'a> {
    /// Artifact, model, calibration and selection semantics.
    pub declaration: &'a Declaration,
    /// Retrieval work and latency, including overlap.
    pub cost: Cost,
    /// Standalone support.
    pub support: Support,
    /// Direct pairs lost if this strategy alone is removed.
    pub unique_candidates: usize,
    /// Labeled positives lost if this strategy alone is removed.
    pub unique_positives: usize,
}

/// Paired diagnostics on a single population.
pub struct Report<'a> {
    /// Deduplicated direct support.
    pub union: Support,
    /// Each strategy measured on exactly the same observations and labels.
    pub strategies: BTreeMap<ProviderId, Strategy<'a>>,
}

impl CandidateGraph {
    /// Evaluate only after generation. The evaluator authenticates the full
    /// eligible population and label alignment to this graph. Unknown pairs
    /// must not be used as labeled negatives in downstream scoring.
    ///
    /// # Errors
    /// Rejects reversed, out-of-range or self-pair labels.
    pub fn evaluate(
        &self,
        truth: &BTreeSet<Pair>,
    ) -> Result<Report<'_>, AdmissionError> {
        let n = self.observations.len();
        if truth.iter().any(|&(i, j)| i >= j || j >= n) {
            return Err(AdmissionError::Projection);
        }
        let mut union = Support::new(n, truth.len());
        let mut strategies = BTreeMap::new();
        for (&id, (declaration, cost)) in &self.providers {
            strategies.insert(
                id,
                Strategy {
                    declaration,
                    cost: *cost,
                    support: Support::new(n, truth.len()),
                    unique_candidates: 0,
                    unique_positives: 0,
                },
            );
        }
        for (&pair, providers) in &self.pairs {
            let hit = truth.contains(&pair);
            union.record(pair, hit)?;
            for id in providers {
                let strategy =
                    strategies.get_mut(id).ok_or(AdmissionError::Provider)?;
                strategy.support.record(pair, hit)?;
                if providers.len() == 1 {
                    strategy.unique_candidates += 1;
                    strategy.unique_positives += usize::from(hit);
                }
            }
        }
        Ok(Report { union, strategies })
    }
}
