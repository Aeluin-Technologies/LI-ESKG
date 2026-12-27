//! Block and whole-world sums sharing a row-wise centering convention.
use std::collections::BTreeMap;

use super::{Law, ModelError};

pub(super) fn sum(values: impl Iterator<Item = f64>) -> f64 {
    let mut total = 0.;
    let mut carry = 0.;
    for x in values {
        let y = x - carry;
        let next = total + y;
        carry = (next - total) - y;
        total = next;
    }
    total
}

pub(super) fn lse(values: &[f64]) -> Result<f64, ModelError> {
    let max = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if !max.is_finite() {
        return Err(ModelError::Mass);
    }
    let result = max + sum(values.iter().map(|x| (x - max).exp())).ln();
    result.is_finite().then_some(result).ok_or(ModelError::Mass)
}

// Do not let a large residual common offset swamp a scenario log weight or
// a small prior contrast. The small-roster envelope also applies to fitting.
// At larger scale cap at 2^17 (binary64 spacing at most 2^-35).
pub(super) fn contrast(value: f64, n: usize) -> Result<f64, ModelError> {
    let bound = if n <= 8 { 8192. } else { 131072. };
    (value.abs() <= bound)
        .then_some(value)
        .ok_or(ModelError::Mass)
}

impl Law {
    /// Integrated absolute log mass of a single, possibly empty entity.
    pub fn block(
        &self,
        t: usize,
        members: &[usize],
    ) -> Result<f64, ModelError> {
        let centered = self.centered_block(t, members)?;
        Ok(centered + sum(members.iter().filter_map(|&i| self.offset(i))))
    }

    /// Block log mass with the shared row offsets removed.
    pub fn centered_block(
        &self,
        t: usize,
        members: &[usize],
    ) -> Result<f64, ModelError> {
        let prior = self.log_prior(t).ok_or(ModelError::Design)?;
        if members.len() > self.size() {
            return Err(ModelError::Design);
        }
        if members.is_empty() {
            return Ok(0.);
        }
        let mut seen = vec![false; self.size()];
        for &i in members {
            let used = seen.get_mut(i).ok_or(ModelError::Design)?;
            if *used {
                return Err(ModelError::Design);
            }
            *used = true;
        }
        let mut terms = prior.to_vec();
        self.accumulate(t, members, &mut terms)?;
        lse(&terms)
    }

    /// Normalized trajectory log probabilities conditional on one
    /// scenario and a nonempty block of distinct observations.
    ///
    /// # Errors
    /// Invalid membership, an unknown scenario or failed normalization.
    pub fn trajectory_logs(
        &self,
        t: usize,
        members: &[usize],
    ) -> Result<Vec<f64>, ModelError> {
        if members.is_empty() {
            return Err(ModelError::Design);
        }
        let normalizer = self.centered_block(t, members)?;
        let mut terms = self.log_prior(t).ok_or(ModelError::Design)?.to_vec();
        self.accumulate(t, members, &mut terms)?;
        for term in &mut terms {
            *term -= normalizer
        }
        Ok(terms)
    }

    pub(super) fn accumulate(
        &self,
        t: usize,
        members: &[usize],
        terms: &mut [f64],
    ) -> Result<(), ModelError> {
        let mut compensation = [0.; super::MAX_STATES];
        for &i in members {
            let row = self.row(t, i).ok_or(ModelError::Design)?;
            let offset = self.offset(i).ok_or(ModelError::Design)?;
            for ((x, total), carry) in
                row.iter().zip(terms.iter_mut()).zip(&mut compensation)
            {
                let y = (*x - offset) - *carry;
                let next = *total + y;
                *carry = (next - *total) - y;
                *total = next;
            }
        }
        Ok(())
    }

    /// Absolute log mass at fixed scenario, before its prior weight.
    pub fn world(
        &self,
        t: usize,
        labels: &[usize],
    ) -> Result<f64, ModelError> {
        Ok(self.centered_world(t, labels)? + self.total_offset())
    }

    /// Fixed-scenario log mass without the common offset or partition prior.
    pub fn centered_world(
        &self,
        t: usize,
        labels: &[usize],
    ) -> Result<f64, ModelError> {
        if labels.len() != self.size() {
            return Err(ModelError::Design);
        }
        let prior = self.log_prior(t).ok_or(ModelError::Design)?;
        let mut groups = BTreeMap::<usize, Vec<usize>>::new();
        for (i, &label) in labels.iter().enumerate() {
            groups.entry(label).or_default().push(i);
        }
        let mut terms = prior.to_vec();
        let mut masses = Vec::with_capacity(groups.len());
        for rows in groups.values() {
            terms.copy_from_slice(prior);
            self.accumulate(t, rows, &mut terms)?;
            masses.push(lse(&terms)?);
        }
        contrast(sum(masses.into_iter()), self.size())
    }

    /// Absolute log mass with one shared scenario per entire roster.
    pub fn integrated(&self, labels: &[usize]) -> Result<f64, ModelError> {
        Ok(self.centered_integrated(labels)? + self.total_offset())
    }

    /// Integrate scenarios before restoring the common log offset.
    pub fn centered_integrated(
        &self,
        labels: &[usize],
    ) -> Result<f64, ModelError> {
        let mut terms = Vec::with_capacity(self.scenarios());
        for (t, s) in self.components.iter().enumerate() {
            terms.push(s.log_weight + self.centered_world(t, labels)?);
        }
        lse(&terms)
    }
}
