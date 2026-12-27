//! Independent admission of all dimensions before matrix construction.
use std::collections::BTreeSet;

use super::{Atom, Channel, Epoch, Missing, Projection, Regime};
use crate::dependence::ModelError;

fn admit(ok: bool) -> Result<(), ModelError> {
    ok.then_some(()).ok_or(ModelError::Design)
}

pub(super) fn poll(live: &mut impl FnMut() -> bool) -> Result<(), ModelError> {
    live().then_some(()).ok_or(ModelError::Cancelled)
}

fn set(values: &[usize], size: usize) -> bool {
    values.len() <= size &&
        values.is_sorted_by(|a, b| a < b) &&
        values.last().is_none_or(|x| *x < size)
}

fn probability(p: f64) -> bool {
    (1e-12..=1. - 1e-12).contains(&p)
}

fn simplex(values: impl Iterator<Item = f64>) -> Result<(), ModelError> {
    let mut total = 0.;
    for value in values {
        if !(value > 0. && value <= 1.) {
            return Err(ModelError::Mass);
        }
        total += value;
    }
    if (total - 1.).abs() > 1e-12 {
        return Err(ModelError::Mass);
    }
    Ok(())
}

impl Channel {
    fn valid(&self) -> bool {
        let mask = match &self.missing {
            Missing::Mcar { rate } => probability(*rate),
            Missing::Mar { rates } | Missing::Mnar { rates } => {
                rates.iter().copied().all(probability)
            },
        };
        mask && [
            self.sensitivity,
            self.specificity,
            self.omission,
            self.introduction,
        ]
        .into_iter()
        .all(probability)
    }
}

impl Epoch {
    fn valid(&self, count: usize, cut: i64) -> bool {
        self.since <= cut &&
            (0.0..=1.).contains(&self.shock) &&
            self.clean.len() == count &&
            self.degraded.len() == count &&
            self.clean.iter().chain(&self.degraded).all(Channel::valid)
    }
}

impl Atom {
    fn valid(self, domains: &[usize]) -> bool {
        domains.get(self.field).is_some_and(|&n| self.value < n)
    }
}

impl Regime {
    pub(super) fn at(
        &self,
        source: usize,
        observed_at: i64,
    ) -> Result<&Epoch, ModelError> {
        let epochs = self.sources.get(source).ok_or(ModelError::Design)?;
        let end = epochs.partition_point(|e| e.since <= observed_at);
        epochs
            .get(end.checked_sub(1).ok_or(ModelError::Design)?)
            .ok_or(ModelError::Design)
    }
}

impl Projection {
    fn bounds(&self) -> Result<usize, ModelError> {
        let n = self.rows.len();
        let h = self.states.len();
        let t = self.scenarios.len();
        admit(
            (1..=4096).contains(&n) &&
                (1..=64).contains(&h) &&
                (1..=4).contains(&t) &&
                (1..=16).contains(&self.domains.len()) &&
                self.domains.iter().all(|n| (1..=64).contains(n)),
        )?;
        // Reserve even absent reports and zero-shock profiles. Dimensions
        // are independently bounded before the product is formed.
        let width = self.domains.iter().sum::<usize>();
        let cells = n
            .checked_mul(h)
            .and_then(|x| x.checked_mul(t))
            .ok_or(ModelError::Design)?;
        admit(
            cells
                .checked_mul(width)
                .is_some_and(|work| work <= 64_000_000),
        )?;
        admit(self.classes.len() == h)?;
        let largest = self
            .classes
            .iter()
            .max()
            .copied()
            .ok_or(ModelError::Design)?;
        admit(
            largest < h && (0..=largest).all(|c| self.classes.contains(&c)),
        )?;
        let sources = self
            .scenarios
            .first()
            .ok_or(ModelError::Design)?
            .sources
            .len();
        admit((1..=16).contains(&sources))?;
        simplex(self.scenarios.iter().map(|s| s.weight))?;
        Ok(sources)
    }

    fn validate_regime(
        &self,
        regime: &Regime,
        sources: usize,
        live: &mut impl FnMut() -> bool,
    ) -> Result<(), ModelError> {
        admit(
            regime.features.len() <= 256 &&
                regime.sources.len() == sources &&
                regime.prior.len() == self.states.len(),
        )?;
        simplex(regime.prior.iter().copied())?;
        for source in &regime.sources {
            poll(live)?;
            admit(
                (1..=64).contains(&source.len()) &&
                    source.is_sorted_by(|a, b| a.since < b.since) &&
                    source.iter().all(|epoch| {
                        epoch.valid(self.domains.len(), self.known_at)
                    }),
            )?;
        }
        for f in &regime.features {
            admit(
                f.at <= self.known_at &&
                    f.log_weight.abs() <= 32. &&
                    f.left.valid(&self.domains) &&
                    f.right.is_none_or(|atom| {
                        atom.field != f.left.field && atom.valid(&self.domains)
                    }),
            )?;
        }
        Ok(())
    }

    pub(super) fn validate(
        &self,
        live: &mut impl FnMut() -> bool,
    ) -> Result<(), ModelError> {
        poll(live)?;
        let sources = self.bounds()?;
        let mut start = self.known_at;
        for regime in &self.scenarios {
            self.validate_regime(regime, sources, live)?;
            for feature in &regime.features {
                start = start.min(feature.at);
            }
        }
        for row in &self.rows {
            poll(live)?;
            admit(
                row.valid_at <= row.observed_at &&
                    row.observed_at <= row.recorded_at &&
                    row.recorded_at <= self.known_at &&
                    row.reports.len() == self.domains.len() &&
                    row.reports.iter().zip(&self.domains).all(
                        |(report, &n)| {
                            report.as_ref().is_none_or(|xs| set(xs, n))
                        },
                    ),
            )?;
            start = start.min(row.valid_at);
            for regime in &self.scenarios {
                regime.at(row.source, row.observed_at)?;
            }
        }
        let mut histories = BTreeSet::new();
        for state in &self.states {
            poll(live)?;
            admit(
                (1..=64).contains(&state.versions.len()) &&
                    state
                        .versions
                        .first()
                        .is_some_and(|v| v.since <= start) &&
                    state.versions.is_sorted_by(|a, b| a.since < b.since),
            )?;
            for version in &state.versions {
                admit(
                    version.since <= self.known_at &&
                        version.values.len() == self.domains.len() &&
                        version
                            .values
                            .iter()
                            .zip(&self.domains)
                            .all(|(xs, &n)| !xs.is_empty() && set(xs, n)),
                )?;
            }
            admit(histories.insert(state))?;
        }
        Ok(())
    }
}
