//! Exact Bayesian updates on a fixed, regularized interaction grid.

use serde::{Deserialize, Serialize};

use super::score::{lse, sum};
use super::{Law, ModelError, check, simplex};

const MAX_FEATURES: usize = 16;

/// Training groups disjoint from support design and evaluation.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Training {
    /// Verified group per training observation, numbered from zero.
    pub groups: Vec<usize>,
    /// Optional likelihood of external supervision by group and state.
    pub responses: Option<Vec<Vec<f64>>>,
    /// Prespecified binary interaction predicates by feature and state.
    pub features: Vec<Vec<usize>>,
    /// Joint coefficient grid indexed by scenario then feature.
    pub betas: Vec<Vec<f64>>,
    /// Nonnegative precision of the zero-centered Gaussian regularizer.
    pub penalty: f64,
}

/// Finite posterior conditional on the supplied design and support.
#[derive(Clone, Debug, Serialize)]
pub struct Fit {
    /// Normalized trajectory masses after applying each scenario's tilt.
    pub priors: Vec<Vec<f64>>,
    /// Updated global weights including the shrinkage prior.
    pub weights: Vec<f64>,
    /// Absolute training log mass conditional on each scenario.
    pub log_evidence: Vec<f64>,
    /// Posterior means over the supplied coefficient grid.
    pub mean_beta: Vec<f64>,
}

impl Training {
    fn validate(
        &self,
        n: usize,
        h: usize,
        t: usize,
    ) -> Result<Vec<Vec<usize>>, ModelError> {
        let j = self.features.len();
        if self.groups.len() != n ||
            j > MAX_FEATURES ||
            j >= h ||
            self.betas.len() != t ||
            !(0.0..=1e6).contains(&self.penalty) ||
            self.betas.iter().any(|b| {
                b.len() != j ||
                    b.iter().any(|x| !(-1024.0..=1024.0).contains(x))
            }) ||
            self.features
                .iter()
                .any(|f| f.len() != h || f.iter().any(|&v| v > 1))
        {
            return Err(ModelError::Design);
        }
        check_rank(&self.features, h)?;
        let largest = self
            .groups
            .iter()
            .copied()
            .max()
            .ok_or(ModelError::Design)?;
        if largest >= n {
            return Err(ModelError::Design);
        }
        let mut members = vec![Vec::new(); largest + 1];
        for (i, &g) in self.groups.iter().enumerate() {
            members.get_mut(g).ok_or(ModelError::Design)?.push(i);
        }
        if members.iter().any(Vec::is_empty) {
            return Err(ModelError::Design);
        }
        if let Some(signals) = &self.responses &&
            (signals.len() != members.len() ||
                signals.iter().any(|row| {
                    row.len() != h ||
                        !row.iter().any(|&a| a > 0.) ||
                        row.iter().any(|a| !(0.0..=1.0).contains(a))
                }))
        {
            return Err(ModelError::Design);
        }
        Ok(members)
    }

    fn tilt(
        &self,
        base: &[f64],
        beta: &[f64],
    ) -> Result<Vec<f64>, ModelError> {
        let mut terms = base.to_vec();
        for (f, &b) in self.features.iter().zip(beta) {
            for (term, &active) in terms.iter_mut().zip(f) {
                if active == 1 {
                    *term += b;
                }
            }
        }
        normalized(&terms)
    }
}

// Orthogonalize binary predicates against the intercept and previous
// columns. Near singular designs are conservatively refused.
fn check_rank(features: &[Vec<usize>], h: usize) -> Result<(), ModelError> {
    let mut basis = vec![vec![1. / (h as f64).sqrt(); h]];
    for feature in features {
        let mut col = feature.iter().map(|&x| x as f64).collect::<Vec<_>>();
        for _ in 0..2 {
            for axis in &basis {
                let p = sum(col.iter().zip(axis).map(|(x, y)| x * y));
                for (x, y) in col.iter_mut().zip(axis) {
                    *x -= p * y;
                }
            }
        }
        let norm = sum(col.iter().map(|x| x * x)).sqrt();
        if norm < 1e-10 {
            return Err(ModelError::Design);
        }
        for x in &mut col {
            *x /= norm;
        }
        basis.push(col);
    }
    Ok(())
}

fn normalized(log_mass: &[f64]) -> Result<Vec<f64>, ModelError> {
    let max = log_mass.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut scaled: Vec<_> =
        log_mass.iter().map(|x| (x - max).exp()).collect();
    let z = sum(scaled.iter().copied());
    for x in &mut scaled {
        *x /= z;
    }
    simplex(&scaled)?;
    Ok(scaled)
}

impl Law {
    /// Fit verified groups on the declared finite grid.
    pub fn fit(&self, design: &Training) -> Result<Fit, ModelError> {
        self.fit_checked(design, || true)
    }

    /// Fit with cancellation checks at group boundaries. The training roster
    /// must be disjoint from every future use of the fitted weights.
    pub fn fit_checked(
        &self,
        design: &Training,
        mut live: impl FnMut() -> bool,
    ) -> Result<Fit, ModelError> {
        check(&mut live)?;
        let members =
            design.validate(self.size(), self.states(), self.scenarios())?;
        let mut priors = Vec::with_capacity(self.scenarios());
        let mut log_evidence = Vec::with_capacity(self.scenarios());
        let mut grid = Vec::with_capacity(self.scenarios());
        for (t, (scenario, beta)) in
            self.components.iter().zip(&design.betas).enumerate()
        {
            let prior = design.tilt(&scenario.log_prior, beta)?;
            let mut masses = Vec::with_capacity(members.len());
            let mut terms = vec![0.; self.states()];
            for (g, rows) in members.iter().enumerate() {
                check(&mut live)?;
                for (x, p) in terms.iter_mut().zip(&prior) {
                    *x = p.ln();
                }
                self.accumulate(t, rows, &mut terms)?;
                if let Some(signals) = &design.responses {
                    for (x, a) in terms
                        .iter_mut()
                        .zip(signals.get(g).ok_or(ModelError::Design)?)
                    {
                        *x += a.ln();
                    }
                }
                masses.push(lse(&terms)?);
            }
            let centered =
                super::score::contrast(sum(masses.into_iter()), self.size())?;
            log_evidence.push(centered + self.total_offset());
            let penalty =
                0.5 * design.penalty * sum(beta.iter().map(|x| x * x));
            grid.push(super::score::contrast(
                scenario.log_weight - penalty + centered,
                self.size(),
            )?);
            priors.push(prior);
        }
        let weights = normalized(&grid)?;
        let mut mean_beta = vec![0.; design.features.len()];
        for (beta, w) in design.betas.iter().zip(&weights) {
            for (x, b) in mean_beta.iter_mut().zip(beta) {
                *x += w * b;
            }
        }
        check(&mut live)?;
        Ok(Fit {
            priors,
            weights,
            log_evidence,
            mean_beta,
        })
    }
}

impl super::Projection {
    /// Update transferable hyperparameters on verified groups. A document
    /// effect varying by scenario is local to this roster and cannot be
    /// exported as a population parameter.
    pub fn fit_checked(
        &self,
        design: &Training,
        mut live: impl FnMut() -> bool,
    ) -> Result<Fit, ModelError> {
        check(&mut live)?;
        let n = self.observations.rows.len();
        let h = self.classes.len();
        let t = self.scenarios.len();
        super::validate_shape(&self.classes, n, t)?;
        design.validate(n, h, t)?;
        let documents = &self
            .scenarios
            .first()
            .ok_or(ModelError::Design)?
            .channel_scenario
            .documents;
        if documents.len() > super::MAX_ROWS ||
            self.scenarios
                .iter()
                .any(|r| &r.channel_scenario.documents != documents)
        {
            return Err(ModelError::Design);
        }
        let law = self.compile_checked(&mut live)?;
        law.fit_checked(design, live)
    }
}
