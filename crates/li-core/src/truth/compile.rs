//! Integrate a shared failure once per row and normalize features once
//! per population scenario. The partition solver retains the scenario.
use super::validate::poll;
use super::{
    Atom, Channel, Epoch, Feature, Missing, Projection, Regime, Row,
    Trajectory, Version,
};
use crate::dependence::{Law, ModelError, Scenario};

#[derive(Default)]
struct Sum {
    value: f64,
    residual: f64,
}

impl Sum {
    fn add(&mut self, term: f64) {
        let diff = term - self.residual;
        let next = self.value + diff;
        self.residual = (next - self.value) - diff;
        self.value = next;
    }
}

impl Atom {
    fn matches(self, version: &Version) -> bool {
        version
            .values
            .get(self.field)
            .is_some_and(|xs| xs.binary_search(&self.value).is_ok())
    }
}

impl Feature {
    fn contribution(&self, history: &Trajectory) -> Result<f64, ModelError> {
        let version = history.at(self.at).ok_or(ModelError::Design)?;
        Ok(
            if self.left.matches(version) &&
                self.right.is_none_or(|a| a.matches(version))
            {
                self.log_weight
            } else {
                0.
            },
        )
    }
}

impl Regime {
    fn tilted(
        &self,
        support: &[Trajectory],
        live: &mut impl FnMut() -> bool,
    ) -> Result<Vec<f64>, ModelError> {
        if self.features.is_empty() {
            return Ok(self.prior.clone());
        }
        let mut terms = Vec::with_capacity(support.len());
        let mut peak = f64::NEG_INFINITY;
        for (history, base) in support.iter().zip(&self.prior) {
            poll(live)?;
            let mut weight = Sum::default();
            weight.add(base.ln());
            for feature in &self.features {
                weight.add(feature.contribution(history)?);
            }
            peak = peak.max(weight.value);
            terms.push(weight.value);
        }
        let mut normalizer = Sum::default();
        for term in &mut terms {
            *term = (*term - peak).exp();
            normalizer.add(*term);
        }
        for term in &mut terms {
            *term /= normalizer.value;
            if !term.is_normal() {
                return Err(ModelError::Mass);
            }
        }
        Ok(terms)
    }
}

/// Both opposing tails come from disjoint detection paths. Preserve the
/// smaller tail directly and evaluate the larger log via log1p.
fn log_pair(reported: f64, absent: f64) -> (f64, f64) {
    if reported < absent {
        (reported.ln(), (-reported).ln_1p())
    } else {
        ((-absent).ln_1p(), absent.ln())
    }
}

impl Channel {
    fn field(
        &self,
        domain: usize,
        truth: &[usize],
        report: Option<&[usize]>,
        context: bool,
    ) -> f64 {
        let missing = match self.missing {
            Missing::Mcar { rate } => rate,
            Missing::Mar { rates: [off, on] } => {
                if context {
                    on
                } else {
                    off
                }
            },
            Missing::Mnar {
                rates: [single, multiple],
            } => {
                if truth.len() > 1 {
                    multiple
                } else {
                    single
                }
            },
        };
        let Some(values) = report else {
            return missing.ln();
        };
        let s = self.sensitivity;
        let c = self.specificity;
        let (hit, miss) =
            log_pair(s * (1. - self.omission), (1. - s) + s * self.omission);
        let (introduced, rejected) = log_pair(
            (1. - c) + c * self.introduction,
            c * (1. - self.introduction),
        );
        // Exchangeable option rates permit four counts. In particular
        // every unreported nonmember still contributes a rejection.
        let overlap = truth
            .iter()
            .filter(|x| values.binary_search(x).is_ok())
            .count();
        let omitted = truth.len() - overlap;
        let extra = values.len() - overlap;
        let outside = domain - truth.len() - extra;
        let mut sum = Sum::default();
        sum.add((-missing).ln_1p());
        for (count, log_mass) in [
            (overlap, hit),
            (omitted, miss),
            (extra, introduced),
            (outside, rejected),
        ] {
            sum.add((count as f64) * log_mass);
        }
        sum.value
    }
}

impl Row {
    fn joint(
        &self,
        channels: &[Channel],
        version: &Version,
        domains: &[usize],
    ) -> f64 {
        let mut total = Sum::default();
        for (((channel, &size), truth), report) in channels
            .iter()
            .zip(domains)
            .zip(&version.values)
            .zip(&self.reports)
        {
            total.add(channel.field(
                size,
                truth,
                report.as_deref(),
                self.context,
            ));
        }
        total.value
    }

    fn emission(
        &self,
        epoch: &Epoch,
        version: &Version,
        domains: &[usize],
    ) -> f64 {
        let q = epoch.shock;
        if q == 0. {
            return self.joint(&epoch.clean, version, domains);
        }
        if q == 1. {
            return self.joint(&epoch.degraded, version, domains);
        }
        let a = (-q).ln_1p() + self.joint(&epoch.clean, version, domains);
        let b = q.ln() + self.joint(&epoch.degraded, version, domains);
        a.max(b) + (-(a - b).abs()).exp().ln_1p()
    }
}

impl Projection {
    /// Compile one complete design into the existing finite trajectory law.
    ///
    /// # Errors
    /// Reject malformed support, incompatible clocks and numerical failures.
    pub fn compile(&self) -> Result<Law, ModelError> {
        self.compile_checked(|| true)
    }

    /// Check all design bounds before allocating the log matrix. The
    /// product of rows, histories, regimes and total vocabulary size is
    /// capped at 64 million per branch. No candidate set is consulted.
    ///
    /// # Errors
    /// Return a sanitized error on invalid inputs, numerical refusal or
    /// cancellation. No partially compiled scenario is returned.
    pub fn compile_checked(
        &self,
        mut live: impl FnMut() -> bool,
    ) -> Result<Law, ModelError> {
        self.validate(&mut live)?;
        let mut scenarios = Vec::with_capacity(self.scenarios.len());
        for regime in &self.scenarios {
            let prior = regime.tilted(&self.states, &mut live)?;
            let mut log_mass = Vec::with_capacity(self.rows.len());
            for row in &self.rows {
                let epoch = regime.at(row.source, row.observed_at)?;
                let mut terms = Vec::with_capacity(self.states.len());
                for (i, state) in self.states.iter().enumerate() {
                    if i % 8 == 0 {
                        poll(&mut live)?;
                    }
                    let version =
                        state.at(row.valid_at).ok_or(ModelError::Design)?;
                    terms.push(row.emission(epoch, version, &self.domains));
                }
                log_mass.push(terms);
            }
            scenarios.push(Scenario {
                weight: regime.weight,
                prior,
                log_mass,
            });
        }
        poll(&mut live)?;
        let law = Law::new(self.classes.clone(), scenarios)?;
        poll(&mut live)?;
        Ok(law)
    }
}
