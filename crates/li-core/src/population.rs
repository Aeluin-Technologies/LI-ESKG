//! Explicit sparse population protocol, independent of dense v1 proposals.
use serde::{Deserialize, Serialize};

use crate::partition::{Evolution, Prior, Selection};
use crate::scoped::{Kind, Ref, ScopeError};

/// Canonical revision for one population and one global prior.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PopulationPin {
    /// Explicit registry selection.
    pub selection: Selection,
    /// Number of authorized occurrences.
    pub n: usize,
    /// Validated prior evolution, never a posterior reuse claim.
    pub evolution: Evolution,
}

impl PopulationPin {
    /// Distinct from the dense joint-enumeration profile.
    pub const KEY: &'static str = "li/partition-model/population-gibbs/v1";

    /// Admit only the four exchangeable adapters with a global kernel.
    pub fn new(selection: Selection, n: usize) -> Result<Self, ScopeError> {
        if !(2..=4096).contains(&n) ||
            !selection.valid() ||
            matches!(selection.prior, Prior::Ordered | Prior::Block { .. })
        {
            return Err(ScopeError);
        }
        Ok(Self {
            selection,
            n,
            evolution: selection.prior.properties().evolution,
        })
    }

    /// Issue one canonical model dependency in the authorized namespace.
    pub fn reference(self, scope: &Ref) -> Result<Ref, ScopeError> {
        if scope.kind() != Kind::Scope ||
            Self::new(self.selection, self.n)? != self
        {
            return Err(ScopeError);
        }
        let wire = serde_json::to_string(&self).map_err(|_| ScopeError)?;
        Ref::new(
            scope.tenant(),
            scope.issuer().clone(),
            Kind::Model,
            Self::KEY,
            &wire,
        )
    }

    /// Refuse an inconsistent family, evolution, size, scope or codec.
    pub fn read(
        value: &Ref,
        scope: &Ref,
        n: usize,
    ) -> Result<Self, ScopeError> {
        let pin: Self =
            serde_json::from_str(value.revision()).map_err(|_| ScopeError)?;
        if pin.n != n || &pin.reference(scope)? != value {
            return Err(ScopeError);
        }
        Ok(pin)
    }
}

/// Frozen execution limits for the population-gibbs/v1 procedure.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Budget {
    /// Number of independently initialized chains.
    pub chains: usize,
    /// Discarded sweeps per chain.
    pub burn: usize,
    /// Retained sweeps per chain.
    pub draws: usize,
    /// Replay seed. No security property.
    pub seed: u64,
    /// Maximum work units for this solve.
    pub work: u64,
    /// Maximum solver payload reservation.
    pub bytes: u64,
}

impl Budget {
    /// Compute one deterministic solver reservation for both planning and
    /// recovery. Edges and requested marginal pairs need not coincide.
    pub fn reservation(
        self,
        n: usize,
        m: usize,
        q: usize,
    ) -> Option<(u64, u64)> {
        if !self.valid() ||
            !(2..=4096).contains(&n) ||
            m > 1_000_000 ||
            q > 1_000_000 ||
            m > n * (n - 1) / 2 ||
            q > n * (n - 1) / 2
        {
            return None;
        }
        let b = self;
        // n and controls have already passed bounded population admission.
        // Charge a full slot scan per site (including empty slots), incidence
        // visits for updates and scores, order, labels and occupancy
        // summaries.
        let (n, m, q) = (n as u64, m as u64, q as u64);
        let draws = b.draws as u64 * b.chains as u64;
        let sweeps = draws + b.burn as u64 * b.chains as u64;
        let work = sweeps * (n * n + 8 * n + 4 * m + 2 * q);
        // Upper envelope of vector payloads including inputs, scratch, and
        // return values on 64-bit targets. Excludes allocator overhead, stack
        // and any host copies, codecs, or downstream processing.
        let bytes = 4096 + 224 * n + 96 * m + 128 * q + (8 * n + 32) * draws;
        if work > b.work || bytes > b.bytes {
            return None;
        }
        Some((work, bytes))
    }

    /// Protocol ceilings, independent of the tighter per-run preflight.
    pub fn valid(self) -> bool {
        (2..=8).contains(&self.chains) &&
            (1..=4096).contains(&self.burn) &&
            (2..=1024).contains(&self.draws) &&
            (1..=100_000_000_000).contains(&self.work) &&
            (1..=536_870_912).contains(&self.bytes)
    }
}

/// Bounded empirical distribution. Completion never certifies convergence.
/// The protocol has no exact or approved decision variant.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Report {
    /// Equal-weight canonical worlds in chain-major sweep order. Keep
    /// repeats.
    pub worlds: Vec<Vec<usize>>,
    /// Target log weights up to a shared constant, not empirical frequencies.
    pub log_weights: Vec<f64>,
    /// Conditional co-membership estimates in explicit query order.
    pub probabilities: Vec<f64>,
    /// Separately integrated non-membership estimates in the same order.
    pub complements: Vec<f64>,
    /// Largest observed chain disagreement across requested pairs only.
    pub max_gap: f64,
    /// Preflight work units.
    pub work: u64,
    /// Reserved solver bytes, excluding consumer serialization.
    pub bytes: u64,
}

impl Report {
    /// Check the entire shape before persistence. Provenance and numerical
    /// truth require independent authorization of the exact result.
    pub fn valid(&self, n: usize, queries: usize, budget: Budget) -> bool {
        budget.valid() &&
            (2..=4096).contains(&n) &&
            queries <= 1_000_000 &&
            queries <= n * (n - 1) / 2 &&
            (1..=budget.work).contains(&self.work) &&
            (1..=budget.bytes).contains(&self.bytes) &&
            self.worlds.len() == budget.chains * budget.draws &&
            self.log_weights.len() == self.worlds.len() &&
            self.log_weights.iter().all(|x| x.is_finite()) &&
            (0.0..=1.0).contains(&self.max_gap) &&
            (queries != 0 || self.max_gap == 0.) &&
            self.probabilities.len() == queries &&
            self.complements.len() == queries &&
            self.probabilities.iter().zip(&self.complements).all(
                |(&p, &q)| {
                    p.is_normal() &&
                        q.is_normal() &&
                        (0.0..=1.0).contains(&p) &&
                        (0.0..=1.0).contains(&q) &&
                        (p + q - 1.).abs() <= 1e-12
                },
            ) &&
            self.worlds.iter().all(|row| {
                let mut k = 0;
                row.len() == n &&
                    row.iter().all(|&x| {
                        if x > k {
                            return false;
                        }
                        k += usize::from(x == k);
                        true
                    })
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::partition::{ModelPin, Profile};
    use crate::scoped::Issuer;

    #[test]
    fn scoped_sparse_contract_never_widens_dense_profile()
    -> Result<(), ScopeError> {
        let scope = Ref::new(
            "tenant",
            Issuer::new("a", "b", "c", "d")?,
            Kind::Scope,
            "s",
            "1",
        )?;
        let selection = Selection {
            profile: Profile::StandardEntityResolution,
            prior: Prior::Kolchin {
                rate_ppm: u32::MAX,
                success_ppm: 999_999,
            },
        };
        let pin = PopulationPin::new(selection, 4096)?;
        let value = pin.reference(&scope)?;
        assert_eq!(PopulationPin::read(&value, &scope, 4096)?, pin);
        assert!(PopulationPin::read(&value, &scope, 4095).is_err());
        assert!(ModelPin::new(selection, 4096).is_err());
        assert!(PopulationPin::new(selection, 4097).is_err());
        assert!(PopulationPin::new(Selection::legacy(0.), 504).is_err());
        Ok(())
    }
}
