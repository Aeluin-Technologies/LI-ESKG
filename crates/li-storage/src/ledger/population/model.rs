//! Canonical, sparse, full-population scientific records.
use std::collections::BTreeSet;

use li_core::population::{Budget, PopulationPin, Report};
use li_core::scoped::{Generation, Kind, Ref};
use serde::{Deserialize, Serialize};

use super::super::proposals::{Basis, codec};
use super::store::MAX_EVENT;
use super::{Error, PROFILE};

/// Closed, authenticated inputs. Existing assignments are historical context
/// only. No assignment is promoted to a constraint on sampled partitions.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Manifest {
    /// Scope, input generation and deployed GOL definition.
    #[serde(with = "codec::generation")]
    pub generation: Generation,
    /// Stable retry key.
    #[serde(with = "codec::reference")]
    pub operation: Ref,
    /// Stable question across all scientific revisions.
    #[serde(with = "codec::reference")]
    pub question: Ref,
    /// Latest transaction for this question, regardless of valid time.
    #[serde(with = "codec::optional")]
    pub previous: Option<Ref>,
    /// Inclusive event time in UTC microseconds.
    pub valid_from: i64,
    /// Exclusive event time in UTC microseconds.
    pub valid_until: i64,
    /// Complete ordered population including isolated occurrences.
    #[serde(with = "codec::references")]
    pub observations: Vec<Ref>,
    /// Immutable host identity pins visible at extraction time.
    #[serde(with = "codec::references")]
    pub existing: Vec<Ref>,
    /// For each occurrence, the previous identity index if known.
    pub assignment: Vec<Option<usize>>,
    /// Exact profile, family, parameters, evolution and population size.
    #[serde(with = "codec::reference")]
    pub model: Ref,
    /// Finite energy assigned to unmeasured pairs.
    pub background: f64,
    /// Versioned sampler settings including seed and resource limits.
    pub budget: Budget,
}

impl Manifest {
    /// Validate structural invariants without conferring rights.
    pub fn validate(&self, scope: &Ref) -> Result<(), Error> {
        let n = self.observations.len();
        let same = |r: &Ref| {
            r.tenant() == scope.tenant() && r.issuer() == scope.issuer()
        };
        if self.generation.scope() != scope ||
            self.generation.definition().is_none() ||
            self.operation.kind() != Kind::Operation ||
            !same(&self.operation) ||
            self.question.kind() != Kind::Identity ||
            !same(&self.question) ||
            self.previous.as_ref().is_some_and(|p| {
                p.kind() != Kind::Operation ||
                    !same(p) ||
                    p.key() == self.operation.key()
            }) ||
            self.valid_from >= self.valid_until ||
            !self.background.is_finite() ||
            self.background.abs() > 256. ||
            !self.budget.valid() ||
            PopulationPin::read(&self.model, scope, n).is_err() ||
            self.assignment.len() != n ||
            self.existing.len() > 4096 ||
            self.assignment
                .iter()
                .flatten()
                .any(|&i| i >= self.existing.len())
        {
            return Err(Error::Invalid);
        }
        for (refs, kind) in [
            (&self.observations, Kind::Observation),
            (&self.existing, Kind::Identity),
        ] {
            let mut seen = BTreeSet::new();
            if refs.iter().any(|r| {
                r.kind() != kind ||
                    r.tenant() != scope.tenant() ||
                    !seen.insert((r.issuer(), r.key()))
            }) {
                return Err(Error::Invalid);
            }
        }
        Ok(())
    }
}

/// One immutable solve. Empirical joint draws preserve multiplicities and
/// order. Conditional marginal estimates correspond to candidates in order.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Revision {
    /// Versioned question inputs and budgets.
    pub manifest: Manifest,
    /// Provenance, raw measurements, absolute log energies and limitations.
    pub basis: Basis,
    /// Strictly ordered unique measured unordered pairs, lower endpoint
    /// first.
    pub candidates: Vec<(usize, usize)>,
    /// Complete global draws, tail estimates and approximation diagnostics.
    pub report: Report,
    /// Ordered, unique deferred occurrence indices still present in draws.
    pub unresolved: Vec<usize>,
    /// Suspected noise. Always deferred for assignment and kept in the
    /// roster.
    pub noise: Vec<usize>,
}

impl Revision {
    /// Verify shape and solver accounting. Approval is separate.
    pub fn validate(&self) -> Result<(), Error> {
        let m = &self.manifest;
        let scope = m.generation.scope();
        m.validate(scope)?;
        let n = m.observations.len();
        if self.candidates.len() > 131072 || self.unresolved.len() > n {
            return Err(Error::Limit);
        }
        if self.candidates.len() != self.basis.scores.len() ||
            self.candidates
                .windows(2)
                .any(|p| !matches!(p,[a,b] if a<b)) ||
            self.candidates.iter().zip(&self.basis.scores).any(
                |(&(a, b), s)| {
                    a >= b ||
                        b >= n ||
                        s.log_potential.abs() > 256. ||
                        (a, b) != (s.left, s.right)
                },
            ) ||
            self.noise.len() > self.unresolved.len() ||
            self.noise.windows(2).any(|p| !matches!(p,[a,b] if a<b)) ||
            self.noise
                .iter()
                .any(|i| self.unresolved.binary_search(i).is_err()) ||
            self.unresolved.iter().any(|&i| i >= n) ||
            self.unresolved
                .windows(2)
                .any(|p| !matches!(p,[a,b] if a<b)) ||
            m.budget.reservation(
                n,
                self.candidates.len(),
                self.candidates.len(),
            ) != Some((self.report.work, self.report.bytes)) ||
            !self.report.valid(n, self.candidates.len(), m.budget) ||
            !self.basis.valid_with_limit(
                scope.tenant(),
                &self.candidates.iter().copied().collect(),
                131072,
            ) ||
            self.basis.dependencies.iter().any(|r| {
                r.kind() == Kind::Model &&
                    (r.key().starts_with("li/partition-model/") ||
                        r.key() == m.model.key())
            })
        {
            return Err(Error::Invalid);
        }
        Ok(())
    }

    pub(super) fn encode(&self) -> Result<Vec<u8>, Error> {
        self.validate()?;
        let size = postcard::experimental::serialized_size(self)
            .map_err(|_| Error::Limit)?;
        if size > MAX_EVENT {
            return Err(Error::Limit);
        }
        let mut buf = vec![0; size];
        let count = postcard::to_slice(self, &mut buf)
            .map_err(|_| Error::Limit)?
            .len();
        buf.truncate(count);
        Ok(buf)
    }

    /// Commitment for independent owner review. Includes the original floating
    /// point bits, every draw, both tails and all lineage and authority pins.
    pub fn digest(&self) -> Result<[u8; 32], Error> {
        Ok(commitment(&self.encode()?))
    }
}
pub(super) fn commitment(bytes: &[u8]) -> [u8; 32] {
    *blake3::Hasher::new()
        .update(PROFILE.as_bytes())
        .update(bytes)
        .finalize()
        .as_bytes()
}
