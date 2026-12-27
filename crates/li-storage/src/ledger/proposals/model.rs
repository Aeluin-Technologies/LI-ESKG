//! Private identity hypothesis DTOs. Admission validates these records before
//! persistence, on recovery and before export.

use std::collections::{BTreeMap, BTreeSet};

use li_core::partition::{ModelPin, Selection};
use li_core::scoped::{Generation, Kind, Ref};
use li_core::{ProviderArtifact, ProviderId};
use serde::{Deserialize, Serialize};

use super::{Error, codec};

/// Completion of collective inference, independent of policy acceptance.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum Status {
    /// Complete normalized law on declared support.
    Exact,
    /// Approximation satisfied its stopping condition.
    Converged,
    /// Approximation stopped outside tolerance.
    NonConverged,
    /// The work bound precluded a usable result.
    Truncated,
    /// The solver returned no distribution.
    Abstained,
}

/// Explicit action scoped to one question and effective interval.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum Decision {
    /// Unreviewed proposal, never promoted.
    Hypothesis,
    /// Policy declined to decide.
    Abstain,
    /// A previous decision is now disputed.
    Contest,
    /// Policy selected one supported complete partition by position.
    Accept(usize),
}

/// A canonical joint alternative. Labels are local to this alternative.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Partition {
    /// First new block is zero, further new blocks increment by one.
    pub labels: Vec<usize>,
    /// Normalized conditional on retained support.
    pub probability: f64,
}

/// Original pair evidence and the distinct energy admitted to inference.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PairScore {
    /// Lower observation position.
    pub left: usize,
    /// Higher observation position.
    pub right: usize,
    /// Provider with an artifact in the basis.
    pub provider: ProviderId,
    /// Retrieval strategies that independently admitted this edge.
    /// These are provenance identifiers, never additional numerical votes.
    pub selectors: Vec<ProviderId>,
    /// First admitting blocking rule.
    pub rule: String,
    /// Model match prior before seeing this pair.
    pub prior: f64,
    /// Conditional pair prediction from this provider.
    pub probability: f64,
    /// Log base two posterior odds for this same prediction.
    pub log2_odds: f64,
    /// Natural log compatibility, adjusted for prior and dependencies.
    pub log_potential: f64,
}

/// Auditable evidence and scientific limitations for one revision.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Basis {
    /// Hypotheses, constraints and approximation profile.
    pub assumptions: String,
    /// Authorized target population.
    pub population: String,
    /// Frozen models, comparison schemas and calibration identifiers.
    pub providers: Vec<ProviderArtifact>,
    /// Provider predictions retained before and after transformation.
    pub scores: Vec<PairScore>,
    /// Immutable evidence roots or contributions, excluding identity
    /// feedback.
    #[serde(with = "codec::references")]
    pub evidence: Vec<Ref>,
    /// Full dependencies including selectors, absent reads, training and
    /// calibration snapshots. Each generation binds the complete manifest.
    #[serde(with = "codec::references")]
    pub dependencies: Vec<Ref>,
    /// Scope in which the reported probabilities can be used.
    pub calibration_limits: String,
    /// Discriminating observation or explicit falsification condition.
    pub refutation: String,
    /// Decision rule and version.
    pub policy: String,
}

/// One untrusted input to the LI identity proposal v1 journal.
/// The host authenticates the binding of evidence to the exact definition,
/// population, calibration, statistical model and projection.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Proposal {
    /// Frozen private scope and GOL definition commitment.
    #[serde(with = "codec::generation")]
    pub generation: Generation,
    /// Immutable retry and materialization key.
    #[serde(with = "codec::reference")]
    pub operation: Ref,
    /// Stable identity question shared by all revisions.
    #[serde(with = "codec::reference")]
    pub question: Ref,
    /// Compare-and-set against the latest operation for this question.
    #[serde(with = "codec::optional")]
    pub previous: Option<Ref>,
    /// Inclusive event time in UTC microseconds.
    pub valid_from: i64,
    /// Exclusive event time in UTC microseconds.
    pub valid_until: i64,
    /// Ordered, authorized observations.
    #[serde(with = "codec::references")]
    pub observations: Vec<Ref>,
    /// Unique unordered support edges in increasing endpoint order.
    pub candidates: Vec<(usize, usize)>,
    /// Concurrent mutually exclusive alternatives.
    pub partitions: Vec<Partition>,
    /// Co-reference marginals on the retained law, including non-candidates.
    pub marginals: Vec<(usize, usize, f64)>,
    /// Upper bound on omitted mass before renormalization.
    pub omitted_mass_bound: f64,
    /// Solver diagnostics category.
    pub status: Status,
    /// Independent policy result.
    pub decision: Decision,
    /// Statistical and epistemic lineage.
    pub basis: Basis,
}

fn text(value: &str) -> bool {
    value.len() <= 1024 &&
        !value.trim().is_empty() &&
        !value.chars().any(char::is_control)
}

fn probability(value: f64) -> bool {
    !value.is_sign_negative() && value <= 1.0
}

impl PairScore {
    /// Check the raw model odds, probability and finite transformed energy.
    pub fn consistent(&self) -> bool {
        if !text(&self.rule) ||
            !(0.0 < self.prior && self.prior < 1.0) ||
            !self.log_potential.is_finite() ||
            !self.log2_odds.is_finite() ||
            !probability(self.probability)
        {
            return false;
        }
        let odds = (-self.log2_odds.abs()).exp2();
        let posterior = if self.log2_odds >= 0.0 {
            1.0 / (1.0 + odds)
        } else {
            odds / (1.0 + odds)
        };
        if posterior == 0.0 ||
            posterior == 1.0 ||
            self.probability == 0.0 ||
            self.probability == 1.0
        {
            self.probability == posterior
        } else {
            (posterior - self.probability).abs() <=
                8.0 * f64::EPSILON * posterior
        }
    }
}

impl Basis {
    pub(in crate::ledger) fn valid_with_limit(
        &self,
        tenant: &str,
        candidates: &BTreeSet<(usize, usize)>,
        score_limit: usize,
    ) -> bool {
        if ![
            &self.assumptions,
            &self.population,
            &self.calibration_limits,
            &self.refutation,
            &self.policy,
        ]
        .iter()
        .all(|s| text(s)) ||
            !(1..=256).contains(&self.providers.len()) ||
            !(1..=4096).contains(&self.evidence.len()) ||
            !(1..=4096).contains(&self.dependencies.len()) ||
            self.scores.len() > score_limit
        {
            return false;
        }
        let mut providers = BTreeSet::new();
        let mut predictions = BTreeSet::new();
        self.providers.iter().all(|p| {
            p.provider.0 != 0 &&
                p.model_version != 0 &&
                p.schema.0 != 0 &&
                p.calibration_id != 0 &&
                providers.insert(p.provider)
        }) && self.evidence.iter().all(|r| {
            r.tenant() == tenant &&
                matches!(
                    r.kind(),
                    Kind::Root | Kind::Payload | Kind::Factor
                )
        }) && self.dependencies.iter().all(|r| {
            r.tenant() == tenant &&
                matches!(
                    r.kind(),
                    Kind::Model |
                        Kind::Payload |
                        Kind::Root |
                        Kind::Factor |
                        Kind::Definition |
                        Kind::Generation
                )
        }) && self.scores.iter().all(|s| {
            providers.contains(&s.provider) &&
                !s.selectors.is_empty() &&
                s.selectors.len() <= providers.len() &&
                s.selectors.iter().all(|id| providers.contains(id)) &&
                s.selectors
                    .windows(2)
                    .all(|pair| matches!(pair,[a,b] if a<b)) &&
                candidates.contains(&(s.left, s.right)) &&
                predictions.insert((s.provider, s.left, s.right)) &&
                s.consistent()
        })
    }
}

pub(super) fn projection(
    scope: &Ref,
    generation: &Generation,
    inputs: &[Ref],
) -> bool {
    let mut seen = BTreeSet::new();
    generation.scope() == scope &&
        generation.definition().is_some() &&
        (1..=256).contains(&inputs.len()) &&
        inputs.iter().all(|r| {
            r.kind() == Kind::Observation &&
                r.tenant() == scope.tenant() &&
                seen.insert((r.issuer(), r.key()))
        })
}

impl Proposal {
    /// Return the immutable family and parameters. The original closed
    /// births v1 wire already carries its block weight in round-trip decimal
    /// form. Older unrelated DTOs have no family. Never infer a new default.
    pub fn partition_model(&self) -> Result<Option<ModelPin>, Error> {
        let mut models = self.basis.dependencies.iter().filter(|r| {
            r.kind() == Kind::Model &&
                r.key().starts_with("li/partition-model/")
        });
        let model = models
            .next()
            .map(|r| {
                ModelPin::read(
                    r,
                    self.generation.scope(),
                    self.observations.len(),
                )
                .map_err(|_| Error::Invalid)
            })
            .transpose()?;
        if models.next().is_some() ||
            self.basis
                .assumptions
                .starts_with("Registered partition v1. ") !=
                model.is_some()
        {
            return Err(Error::Invalid);
        }
        if model.is_none() &&
            self.basis.assumptions.starts_with("Closed births, ")
        {
            let (_, tail) = self
                .basis
                .assumptions
                .split_once(", log block weight ")
                .ok_or(Error::Invalid)?;
            let (literal, _) = tail.split_once(", ").ok_or(Error::Invalid)?;
            let value = literal.parse::<f64>().map_err(|_| Error::Invalid)?;
            if literal != value.to_string() {
                return Err(Error::Invalid);
            }
            return ModelPin::new(
                Selection::legacy(value),
                self.observations.len(),
            )
            .map(Some)
            .map_err(|_| Error::Invalid);
        }
        Ok(model)
    }

    /// Bind the model once before publication without changing the existing
    /// v1 serialization layout or rewriting previously sealed revisions.
    pub fn bind_partition_model(
        &mut self,
        model: ModelPin,
    ) -> Result<(), Error> {
        if self.basis.dependencies.iter().any(|r| {
            r.kind() == Kind::Model &&
                r.key().starts_with("li/partition-model/")
        }) || self
            .basis
            .assumptions
            .starts_with("Registered partition v1. ") ||
            model.n != self.observations.len()
        {
            return Err(Error::Invalid);
        }
        let reference = model
            .reference(self.generation.scope())
            .map_err(|_| Error::Invalid)?;
        self.basis
            .assumptions
            .insert_str(0, "Registered partition v1. ");
        self.basis.dependencies.push(reference);
        Ok(())
    }

    pub(super) fn validate(&self, scope: &Ref) -> Result<(), Error> {
        if !projection(scope, &self.generation, &self.observations) ||
            self.operation.kind() != Kind::Operation ||
            self.question.kind() != Kind::Identity ||
            self.valid_from >= self.valid_until ||
            [&self.operation, &self.question].iter().any(|r| {
                r.tenant() != scope.tenant() || r.issuer() != scope.issuer()
            }) ||
            (self.decision == Decision::Contest && self.previous.is_none())
        {
            return Err(Error::Invalid);
        }
        self.partition_model()?;
        let n = self.observations.len();
        let mut pairs = BTreeSet::new();
        if self.candidates.len() > 32768 ||
            !self
                .candidates
                .iter()
                .all(|&(i, j)| i < j && j < n && pairs.insert((i, j))) ||
            !self.basis.valid_with_limit(scope.tenant(), &pairs, 32768) ||
            !probability(self.omitted_mass_bound)
        {
            return Err(Error::Invalid);
        }
        if matches!(self.status, Status::Truncated | Status::Abstained) {
            return if self.partitions.is_empty() &&
                self.marginals.is_empty() &&
                self.omitted_mass_bound == 1.0 &&
                matches!(
                    self.decision,
                    Decision::Abstain | Decision::Contest
                ) {
                Ok(())
            } else {
                Err(Error::Invalid)
            };
        }
        if (self.status == Status::Exact) != (self.omitted_mass_bound == 0.0) {
            return Err(Error::Invalid);
        }
        if let Decision::Accept(index) = self.decision &&
            (self.status != Status::Exact ||
                self.partitions
                    .get(index)
                    .is_none_or(|p| p.probability <= 0.0))
        {
            return Err(Error::Invalid);
        }
        self.validate_joint(n)
    }

    fn validate_joint(&self, n: usize) -> Result<(), Error> {
        let edges = n * (n - 1) / 2;
        if self.partitions.is_empty() ||
            self.partitions.len() > 65536 ||
            self.marginals.len() != edges ||
            self.partitions.len().saturating_mul(edges) > 16_777_216
        {
            return Err(Error::Limit);
        }
        let mut seen = BTreeSet::new();
        let mut mass = 0.0;
        for world in &self.partitions {
            if world.labels.len() != n ||
                !probability(world.probability) ||
                !seen.insert(&world.labels)
            {
                return Err(Error::Invalid);
            }
            let mut next = 0;
            for &label in &world.labels {
                if label > next {
                    return Err(Error::Invalid);
                }
                next += usize::from(label == next);
            }
            mass += world.probability;
        }
        if (mass - 1.0).abs() > 1e-10 {
            return Err(Error::Invalid);
        }
        let mut unique = BTreeMap::new();
        for &(i, j, p) in &self.marginals {
            if i >= j ||
                j >= n ||
                !probability(p) ||
                unique.insert((i, j), p).is_some()
            {
                return Err(Error::Invalid);
            }
            let expected: f64 = self
                .partitions
                .iter()
                .filter(|w| w.labels.get(i) == w.labels.get(j))
                .map(|w| w.probability)
                .sum();
            if (expected - p).abs() > 1e-10 {
                return Err(Error::Invalid);
            }
        }
        Ok(())
    }
}
