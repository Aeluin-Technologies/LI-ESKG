//! Joint structured resolution for a closed, host-authorized cohort.
//!
//! The single energy declaration binds every input, including retrieval-only
//! strategies and losing candidates. Its model pin commits the full Splink
//! configuration, TF population, training ancestry and constraint set.
//! Cross-channel independence is never inferred from separate provider IDs.

use std::collections::{BTreeMap, BTreeSet};

use li_core::ProviderId;
use li_core::partition::{ModelPin, Selection};
use li_core::scoped::{Kind, Ref};
use li_factors::admission::{AdmissionError, Gate, Projection, Term};
use li_factors::candidates::{CandidateLimits, Channel, Signal, collect};
use li_inference::finite::SolveError;
use li_inference::partitions::{self, Problem, Search};
use li_inference::registry::{self, Registered};
use li_storage::ledger::proposals::{
    self, Authority, Basis, Decision, PairScore, Partition, Proposal,
    ProposalJournal, Status,
};
use li_storage::{CommitResult, KvBackend};

/// Refusals are intentionally independent of private row identifiers.
#[derive(Debug, thiserror::Error)]
pub enum Failure {
    /// An input, model, ancestry or retrieval strategy was unavailable.
    #[error(transparent)]
    Admission(#[from] AdmissionError),
    /// The solver could not establish a supported distribution.
    #[error(transparent)]
    Solve(#[from] SolveError),
    /// The live grant or the durable operation failed.
    #[error(transparent)]
    Journal(#[from] proposals::Error),
}

/// An authenticated request. Scope and bundle are resolved independently
/// by the authority. Never construct these from raw caller-supplied grants.
pub struct Question {
    /// Closed birth-only axes, one joint energy and all authorized providers.
    pub projection: Projection,
    /// Host-attested complete predecessor lists, checked before extraction.
    pub parents: BTreeMap<Ref, Vec<Ref>>,
    /// Stable question for bitemporal lookup.
    pub question: Ref,
    /// Stable operation key for exactly this request.
    pub operation: Ref,
    /// Required previous operation on correction.
    pub previous: Option<Ref>,
    /// Half-open UTC microsecond interval.
    pub valid: (i64, i64),
    /// Authorized target population.
    pub population: String,
    /// Discriminating observation or explicit falsification condition.
    pub refutation: String,
    /// Scoped hard constraints, temporal patterns and block prior.
    /// Pair energies must be empty before scoring.
    pub constraints: Problem,
    /// Work and approximation policy.
    pub search: Search,
    /// Independent review, never derived from one pair score.
    pub policy: Policy,
}

/// A reviewed assignment must name the complete partition in roster order.
/// The authority authenticates both the review and the specific generation.
pub enum Policy {
    /// Preserve uncertainty for later review.
    Propose,
    /// Accept this complete assignment only on exact support.
    Reviewed(Vec<usize>),
    /// Invalidate a previous action and retain the evidence for review.
    Contest,
}

/// One unthresholded Splink prediction, ordered by observation position.
#[derive(PartialEq)]
pub struct Link {
    /// First endpoint.
    pub left: usize,
    /// Second endpoint.
    pub right: usize,
    /// First admitting blocking rule.
    pub rule: String,
    /// Conditional pair estimate.
    pub probability: f64,
    /// Base two log posterior odds, including the model's match prior.
    pub log2_odds: f64,
}

/// Complete predictions for one frozen roster and frequency population.
pub struct Batch<'a> {
    /// Provider authorized for the joint declaration.
    pub provider: ProviderId,
    /// Model probability for a random pair before comparison.
    pub prior: f64,
    /// Realized normalized projection commitment, including missing rows.
    pub projection_digest: [u8; 32],
    /// Digest of additional projected measurements when present.
    pub features_digest: Option<[u8; 32]>,
    /// Unique unordered predictions, including negative evidence.
    pub links: Vec<Link>,
    /// Other authorized retrieval strategies with explicit provenance.
    pub additional: Vec<Channel<'a>>,
}

/// Opt-in factor key for fixed weighting over all authorized roster pairs.
/// The host must also pin [ROSTER_MODEL] and authenticate its parameters.
pub const ROSTER_FACTOR: &str = "roster-llr/v2";
/// Model namespace reserved for [ROSTER_FACTOR]. Mixed pins are invalid.
pub const ROSTER_MODEL: &str = "splink-5/jw88-postcode/roster-llr/v2";

enum Pool {
    Shared,
    Roster(usize),
}

impl Question {
    fn validate(&self, rows: &[Ref]) -> Result<Pool, AdmissionError> {
        let p = &self.projection;
        let scope = p.generation.scope();
        let scoped = |r: &Ref, kind| {
            r.tenant() == scope.tenant() &&
                r.issuer() == scope.issuer() &&
                r.kind() == kind
        };
        if !scoped(&self.operation, Kind::Operation) ||
            !scoped(&self.question, Kind::Identity) ||
            self.previous.as_ref().is_some_and(|r| {
                !scoped(r, Kind::Operation) || r == &self.operation
            }) ||
            self.valid.0 >= self.valid.1 ||
            self.constraints.size != rows.len() ||
            !self.constraints.pairs.is_empty() ||
            p.declarations.len() != 1 ||
            !p.relations.is_empty() ||
            p.providers.len() > 64 ||
            self.parents.len() > 4096 ||
            p.origins.len() > 4096 ||
            p.observations.iter().any(|o| {
                !o.birth ||
                    o.noise ||
                    !o.aliases.is_empty() ||
                    o.gate != Gate::Complete
            })
        {
            return Err(AdmissionError::Projection);
        }
        let (factor, declaration) = p
            .declarations
            .first_key_value()
            .ok_or(AdmissionError::Projection)?;
        if declaration.term != Term::Energy ||
            declaration.axes != rows ||
            declaration.roots.iter().collect::<BTreeSet<_>>() !=
                p.origins.values().collect::<BTreeSet<_>>()
        {
            return Err(AdmissionError::Lineage);
        }
        p.validate_ancestry(&self.parents, 100_000)?;
        match (factor.key(), declaration.model.key()) {
            (ROSTER_FACTOR, ROSTER_MODEL) => {
                let n = rows.len();
                Ok(Pool::Roster(n * n.saturating_sub(1) / 2))
            },
            (ROSTER_FACTOR, _) | (_, ROSTER_MODEL) => {
                Err(AdmissionError::Projection)
            },
            _ => Ok(Pool::Shared),
        }
    }
}

fn transform(
    batch: &Batch<'_>,
    pairs: usize,
) -> Result<Vec<PairScore>, AdmissionError> {
    if batch.projection_digest == [0; 32] ||
        batch.links.len() > 32640 ||
        !(0.0 < batch.prior && batch.prior < 1.0)
    {
        return Err(AdmissionError::Provider);
    }
    let prior = batch.prior.ln() - (-batch.prior).ln_1p();
    let count =
        u32::try_from(pairs.max(1)).map_err(|_| AdmissionError::Budget)?;
    // A single log opinion pool over all rows sharing the model and TF
    // population. Normalization is over worlds, never over the edges.
    batch
        .links
        .iter()
        .map(|link| {
            let score = PairScore {
                left: link.left,
                right: link.right,
                provider: batch.provider,
                selectors: vec![],
                rule: link.rule.clone(),
                prior: batch.prior,
                probability: link.probability,
                log2_odds: link.log2_odds,
                log_potential: (link.log2_odds * std::f64::consts::LN_2 -
                    prior) /
                    f64::from(count),
            };
            if link.left >= link.right || !score.consistent() {
                return Err(AdmissionError::Provider);
            }
            Ok(score)
        })
        .collect()
}

fn select(
    policy: &Policy,
    status: Status,
    partitions: &[Partition],
) -> Result<Decision, AdmissionError> {
    if matches!(policy, Policy::Contest) {
        return Ok(Decision::Contest);
    }
    if matches!(
        status,
        Status::NonConverged | Status::Truncated | Status::Abstained
    ) {
        return Ok(Decision::Abstain);
    }
    match policy {
        Policy::Reviewed(labels) if status == Status::Exact => partitions
            .iter()
            .position(|p| &p.labels == labels)
            .map(Decision::Accept)
            .ok_or(AdmissionError::Projection),
        Policy::Reviewed(_) => Ok(Decision::Abstain),
        _ => Ok(Decision::Hypothesis),
    }
}

fn measurement(
    scope: &Ref,
    key: &str,
    digest: [u8; 32],
) -> Result<Ref, AdmissionError> {
    let revision =
        digest
            .iter()
            .try_fold(String::with_capacity(64), |mut s, b| {
                use std::fmt::Write;
                write!(&mut s, "{b:02x}")
                    .map_err(|_| AdmissionError::Projection)?;
                Ok::<_, AdmissionError>(s)
            })?;
    Ref::new(
        scope.tenant(),
        scope.issuer().clone(),
        Kind::Payload,
        key,
        &revision,
    )
    .map_err(|_| AdmissionError::Projection)
}

struct Execution {
    pool: Pool,
    prior: Option<Registered>,
    pin: Option<ModelPin>,
}

fn stage(
    mut q: Question,
    rows: Vec<Ref>,
    mut batch: Batch<'_>,
    execution: Execution,
    complete: impl FnOnce(&[(usize, usize)]) -> Result<Vec<Link>, AdmissionError>,
    live: &impl Fn() -> bool,
) -> Result<Proposal, Failure> {
    let p = &q.projection;
    let (factor, declaration) = p
        .declarations
        .first_key_value()
        .ok_or(AdmissionError::Projection)?;
    if batch.features_digest.is_some() == batch.additional.is_empty() ||
        batch.features_digest == Some([0; 32]) ||
        batch.provider != declaration.provider ||
        batch.additional.len() + 1 != p.providers.len() ||
        batch.additional.iter().any(|ch| {
            p.providers.get(&ch.artifact.provider) != Some(&ch.artifact)
        })
    {
        return Err(AdmissionError::Provider.into());
    }
    if batch.links.len() > 32640 {
        return Err(AdmissionError::Budget.into());
    }
    let edges = batch
        .links
        .iter()
        .map(|s| (s.left, s.right))
        .collect::<Vec<_>>();
    let mut channels = Vec::with_capacity(p.providers.len());
    channels.push(Channel {
        generation: &p.generation,
        observations: &rows,
        artifact: p
            .providers
            .get(&batch.provider)
            .ok_or(AdmissionError::Provider)?
            .clone(),
        signal: Signal::Structured(&edges),
    });
    channels.extend(std::mem::take(&mut batch.additional));
    let graph = collect(
        &p.generation,
        &rows,
        &channels,
        CandidateLimits::default(),
        live,
    )?;
    let candidates: Vec<_> = graph.pairs().keys().copied().collect();
    if candidates.len() != batch.links.len() {
        let all = complete(&candidates)?;
        let previous = batch
            .links
            .iter()
            .map(|s| ((s.left, s.right), s))
            .collect::<BTreeMap<_, _>>();
        if all.len() != candidates.len() ||
            all.iter().zip(&candidates).any(|(s, pair)| {
                (s.left, s.right) != *pair ||
                    previous.get(pair).is_some_and(|old| *old != s)
            })
        {
            return Err(AdmissionError::Provider.into());
        }
        batch.links = all;
    }
    let (pool_name, pairs) = match execution.pool {
        Pool::Shared => ("shared", batch.links.len()),
        Pool::Roster(count) => (ROSTER_FACTOR, count),
    };
    let mut scores = transform(&batch, pairs)?;
    for score in &mut scores {
        let selectors = graph
            .pairs()
            .get(&(score.left, score.right))
            .ok_or(AdmissionError::Provider)?;
        score.selectors = selectors.iter().copied().collect();
    }
    q.constraints.pairs = scores
        .iter()
        .map(|s| (s.left, s.right, s.log_potential))
        .collect();
    let law = match &execution.prior {
        Some(prior) => registry::infer(&q.constraints, prior, q.search, live)?,
        None => partitions::solve(&q.constraints, q.search, live)?,
    };
    let status = match law.status {
        partitions::Status::Exact => Status::Exact,
        partitions::Status::ApproximateConverged => Status::Converged,
        partitions::Status::ApproximateUnconverged => Status::NonConverged,
        partitions::Status::Truncated => Status::Truncated,
        partitions::Status::Abstained => Status::Abstained,
    };
    let partitions: Vec<_> = law
        .partitions
        .into_iter()
        .map(|p| Partition {
            labels: p.labels,
            probability: p.probability,
        })
        .collect();
    let decision = select(&q.policy, status, &partitions)?;
    let policy = match q.policy {
        Policy::Propose => "proposal/v1",
        Policy::Reviewed(_) => "reviewed-exact/v1",
        Policy::Contest => "contest/v1",
    };
    let projection = measurement(
        p.generation.scope(),
        "structured-projection/sha256",
        batch.projection_digest,
    )?;
    let mut dependencies = vec![
        projection,
        p.generation.bundle().clone(),
        declaration.model.clone(),
        factor.clone(),
    ];
    if let Some(digest) = batch.features_digest {
        dependencies.push(measurement(
            p.generation.scope(),
            "features/blake3",
            digest,
        )?);
    }
    dependencies.extend(
        q.parents
            .into_keys()
            .filter(|r| r.kind() == li_core::scoped::Kind::Payload),
    );
    let assumptions = format!(
        "Closed births, {pool_name} pool 1/max(1,{pairs}), log block weight {}, {} required, {} excluded, {} patterns, {:?}. Full constraints bound by model.",
        q.constraints.log_block_weight,
        q.constraints.must_link.len(),
        q.constraints.cannot_link.len(),
        q.constraints.patterns.len(),
        q.search
    );
    let basis = Basis {
        assumptions,
        population: q.population,
        providers: p.providers.values().cloned().collect(),
        scores,
        evidence: p.origins.keys().cloned().collect(),
        dependencies,
        calibration_limits: concat!(
            "Scoped composite energy with shared observations and frequencies. ",
            "Missing pairs are neutral. Approximation conditions on retained support."
        ).into(),
        refutation: q.refutation,
        policy: policy.into(),
    };
    let mut proposal = Proposal {
        generation: q.projection.generation,
        operation: q.operation,
        question: q.question,
        previous: q.previous,
        valid_from: q.valid.0,
        valid_until: q.valid.1,
        observations: rows,
        candidates,
        partitions,
        marginals: law.marginals,
        omitted_mass_bound: law.omitted_mass_bound,
        status,
        decision,
        basis,
    };
    if let Some(model) = execution.pin {
        proposal.bind_partition_model(model)?;
    }
    Ok(proposal)
}

/// Authorize before extraction, admit all strategies, infer jointly and
/// commit a private revision under freshly checked publication authority.
/// Use the journal's fenced export and reconciliation APIs separately.
///
/// # Errors
/// A refused request never returns a staged result. Reopen after an unknown
/// storage outcome. Retrying an identical operation cannot append it twice.
pub fn resolve<'a, B: KvBackend, A: Authority>(
    journal: &mut ProposalJournal<B, A>,
    q: Question,
    extract: impl FnOnce() -> Result<Batch<'a>, AdmissionError>,
    live: impl Fn() -> bool,
) -> Result<CommitResult, Failure> {
    resolve_union(
        journal,
        q,
        extract,
        |_| Err(AdmissionError::Unsupported),
        live,
    )
}

/// As [resolve], with an explicit rescoring port for edges discovered by
/// other strategies. The second pass must return the entire ordered union
/// and preserve every first-pass score. No partial scoring is admissible.
/// Only the paired [ROSTER_FACTOR] and [ROSTER_MODEL] pins opt into fixed
/// weights. Historical declarations retain their realized-edge divisor.
///
/// # Errors
/// Returns the same refusals as [resolve], plus incomplete union errors.
pub fn resolve_union<'a, B: KvBackend, A: Authority>(
    journal: &mut ProposalJournal<B, A>,
    q: Question,
    extract: impl FnOnce() -> Result<Batch<'a>, AdmissionError>,
    complete: impl FnOnce(&[(usize, usize)]) -> Result<Vec<Link>, AdmissionError>,
    live: impl Fn() -> bool,
) -> Result<CommitResult, Failure> {
    execute(journal, q, None, extract, complete, live)
}

/// Resolve using one explicitly authorized partition prior. Evidence
/// generation and review are identical to the compatibility route.
/// Changing family or hyperparameters requires a new operation and review.
/// No experimental prior can be selected by omission.
pub fn resolve_profiled<'a, B: KvBackend, A: Authority>(
    journal: &mut ProposalJournal<B, A>,
    q: Question,
    model: Selection,
    extract: impl FnOnce() -> Result<Batch<'a>, AdmissionError>,
    complete: impl FnOnce(&[(usize, usize)]) -> Result<Vec<Link>, AdmissionError>,
    live: impl Fn() -> bool,
) -> Result<CommitResult, Failure> {
    execute(journal, q, Some(model), extract, complete, live)
}

fn execute<'a, B: KvBackend, A: Authority>(
    journal: &mut ProposalJournal<B, A>,
    q: Question,
    model: Option<Selection>,
    extract: impl FnOnce() -> Result<Batch<'a>, AdmissionError>,
    complete: impl FnOnce(&[(usize, usize)]) -> Result<Vec<Link>, AdmissionError>,
    live: impl Fn() -> bool,
) -> Result<CommitResult, Failure> {
    if !live() || q.projection.observations.len() > 256 {
        return Err(AdmissionError::Projection.into());
    }
    let rows = q
        .projection
        .observations
        .iter()
        .map(|o| o.observation.clone())
        .collect::<Vec<_>>();
    let generation = q.projection.generation.clone();
    let pool = q.validate(&rows)?;
    if model.is_some() && q.constraints.log_block_weight != 0.0 {
        return Err(AdmissionError::Projection.into());
    }
    let prior = model.map(|s| Registered::new(s, rows.len())).transpose()?;
    let selection = model
        .unwrap_or_else(|| Selection::legacy(q.constraints.log_block_weight));
    let expected = ModelPin::new(selection, rows.len())
        .map_err(|_| AdmissionError::Projection)?;
    match journal.operation(&q.operation) {
        Ok((_, stored)) => match stored.partition_model()? {
            Some(original) if original == expected => (),
            _ => return Err(proposals::Error::Conflict.into()),
        },
        Err(proposals::Error::Stale) => (),
        Err(e) => return Err(e.into()),
    };
    // The v1 exchange already records the precise block weight. Preserve
    // both its signed bytes and its historical approval on retry.
    let execution = Execution {
        pool,
        prior,
        pin: model.map(|_| expected),
    };
    let proposal = journal.with_projection(&generation, &rows, || {
        if !live() {
            return Err(Failure::Admission(AdmissionError::Cancelled));
        }
        stage(q, rows.clone(), extract()?, execution, complete, &live)
    })??;
    if !live() {
        return Err(AdmissionError::Cancelled.into());
    }
    Ok(journal.commit(proposal)?)
}
