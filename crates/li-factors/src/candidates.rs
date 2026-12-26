//! Direct observation-pair retrieval over a single authorized projection.
//!
//! The caller authenticates the complete ordered roster, provider set, fields,
//! policy and dependency pins **before extraction**, and fences publication.
//! Only the candidate graph and retrieval diagnostics leave this stage.
//! Selection never certifies coverage or implies a factor or identity.

#![deny(missing_docs)]

mod indexed;
mod report;
mod signals;

use std::collections::{BTreeMap, BTreeSet};
use std::time::{Duration, Instant};

pub use indexed::IndexedReferences;
use li_core::scoped::{Generation, Kind, Ref};
use li_core::{ProviderArtifact, ProviderId};
pub use report::{Report, Strategy, Support};
pub use signals::{Contribution, Modality, Profile, Signal};

use crate::admission::AdmissionError;

/// Zero-based positions in the sealed observation order. Stored with i < j.
pub type Pair = (usize, usize);

/// Cost limits for one union. Refusal discards all partial results.
#[derive(Clone, Copy)]
pub struct CandidateLimits {
    /// Maximum roster length, also subject to a 16,384-row ceiling.
    pub observations: usize,
    /// Aggregate provider work, including dimensions, tests and offers.
    pub work: usize,
    /// All offers before cross-provider deduplication.
    pub proposals: usize,
}

impl Default for CandidateLimits {
    fn default() -> Self {
        Self {
            observations: 4096,
            work: 16_000_000,
            proposals: 500_000,
        }
    }
}

/// One host-authorized strategy. Use independent provider IDs for distinct
/// strategies even if they read the same modality.
pub struct Channel<'a> {
    /// Binds the input, transformation, provider and authority revisions.
    pub generation: &'a Generation,
    /// Exact occurrence revisions in the input order used by this provider.
    pub observations: &'a [Ref],
    /// Approved schema, provider, model and calibration versions.
    pub artifact: ProviderArtifact,
    /// Authorized features or a scoped provider over the same inputs.
    pub signal: Signal<'a>,
}

/// Retrieval-only port. The host must confine external providers separately,
/// including work, memory and cancellation outside the proposal sink.
pub trait CandidateProvider {
    /// Describe the frozen implementation and selection semantics.
    fn profile(&self) -> Profile;

    /// Charge work before comparing and submit each unordered pair once.
    /// Return an error on unavailable inputs or incomplete generation.
    fn generate(&self, sink: &mut Proposals<'_>)
    -> Result<(), AdmissionError>;
}

/// Provenance retained even for providers returning no pairs.
pub struct Declaration {
    /// Exact artifact approved by the host.
    pub artifact: ProviderArtifact,
    /// Selection profile and interpretation of any companion evidence.
    pub profile: Profile,
}

/// In-process retrieval cost. Excludes extraction, upstream scoring and
/// evaluation. Durations do not participate in evidence or replay keys.
#[derive(Clone, Copy)]
pub struct Cost {
    /// Deterministic work charged to this provider.
    pub work: usize,
    /// Time spent generating and inserting pairs.
    pub elapsed: Duration,
}

type Edges = BTreeMap<Pair, BTreeSet<ProviderId>>;

/// A bounded, sticky-error sink. Calling code cannot restore a rejected batch.
pub struct Proposals<'a> {
    provider: ProviderId,
    limits: &'a mut CandidateLimits,
    count: usize,
    live: &'a dyn Fn() -> bool,
    pairs: &'a mut Edges,
    failure: Option<AdmissionError>,
}

impl Proposals<'_> {
    /// Number of authorized rows.
    pub fn len(&self) -> usize {
        self.count
    }

    /// Whether this provider sees an empty roster.
    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    fn reject(
        &mut self,
        reason: AdmissionError,
    ) -> Result<(), AdmissionError> {
        Err(*self.failure.get_or_insert(reason))
    }

    /// Check cancellation and reserve units before doing work.
    pub fn charge(&mut self, work: usize) -> Result<(), AdmissionError> {
        if let Some(reason) = self.failure {
            return Err(reason);
        }
        if !(self.live)() {
            return self.reject(AdmissionError::Cancelled);
        }
        let Some(remaining) = self.limits.work.checked_sub(work) else {
            return self.reject(AdmissionError::Budget);
        };
        self.limits.work = remaining;
        Ok(())
    }

    /// Charge a raw offer, canonicalize orientation and retain its provider.
    /// Self-links, invalid endpoints and repeats by this strategy fail closed.
    pub fn offer(&mut self, i: usize, j: usize) -> Result<(), AdmissionError> {
        self.charge(1)?;
        if i == j || i.max(j) >= self.count {
            return self.reject(AdmissionError::Provider);
        }
        let Some(remaining) = self.limits.proposals.checked_sub(1) else {
            return self.reject(AdmissionError::Budget);
        };
        self.limits.proposals = remaining;
        let edge = self.pairs.entry((i.min(j), i.max(j))).or_default();
        if !edge.insert(self.provider) {
            return self.reject(AdmissionError::Provider);
        }
        Ok(())
    }
}

/// Canonical direct edges with complete attribution. No transitive closure.
pub struct CandidateGraph {
    generation: Generation,
    observations: Vec<Ref>,
    pairs: Edges,
    providers: BTreeMap<ProviderId, (Declaration, Cost)>,
}

impl CandidateGraph {
    /// Pinned generation including selection dependencies.
    pub fn generation(&self) -> &Generation {
        &self.generation
    }

    /// Ordered endpoints, including observations with zero candidates.
    pub fn observations(&self) -> &[Ref] {
        &self.observations
    }

    /// Each direct edge and all providers admitting it.
    pub fn pairs(&self) -> &BTreeMap<Pair, BTreeSet<ProviderId>> {
        &self.pairs
    }

    /// Inspect every strategy including those that emitted nothing.
    pub fn providers(&self) -> &BTreeMap<ProviderId, (Declaration, Cost)> {
        &self.providers
    }
}

fn validate(
    generation: &Generation,
    observations: &[Ref],
    channels: &[Channel<'_>],
    limits: CandidateLimits,
) -> Result<(), AdmissionError> {
    if observations.len() > limits.observations.min(16_384) ||
        channels.len() > 64
    {
        return Err(AdmissionError::Budget);
    }
    if observations.is_empty() || channels.is_empty() {
        return Err(AdmissionError::Projection);
    }
    let mut keys = BTreeSet::new();
    for row in observations {
        if row.kind() != Kind::Observation ||
            row.tenant() != generation.scope().tenant() ||
            !keys.insert((row.issuer(), row.key()))
        {
            return Err(AdmissionError::Projection);
        }
    }
    let mut ids = BTreeSet::new();
    for channel in channels {
        let artifact = &channel.artifact;
        if channel.generation != generation ||
            channel.observations != observations ||
            artifact.provider.0 == 0 ||
            artifact.schema.0 == 0 ||
            artifact.model_version == 0 ||
            artifact.calibration_id == 0 ||
            !ids.insert(artifact.provider)
        {
            return Err(AdmissionError::Projection);
        }
    }
    Ok(())
}

/// Collect direct candidates without reading labels or inferring identities.
///
/// # Errors
/// A stale generation, malformed provider, bad roster, or exceeded budget
/// aborts the entire union. The caller must enforce live authorization before
/// projection and again at publication. The callback also covers cancellation.
pub fn collect(
    generation: &Generation,
    observations: &[Ref],
    channels: &[Channel<'_>],
    mut limits: CandidateLimits,
    live: impl Fn() -> bool,
) -> Result<CandidateGraph, AdmissionError> {
    if !live() {
        return Err(AdmissionError::Cancelled);
    }
    validate(generation, observations, channels, limits)?;
    let mut pairs = BTreeMap::new();
    let mut providers = BTreeMap::new();
    for channel in channels {
        let start = Instant::now();
        let initial = limits.work;
        let provider = channel.artifact.provider;
        let mut sink = Proposals {
            provider,
            limits: &mut limits,
            count: observations.len(),
            live: &live,
            pairs: &mut pairs,
            failure: None,
        };
        sink.charge(1)?;
        let profile = channel.signal.profile();
        if profile.version == 0 ||
            profile.admission.trim().is_empty() ||
            profile.limitation.trim().is_empty()
        {
            return Err(AdmissionError::Provider);
        }
        sink.charge(0)?;
        channel.signal.generate(&mut sink)?;
        sink.charge(0)?;
        let declaration = Declaration {
            artifact: channel.artifact.clone(),
            profile,
        };
        let cost = Cost {
            work: initial - limits.work,
            elapsed: start.elapsed(),
        };
        providers.insert(provider, (declaration, cost));
    }
    let graph = CandidateGraph {
        generation: generation.clone(),
        observations: observations.to_vec(),
        pairs,
        providers,
    };
    if !live() {
        return Err(AdmissionError::Cancelled);
    }
    Ok(graph)
}
