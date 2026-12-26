//! Prepare private global revisions. Only the separately authorized
//! storage owner may commit or transfer them. No identity write path.
use std::collections::{BTreeMap, BTreeSet};

use li_core::population::PopulationPin;
use li_inference::finite::SolveError;
use li_inference::population::sample;
use li_storage::KvBackend;
use li_storage::ledger::population::{
    Authority, Error, Journal, Manifest, Revision,
};
use li_storage::ledger::proposals::Basis;

/// Outcome of fresh authorization and comparison with immutable history.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Update {
    /// Exact operation retry. No provider callback or new draw.
    Replay,
    /// Same authorized law. Re-evaluate only assignment and deferral metadata.
    Reconcile,
    /// A new global posterior was required.
    Global,
}

/// Provider output computed inside the owner's authenticated extraction.
pub struct Inputs {
    /// Frozen raw scores, sparse energies and dependencies.
    pub basis: Basis,
    /// Occurrences explicitly deferred for identity assignment.
    pub unresolved: Vec<usize>,
    /// Subset of deferred occurrences flagged as potentially spurious.
    pub noise: Vec<usize>,
}

/// Fail closed on stale evidence, missing authority or incomplete inference.
#[derive(Debug, thiserror::Error)]
pub enum Failure {
    /// Journal or admission refusal.
    #[error(transparent)]
    Journal(#[from] Error),
    /// No complete global sample is available.
    #[error(transparent)]
    Solve(#[from] SolveError),
}

fn same_law(a: &Manifest, b: &Manifest) -> bool {
    a.question == b.question &&
        a.generation == b.generation &&
        a.model == b.model &&
        a.background.to_bits() == b.background.to_bits() &&
        a.budget == b.budget &&
        a.observations == b.observations &&
        a.valid_from == b.valid_from &&
        a.valid_until == b.valid_until
}

/// Resolve under the user's closed projection. The owner must bind all
/// extraction inputs to the generation, including negative reads and every
/// provider version. Any changed input requires a new immutable operation.
/// Replay never delegates to potentially newer provider code.
///
/// # Errors
/// Returns no partial sample on failure. The returned draft is private and
/// still requires independent digest approval at commit and replay.
pub fn draft<B: KvBackend, A: Authority>(
    journal: &Journal<B, A>,
    m: Manifest,
    extract: impl FnOnce() -> Result<Inputs, Error>,
    live: impl Fn() -> bool,
) -> Result<(Revision, Update), Failure> {
    if !live() {
        return Err(SolveError::Cancelled.into());
    }
    match journal.operation(&m.operation) {
        Ok((_, old)) => {
            if old.manifest != m ||
                old.manifest.background.to_bits() != m.background.to_bits()
            {
                return Err(Error::Conflict.into());
            }
            journal.with_projection(&m, || ())?;
            return journal.with_evidence(&m, &old.basis, || {
                if !live() {
                    return Err(SolveError::Cancelled.into());
                }
                Ok((old.clone(), Update::Replay))
            })?;
        },
        Err(Error::Stale) => (),
        Err(e) => return Err(e.into()),
    }
    let previous = m
        .previous
        .as_ref()
        .map(|key| journal.operation(key))
        .transpose()?
        .map(|(_, r)| r);
    if previous.is_some_and(|r| r.manifest.question != m.question) {
        return Err(Error::Stale.into());
    }
    let inputs = journal.with_projection(&m, extract)??;
    let n = m.observations.len();
    let pin = PopulationPin::read(&m.model, m.generation.scope(), n)
        .map_err(|_| Error::Invalid)?;
    let (report, route, candidates) = journal.with_evidence(
        &m,
        &inputs.basis,
        || -> Result<_, Failure> {
            if !live() {
                return Err(SolveError::Cancelled.into());
            }
            if let Some(old) = previous &&
                same_law(&m, &old.manifest) &&
                old.basis == inputs.basis &&
                old.basis.scores.iter().zip(&inputs.basis.scores).all(
                    |(a, b)| {
                        a.log_potential.to_bits() == b.log_potential.to_bits()
                    },
                )
            {
                return Ok((
                    old.report.clone(),
                    Update::Reconcile,
                    old.candidates.clone(),
                ));
            }
            let edges = inputs
                .basis
                .scores
                .iter()
                .map(|s| (s.left, s.right, s.log_potential))
                .collect::<Vec<_>>();
            let pairs =
                edges.iter().map(|&(i, j, _)| (i, j)).collect::<Vec<_>>();
            let report = sample(
                pin.selection,
                n,
                m.background,
                &edges,
                &pairs,
                m.budget,
                &live,
            )?;
            Ok((report, Update::Global, pairs))
        },
    )??;
    let result = Revision {
        manifest: m,
        basis: inputs.basis,
        candidates,
        report,
        unresolved: inputs.unresolved,
        noise: inputs.noise,
    };
    result.validate()?;
    if !live() {
        return Err(SolveError::Cancelled.into());
    }
    Ok((result, route))
}

/// Per-world proposals. Block numbers are meaningful only in this draw.
/// Existing identity positions refer to the revision's immutable roster.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Lineage {
    /// Block to all prior identity indices it would merge.
    pub merges: BTreeMap<usize, Vec<usize>>,
    /// Existing identity to the different blocks it would split into.
    pub splits: BTreeMap<usize, Vec<usize>>,
    /// Previously unassigned occurrence to all existing identities sharing
    /// its block.
    pub attachments: BTreeMap<usize, std::sync::Arc<[usize]>>,
    /// New blocks with no existing anchor, including possible duplicate
    /// records.
    pub births: BTreeMap<usize, Vec<usize>>,
}

/// Map one complete draw to historical anchors, keeping competing outcomes
/// separate. Deferred observations remain in the scientific distribution.
/// No stable identity is allocated, deleted or reassigned by this operation.
pub fn lineage(revision: &Revision, draw: usize) -> Result<Lineage, Error> {
    revision.validate()?;
    let labels = revision.report.worlds.get(draw).ok_or(Error::Invalid)?;
    let mut anchors = BTreeMap::<usize, BTreeSet<usize>>::new();
    let mut destinations = BTreeMap::<usize, BTreeSet<usize>>::new();
    let mut pending = Vec::new();
    for (i, (&block, prior)) in
        labels.iter().zip(&revision.manifest.assignment).enumerate()
    {
        if revision.unresolved.binary_search(&i).is_ok() {
            continue;
        }
        if let Some(&id) = prior.as_ref() {
            anchors.entry(block).or_default().insert(id);
            destinations.entry(id).or_default().insert(block);
        } else {
            pending.push((i, block));
        }
    }
    let memberships = anchors
        .iter()
        .map(|(&block, ids)| {
            (
                block,
                std::sync::Arc::<[usize]>::from_iter(ids.iter().copied()),
            )
        })
        .collect::<BTreeMap<_, _>>();
    let mut attachments = BTreeMap::new();
    let mut births = BTreeMap::<usize, Vec<usize>>::new();
    for (i, block) in pending {
        if let Some(ids) = memberships.get(&block) {
            attachments.insert(i, std::sync::Arc::clone(ids));
        } else {
            births.entry(block).or_default().push(i);
        }
    }
    let multiple = |map: BTreeMap<usize, BTreeSet<usize>>| {
        map.into_iter()
            .filter(|(_, v)| v.len() > 1)
            .map(|(k, v)| (k, v.into_iter().collect()))
            .collect()
    };
    Ok(Lineage {
        merges: multiple(anchors),
        splits: multiple(destinations),
        attachments,
        births,
    })
}
