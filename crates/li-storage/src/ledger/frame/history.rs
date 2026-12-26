//! Private resolution indexes rebuilt from the verified prefix.
use hashbrown::{HashMap, HashSet};
use li_core::scoped::{Kind, Ref};
use li_core::{CommitVersion, Probability};

use super::{
    Accepted, AdmissionError, CommitResult, FrameError, LocalHead,
    LocalJournal,
};

pub(super) const MAX_INFLUENCES: usize = 4096;
const MAX_POSTINGS: usize = 1 << 20;

/// An independently authorized administrative supersession.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Correction {
    /// Earlier current operation under the same approved generation.
    pub predecessor: Ref,
    /// Fresh administrative review evidence, never a new inference input.
    pub basis: Ref,
}

/// Ordered co-reference marginals against the first sealed member.
#[derive(Clone, Debug, PartialEq)]
pub struct Outcome {
    /// One probability per observation in original order.
    pub members: Box<[(Ref, Probability)]>,
    /// Nonempty mandatory direct mentions in read order including repeated
    /// roles.
    pub influences: Box<[Ref]>,
    /// Exact correction declared at acceptance.
    pub correction: Option<Correction>,
}

/// Immutable resolved operation at one recording cut.
#[derive(Debug)]
pub struct Revision {
    /// Scoped operation identity.
    pub operation: Ref,
    /// Resolution sequence.
    pub version: CommitVersion,
    /// Original marginal result and direct dependencies.
    pub outcome: Outcome,
}

pub(super) enum Phase {
    Accept(Option<Correction>),
    Resolve(Outcome),
}
impl Phase {
    pub(super) fn correction(&self) -> Option<&Correction> {
        match self {
            Self::Accept(c) => c.as_ref(),
            Self::Resolve(o) => o.correction.as_ref(),
        }
    }

    fn influences(&self) -> &[Ref] {
        match self {
            Self::Accept(_) => &[],
            Self::Resolve(o) => &o.influences,
        }
    }
}

#[derive(Default)]
pub(super) struct History {
    pub(super) revisions: HashMap<Ref, Revision>,
    pub(super) closed: HashMap<Ref, CommitVersion>,
    pub(super) postings: HashMap<Ref, Vec<CommitVersion>>,
    pub(super) cuts: Vec<CommitVersion>,
    // Generation and query are fixed for the file. Preserve the first
    // resolution even after its administrative retirement.
    first_by_members: HashMap<Box<[Ref]>, Ref>,
    corrections: HashMap<Ref, Correction>,
    bases: HashSet<Ref>,
    count: usize,
}
impl History {
    pub(super) fn current(
        &self,
        op: &Ref,
    ) -> Result<Option<&Revision>, FrameError> {
        if self.closed.contains_key(op) ||
            (!self.revisions.contains_key(op) &&
                self.corrections.get(op).is_some_and(|c| {
                    self.closed.contains_key(&c.predecessor)
                }))
        {
            return Err(AdmissionError::Stale.into());
        }
        Ok(self.revisions.get(op))
    }

    fn predecessor(
        &self,
        record: &Accepted,
        c: &Correction,
        fresh: bool,
    ) -> Result<&Revision, FrameError> {
        if c.basis.kind() != Kind::Payload ||
            c.basis.tenant() != record.operation.tenant() ||
            (fresh && self.bases.contains(&c.basis))
        {
            return Err(FrameError::Invalid);
        }
        let prior =
            self.current(&c.predecessor)?.ok_or(FrameError::Invalid)?;
        if prior
            .outcome
            .members
            .iter()
            .map(|(r, _)| r)
            .ne(record.members.iter())
        {
            return Err(FrameError::Invalid);
        }
        Ok(prior)
    }

    pub(super) fn prepare(
        &self,
        journal: &LocalJournal,
        expected: &LocalHead,
        record: &Accepted,
        phase: &Phase,
    ) -> Result<CommitResult, FrameError> {
        let op = &record.operation;
        if op.revision() != "co-reference-first-v1" ||
            !op.key()
                .parse::<std::num::NonZeroU64>()
                .is_ok_and(|id| id.to_string() == op.key())
        {
            return Err(FrameError::Invalid);
        }
        let admission = journal.prepare(
            expected,
            op,
            &record.generation,
            &record.members,
        )?;
        let prior = self.current(op)?;
        if admission.replayed && self.corrections.get(op) != phase.correction()
        {
            return Err(AdmissionError::Conflict.into());
        }
        let result = match phase {
            Phase::Accept(correction) => {
                if admission.replayed {
                    return Ok(admission);
                }
                if let Some(c) = correction {
                    self.predecessor(record, c, true)?;
                }
                admission
            },
            Phase::Resolve(outcome) => {
                if !admission.replayed ||
                    outcome.influences.is_empty() ||
                    outcome
                        .members
                        .iter()
                        .map(|(r, _)| r)
                        .ne(record.members.iter()) ||
                    outcome
                        .influences
                        .iter()
                        .any(|r| r.tenant() != op.tenant())
                {
                    return Err(FrameError::Invalid);
                }
                if let Some(revision) = prior {
                    if &revision.outcome != outcome {
                        return Err(AdmissionError::Conflict.into());
                    }
                    return Ok(CommitResult {
                        version: revision.version,
                        replayed: true,
                    });
                }
                if let Some(c) = &outcome.correction {
                    self.predecessor(record, c, false)?;
                }
                if let Some(first) =
                    self.first_by_members.get(record.members.as_ref())
                {
                    let canonical = &self
                        .revisions
                        .get(first)
                        .ok_or(FrameError::Invalid)?
                        .outcome;
                    if canonical.members != outcome.members ||
                        canonical.influences != outcome.influences
                    {
                        return Err(AdmissionError::Conflict.into());
                    }
                }
                journal.next(expected)?
            },
        };
        // Five fixed pins plus at most two administrative pins.
        if phase.influences().len() > MAX_INFLUENCES ||
            self.count
                .checked_add(record.members.len())
                .and_then(|n| n.checked_add(phase.influences().len()))
                .and_then(|n| n.checked_add(7))
                .is_none_or(|n| n > MAX_POSTINGS)
        {
            return Err(FrameError::Limit);
        }
        Ok(result)
    }

    fn mention(&mut self, pin: &Ref, version: CommitVersion) {
        let versions = self.postings.entry_ref(pin).or_default();
        if versions.last() != Some(&version) {
            versions.push(version);
            self.count += 1;
        }
    }

    pub(super) fn publish(
        &mut self,
        journal: &mut LocalJournal,
        record: Accepted,
        phase: Phase,
    ) {
        let version = record.version;
        self.cuts.push(version);
        self.mention(&record.operation, version);
        self.mention(record.generation.scope(), version);
        self.mention(record.generation.bundle(), version);
        if let Some(pin) = record.generation.definition() {
            let fields = pin.fields();
            self.mention(&fields.source, version);
            self.mention(&fields.evidence, version);
        }
        for reference in record.members.iter().chain(phase.influences()) {
            self.mention(reference, version);
        }
        if let Some(c) = phase.correction() {
            self.mention(&c.predecessor, version);
            self.mention(&c.basis, version);
        }
        match phase {
            Phase::Accept(correction) => {
                if let Some(c) = correction {
                    self.bases.insert(c.basis.clone());
                    self.corrections.insert(record.operation.clone(), c);
                }
                journal.publish(record);
            },
            Phase::Resolve(outcome) => {
                if let Some(c) = &outcome.correction {
                    self.closed.insert(c.predecessor.clone(), version);
                }
                self.first_by_members
                    .entry(record.members)
                    .or_insert_with(|| record.operation.clone());
                self.revisions.insert(
                    record.operation.clone(),
                    Revision {
                        operation: record.operation,
                        version,
                        outcome,
                    },
                );
                journal.advance_resolution(version);
            },
        }
    }
}
