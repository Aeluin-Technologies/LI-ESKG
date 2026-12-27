//! Rebuildable indexes for immutable proposal revisions and receipts.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use li_core::CommitVersion;
use li_core::scoped::{Kind, Ref};

use super::{CommitResult, Decision, Error, Proposal, Slice};

// Own the exact revisions across the private lookup and external fence.
// Borrow them only while rechecking all slices and replacing the host state.
pub(super) struct Window {
    from: i64,
    until: i64,
    proposal: Arc<Proposal>,
}

impl Window {
    pub(super) fn borrow(&self) -> Slice<'_> {
        Slice {
            from: self.from,
            until: self.until,
            proposal: &self.proposal,
        }
    }
}

#[derive(Default)]
struct Question {
    revisions: Vec<CommitVersion>,
    // A previous attempt can have succeeded without a durable receipt.
    // Once an acceptance exists, every correction must reconcile the sink.
    requires_replacement: bool,
    receipt: Option<CommitVersion>,
}

#[derive(Default)]
pub(super) struct History {
    pub(super) version: CommitVersion,
    records: BTreeMap<CommitVersion, Arc<Proposal>>,
    keys: BTreeMap<String, CommitVersion>,
    questions: BTreeMap<Ref, Question>,
    outstanding: BTreeSet<CommitVersion>,
    postings: BTreeMap<Ref, BTreeSet<CommitVersion>>,
}

impl History {
    pub(super) fn get(
        &self,
        version: CommitVersion,
    ) -> Result<&Arc<Proposal>, Error> {
        self.records.get(&version).ok_or(Error::Storage)
    }

    pub(super) fn lookup(
        &self,
        operation: &Ref,
    ) -> Result<CommitVersion, Error> {
        let version = *self.keys.get(operation.key()).ok_or(Error::Stale)?;
        if &self.get(version)?.operation != operation {
            return Err(Error::Conflict);
        }
        Ok(version)
    }

    pub(super) fn prepare(&self, p: &Proposal) -> Result<CommitResult, Error> {
        if self.keys.contains_key(p.operation.key()) {
            let version = self.lookup(&p.operation)?;
            if self.get(version)?.as_ref() != p {
                return Err(Error::Conflict);
            }
            return Ok(CommitResult {
                version,
                replayed: true,
            });
        }
        let previous = self
            .questions
            .get(&p.question)
            .and_then(|q| q.revisions.last())
            .map(|&v| self.get(v))
            .transpose()?;
        if p.previous.as_ref() != previous.map(|prior| &prior.operation) {
            return Err(Error::Stale);
        }
        Ok(CommitResult {
            version: self.version.checked_next().ok_or(Error::Limit)?,
            replayed: false,
        })
    }

    pub(super) fn reserved_after(&self, p: &Proposal) -> usize {
        let q = self.questions.get(&p.question);
        let already_pending =
            q.is_some_and(|q| q.requires_replacement && q.receipt.is_none());
        let required = q.is_some_and(|q| q.requires_replacement) ||
            matches!(p.decision, Decision::Accept(_));
        self.outstanding.len() + usize::from(required && !already_pending)
    }

    pub(super) fn publish(
        &mut self,
        version: CommitVersion,
        p: Arc<Proposal>,
    ) {
        let q = self.questions.entry(p.question.clone()).or_default();
        if let Some(old) = q.revisions.last() {
            self.outstanding.remove(old);
        }
        q.revisions.push(version);
        q.requires_replacement |= matches!(p.decision, Decision::Accept(_));
        if q.requires_replacement {
            self.outstanding.insert(version);
        }
        q.receipt = None;
        self.keys.insert(p.operation.key().to_owned(), version);
        for r in p
            .observations
            .iter()
            .chain(&p.basis.evidence)
            .chain(&p.basis.dependencies)
            .chain([p.generation.bundle(), p.generation.scope()])
        {
            self.postings.entry(r.clone()).or_default().insert(version);
        }
        if let Some(definition) = p.generation.definition() {
            let fields = definition.fields();
            for r in [fields.source, fields.evidence] {
                self.postings.entry(r).or_default().insert(version);
            }
        }
        self.records.insert(version, p);
        self.version = version;
    }

    pub(super) fn delivery(
        &self,
        version: CommitVersion,
    ) -> Result<CommitResult, Error> {
        let p = self.get(version)?;
        let q = self.questions.get(&p.question).ok_or(Error::Storage)?;
        if q.revisions.last() != Some(&version) || !q.requires_replacement {
            return Err(Error::Stale);
        }
        match q.receipt {
            Some(receipt) => Ok(CommitResult {
                version: receipt,
                replayed: true,
            }),
            None => Ok(CommitResult {
                version: self.version.checked_next().ok_or(Error::Limit)?,
                replayed: false,
            }),
        }
    }

    pub(super) fn confirm(
        &mut self,
        revision: CommitVersion,
        version: CommitVersion,
    ) -> Result<(), Error> {
        let p = self.records.get(&revision).ok_or(Error::Storage)?;
        self.outstanding.remove(&revision);
        self.questions
            .get_mut(&p.question)
            .ok_or(Error::Storage)?
            .receipt = Some(version);
        self.version = version;
        Ok(())
    }

    pub(super) fn pending(&self) -> impl Iterator<Item = &Ref> {
        self.outstanding
            .iter()
            .filter_map(|v| self.records.get(v))
            .map(|p| &p.operation)
    }

    pub(super) fn at(
        &self,
        scope: &Ref,
        question: &Ref,
        t: i64,
        known: CommitVersion,
    ) -> Result<Option<(CommitVersion, &Proposal)>, Error> {
        if question.tenant() != scope.tenant() ||
            question.issuer() != scope.issuer() ||
            question.kind() != Kind::Identity ||
            known > self.version
        {
            return Err(Error::Invalid);
        }
        if let Some(q) = self.questions.get(question) {
            for &v in q.revisions.iter().rev().filter(|&&v| v <= known) {
                let p = self.get(v)?;
                if (p.valid_from..p.valid_until).contains(&t) {
                    return Ok(Some((v, p)));
                }
            }
        }
        Ok(None)
    }

    pub(super) fn affected(
        &self,
        scope: &Ref,
        changed: &Ref,
        t: i64,
    ) -> Result<Vec<&Proposal>, Error> {
        if changed.tenant() != scope.tenant() {
            return Err(Error::Invalid);
        }
        let mut affected = Vec::new();
        let mut seen = BTreeSet::new();
        for &v in self.postings.get(changed).into_iter().flatten().rev() {
            let p = self.get(v)?;
            if (p.valid_from..p.valid_until).contains(&t) &&
                seen.insert(&p.question) &&
                self.at(scope, &p.question, t, self.version)?
                    .is_some_and(|(current, _)| current == v)
            {
                affected.push(p.as_ref());
            }
        }
        Ok(affected)
    }

    // Sweep effective endpoints. At each event time the greatest still
    // valid commit wins. O(r log r) over revisions of just one question.
    pub(super) fn slices(&self, question: &Ref) -> Result<Vec<Window>, Error> {
        let q = self.questions.get(question).ok_or(Error::Storage)?;
        let mut changes = BTreeMap::<i64, Vec<(CommitVersion, bool)>>::new();
        for &v in &q.revisions {
            let p = self.get(v)?;
            changes.entry(p.valid_from).or_default().push((v, true));
            changes.entry(p.valid_until).or_default().push((v, false));
        }
        let mut slices = Vec::<Window>::new();
        let mut active = BTreeSet::new();
        let mut iter = changes.into_iter().peekable();
        while let Some((from, edits)) = iter.next() {
            for (v, open) in edits {
                if open {
                    active.insert(v);
                } else {
                    active.remove(&v);
                }
            }
            if let (Some(&version), Some((until, _))) =
                (active.last(), iter.peek())
            {
                let proposal = self.get(version)?;
                if matches!(proposal.decision, Decision::Accept(_)) {
                    if let Some(last) = slices.last_mut() &&
                        last.until == from &&
                        last.proposal.operation == proposal.operation
                    {
                        last.until = *until;
                    } else {
                        slices.push(Window {
                            from,
                            until: *until,
                            proposal: Arc::clone(proposal),
                        });
                    }
                }
            }
        }
        Ok(slices)
    }
}
