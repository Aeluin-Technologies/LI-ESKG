//! Experimental full-population scientific journal. One exclusive owner,
//! no materialization or implicit identity writes. The owner must guard the
//! database against malicious edits and rollback, serialize revocation and
//! keep independently approved digests outside this namespace. Each event
//! is at most 32 MiB, each scope at most 128 MiB and 4096 events on disk.
//! KV reads must enforce these limits at the storage boundary too.
#![deny(missing_docs)]

pub mod handoff;
mod model;
mod store;

use li_core::CommitVersion;
use li_core::scoped::{Kind, Ref};
pub use model::{Manifest, Revision};
use store::{Entry, Store};

use super::CommitResult;
pub use super::proposals::Error;
use crate::KvBackend;

/// Disjoint experimental scientific protocol.
pub const PROFILE: &str = "li/population/v1";

/// Transfer view held only while the live consumer grant is fenced.
#[derive(Clone, Copy, serde::Serialize)]
pub struct Exchange<'a> {
    /// Wire version.
    pub profile: &'static str,
    /// Transaction coordinate.
    pub revision: CommitVersion,
    /// Approved scientific record, including the empirical joint law.
    pub proposal: &'a Revision,
    /// Immutable approval commitment, never itself an authorization.
    pub digest: [u8; 32],
}

/// Each action requires a fresh authenticated closed-scope grant.
pub enum Access<'a> {
    /// Authorize recovery of the complete history before any access.
    Recover(&'a Ref),
    /// Reauthorize historical reads.
    History(&'a Ref),
    /// Authorize the exact manifest before extraction and statistics.
    Extract(&'a Manifest),
    /// Reauthorize the exact measured evidence before it affects inference.
    Influence(&'a Manifest, &'a super::proposals::Basis),
    /// Require independent approval of this exact result before persistence.
    Publish(&'a Revision, [u8; 32]),
    /// Authenticate a historical record against the owner's approved digest.
    Replay(&'a Revision, [u8; 32]),
    /// Recheck the approved content and consumer before one-way transfer.
    Transfer(&'a Exchange<'a>),
}

/// Bind actor, tenant, purpose, exact scope and generations, GOL capabilities,
/// all observations, dependencies, negative reads and independent approvals.
/// Check Read for the entire history and Contribute and Influence for any
/// extraction, publication or transfer. Retire a scope on any grant change.
/// Never accept an approval from the journal itself. Serialize revocation
/// through the whole action. Never call it on denial or uncertainty.
pub trait Authority {
    /// Invoke exactly once when authorized and return None otherwise.
    fn with_access<T>(
        &self,
        access: Access<'_>,
        action: impl FnOnce() -> T,
    ) -> Option<T>;
}

/// Exclusive bitemporal owner. Borrowed private reads stay with the owner.
/// Only export may hand a result to an independently authorized consumer.
pub struct Journal<B, A> {
    scope: Ref,
    authority: A,
    store: Store<B>,
}

impl<B: KvBackend, A: Authority> Journal<B, A> {
    /// Validate the complete prefix and every approval before admitting use.
    pub fn open(backend: B, scope: Ref, authority: A) -> Result<Self, Error> {
        if scope.kind() != Kind::Scope {
            return Err(Error::Invalid);
        }
        let store = authority
            .with_access(Access::Recover(&scope), || {
                Store::open(backend, &scope)
            })
            .ok_or(Error::Denied)??;
        let journal = Self {
            scope,
            authority,
            store,
        };
        for entry in journal.store.history()? {
            journal.approved(entry)?;
        }
        Ok(journal)
    }

    fn approved(&self, e: &Entry) -> Result<(), Error> {
        self.authority
            .with_access(Access::Replay(&e.proposal, e.digest), || ())
            .ok_or(Error::Denied)
    }

    /// Return the exclusive backend, including after an uncertain write.
    pub fn into_backend(self) -> B {
        self.store.backend
    }

    /// Last transaction committed to this scope.
    pub fn version(&self) -> Result<CommitVersion, Error> {
        self.authority
            .with_access(Access::History(&self.scope), || self.store.version())
            .ok_or(Error::Denied)?
    }

    /// Fence the full extraction, including provider frequencies and ranks.
    pub fn with_projection<T>(
        &self,
        manifest: &Manifest,
        action: impl FnOnce() -> T,
    ) -> Result<T, Error> {
        manifest.validate(&self.scope)?;
        self.authority
            .with_access(Access::Extract(manifest), || {
                self.store.history()?;
                Ok(action())
            })
            .ok_or(Error::Denied)?
    }

    /// Check the provider output and authenticate its complete lineage before
    /// any solve. The Extract grant covers all upstream statistics.
    pub fn with_evidence<T>(
        &self,
        m: &Manifest,
        basis: &super::proposals::Basis,
        action: impl FnOnce() -> T,
    ) -> Result<T, Error> {
        m.validate(&self.scope)?;
        let n = m.observations.len();
        if basis.scores.len() > 131072 ||
            basis.scores.iter().any(|s| {
                s.left >= s.right ||
                    s.right >= n ||
                    s.log_potential.abs() > 256.
            }) ||
            basis.scores.windows(2).any(
                |p| !matches!(p,[a,b] if (a.left,a.right)<(b.left,b.right)),
            ) ||
            basis.dependencies.iter().any(|r| {
                r.kind() == Kind::Model &&
                    r.key().starts_with("li/partition-model/")
            }) ||
            !basis.valid_with_limit(
                self.scope.tenant(),
                &basis.scores.iter().map(|s| (s.left, s.right)).collect(),
                131072,
            )
        {
            return Err(Error::Invalid);
        }
        self.authority
            .with_access(Access::Influence(m, basis), || {
                self.store.history()?;
                Ok(action())
            })
            .ok_or(Error::Denied)?
    }

    /// Atomically append approved contents and chain head. Only identical
    /// retries under the original operation are idempotent.
    pub fn commit(
        &mut self,
        proposal: Revision,
    ) -> Result<CommitResult, Error> {
        if proposal.manifest.generation.scope() != &self.scope {
            return Err(Error::Invalid);
        }
        let bytes = proposal.encode()?;
        let digest = model::commitment(&bytes);
        let shared = std::sync::Arc::new(proposal);
        let published = std::sync::Arc::clone(&shared);
        self.authority
            .with_access(Access::Publish(&shared, digest), || {
                self.store.commit(published, bytes, digest)
            })
            .ok_or(Error::Denied)?
    }

    /// Reauthorize an immutable historical operation for its private owner.
    pub fn operation(
        &self,
        key: &Ref,
    ) -> Result<(CommitVersion, &Revision), Error> {
        let entry = self
            .authority
            .with_access(Access::History(&self.scope), || {
                if key.kind() != Kind::Operation ||
                    key.tenant() != self.scope.tenant() ||
                    key.issuer() != self.scope.issuer()
                {
                    return Err(Error::Invalid);
                }
                let e = self
                    .store
                    .history()?
                    .iter()
                    .find(|e| e.proposal.manifest.operation.key() == key.key())
                    .ok_or(Error::Stale)?;
                if &e.proposal.manifest.operation != key {
                    return Err(Error::Conflict);
                }
                Ok(e)
            })
            .ok_or(Error::Denied)??;
        self.approved(entry)?;
        Ok((entry.version, &entry.proposal))
    }

    fn select(
        &self,
        question: &Ref,
        valid_at: i64,
        known_at: CommitVersion,
    ) -> Result<Option<&Entry>, Error> {
        self.authority
            .with_access(Access::History(&self.scope), || {
                if question.kind() != Kind::Identity ||
                    question.tenant() != self.scope.tenant() ||
                    question.issuer() != self.scope.issuer()
                {
                    return Err(Error::Invalid);
                }
                if known_at > self.store.version()? {
                    return Err(Error::Stale);
                }
                Ok(self.store.history()?.iter().rev().find(|e| {
                    let m = &e.proposal.manifest;
                    e.version <= known_at &&
                        &m.question == question &&
                        (m.valid_from..m.valid_until).contains(&valid_at)
                }))
            })
            .ok_or(Error::Denied)?
    }

    /// Last authorized revision covering the requested event time as known
    /// at a transaction coordinate. Never fall back on denied access.
    pub fn as_of(
        &self,
        question: &Ref,
        valid_at: i64,
        known_at: CommitVersion,
    ) -> Result<Option<&Revision>, Error> {
        let Some(e) = self.select(question, valid_at, known_at)? else {
            return Ok(None);
        };
        self.approved(e)?;
        Ok(Some(&e.proposal))
    }

    /// Deliver only the complete independently reviewed record, with the
    /// live transfer grant held until the consumer action finishes.
    pub fn export<T>(
        &self,
        question: &Ref,
        valid_at: i64,
        known_at: CommitVersion,
        consume: impl FnOnce(Exchange<'_>) -> T,
    ) -> Result<Option<T>, Error> {
        let Some(e) = self.select(question, valid_at, known_at)? else {
            return Ok(None);
        };
        self.approved(e)?;
        let view = Exchange {
            profile: PROFILE,
            revision: e.version,
            proposal: &e.proposal,
            digest: e.digest,
        };
        self.authority
            .with_access(Access::Transfer(&view), || Some(consume(view)))
            .ok_or(Error::Denied)
    }
}
