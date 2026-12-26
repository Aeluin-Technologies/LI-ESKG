//! Versioned LI identity proposals in the resolution ledger column.
//!
//! The private journal is an additional namespace for collective results.
//! It never writes host relations or changes existing per-observation records.
//! One trusted owner must hold exclusive backend access, prevent rollback,
//! isolate credentials and authenticate the **entire** historical view. For
//! shared writers or untrusted storage this profile is unsupported.
//!
//! An accepted partition creates a transactional outbox obligation in the
//! same record. Later revisions replace the effective timeline. The sink
//! must atomically replace a question by operation key, including withdrawal,
//! and deduplicate ambiguous retries. The owner orders calls to the sink
//! through completion and cannot release an older delayed write afterward.

#![deny(missing_docs)]

pub mod blocks;
pub(super) mod codec;
mod model;
mod store;
mod timeline;

use li_core::CommitVersion;
use li_core::scoped::{Generation, Kind, Ref};

pub use self::model::{
    Basis, Decision, PairScore, Partition, Proposal, Status,
};
use self::store::Store;
use super::CommitResult;
use crate::KvBackend;

/// Version of the one-way scientific exchange, distinct from host identity.
pub const PROFILE: &str = "li/identity-proposal/v1";

/// Independent rights. A more privileged operation requires all earlier
/// rights explicitly.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Right {
    /// Read all projected fields and their provenance.
    Read,
    /// Contribute to hypotheses and population statistics.
    Contribute,
    /// Influence candidate order, partitions and decisions.
    Influence,
    /// Publish or withdraw the accepted timeline at the intended sink.
    Materialize,
}

/// Operation passed to an authenticated private-scope authority.
pub enum Access<'a> {
    /// Authorize opening the complete, closed history before any data access.
    Recover(&'a Ref),
    /// Reauthorize every record of this private history, including old pins.
    History(&'a Ref),
    /// Authorize the complete projection before extraction and statistics.
    Extract(&'a Generation, &'a [Ref]),
    /// Verify the proposed revision, dependencies and current generation.
    Publish(&'a Proposal),
    /// Recheck the selected scientific result and consumer before transfer.
    Transfer(&'a Exchange<'a>),
    /// Reauthorize every effective slice, withdrawal and destination.
    Materialize(&'a Proposal, &'a [Slice<'a>]),
}

impl Access<'_> {
    /// Check each right on the full manifest, never merely on a question.
    pub fn required(&self) -> &'static [Right] {
        match self {
            Self::Recover(_) | Self::History(_) => &[Right::Read],
            Self::Extract(..) | Self::Publish(_) | Self::Transfer(_) => {
                &[Right::Read, Right::Contribute, Right::Influence]
            },
            Self::Materialize(..) => &[
                Right::Read,
                Right::Contribute,
                Right::Influence,
                Right::Materialize,
            ],
        }
    }
}

/// Trusted authority for a single externally authenticated private view.
///
/// Authenticate actor, purpose, exact tenant, issuer, scope revision, GOL
/// deployments and capabilities. Resolve the entire closed manifest on
/// every call, including historical records, negative reads, training
/// populations, score transformations and compensation targets. Reject
/// derived identity feedback transitively. Deny missing or revoked rights,
/// stale generations, unsupported profiles, changed pins and timeouts.
/// Retire the entire scope on any permission change. Never derive authority
/// from a caller's proposal, a durable receipt or a cached projection.
///
/// Serialize revocation through the action and return, including publication,
/// host effects and sync. Call the action exactly once on success, never on
/// denial. Unsupported when the owner cannot provide these guarantees.
pub trait Authority {
    /// Return None on denial or unavailable authority.
    fn with_access<T>(
        &self,
        access: Access<'_>,
        action: impl FnOnce() -> T,
    ) -> Option<T>;
}

/// Errors are intentionally opaque. Do not expose distinctions outside the
/// trusted private view.
#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
pub enum Error {
    /// Missing permission or unavailable authority.
    #[error("proposal denied")]
    Denied,
    /// Bad domain shape or inconsistent distribution.
    #[error("invalid proposal")]
    Invalid,
    /// Stale predecessor, mismatched question or superseded outbox.
    #[error("stale proposal")]
    Stale,
    /// Different contents reused a stable operation key.
    #[error("proposal conflict")]
    Conflict,
    /// The bounded private profile cannot admit the request.
    #[error("proposal limit")]
    Limit,
    /// Unknown commit or untrusted recovery. Reopen before any more work.
    #[error("proposal storage failure")]
    Storage,
    /// The external sink did not confirm the entire replacement.
    #[error("proposal delivery unconfirmed")]
    Delivery,
}

/// Accepted part of the desired host timeline. Gaps must be withdrawn.
#[derive(serde::Serialize)]
pub struct Slice<'a> {
    /// Inclusive event time.
    pub from: i64,
    /// Exclusive event time.
    pub until: i64,
    /// Accepted proposal authoritative for this interval only.
    pub proposal: &'a Proposal,
}

/// A unidirectional consumer view. This is not a source of independent
/// evidence. Never feed consumer results back into this projection.
#[derive(Clone, Copy, serde::Serialize)]
pub struct Exchange<'a> {
    /// Exact profile discriminator.
    pub profile: &'static str,
    /// Durable transaction coordinate of the selected proposal.
    pub revision: CommitVersion,
    /// Immutable, bitemporal scientific result, distinct from an identity.
    pub proposal: &'a Proposal,
}

/// Bounded single-owner journal over the existing transactional backend.
/// Borrowed results stay inside the trusted owner. External transfer must
/// run inside [Self::export] or [Self::reconcile].
pub struct ProposalJournal<B, A> {
    scope: Ref,
    authority: A,
    store: Store<B>,
}

impl<B: KvBackend, A: Authority> ProposalJournal<B, A> {
    /// Recover only an authorized, contiguous private prefix.
    ///
    /// Requires [KvBackend::has_key_in_range] to exclude sparse events beyond
    /// the head. This cannot detect a rollback of the complete namespace.
    ///
    /// # Errors
    /// Refuse denied recovery, invalid history or an unavailable range probe.
    pub fn open(backend: B, scope: Ref, authority: A) -> Result<Self, Error> {
        if scope.kind() != Kind::Scope {
            return Err(Error::Invalid);
        }
        let store = authority
            .with_access(Access::Recover(&scope), || {
                Store::open(backend, &scope)
            })
            .ok_or(Error::Denied)??;
        Ok(Self {
            scope,
            authority,
            store,
        })
    }

    /// Return the physical backend to its exclusive trusted owner.
    pub fn into_backend(self) -> B {
        self.store.backend
    }

    fn history<T>(
        &self,
        read: impl FnOnce(&timeline::History) -> Result<T, Error>,
    ) -> Result<T, Error> {
        self.authority
            .with_access(Access::History(&self.scope), || {
                read(self.store.history()?)
            })
            .ok_or(Error::Denied)?
    }

    /// Current transaction coordinate, including delivery receipts.
    pub fn version(&self) -> Result<CommitVersion, Error> {
        self.history(|h| Ok(h.version))
    }

    /// Execute extraction only after a live grant. The owner must bind
    /// selectors, field contents and negative reads in the generation.
    pub fn with_projection<T>(
        &self,
        generation: &Generation,
        inputs: &[Ref],
        action: impl FnOnce() -> T,
    ) -> Result<T, Error> {
        if !model::projection(&self.scope, generation, inputs) {
            return Err(Error::Invalid);
        }
        self.authority
            .with_access(Access::Extract(generation, inputs), || {
                self.store.history()?;
                Ok(action())
            })
            .ok_or(Error::Denied)?
    }

    /// Publish one complete revision and its outbox intent atomically.
    /// Exact retries return their first coordinate without a new effect.
    pub fn commit(
        &mut self,
        proposal: Proposal,
    ) -> Result<CommitResult, Error> {
        let proposal = std::sync::Arc::new(proposal);
        let published = std::sync::Arc::clone(&proposal);
        self.authority
            .with_access(Access::Publish(&proposal), || {
                published.validate(&self.scope)?;
                self.store.commit(published)
            })
            .ok_or(Error::Denied)?
    }

    /// Latest revision effective at event time and known at the supplied
    /// transaction time. Historical membership is never rewritten.
    pub fn as_of(
        &self,
        question: &Ref,
        valid_at: i64,
        known_at: CommitVersion,
    ) -> Result<Option<&Proposal>, Error> {
        self.authority
            .with_access(Access::History(&self.scope), || {
                Ok(self
                    .store
                    .history()?
                    .at(&self.scope, question, valid_at, known_at)?
                    .map(|(_, p)| p))
            })
            .ok_or(Error::Denied)?
    }

    /// Recover an immutable operation inside the private owner. Use
    /// [Self::export] before transferring any historical data.
    pub fn operation(
        &self,
        key: &Ref,
    ) -> Result<(CommitVersion, &Proposal), Error> {
        self.authority
            .with_access(Access::History(&self.scope), || {
                let history = self.store.history()?;
                let version = history.lookup(key)?;
                Ok((version, history.get(version)?.as_ref()))
            })
            .ok_or(Error::Denied)?
    }

    /// Export the complete authorized cut to the bound consumer under the
    /// same live authority. The callback must finish before the fence exits.
    pub fn export<T>(
        &self,
        question: &Ref,
        valid_at: i64,
        known_at: CommitVersion,
        consume: impl FnOnce(Exchange<'_>) -> T,
    ) -> Result<Option<T>, Error> {
        let selected = self
            .authority
            .with_access(Access::History(&self.scope), || {
                self.store.history()?.at(
                    &self.scope,
                    question,
                    valid_at,
                    known_at,
                )
            })
            .ok_or(Error::Denied)??;
        let Some((revision, proposal)) = selected else {
            return Ok(None);
        };
        let view = Exchange {
            profile: PROFILE,
            revision,
            proposal,
        };
        self.authority
            .with_access(Access::Transfer(&view), || Some(consume(view)))
            .ok_or(Error::Denied)
    }

    /// Select only current questions affected by a changed immutable pin at
    /// this event time. Late arrivals must also name the old population or
    /// selector pin, even if the old result had no candidates. An incomplete
    /// manifest cannot justify reuse.
    pub fn affected(
        &self,
        changed: &Ref,
        valid_at: i64,
    ) -> Result<Vec<&Proposal>, Error> {
        self.authority
            .with_access(Access::History(&self.scope), || {
                self.store
                    .history()?
                    .affected(&self.scope, changed, valid_at)
            })
            .ok_or(Error::Denied)?
    }

    /// Current pending operation keys, including withdrawals after restart.
    pub fn pending(&self) -> Result<Vec<&Ref>, Error> {
        self.authority
            .with_access(Access::History(&self.scope), || {
                Ok(self.store.history()?.pending().collect())
            })
            .ok_or(Error::Denied)?
    }

    /// Deliver only a single accepted window. Use [Self::reconcile] for
    /// multiple windows, withdrawals and interval corrections.
    pub fn deliver(
        &mut self,
        operation: &Ref,
        apply: impl FnOnce(&Proposal) -> bool,
    ) -> Result<CommitResult, Error> {
        self.reconcile(operation, |p, slices| {
            matches!(slices, [only] if only.proposal.operation == p.operation
                && only.from == p.valid_from && only.until == p.valid_until) &&
                apply(p)
        })
    }

    /// Reconcile the complete effective question timeline, keyed by the
    /// current operation. Empty slices withdraw an earlier acceptance.
    /// Return true only on an idempotently confirmed host replacement.
    pub fn reconcile(
        &mut self,
        operation: &Ref,
        apply: impl FnOnce(&Proposal, &[Slice<'_>]) -> bool,
    ) -> Result<CommitResult, Error> {
        let (version, proposal, windows) = self.history(|h| {
            let version = h.lookup(operation)?;
            h.delivery(version)?;
            let proposal = std::sync::Arc::clone(h.get(version)?);
            let windows = h.slices(&proposal.question)?;
            Ok((version, proposal, windows))
        })?;
        let slices = windows
            .iter()
            .map(timeline::Window::borrow)
            .collect::<Vec<_>>();
        self.authority
            .with_access(Access::Materialize(&proposal, &slices), || {
                self.store.deliver(version, || apply(&proposal, &slices))
            })
            .ok_or(Error::Denied)?
    }
}
