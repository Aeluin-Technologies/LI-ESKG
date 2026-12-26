//! Volatile, single-owner evidence acceptance by immutable reference.
//!
//! The trusted owner must authorize the entire request before every call,
//! including retries. It retains immutable evidence and binds the operation
//! revision to the complete semantic request, including grouping and output
//! modes. One issuer collection denotes one stable caller and purpose. No
//! credentials, host effects, shared writers, codec or crash durability.
//! The journal is private to one authority view and cannot grant access.

use std::sync::Arc;

use hashbrown::{HashMap, HashSet};
use li_core::CommitVersion;
use li_core::scoped::{Generation, Kind, Ref};

use super::CommitResult;

/// Local admission failure. Keep these distinctions inside the trusted owner.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum AdmissionError {
    /// Malformed request or wrong authority view.
    #[error("invalid acceptance request")]
    Invalid,
    /// Another journal or a superseded writer supplied this head.
    #[error("writer is no longer current")]
    Expired,
    /// A different operation advanced the journal.
    #[error("stale journal head")]
    Stale,
    /// The client key already denotes different semantics.
    #[error("conflicting retry")]
    Conflict,
    /// The journal or request has reached its bound.
    #[error("acceptance capacity exhausted")]
    Capacity,
}

/// Compare token for one writer incarnation and exact immutable prefix.
/// Only the journal can mint tokens. Arc identity prevents reuse while an
/// old token exists, including across independent journals at the same cut.
#[derive(Clone)]
pub struct LocalHead {
    writer: Arc<()>,
    version: CommitVersion,
}

/// One immutable accepted operation and the ordered evidence it admitted.
pub struct Accepted {
    /// Monotone local transaction coordinate.
    pub version: CommitVersion,
    /// Client key and exact request revision.
    pub operation: Ref,
    /// Original generation to resume.
    pub generation: Generation,
    /// Complete sealed evidence in caller order.
    pub members: Box<[Ref]>,
}

/// Bounded private journal. No eviction or reuse of accepted operation keys.
pub struct LocalJournal {
    scope: Ref,
    head: LocalHead,
    max_records: usize,
    max_members: usize,
    records: Vec<Accepted>,
    by_key: HashMap<Box<str>, usize>,
}

impl LocalJournal {
    /// Starts an independent journal under a fixed scope.
    ///
    /// # Errors
    /// Rejects a non-scope pin or a zero limit.
    pub fn new(
        scope: Ref,
        max_records: usize,
        max_members: usize,
    ) -> Result<Self, AdmissionError> {
        if scope.kind() != Kind::Scope || max_records == 0 || max_members == 0
        {
            return Err(AdmissionError::Invalid);
        }
        Ok(Self {
            scope,
            head: LocalHead {
                writer: Arc::new(()),
                version: CommitVersion::ZERO,
            },
            max_records,
            max_members,
            records: Vec::new(),
            by_key: HashMap::new(),
        })
    }

    /// Captures the current writer and cut for a prospective append.
    pub fn head(&self) -> LocalHead {
        self.head.clone()
    }

    /// Invalidates all outstanding write tokens without retiring evidence.
    pub fn rotate_writer(&mut self) {
        self.head.writer = Arc::new(());
    }

    /// Enumerates immutable markers in append order for the trusted owner.
    pub fn accepted(&self) -> impl ExactSizeIterator<Item = &Accepted> {
        self.records.iter()
    }

    /// Accepts one ordered batch or returns its original coordinate on retry.
    /// The owner must first verify live authority and all pinned revisions.
    ///
    /// # Errors
    /// Rejects malformed or mixed requests, expired writers, conflicting
    /// retries and new appends against a stale head or exhausted budget.
    pub fn accept(
        &mut self,
        expected: &LocalHead,
        operation: &Ref,
        generation: &Generation,
        members: &[Ref],
    ) -> Result<CommitResult, AdmissionError> {
        let result = self.prepare(expected, operation, generation, members)?;
        if !result.replayed {
            self.publish(Accepted {
                version: result.version,
                operation: operation.clone(),
                generation: generation.clone(),
                members: members.into(),
            });
        }
        Ok(result)
    }

    pub(super) fn prepare(
        &self,
        expected: &LocalHead,
        operation: &Ref,
        generation: &Generation,
        members: &[Ref],
    ) -> Result<CommitResult, AdmissionError> {
        if !Arc::ptr_eq(&expected.writer, &self.head.writer) {
            return Err(AdmissionError::Expired);
        }
        if generation.scope() != &self.scope ||
            operation.kind() != Kind::Operation ||
            operation.tenant() != self.scope.tenant() ||
            operation.issuer() != self.scope.issuer() ||
            members.is_empty()
        {
            return Err(AdmissionError::Invalid);
        }
        if members.len() > self.max_members {
            return Err(AdmissionError::Capacity);
        }
        let mut seen = HashSet::new();
        for member in members {
            if member.kind() != Kind::Observation ||
                member.tenant() != self.scope.tenant() ||
                !seen.insert((member.issuer(), member.key()))
            {
                return Err(AdmissionError::Invalid);
            }
        }

        if let Some(index) = self.by_key.get(operation.key()) {
            let prior =
                self.records.get(*index).ok_or(AdmissionError::Invalid)?;
            if &prior.operation != operation ||
                &prior.generation != generation ||
                prior.members.as_ref() != members
            {
                return Err(AdmissionError::Conflict);
            }
            return Ok(CommitResult {
                version: prior.version,
                replayed: true,
            });
        }
        self.next(expected)
    }

    pub(super) fn advance_resolution(&mut self, version: CommitVersion) {
        self.head.version = version;
    }

    pub(super) fn next(
        &self,
        expected: &LocalHead,
    ) -> Result<CommitResult, AdmissionError> {
        if expected.version != self.head.version {
            return Err(AdmissionError::Stale);
        }
        if usize::try_from(self.head.version.get())
            .map_err(|_| AdmissionError::Capacity)? >=
            self.max_records
        {
            return Err(AdmissionError::Capacity);
        }
        let version = self
            .head
            .version
            .checked_next()
            .ok_or(AdmissionError::Capacity)?;
        Ok(CommitResult {
            version,
            replayed: false,
        })
    }

    pub(super) fn publish(&mut self, record: Accepted) {
        self.by_key
            .insert(record.operation.key().into(), self.records.len());
        self.head.version = record.version;
        self.records.push(record);
    }
}
