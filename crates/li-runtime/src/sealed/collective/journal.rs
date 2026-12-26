//! Evidence acceptance adapters for one private lane.

use std::fs::File;
use std::sync::{Arc, Mutex};

use li_core::scoped::{Generation, Ref};
use li_storage::ledger::acceptance::{AdmissionError, LocalJournal};
use li_storage::ledger::frame::{
    AnchorStore, FileJournal, FrameError, Limits,
};

use super::{Cancellation, Failure, Fence, PrivateJournal, SealedBatch};

/// The file owner must authorize both historical reads and new appends.
pub enum JournalAccess<'a> {
    /// Verify the entire history and claim a fresh writer epoch.
    Recover(&'a Ref),
    /// Require the exact independently approved deployment and profile.
    RecoverBound(&'a Generation),
    /// Check the exact payload and full current authority, including retries.
    Accept(&'a SealedBatch),
}

/// Host authority for private local file operations. In addition to short
/// release checks, a host must order revocation with the complete recovery
/// or append action including sync and anchor advancement. Refuse if this
/// cannot be guaranteed. Never call back into the lane from an action.
pub trait JournalFence: Fence {
    /// Invoke once while authorized or refuse without invoking the action.
    fn with_journal_access<T>(
        &self,
        access: JournalAccess<'_>,
        action: impl FnOnce() -> T,
    ) -> Option<T>;
}

/// Private marker acceptance. The lane creates leases only for the local
/// or independently anchored file journal.
pub trait EvidenceJournal<G: Fence>: Send + 'static {
    /// Accept evidence before candidates under current authority. A failure
    /// blocks all downstream callbacks. This never commits an inference.
    fn record(
        &mut self,
        gate: &G,
        batch: &SealedBatch,
        cancel: &Cancellation,
        op: &Ref,
    ) -> Result<(), Failure>;
}

fn refused(err: AdmissionError) -> Failure {
    match err {
        AdmissionError::Capacity => Failure::Capacity,
        AdmissionError::Invalid => Failure::Denied,
        AdmissionError::Conflict |
        AdmissionError::Stale |
        AdmissionError::Expired => Failure::Stale,
    }
}

impl<G: Fence> EvidenceJournal<G> for LocalJournal {
    fn record(
        &mut self,
        gate: &G,
        batch: &SealedBatch,
        cancel: &Cancellation,
        op: &Ref,
    ) -> Result<(), Failure> {
        gate.with_access(batch, || {
            if cancel.requested() {
                return Err(Failure::Cancelled);
            }
            self.accept(&self.head(), op, batch.generation(), batch.members())
                .map(|_| ())
                .map_err(refused)
        })
        .ok_or(Failure::Denied)?
    }
}

impl<A: AnchorStore> PrivateJournal<FileJournal<A>> {
    fn opened(
        result: Result<FileJournal<A>, FrameError>,
    ) -> Result<Self, Failure> {
        result
            .map(|journal| Self(Arc::new(Mutex::new(journal))))
            .map_err(|err| match err {
                FrameError::Limit => Failure::Capacity,
                _ => Failure::Denied,
            })
    }

    /// Recover a definition-bound file only against the independently
    /// trusted generation. Never fall back to the unbound profile.
    pub fn open_bound_file(
        file: File,
        trusted: Generation,
        owner: A,
        limits: Limits,
        gate: &impl JournalFence,
    ) -> Result<Self, Failure> {
        gate.with_journal_access(JournalAccess::RecoverBound(&trusted), || {
            Self::opened(FileJournal::open_bound(
                file,
                trusted.clone(),
                owner,
                limits,
            ))
        })
        .ok_or(Failure::Denied)?
    }

    /// Open an existing private file under historical authority and verify
    /// the independent authenticated anchor. The owner provisions both.
    /// No implicit genesis, truncation or fallback on failure.
    pub fn open_file(
        file: File,
        scope: Ref,
        owner: A,
        limits: Limits,
        gate: &impl JournalFence,
    ) -> Result<Self, Failure> {
        gate.with_journal_access(JournalAccess::Recover(&scope), || {
            Self::opened(FileJournal::open(file, scope.clone(), owner, limits))
        })
        .ok_or(Failure::Denied)?
    }
}

impl<G: JournalFence, A: AnchorStore + Send + 'static> EvidenceJournal<G>
    for FileJournal<A>
{
    fn record(
        &mut self,
        gate: &G,
        batch: &SealedBatch,
        cancel: &Cancellation,
        op: &Ref,
    ) -> Result<(), Failure> {
        gate.with_journal_access(JournalAccess::Accept(batch), || {
            if cancel.requested() {
                return Err(Failure::Cancelled);
            }
            self.accept(&self.head(), op, batch.generation(), batch.members())
                .map(|_| ())
                .map_err(|err| match err {
                    FrameError::Admission(reason) => refused(reason),
                    FrameError::Limit => Failure::Capacity,
                    FrameError::Invalid => Failure::Denied,
                    FrameError::Untrusted | FrameError::File => {
                        Failure::UnknownCommit
                    },
                })
        })
        .ok_or(Failure::Denied)?
    }
}
