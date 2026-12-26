//! Single-owner local L/2.0 acceptance file, separate from the 0.2.0 log.
//!
//! The trusted host supplies a private regular file in a durable directory,
//! an independent authenticated anchor and an exclusively owned incarnation.
//! It authorizes the full scope and evidence before open and every retry.
//! Only immutable evidence references are stored. No automatic migration,
//! distributed writers, resolution records, host dispatch or reconciliation.
//! The digest authenticates history only relative to the trusted anchor.

mod codec;

use std::fs::File;
use std::io::{Read, Seek, Write};
use std::num::NonZeroU64;

use li_core::scoped::{Generation, Kind, Ref};

use super::CommitResult;
use super::acceptance::{Accepted, AdmissionError, LocalHead, LocalJournal};

/// Failures stop recovery before exposing any recovered operations.
#[derive(Debug, thiserror::Error)]
pub enum FrameError {
    /// Unknown version, malformed data or inconsistent replay.
    #[error("invalid acceptance frame")]
    Invalid,
    /// The anchor is absent, unavailable, stale or inconsistent.
    #[error("unverified acceptance head")]
    Untrusted,
    /// The caller's budget, profile limit or integer range was exceeded.
    #[error("acceptance limit exceeded")]
    Limit,
    /// Local file unavailable or incomplete. A write might have persisted.
    #[error("acceptance file unavailable")]
    File,
    /// Writer conflict, excessive membership or inconsistent semantics.
    #[error(transparent)]
    Admission(#[from] AdmissionError),
}

impl From<std::io::Error> for FrameError {
    fn from(_: std::io::Error) -> Self {
        Self::File
    }
}

/// Caller budgets, validated before replay. Frames additionally have a
/// one MiB body limit and a maximum of 4096 members.
#[derive(Clone, Copy)]
pub struct Limits {
    /// Total accepted operations retained in this file.
    pub records: usize,
    /// Maximum members per operation.
    pub members: usize,
    /// Maximum file length including all framing overhead.
    pub bytes: u64,
}

/// Independently authenticated L/2.0 acceptance head. The digest is BLAKE3
/// over the preceding frame including its length, excluding its own digest.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Anchor {
    /// Exact permitted view with tenant, issuer and workspace.
    pub scope: Ref,
    /// Unique store identity never reused after a restore or fork.
    pub incarnation: NonZeroU64,
    /// Latest successful writer claim, including empty sessions.
    pub epoch: u64,
    /// Number of acknowledged frames.
    pub sequence: u64,
    /// Last acknowledged digest. Empty histories start with all zeros.
    pub digest: [u8; 32],
}

impl Anchor {
    /// Provision a fresh empty store. Never infer genesis from a missing head.
    ///
    /// # Errors
    /// The reference must identify a scope.
    pub fn initial(
        scope: Ref,
        incarnation: NonZeroU64,
    ) -> Result<Self, FrameError> {
        if scope.kind() != Kind::Scope {
            return Err(FrameError::Invalid);
        }
        Ok(Self {
            scope,
            incarnation,
            epoch: 0,
            sequence: 0,
            digest: [0; 32],
        })
    }
}

/// Trusted owner port, independent of the file and its rollback domain.
/// Implementations must serialize access and authenticate every field.
/// This port supplies integrity and monotonicity, never access permission.
pub trait AnchorStore {
    /// Read the latest authenticated head for this exact private store.
    ///
    /// # Errors
    /// Refuse a missing or unverifiable anchor.
    fn load(&self, scope: &Ref) -> Result<Anchor, FrameError>;

    /// Atomically compare every field, then durably install the successor.
    ///
    /// # Errors
    /// Refuse stale owners or unconfirmed persistence.
    fn advance(
        &mut self,
        expected: &Anchor,
        next: &Anchor,
    ) -> Result<(), FrameError>;
}

/// Locked local acceptance log. A failed write fences the handle. Any
/// unacknowledged tail requires owner reconciliation outside this API.
pub struct FileJournal<A> {
    file: File,
    owner: A,
    anchor: Anchor,
    journal: LocalJournal,
    length: u64,
    max_bytes: u64,
    fenced: bool,
}

impl<A: AnchorStore> FileJournal<A> {
    /// Lock an existing private file and verify every frame against the
    /// external head before claiming a fresh writer epoch. The owner supplies
    /// a dedicated read/write file description without aliases or truncation.
    ///
    /// # Errors
    /// Rejects competing locks, wrong views, unsupported encodings, gaps,
    /// duplicate operations, stale or ahead histories and exhausted budgets.
    pub fn open(
        mut file: File,
        scope: Ref,
        mut owner: A,
        limits: Limits,
    ) -> Result<Self, FrameError> {
        file.try_lock().map_err(|_| FrameError::File)?;
        let metadata = file.metadata()?;
        if !metadata.is_file() ||
            limits.bytes == 0 ||
            metadata.len() > limits.bytes ||
            limits.members > codec::MAX_MEMBERS
        {
            return Err(FrameError::Limit);
        }
        let trusted = owner.load(&scope)?;
        if trusted.scope != scope {
            return Err(FrameError::Untrusted);
        }
        if usize::try_from(trusted.sequence).map_err(|_| FrameError::Limit)? >
            limits.records
        {
            return Err(FrameError::Limit);
        }
        let mut cursor = Anchor::initial(scope.clone(), trusted.incarnation)?;
        let mut journal =
            LocalJournal::new(scope, limits.records, limits.members)?;
        file.rewind()?;
        let mut source = Read::take(&mut file, metadata.len());
        for _ in 0..trusted.sequence {
            let (record, next) = codec::decode(
                &mut source,
                &cursor,
                trusted.epoch,
                limits.members,
            )?;
            let result = journal.prepare(
                &journal.head(),
                &record.operation,
                &record.generation,
                &record.members,
            )?;
            if result.replayed || result.version != record.version {
                return Err(FrameError::Invalid);
            }
            journal.publish(record);
            cursor = next;
        }
        if source.limit() != 0 ||
            file.read(&mut [0])? != 0 ||
            cursor.digest != trusted.digest
        {
            return Err(FrameError::Untrusted);
        }
        let anchor = Anchor {
            epoch: trusted.epoch.checked_add(1).ok_or(FrameError::Limit)?,
            ..trusted.clone()
        };
        owner.advance(&trusted, &anchor)?;
        Ok(Self {
            file,
            owner,
            anchor,
            journal,
            length: metadata.len(),
            max_bytes: limits.bytes,
            fenced: false,
        })
    }

    /// Compare token for this specific session.
    pub fn head(&self) -> LocalHead {
        self.journal.head()
    }

    /// Acknowledge only after file sync and independent anchor advancement.
    /// The trusted host must authorize the entire request, including retries.
    ///
    /// # Errors
    /// Rejects invalid membership, conflict, stale writers and exhausted
    /// budgets. After a barrier failure the outcome is unknown until recovery.
    pub fn accept(
        &mut self,
        expected: &LocalHead,
        operation: &Ref,
        generation: &Generation,
        members: &[Ref],
    ) -> Result<CommitResult, FrameError> {
        if self.fenced ||
            self.owner.load(&self.anchor.scope)? != self.anchor ||
            self.file.metadata()?.len() != self.length
        {
            return Err(FrameError::Untrusted);
        }
        // L/2.0 cannot represent a definition pin. Never drop it on replay.
        if generation.definition().is_some() {
            return Err(FrameError::Invalid);
        }
        let result = self
            .journal
            .prepare(expected, operation, generation, members)?;
        if result.replayed {
            return Ok(result);
        }
        let record = Accepted {
            version: result.version,
            operation: operation.clone(),
            generation: generation.clone(),
            members: members.into(),
        };
        let (frame, digest) = codec::encode(&self.anchor, &record)?;
        let length = self
            .length
            .checked_add(
                u64::try_from(frame.len()).map_err(|_| FrameError::Limit)?,
            )
            .filter(|length| *length <= self.max_bytes)
            .ok_or(FrameError::Limit)?;
        let next = Anchor {
            sequence: result.version.get(),
            digest,
            ..self.anchor.clone()
        };
        self.fenced = true;
        self.file.write_all(&frame)?;
        self.file.sync_all()?;
        self.owner.advance(&self.anchor, &next)?;
        self.journal.publish(record);
        self.length = length;
        self.anchor = next;
        self.fenced = false;
        Ok(result)
    }
}
