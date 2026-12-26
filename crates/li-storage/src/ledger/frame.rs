//! Single-owner local L/2 file, separate from the 0.2.0 log.
//!
//! The trusted host supplies a private regular file in a durable directory,
//! an independent authenticated anchor and an exclusively owned incarnation.
//! It authorizes the full scope and evidence before open and every retry.
//! Only L/2.2 retains marginal results. No automatic migration,
//! distributed writers or host dispatch. Tail confirmation is owner-only.
//! The digest authenticates history only relative to the trusted anchor.

mod codec;
mod history;
mod recovery;
pub use recovery::{
    Inspection, TailAuthority, inspect_import, reconcile_tail,
};
#[cfg(test)]
mod interruption;
mod resolution;
use std::fs::File;
use std::io::{Read, Seek, Write};
use std::num::NonZeroU64;

pub use history::{Correction, Outcome, Revision};
use history::{History, Phase};
use li_core::scoped::{Generation, Kind, Ref};
pub use resolution::ResolutionJournal;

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
    /// Total frames including both acceptance and resolution.
    pub records: usize,
    /// Maximum members per operation.
    pub members: usize,
    /// Maximum file length including all framing overhead.
    pub bytes: u64,
}

/// Independently authenticated L/2 acceptance head. The digest is BLAKE3
/// over the preceding frame including its length, excluding its own digest.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Anchor {
    /// Exact permitted view with tenant, issuer and workspace.
    pub scope: Ref,
    /// None selects L/2.0. Some pins a single approved generation,
    /// including the definition. Authenticated even for an empty journal.
    pub generation: Option<Generation>,
    /// Separate L/2.2 resolution profile authenticated even at genesis.
    pub resolutions: bool,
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
    /// Provision a fresh L/2.2 resolution history under a closed projection.
    ///
    /// # Errors
    /// Requires an independently approved definition-bearing generation.
    pub fn initial_resolutions(
        generation: Generation,
        incarnation: NonZeroU64,
    ) -> Result<Self, FrameError> {
        let mut anchor = Self::initial_bound(generation, incarnation)?;
        anchor.resolutions = true;
        Ok(anchor)
    }

    /// Provision L/2.1 with the complete independently verified generation.
    ///
    /// # Errors
    /// Requires a definition pin. No implicit upgrade from an unbound head.
    pub fn initial_bound(
        generation: Generation,
        incarnation: NonZeroU64,
    ) -> Result<Self, FrameError> {
        if generation.definition().is_none() {
            return Err(FrameError::Invalid);
        }
        let mut anchor =
            Self::initial(generation.scope().clone(), incarnation)?;
        anchor.generation = Some(generation);
        Ok(anchor)
    }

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
            generation: None,
            resolutions: false,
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

    /// Optional L/2.2 intent retention under the same private owner fence.
    /// The default retains nothing. Retention never authorizes recovery.
    /// Opting in requires durable binding of both complete heads, canonical
    /// bytes and current request context. A writer claim or advancement
    /// invalidates every earlier proposal. Keep frame data private.
    ///
    /// # Errors
    /// Reject conflicting or expired intent and uncertain retention. The
    /// journal remains untouched and the handle stays fenced on error.
    fn retain_proposal(
        &mut self,
        _current: &Anchor,
        _proposed: &Anchor,
        _frame: &[u8],
    ) -> Result<(), FrameError> {
        Ok(())
    }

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
/// unacknowledged tail requires independent owner approval via
/// [reconcile_tail] for L/2.2. Other profiles stay quarantined.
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
        file: File,
        scope: Ref,
        owner: A,
        limits: Limits,
    ) -> Result<Self, FrameError> {
        Self::recover(file, scope, None, owner, limits, None)
    }

    /// Recover L/2.1 using one independently approved generation. The host
    /// verifies the live deployment and evidence before open and every retry.
    /// No definition or capability can be inferred from file contents.
    ///
    /// # Errors
    /// Rejects unbound or changed generations and all errors of [Self::open].
    pub fn open_bound(
        file: File,
        trusted: Generation,
        owner: A,
        limits: Limits,
    ) -> Result<Self, FrameError> {
        if trusted.definition().is_none() {
            return Err(FrameError::Invalid);
        }
        Self::recover(
            file,
            trusted.scope().clone(),
            Some(trusted),
            owner,
            limits,
            None,
        )
    }

    fn recover(
        mut file: File,
        scope: Ref,
        generation: Option<Generation>,
        mut owner: A,
        limits: Limits,
        history: Option<&mut History>,
    ) -> Result<Self, FrameError> {
        file.try_lock().map_err(|_| FrameError::File)?;
        let trusted = owner.load(&scope)?;
        if trusted.scope != scope ||
            trusted.generation != generation ||
            trusted.resolutions != history.is_some()
        {
            return Err(FrameError::Untrusted);
        }
        let (journal, length) =
            replay(&mut file, &trusted, limits, history, None)?;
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
            length,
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
        self.verify_head()?;
        match &self.anchor.generation {
            Some(trusted) if trusted == generation => {},
            None if generation.definition().is_none() => {},
            _ => return Err(FrameError::Invalid),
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
        self.append(&record, &Phase::Accept(None))?;
        self.journal.publish(record);
        self.fenced = false;
        Ok(result)
    }

    fn verify_head(&self) -> Result<(), FrameError> {
        if self.fenced ||
            self.owner.load(&self.anchor.scope)? != self.anchor ||
            self.file.metadata()?.len() != self.length
        {
            return Err(FrameError::Untrusted);
        }
        Ok(())
    }

    fn append(
        &mut self,
        record: &Accepted,
        phase: &Phase,
    ) -> Result<(), FrameError> {
        let (frame, digest) = codec::encode(&self.anchor, record, phase)?;
        let length = self
            .length
            .checked_add(
                u64::try_from(frame.len()).map_err(|_| FrameError::Limit)?,
            )
            .filter(|length| *length <= self.max_bytes)
            .ok_or(FrameError::Limit)?;
        let next = Anchor {
            sequence: record.version.get(),
            digest,
            ..self.anchor.clone()
        };
        self.fenced = true;
        if self.anchor.resolutions {
            self.owner.retain_proposal(&self.anchor, &next, &frame)?;
        }
        #[cfg(test)]
        interruption::visit(0);
        self.file.write_all(&frame)?;
        #[cfg(test)]
        interruption::visit(1);
        self.file.sync_all()?;
        #[cfg(test)]
        interruption::visit(2);
        self.owner.advance(&self.anchor, &next)?;
        #[cfg(test)]
        interruption::visit(3);
        self.length = length;
        self.anchor = next;
        Ok(())
    }
}

// The caller owns the exclusive lock and binds the profile to the anchor.
fn replay(
    file: &mut File,
    trusted: &Anchor,
    limits: Limits,
    mut history: Option<&mut History>,
    acknowledged: Option<&Anchor>,
) -> Result<(LocalJournal, u64), FrameError> {
    let metadata = file.metadata()?;
    if !metadata.is_file() ||
        limits.bytes == 0 ||
        metadata.len() > limits.bytes ||
        limits.members > codec::MAX_MEMBERS
    {
        return Err(FrameError::Limit);
    }
    if usize::try_from(trusted.sequence).map_err(|_| FrameError::Limit)? >
        limits.records
    {
        return Err(FrameError::Limit);
    }
    let scope = trusted.scope.clone();
    let mut cursor = Anchor::initial(scope.clone(), trusted.incarnation)?;
    cursor.generation = trusted.generation.clone();
    cursor.resolutions = history.is_some();
    let mut journal =
        LocalJournal::new(scope, limits.records, limits.members)?;
    file.rewind()?;
    let mut source = Read::take(&mut *file, metadata.len());
    for _ in 0..trusted.sequence {
        let (record, phase, next) = codec::decode(
            &mut source,
            &cursor,
            trusted.epoch,
            limits.members,
        )?;
        if let Some(head) = acknowledged &&
            next.sequence == trusted.sequence &&
            (cursor.sequence != head.sequence ||
                cursor.digest != head.digest ||
                next.epoch != head.epoch)
        {
            return Err(FrameError::Untrusted);
        }
        let result = if let Some(state) = history.as_deref() {
            state.prepare(&journal, &journal.head(), &record, &phase)?
        } else {
            journal.prepare(
                &journal.head(),
                &record.operation,
                &record.generation,
                &record.members,
            )?
        };
        if result.replayed || result.version != record.version {
            return Err(FrameError::Invalid);
        }
        if let Some(state) = history.as_deref_mut() {
            state.publish(&mut journal, record, phase);
        } else {
            journal.publish(record);
        }
        cursor = next;
    }
    if !super::checks::at_anchor(
        cursor.sequence,
        trusted.sequence,
        source.limit(),
        file.read(&mut [0])? != 0,
        cursor.digest == trusted.digest,
    ) {
        return Err(FrameError::Untrusted);
    }
    Ok((journal, metadata.len()))
}
