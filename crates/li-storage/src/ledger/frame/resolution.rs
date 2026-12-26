//! L/2.2 resolution and correction use cases.
use std::fs::File;

use li_core::CommitVersion;
use li_core::scoped::{Generation, Ref};

use super::history::MAX_INFLUENCES;
use super::{
    Accepted, AnchorStore, CommitResult, Correction, FileJournal, FrameError,
    History, Limits, LocalHead, Outcome, Phase, Revision, codec,
};

/// Private L/2.2 journal for the co-reference-first-v1 query.
///
/// # Owner obligations
///
/// Every call and borrowed result must stay inside the trusted owner's live
/// authorization fence for the entire history, including declined requests,
/// retries, negative reads, discarded influences and destinations. The
/// owner serializes revocation and cancellation with reads and sync. It must
/// authenticate the closed generation manifest, stable caller and purpose
/// namespace, and any separate administrative review basis. A changed input,
/// manifest or approval invalidates the whole file. No narrow reuse.
pub struct ResolutionJournal<A> {
    log: FileJournal<A>,
    history: History,
}
impl<A: AnchorStore> ResolutionJournal<A> {
    /// Recover a dedicated file and direct postings without inference.
    ///
    /// # Errors
    /// Rejects missing or inconsistent L/2.2 anchors, profiles or histories.
    pub fn open(
        file: File,
        trusted: Generation,
        owner: A,
        limits: Limits,
    ) -> Result<Self, FrameError> {
        if trusted.definition().is_none() {
            return Err(FrameError::Invalid);
        }
        let mut history = History::default();
        let log = FileJournal::recover(
            file,
            trusted.scope().clone(),
            Some(trusted),
            owner,
            limits,
            Some(&mut history),
        )?;
        Ok(Self { log, history })
    }

    /// Return the current session token.
    ///
    /// # Errors
    /// Refuses a fenced writer or stale anchor.
    pub fn head(&self) -> Result<LocalHead, FrameError> {
        self.log.verify_head()?;
        Ok(self.log.head())
    }

    /// Accept a sealed operation before inference.
    ///
    /// # Errors
    /// Refuses stale, conflicting, malformed or oversized submissions.
    pub fn accept(
        &mut self,
        expected: &LocalHead,
        operation: &Ref,
        generation: &Generation,
        members: &[Ref],
    ) -> Result<CommitResult, FrameError> {
        self.admit(expected, operation, generation, members, None)
    }

    /// Bind one current predecessor and a fresh review basis.
    ///
    /// # Errors
    /// Refuses changed evidence, reused reviews and all acceptance errors.
    pub fn accept_correction(
        &mut self,
        expected: &LocalHead,
        operation: &Ref,
        generation: &Generation,
        members: &[Ref],
        correction: Correction,
    ) -> Result<CommitResult, FrameError> {
        self.admit(expected, operation, generation, members, Some(correction))
    }

    fn admit(
        &mut self,
        expected: &LocalHead,
        operation: &Ref,
        generation: &Generation,
        members: &[Ref],
        correction: Option<Correction>,
    ) -> Result<CommitResult, FrameError> {
        self.log.verify_head()?;
        if self.log.anchor.generation.as_ref() != Some(generation) {
            return Err(FrameError::Untrusted);
        }
        if members.len() > codec::MAX_MEMBERS {
            return Err(FrameError::Limit);
        }
        self.commit(
            expected,
            Accepted {
                version: CommitVersion::ZERO,
                operation: operation.clone(),
                generation: generation.clone(),
                members: members.into(),
            },
            Phase::Accept(correction),
        )
    }

    /// Publish or exactly retry a terminal marginal answer.
    ///
    /// # Errors
    /// Rejects missing or retired acceptances, changed membership or
    /// conflicting results. A barrier failure requires owner reconciliation.
    pub fn resolve(
        &mut self,
        expected: &LocalHead,
        operation: &Ref,
        outcome: Outcome,
    ) -> Result<CommitResult, FrameError> {
        self.log.verify_head()?;
        if outcome.members.len() > codec::MAX_MEMBERS ||
            outcome.influences.len() > MAX_INFLUENCES
        {
            return Err(FrameError::Limit);
        }
        let record = Accepted {
            version: CommitVersion::ZERO,
            operation: operation.clone(),
            generation: self
                .log
                .anchor
                .generation
                .clone()
                .ok_or(FrameError::Untrusted)?,
            members: outcome.members.iter().map(|(r, _)| r.clone()).collect(),
        };
        self.commit(expected, record, Phase::Resolve(outcome))
    }

    fn commit(
        &mut self,
        expected: &LocalHead,
        mut record: Accepted,
        phase: Phase,
    ) -> Result<CommitResult, FrameError> {
        let result = self.history.prepare(
            &self.log.journal,
            expected,
            &record,
            &phase,
        )?;
        if !result.replayed {
            record.version = result.version;
            self.log.append(&record, &phase)?;
            self.history.publish(&mut self.log.journal, record, phase);
            self.log.fenced = false;
        }
        Ok(result)
    }

    fn verify(&self, pin: &Ref) -> Result<(), FrameError> {
        self.log.verify_head()?;
        if pin.tenant() != self.log.anchor.scope.tenant() {
            return Err(FrameError::Invalid);
        }
        Ok(())
    }

    /// Inspect a current result under whole-history access.
    ///
    /// # Errors
    /// Rejects retired operations, foreign tenants and untrusted heads.
    pub fn current(&self, op: &Ref) -> Result<Option<&Revision>, FrameError> {
        self.verify(op)?;
        self.history.current(op)
    }

    /// Inspect an immutable operation at a historical cut.
    ///
    /// # Errors
    /// Rejects future cuts, foreign tenants and untrusted heads.
    pub fn as_of(
        &self,
        op: &Ref,
        cut: CommitVersion,
    ) -> Result<Option<&Revision>, FrameError> {
        self.verify(op)?;
        if cut.get() > self.log.anchor.sequence {
            return Err(FrameError::Invalid);
        }
        Ok(self.history.revisions.get(op).filter(|r| {
            crate::ledger::checks::visible(
                r.version.get(),
                self.history.closed.get(op).copied().map(CommitVersion::get),
                cut.get(),
            )
        }))
    }

    /// Invalidate every cut for any change including an empty selector.
    ///
    /// # Errors
    /// Rejects foreign tenants and untrusted heads.
    pub fn affected(
        &self,
        input: &Ref,
    ) -> Result<&[CommitVersion], FrameError> {
        self.verify(input)?;
        Ok(&self.history.cuts)
    }

    /// Direct mentions for private audit. Absence never implies independence.
    ///
    /// # Errors
    /// Rejects foreign tenants and untrusted heads.
    pub fn direct_mentions(
        &self,
        input: &Ref,
    ) -> Result<&[CommitVersion], FrameError> {
        self.verify(input)?;
        Ok(self.history.postings.get(input).map_or(&[], Vec::as_slice))
    }
}
