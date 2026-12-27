//! Whole-history owner operations. Neither function grants a reader lease.
use std::fs::File;

use li_core::scoped::Generation;

use super::{Anchor, AnchorStore, FrameError, History, Limits, replay};
use crate::ledger::checks;

/// Independent, single-use approval for one specific proposed successor.
/// The owner fences the entire call against concurrent work and revocation.
pub trait TailAuthority: AnchorStore {
    /// Authenticate a previously retained proposed transition, including
    /// its predecessor and exact result digest, independently of this file.
    ///
    /// # Errors
    /// Deny missing, expired, cancelled or superseded approvals.
    fn approved_tail(
        &self,
        acknowledged: &Anchor,
    ) -> Result<Anchor, FrameError>;

    /// Recheck live authority and cancellation, consume the exact approval,
    /// compare the complete acknowledged head and durably install the
    /// successor with a fresh epoch in one indivisible operation.
    ///
    /// # Errors
    /// Deny stale heads or revoked approvals. A lost reply is indeterminate.
    fn confirm(
        &mut self,
        acknowledged: &Anchor,
        approved: &Anchor,
        next: &Anchor,
    ) -> Result<(), FrameError>;
}

fn head(
    owner: &impl AnchorStore,
    generation: &Generation,
) -> Result<Anchor, FrameError> {
    let head = owner.load(generation.scope())?;
    if !head.resolutions ||
        head.scope != *generation.scope() ||
        generation.definition().is_none() ||
        head.generation.as_ref() != Some(generation)
    {
        return Err(FrameError::Untrusted);
    }
    Ok(head)
}

/// Confirm exactly one independently approved L/2.2 tail after verified
/// replay and a fresh file sync. Requires the same whole-history live fence
/// and private file ownership as [super::ResolutionJournal].
///
/// # Errors
/// Rejects all mismatches without truncation. After any uncertain outcome
/// perform ordinary verified recovery before considering a new approval.
pub fn reconcile_tail(
    mut file: File,
    generation: &Generation,
    owner: &mut impl TailAuthority,
    limits: Limits,
) -> Result<(), FrameError> {
    file.try_lock().map_err(|_| FrameError::File)?;
    let acknowledged = head(owner, generation)?;
    let approved = owner.approved_tail(&acknowledged)?;
    let epoch = checks::reconciled_epoch(
        acknowledged.sequence,
        approved.sequence,
        acknowledged.epoch,
        approved.epoch,
    )
    .ok_or(FrameError::Untrusted)?;
    if approved.scope != acknowledged.scope ||
        approved.generation != acknowledged.generation ||
        approved.incarnation != acknowledged.incarnation ||
        !approved.resolutions
    {
        return Err(FrameError::Untrusted);
    }
    replay(
        &mut file,
        &approved,
        limits,
        Some(&mut History::default()),
        Some(&acknowledged),
    )?;
    file.sync_all()?;
    let next = Anchor {
        epoch,
        ..approved.clone()
    };
    owner.confirm(&acknowledged, &approved, &next)
}

/// Private counts only, never a migration receipt or authority token.
#[derive(Debug, PartialEq, Eq)]
pub struct Inspection {
    /// All accepted operations, including resolved ones.
    pub accepted: usize,
    /// Terminal answers, including historical ones.
    pub resolved: usize,
    /// Answers closed by an administrative successor.
    pub superseded: usize,
}

/// Check a read-only L/2.2 import source and rebuild its indexes privately.
/// The owner must fence the entire inspection under whole-history access.
/// No conversion, writer claim, copy or activation occurs.
///
/// # Errors
/// Rejects incompatible sources, stale anchors and malformed histories.
pub fn inspect_import(
    mut file: File,
    generation: &Generation,
    owner: &impl AnchorStore,
    limits: Limits,
) -> Result<Inspection, FrameError> {
    file.try_lock().map_err(|_| FrameError::File)?;
    let trusted = head(owner, generation)?;
    let mut history = History::default();
    let (journal, _) =
        replay(&mut file, &trusted, limits, Some(&mut history), None)?;
    if head(owner, generation)? != trusted {
        return Err(FrameError::Untrusted);
    }
    Ok(Inspection {
        accepted: journal.accepted().len(),
        resolved: history.revisions.len(),
        superseded: history.closed.len(),
    })
}
