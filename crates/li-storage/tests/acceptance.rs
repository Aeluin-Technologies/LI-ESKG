//! Single-owner operation admission and immutable retry witnesses.

use li_core::scoped::{Generation, Issuer, Kind, Ref, ScopeError};
use li_storage::ledger::acceptance::{AdmissionError, LocalJournal};

type TestResult = Result<(), Box<dyn std::error::Error>>;

fn reference(
    kind: Kind,
    key: &str,
    revision: &str,
) -> Result<Ref, ScopeError> {
    Ref::new(
        "tenant",
        Issuer::new("owner", "installation", "workspace", "caller-purpose")?,
        kind,
        key,
        revision,
    )
}

#[test]
fn evidence_only_resume_survives_writer_rotation_and_rejects_conflicts()
-> TestResult {
    let scope = reference(Kind::Scope, "owner", "view")?;
    let generation = Generation::new(
        scope.clone(),
        reference(Kind::Generation, "solver", "1")?,
    )?;
    let op = reference(Kind::Operation, "client", "request")?;
    let first = reference(Kind::Observation, "a", "1")?;
    let second = reference(Kind::Observation, "b", "1")?;
    let members = [first.clone(), second.clone()];
    let mut journal = LocalJournal::new(scope, 2, 2)?;
    let old = journal.head();
    let accepted = journal.accept(&old, &op, &generation, &members)?;
    assert!(!accepted.replayed);
    assert_eq!(
        journal.accept(&old, &op, &generation, &members)?.version,
        accepted.version
    );
    assert!(journal.accept(&old, &op, &generation, &members)?.replayed);
    let next = reference(Kind::Operation, "other", "request")?;
    assert_eq!(
        journal.accept(&old, &next, &generation, &members),
        Err(AdmissionError::Stale)
    );
    journal.rotate_writer();
    assert_eq!(
        journal.accept(&old, &op, &generation, &members),
        Err(AdmissionError::Expired)
    );
    let head = journal.head();
    assert!(journal.accept(&head, &op, &generation, &members)?.replayed);
    assert_eq!(
        journal.accept(&head, &op, &generation, &[second, first]),
        Err(AdmissionError::Conflict)
    );
    let changed = reference(Kind::Operation, "client", "changed")?;
    assert_eq!(
        journal.accept(&head, &changed, &generation, &members),
        Err(AdmissionError::Conflict)
    );
    let successor = Generation::new(
        generation.scope().clone(),
        reference(Kind::Generation, "solver", "2")?,
    )?;
    assert_eq!(
        journal.accept(&head, &op, &successor, &members),
        Err(AdmissionError::Conflict)
    );
    assert_eq!(journal.accepted().count(), 1);
    journal.accept(&head, &next, &generation, &members)?;
    assert_eq!(journal.accepted().count(), 2);
    assert!(journal.accept(&head, &op, &generation, &members)?.replayed);
    Ok(())
}

#[test]
fn reject_foreign_heads_malformed_members_and_other_views_before_publication()
-> TestResult {
    let scope = reference(Kind::Scope, "owner", "view")?;
    let generation = Generation::new(
        scope.clone(),
        reference(Kind::Generation, "solver", "1")?,
    )?;
    let op = reference(Kind::Operation, "client", "request")?;
    let first = reference(Kind::Observation, "a", "1")?;
    let second = reference(Kind::Observation, "a", "2")?;
    let members = [first.clone()];
    let mut journal = LocalJournal::new(scope.clone(), 1, 2)?;
    let other = LocalJournal::new(scope, 1, 2)?;
    assert_eq!(
        journal.accept(&other.head(), &op, &generation, &members),
        Err(AdmissionError::Expired)
    );
    let head = journal.head();
    let foreign =
        Ref::new("other", op.issuer().clone(), Kind::Observation, "x", "1")?;
    for invalid in [
        vec![],
        vec![first.clone(), first.clone()],
        vec![first.clone(), second],
        vec![op.clone()],
        vec![foreign],
    ] {
        assert_eq!(
            journal.accept(&head, &op, &generation, &invalid),
            Err(AdmissionError::Invalid)
        );
    }
    assert_eq!(journal.accepted().count(), 0);
    journal.accept(&head, &op, &generation, &members)?;
    let narrower = Generation::new(
        reference(Kind::Scope, "owner", "narrow")?,
        generation.bundle().clone(),
    )?;
    assert_eq!(
        journal.accept(&head, &op, &narrower, &members),
        Err(AdmissionError::Invalid)
    );
    let other = reference(Kind::Operation, "other", "request")?;
    assert_eq!(
        journal.accept(&journal.head(), &other, &generation, &members),
        Err(AdmissionError::Capacity)
    );
    Ok(())
}
