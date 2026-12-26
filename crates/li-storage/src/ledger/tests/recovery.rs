//! Reopen the persisted prefix at each interruption without provider or host
//! calls.

use super::*;

type TestResult<T = ()> = Result<T, Box<dyn std::error::Error>>;
type Ledger = DurableLedger<MemoryKvBackend>;

fn evidence() -> TestResult<CommandEnvelope> {
    Ok(envelope(
        1,
        0,
        vec![ResolutionCommand::PersistObservation(observation(1, None)?)],
    )?)
}

fn enqueue(id: u64) -> ResolutionCommand {
    ResolutionCommand::EnqueueMaterialization {
        materialization: MaterializationId(id),
        decision: DecisionId(2),
        relation: HostRelation::Occur {
            event: li_core::EventId(1),
            physical: li_core::PhysicalNodeId(1),
        },
    }
}

fn resolved() -> TestResult<Ledger> {
    let mut ledger = Ledger::open(MemoryKvBackend::new())?;
    ledger.commit_envelope(evidence()?)?;
    let (inference, decision) = inference_and_decision(
        2,
        ObservationId(1),
        DecisionAction::CreateIdentity,
    )?;
    ledger.commit_envelope(envelope(
        2,
        1,
        vec![
            ResolutionCommand::CommitResolution {
                inference,
                decision,
                created_identity: Some(IdentityId(7)),
            },
            enqueue(3),
        ],
    )?)?;
    Ok(ledger)
}

fn reverted(id: u64, mode: RevertMode) -> TestResult<Ledger> {
    let mut ledger = resolved()?;
    ledger.commit_envelope(envelope(3, 2, vec![enqueue(id)])?)?;
    ledger.commit_envelope(envelope(
        4,
        3,
        vec![ResolutionCommand::Revert {
            transaction: TransactionId(3),
            mode,
        }],
    )?)?;
    assert!(ledger.materialization(MaterializationId(id)).is_none());
    Ok(Ledger::open(ledger.into_backend())?)
}

#[test]
fn issuance_survives_reversal_and_restart() -> TestResult {
    for mode in [RevertMode::Strict, RevertMode::Cascade] {
        for issued in [4, 9, u64::MAX - 1, u64::MAX] {
            let mut ledger = reverted(issued, mode)?;
            let marks = ledger.high_watermarks();
            assert_eq!(
                marks,
                LedgerHighWatermarks {
                    transaction: 4,
                    inference: 2,
                    decision: 2,
                    identity: 7,
                    materialization: issued,
                }
            );
            if let Some(next) = marks.materialization.checked_add(1) {
                ledger.commit_envelope(envelope(
                    5,
                    4,
                    vec![enqueue(next)],
                )?)?;
                assert!(next > issued);
                assert_eq!(
                    Ledger::open(ledger.into_backend())?
                        .high_watermarks()
                        .materialization,
                    next
                );
            }
        }
    }
    Ok(())
}

#[test]
fn explicit_reuse_of_a_reverted_key_is_forbidden_even_below_maximum()
-> TestResult {
    let mut ledger = reverted(1, RevertMode::Strict)?;
    let replay = ledger.commit_envelope(envelope(3, 2, vec![enqueue(1)])?)?;
    assert!(replay.replayed);
    assert_eq!(
        ledger.commit_envelope(envelope(5, 4, vec![enqueue(1)])?),
        Err(LedgerError::DuplicateMaterialization(MaterializationId(1)))
    );
    assert!(ledger.materialization(MaterializationId(1)).is_none());
    assert_eq!(ledger.current_version(), CommitVersion::new(4));
    Ok(())
}

#[test]
fn evidence_only_restart_requires_original_key_and_payload() -> TestResult {
    let mut ledger = Ledger::open(MemoryKvBackend::new())?;
    let original = ledger.commit_envelope(evidence()?)?;
    let mut reopened = Ledger::open(ledger.into_backend())?;
    let retry = reopened.commit_envelope(evidence()?)?;
    assert!(retry.replayed);
    assert_eq!(retry.version, original.version);
    assert_eq!(
        reopened.commit_envelope(envelope(
            1,
            0,
            vec![ResolutionCommand::PersistObservation(observation(2, None)?),]
        )?),
        Err(LedgerError::IdempotencyCollision)
    );
    assert_eq!(
        reopened.commit_envelope(envelope(
            2,
            1,
            vec![ResolutionCommand::PersistObservation(observation(1, None)?),]
        )?),
        Err(LedgerError::ImmutableObservation(ObservationId(1)))
    );
    assert_eq!(reopened.memory().transactions().len(), 1);
    Ok(())
}

#[test]
fn association_cannot_claim_an_existing_merge_decision() -> TestResult {
    let mut ledger = resolved()?;
    ledger.commit_envelope(envelope(
        3,
        2,
        vec![
            ResolutionCommand::CreateIdentity {
                identity: IdentityId(9),
                created_at: Timestamp::UNIX_EPOCH,
            },
            ResolutionCommand::merge(
                DecisionId(4),
                IdentityId(7),
                IdentityId(9),
                vec![],
                1,
                1,
            )?,
        ],
    )?)?;
    let (inference, decision) =
        inference_and_decision(4, ObservationId(1), DecisionAction::Abstain)?;
    assert_eq!(
        ledger.commit_envelope(envelope(
            4,
            3,
            vec![ResolutionCommand::CommitResolution {
                inference,
                decision,
                created_identity: None,
            },]
        )?),
        Err(LedgerError::DuplicateRecord)
    );
    Ok(())
}
