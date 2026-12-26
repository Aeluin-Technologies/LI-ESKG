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

#[derive(Default)]
struct LostAck {
    inner: MemoryKvBackend,
    lost: bool,
}

impl KvBackend for LostAck {
    fn get(
        &self,
        cf: ColumnFamily,
        key: &[u8],
    ) -> Result<Option<Vec<u8>>, StorageError> {
        self.inner.get(cf, key)
    }

    fn prefix_scan(
        &self,
        cf: ColumnFamily,
        prefix: &[u8],
    ) -> Result<Vec<crate::traits::KvRecord>, StorageError> {
        self.inner.prefix_scan(cf, prefix)
    }

    fn apply_transaction(
        &mut self,
        batch: &[KvOp],
    ) -> Result<(), StorageError> {
        self.inner.apply_transaction(batch)?;
        if !self.lost {
            self.lost = true;
            return Err(StorageError::TransactionFailed);
        }
        Ok(())
    }
}

#[test]
fn ambiguous_commit_blocks_overwrite_until_verified_reopen() -> TestResult {
    let mut ledger = DurableLedger::open(LostAck::default())?;
    assert_eq!(
        ledger.commit_envelope(evidence()?),
        Err(LedgerError::Storage(StorageError::TransactionFailed))
    );
    assert_eq!(ledger.high_watermarks(), LedgerHighWatermarks::default());
    let alternative = envelope(
        2,
        0,
        vec![ResolutionCommand::PersistObservation(observation(2, None)?)],
    )?;
    assert!(matches!(
        ledger.commit_envelope(alternative),
        Err(LedgerError::Storage(_))
    ));
    let mut reopened = DurableLedger::open(ledger.into_backend())?;
    assert!(reopened.commit_envelope(evidence()?)?.replayed);
    assert_eq!(reopened.memory().transactions().len(), 1);
    Ok(())
}

#[test]
fn rejects_bypassed_constructors_trailing_data_and_gaps() -> TestResult {
    let mut trailing = serialize(&evidence()?)?;
    trailing.push(0);
    for (version, value) in [
        (1, trailing),
        (
            1,
            serialize(&(
                TransactionId(1),
                CommitVersion::ZERO,
                [0u8; 16],
                Timestamp::UNIX_EPOCH,
                Vec::<TransactionId>::new(),
                evidence()?.commands(),
            ))?,
        ),
        (
            1,
            serialize(&(
                TransactionId(1),
                CommitVersion::ZERO,
                key(1)?,
                Timestamp::UNIX_EPOCH,
                Vec::<TransactionId>::new(),
                Vec::<ResolutionCommand>::new(),
            ))?,
        ),
        (2, serialize(&evidence()?)?),
    ] {
        let mut backend = MemoryKvBackend::new();
        backend.apply_transaction(&[KvOp::Put {
            cf: ColumnFamily::ResolutionLedger,
            key: durable_key(CommitVersion::new(version)).to_vec(),
            value,
        }])?;
        assert!(matches!(
            Ledger::open(backend),
            Err(LedgerError::CorruptDurableLog)
        ));
    }
    Ok(())
}

#[test]
fn receipt_replay_is_exactly_once_and_missing_confirmation_stays_pending()
-> TestResult {
    let mut ledger = Ledger::open(resolved()?.into_backend())?;
    let id = MaterializationId(3);
    assert_eq!(
        ledger.materialization(id).map(|row| row.completed),
        Some(false)
    );
    let receipt = ResolutionCommand::Materialized {
        materialization: id,
        decision: DecisionId(2),
    };
    assert_eq!(
        ledger.commit_envelope(envelope(
            3,
            2,
            vec![receipt.clone(), receipt.clone()]
        )?),
        Err(LedgerError::InvalidReceipt)
    );
    let record = envelope(3, 2, vec![receipt])?;
    ledger.commit_envelope(record.clone())?;
    let mut reopened = Ledger::open(ledger.into_backend())?;
    assert!(reopened.commit_envelope(record)?.replayed);
    assert_eq!(reopened.memory().receipts.len(), 1);
    assert_eq!(
        reopened.materialization(id).map(|row| row.completed),
        Some(true)
    );
    Ok(())
}

#[test]
fn ambiguous_receipt_cannot_be_redispatched_from_a_stale_outbox() -> TestResult
{
    let mut ledger = DurableLedger::open(LostAck {
        inner: resolved()?.into_backend(),
        lost: false,
    })?;
    let id = MaterializationId(3);
    let receipt = envelope(
        3,
        2,
        vec![ResolutionCommand::Materialized {
            materialization: id,
            decision: DecisionId(2),
        }],
    )?;
    assert_eq!(
        ledger.commit_envelope(receipt.clone()),
        Err(LedgerError::Storage(StorageError::TransactionFailed))
    );
    assert!(ledger.materialization(id).is_none());
    let mut reopened = DurableLedger::open(ledger.into_backend())?;
    assert!(reopened.commit_envelope(receipt)?.replayed);
    assert_eq!(
        reopened.materialization(id).map(|row| row.completed),
        Some(true)
    );
    Ok(())
}

#[test]
fn issuance_matches_full_history_across_sparse_reversal_schedules()
-> TestResult {
    // Every nonzero stride permutes the 31 residues. The independent oracle
    // stores every issued key, regardless of outbox or transaction status.
    for stride in 1_u64..31 {
        let mut ledger = resolved()?;
        let mut history = std::collections::BTreeSet::from([3]);
        let mut transaction = 3;
        for position in 0..31 {
            let effect = 4 + (position * stride) % 31;
            let issued = transaction;
            let original =
                envelope(issued, issued - 1, vec![enqueue(effect)])?;
            ledger.commit_envelope(original.clone())?;
            history.insert(effect);
            transaction += 1;
            let revert = (position + stride) % 3 != 0;
            if revert {
                ledger.commit_envelope(envelope(
                    transaction,
                    transaction - 1,
                    vec![ResolutionCommand::Revert {
                        transaction: TransactionId(issued),
                        mode: RevertMode::Strict,
                    }],
                )?)?;
                transaction += 1;
            }
            ledger = Ledger::open(ledger.into_backend())?;
            assert_eq!(
                history.last().copied(),
                Some(ledger.high_watermarks().materialization)
            );
            assert!(ledger.commit_envelope(original)?.replayed);
            assert_eq!(
                ledger.materialization(MaterializationId(effect)).is_none(),
                revert
            );
            assert_eq!(
                ledger.commit_envelope(envelope(
                    transaction,
                    transaction - 1,
                    vec![enqueue(effect)]
                )?),
                Err(LedgerError::DuplicateMaterialization(MaterializationId(
                    effect
                )))
            );
        }
    }
    Ok(())
}
