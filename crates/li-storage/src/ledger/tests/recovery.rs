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
    assert!(ledger.memory().outbox(id).is_none());
    assert!(ledger.memory().materialization(id).is_none());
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

fn revert_decision() -> ResolutionCommand {
    ResolutionCommand::Revert {
        transaction: TransactionId(2),
        mode: RevertMode::Strict,
    }
}

fn successor() -> TestResult<ResolutionCommand> {
    let (inference, decision) = inference_and_decision(
        3,
        ObservationId(1),
        DecisionAction::RejectNoise,
    )?;
    Ok(ResolutionCommand::CommitResolution {
        inference,
        decision,
        created_identity: None,
    })
}

#[test]
fn reverting_superseded_decision_preserves_original_interval() -> TestResult {
    let mut ledger = resolved()?;
    ledger.commit_envelope(envelope(3, 2, vec![successor()?])?)?;
    ledger.commit_envelope(envelope(4, 3, vec![revert_decision()])?)?;
    let reopened = Ledger::open(ledger.into_backend())?;
    for (cut, expected) in [(2, 2), (3, 3), (4, 3)] {
        let version = CommitVersion::new(cut);
        let memory = reopened.memory();
        assert_eq!(
            memory
                .decisions
                .values()
                .filter(|row| row.validity.contains(version))
                .count(),
            1
        );
        assert_eq!(
            memory
                .decision_as_of(ObservationId(1), version)
                .map(|row| row.id),
            Some(DecisionId(expected))
        );
    }
    Ok(())
}

#[test]
fn reverted_decision_cannot_authorize_new_intents() -> TestResult {
    let mut ledger = resolved()?;
    ledger.commit_envelope(envelope(3, 2, vec![revert_decision()])?)?;
    let mut reopened = Ledger::open(ledger.into_backend())?;
    assert_eq!(
        reopened.commit_envelope(envelope(4, 3, vec![enqueue(4)])?),
        Err(LedgerError::InvalidLineage)
    );
    assert!(reopened.materialization(MaterializationId(4)).is_none());
    Ok(())
}

#[test]
fn closing_decision_fences_pending_intents_from_other_transactions()
-> TestResult {
    for close in [revert_decision(), {
        let (inference, decision) = inference_and_decision(
            4,
            ObservationId(1),
            DecisionAction::RejectNoise,
        )?;
        ResolutionCommand::CommitResolution {
            inference,
            decision,
            created_identity: None,
        }
    }] {
        let mut ledger = resolved()?;
        ledger.commit_envelope(envelope(3, 2, vec![enqueue(4)])?)?;
        ledger.commit_envelope(envelope(4, 3, vec![close])?)?;
        let reopened = Ledger::open(ledger.into_backend())?;
        assert!(reopened.memory().outbox(MaterializationId(4)).is_none());
        assert!(reopened.materialization(MaterializationId(4)).is_none());
        assert_eq!(reopened.high_watermarks().materialization, 4);
    }
    Ok(())
}

#[test]
fn closure_and_new_intent_for_same_decision_cannot_commit_together()
-> TestResult {
    for close in [revert_decision(), successor()?] {
        for commands in
            [vec![close.clone(), enqueue(4)], vec![enqueue(4), close]]
        {
            let mut ledger = resolved()?;
            assert_eq!(
                ledger.commit_envelope(envelope(3, 2, commands)?),
                Err(LedgerError::InvalidLineage)
            );
            assert_eq!(ledger.current_version(), CommitVersion::new(2));
        }
    }
    Ok(())
}

#[test]
fn cascade_fences_intents_of_transitive_dependents_in_same_envelope()
-> TestResult {
    let mut ledger = Ledger::open(MemoryKvBackend::new())?;
    ledger.commit_envelope(evidence()?)?;
    let (inference, decision) = inference_and_decision(
        2,
        ObservationId(1),
        DecisionAction::CreateIdentity,
    )?;
    ledger.commit_envelope(CommandEnvelope::new(
        TransactionId(2),
        CommitVersion::new(1),
        key(2)?,
        Timestamp::UNIX_EPOCH,
        vec![TransactionId(1)],
        vec![ResolutionCommand::CommitResolution {
            inference,
            decision,
            created_identity: Some(IdentityId(7)),
        }],
    )?)?;
    let cascade = ResolutionCommand::Revert {
        transaction: TransactionId(1),
        mode: RevertMode::Cascade,
    };
    assert_eq!(
        ledger.commit_envelope(envelope(3, 2, vec![enqueue(3), cascade])?),
        Err(LedgerError::InvalidLineage)
    );
    assert_eq!(ledger.high_watermarks().materialization, 0);
    ledger.commit_envelope(envelope(3, 2, vec![enqueue(3)])?)?;
    assert!(ledger.materialization(MaterializationId(3)).is_some());
    Ok(())
}

#[test]
fn cascade_restart_preserves_historical_receipts_and_unrelated_branches()
-> TestResult {
    let mut ledger = resolved()?;
    let effect = MaterializationId(8);
    ledger.commit_envelope(CommandEnvelope::new(
        TransactionId(3),
        CommitVersion::new(2),
        key(3)?,
        Timestamp::UNIX_EPOCH,
        vec![TransactionId(2)],
        vec![enqueue(effect.0)],
    )?)?;
    ledger.commit_envelope(CommandEnvelope::new(
        TransactionId(4),
        CommitVersion::new(3),
        key(4)?,
        Timestamp::UNIX_EPOCH,
        vec![TransactionId(3)],
        vec![ResolutionCommand::Materialized {
            materialization: effect,
            decision: DecisionId(2),
        }],
    )?)?;
    ledger.commit_envelope(envelope(
        5,
        4,
        vec![ResolutionCommand::PersistObservation(observation(2, None)?)],
    )?)?;
    let mut ledger = Ledger::open(ledger.into_backend())?;
    assert_eq!(
        ledger.commit_envelope(envelope(6, 5, vec![revert_decision()])?),
        Err(LedgerError::ActiveDependents)
    );
    assert_eq!(
        ledger.materialization(effect).map(|row| row.completed),
        Some(true)
    );

    let cascade = envelope(
        6,
        5,
        vec![ResolutionCommand::Revert {
            transaction: TransactionId(2),
            mode: RevertMode::Cascade,
        }],
    )?;
    ledger.commit_envelope(cascade.clone())?;
    let mut reopened = Ledger::open(ledger.into_backend())?;
    assert!(reopened.commit_envelope(cascade)?.replayed);
    assert_eq!(reopened.current_version(), CommitVersion::new(6));
    let memory = reopened.memory();
    assert_eq!(
        memory
            .transactions()
            .iter()
            .map(|record| record.active)
            .collect::<Vec<_>>(),
        [true, false, false, false, true, true]
    );
    assert!(memory.observation(ObservationId(2)).is_some());
    assert_eq!(memory.receipts.len(), 1);
    assert_eq!(
        memory.receipts.first().map(|row| row.materialization),
        Some(effect)
    );
    assert!(memory.outbox(effect).is_none());
    assert_eq!(memory.high_watermarks().materialization, 8);
    for cut in 0..=6 {
        assert_eq!(
            memory
                .decision_as_of(ObservationId(1), CommitVersion::new(cut))
                .map(|record| record.id),
            (2..6).contains(&cut).then_some(DecisionId(2))
        );
    }
    Ok(())
}

fn merge_with_support(id: u64) -> TestResult<Vec<ResolutionCommand>> {
    Ok(vec![
        ResolutionCommand::CreateIdentity {
            identity: IdentityId(9),
            created_at: Timestamp::UNIX_EPOCH,
        },
        ResolutionCommand::merge(
            DecisionId(10),
            IdentityId(7),
            IdentityId(9),
            vec![DecisionId(id)],
            1,
            1,
        )?,
    ])
}

#[test]
fn merge_cannot_support_itself_or_use_retracted_associations_on_restart()
-> TestResult {
    for close in [None, Some(revert_decision()), Some(successor()?)] {
        let mut ledger = resolved()?;
        let (transaction, support) = if let Some(close) = close {
            ledger.commit_envelope(envelope(3, 2, vec![close])?)?;
            (4, 2)
        } else {
            (3, 10)
        };
        let mut reopened = Ledger::open(ledger.into_backend())?;
        let command = envelope(
            transaction,
            transaction - 1,
            merge_with_support(support)?,
        )?;
        assert_eq!(
            reopened.commit_envelope(command.clone()),
            Err(LedgerError::InvalidMerge)
        );
        assert!(reopened.memory().canonical(IdentityId(9)).is_none());
        let mut backend = reopened.into_backend();
        backend.apply_transaction(&[KvOp::Put {
            cf: ColumnFamily::ResolutionLedger,
            key: durable_key(CommitVersion::new(transaction)).to_vec(),
            value: serialize(&command)?,
        }])?;
        assert!(matches!(
            Ledger::open(backend),
            Err(LedgerError::InvalidMerge)
        ));
    }
    Ok(())
}

#[test]
fn merge_requires_support_to_survive_the_entire_commit() -> TestResult {
    for close in [revert_decision(), successor()?] {
        for close_first in [false, true] {
            let mut commands = merge_with_support(2)?;
            if close_first {
                commands =
                    std::iter::once(close.clone()).chain(commands).collect();
            } else {
                commands.push(close.clone());
            }
            let mut ledger = resolved()?;
            assert_eq!(
                ledger.commit_envelope(envelope(3, 2, commands)?),
                Err(LedgerError::InvalidMerge)
            );
            assert_eq!(ledger.current_version(), CommitVersion::new(2));
        }
    }
    let mut ledger = resolved()?;
    ledger.commit_envelope(envelope(3, 2, merge_with_support(2)?)?)?;
    assert_eq!(
        Ledger::open(ledger.into_backend())?
            .memory()
            .canonical(IdentityId(9)),
        Some(IdentityId(7))
    );
    Ok(())
}

#[test]
fn scalar_checks_match_independent_boundary_oracles() {
    let ids = [0, 1, 2, u64::MAX - 1, u64::MAX];
    for prior in ids {
        for next in ids {
            let history = std::collections::BTreeSet::from([prior, next]);
            assert_eq!(Some(&checks::issued(prior, next)), history.last());
            for current in [false, true] {
                for pending in [false, true] {
                    assert_eq!(
                        checks::unissued(current, pending),
                        (current, pending) == (false, false)
                    );
                    let mut allowed = std::collections::BTreeSet::new();
                    if current || pending {
                        allowed.insert(next);
                    }
                    allowed.remove(&prior);
                    assert_eq!(
                        checks::supports(prior, next, current, pending),
                        allowed.contains(&next)
                    );
                }
            }
            for epoch in ids {
                for prior_epoch in ids {
                    for ceiling in ids {
                        let successor =
                            u128::from(prior) + 1 == u128::from(next);
                        let epoch_allowed = (1..=ceiling).contains(&epoch) &&
                            epoch >= prior_epoch;
                        assert_eq!(
                            checks::follows(
                                prior,
                                next,
                                prior_epoch,
                                epoch,
                                ceiling
                            ),
                            successor && epoch_allowed
                        );
                    }
                }
            }
            for remaining in ids {
                for extra in [false, true] {
                    for digest in [false, true] {
                        let observation = (prior, remaining, extra, digest);
                        assert_eq!(
                            checks::at_anchor(
                                prior, next, remaining, extra, digest
                            ),
                            observation == (next, 0, false, true)
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn historical_membership_matches_independent_cut_ranges() {
    let cuts = [0, 1, 2, u64::MAX - 1, u64::MAX];
    for start in cuts {
        for cut in cuts {
            for end in cuts.into_iter().map(Some).chain([None]) {
                let oracle = end.map_or_else(
                    || (start..).contains(&cut),
                    |limit| (start..limit).contains(&cut),
                );
                assert_eq!(checks::visible(start, end, cut), oracle);
            }
        }
    }
}

#[test]
fn reconciliation_matches_widened_successor_only_for_current_writer() {
    let ids = [0, 1, 2, u64::MAX - 1, u64::MAX];
    for sequence in ids {
        for proposed in ids {
            for epoch in ids {
                for writer in ids {
                    let expected = if u128::from(sequence) + 1 ==
                        u128::from(proposed) &&
                        writer == epoch &&
                        writer > 0
                    {
                        u64::try_from(u128::from(writer) + 1).ok()
                    } else {
                        None
                    };
                    assert_eq!(
                        checks::reconciled_epoch(
                            sequence, proposed, epoch, writer
                        ),
                        expected
                    );
                }
            }
        }
    }
}
