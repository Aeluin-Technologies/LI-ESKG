//! Public contract checks for versioned private identity proposals.

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use li_core::scoped::{
    DefinitionFields, DefinitionPin, Generation, Issuer, Kind, Ref,
};
use li_core::{CommitVersion, ProviderArtifact, ProviderId, SchemaId};
use li_storage::ledger::proposals::{
    Access, Authority, Basis, Decision, Error, PairScore, Partition, Proposal,
    ProposalJournal, Right, Status,
};
use li_storage::{MemoryKvBackend, StorageError};

type Test<T = ()> = Result<T, Box<dyn std::error::Error>>;

fn pin(kind: Kind, key: &str) -> Test<Ref> {
    Ok(Ref::new(
        "tenant",
        Issuer::new("owner", "installation", "workspace", "collection")?,
        kind,
        key,
        "r1",
    )?)
}

fn generation(bundle: &str) -> Test<Generation> {
    let definition = DefinitionPin::new(DefinitionFields {
        source: pin(Kind::Definition, "commit")?,
        namespace: "private",
        ontology: "identity",
        version: "2.0.0",
        symbol_kind: "type",
        symbol_key: "Hypothesis",
        generation: "7",
        deployment: "release",
        profile: "verified",
        archive: [1; 32],
        compiled: [2; 32],
        required: 1,
        evidence: pin(Kind::Payload, "verification")?,
    })?;
    Ok(Generation::new(
        pin(Kind::Scope, "owner-view")?,
        pin(Kind::Generation, bundle)?,
    )?
    .with_definition(definition, "verified", 1)?)
}

fn proposal(key: &str, previous: Option<&Ref>) -> Test<Proposal> {
    Ok(Proposal {
        generation: generation("g1")?,
        operation: pin(Kind::Operation, key)?,
        question: pin(Kind::Identity, "q")?,
        previous: previous.cloned(),
        valid_from: 10,
        valid_until: 80,
        observations: vec![
            pin(Kind::Observation, "a")?,
            pin(Kind::Observation, "b")?,
        ],
        candidates: vec![(0, 1)],
        partitions: vec![
            Partition {
                labels: vec![0, 0],
                probability: 0.75,
            },
            Partition {
                labels: vec![0, 1],
                probability: 0.25,
            },
        ],
        marginals: vec![(0, 1, 0.75)],
        status: Status::Exact,
        omitted_mass_bound: 0.0,
        decision: Decision::Hypothesis,
        basis: Basis {
            assumptions: "closed".into(),
            population: "approved sample".into(),
            providers: vec![ProviderArtifact {
                provider: ProviderId(1),
                schema: SchemaId(1),
                model_version: 1,
                calibration_id: 1,
            }],
            scores: vec![PairScore {
                left: 0,
                right: 1,
                provider: ProviderId(1),
                rule: "name".into(),
                prior: 0.5,
                probability: 0.75,
                log2_odds: 3.0_f64.log2(),
                log_potential: 3.0_f64.ln(),
            }],
            evidence: vec![pin(Kind::Root, "raw")?],
            dependencies: vec![pin(Kind::Model, "frequency")?],
            calibration_limits: "sample only".into(),
            refutation: "contradictory birth record".into(),
            policy: "manual/v1".into(),
        },
    })
}

#[derive(Clone, Default)]
struct Gate(Rc<Cell<Option<Right>>>);

impl Authority for Gate {
    fn with_access<T>(
        &self,
        access: Access<'_>,
        action: impl FnOnce() -> T,
    ) -> Option<T> {
        if self
            .0
            .get()
            .is_some_and(|denied| access.required().contains(&denied))
        {
            return None;
        }
        Some(action())
    }
}

fn journal(gate: Gate) -> Test<ProposalJournal<MemoryKvBackend, Gate>> {
    Ok(ProposalJournal::open(
        MemoryKvBackend::new(),
        pin(Kind::Scope, "owner-view")?,
        gate,
    )?)
}

#[test]
fn retroactive_split_preserves_both_clocks_and_replaces_outbox() -> Test {
    let mut log = journal(Gate::default())?;
    let mut first = proposal("merge", None)?;
    first.decision = Decision::Accept(0);
    let at = log.commit(first.clone())?.version;
    let mut second = proposal("split", Some(&first.operation))?;
    second.valid_from = 30;
    second.valid_until = 50;
    second.generation = generation("g2")?;
    second.decision = Decision::Accept(1);
    let now = log.commit(second.clone())?.version;
    assert!(matches!(
        log.deliver(&first.operation, |_| true),
        Err(Error::Stale)
    ));
    assert!(log.deliver(&second.operation, |_| true).is_err());
    let mut log = ProposalJournal::open(
        log.into_backend(),
        first.generation.scope().clone(),
        Gate::default(),
    )?;
    assert!(log.commit(second.clone())?.replayed);
    for t in 0..100 {
        let old = (10..80).contains(&t).then_some(&first);
        let latest = if (30..50).contains(&t) {
            Some(&second)
        } else {
            old
        };
        assert_eq!(log.as_of(&first.question, t, at)?, old);
        assert_eq!(log.as_of(&first.question, t, now)?, latest);
    }
    let receipt = log.reconcile(&second.operation, |_, slices| {
        let ranges = slices
            .iter()
            .map(|s| (s.from, s.until, s.proposal.decision))
            .collect::<Vec<_>>();
        ranges ==
            vec![
                (10, 30, Decision::Accept(0)),
                (30, 50, Decision::Accept(1)),
                (50, 80, Decision::Accept(0)),
            ]
    })?;
    assert!(!receipt.replayed);
    let mut log = ProposalJournal::open(
        log.into_backend(),
        first.generation.scope().clone(),
        Gate::default(),
    )?;
    assert!(log.reconcile(&second.operation, |_, _| false)?.replayed);
    let mut contest = proposal("invalidate", Some(&second.operation))?;
    contest.decision = Decision::Contest;
    log.commit(contest.clone())?;
    assert!(
        !log.reconcile(&contest.operation, |_, slices| slices.is_empty())?
            .replayed
    );
    assert_eq!(log.as_of(&first.question, 40, now)?, Some(&second));
    Ok(())
}

#[test]
fn projection_publication_and_delivery_each_require_live_rights() -> Test {
    let gate = Gate::default();
    let mut log = journal(gate.clone())?;
    let mut record = proposal("accepted", None)?;
    record.decision = Decision::Accept(1);
    let invoked = Cell::new(false);
    for right in [Right::Read, Right::Contribute, Right::Influence] {
        gate.0.set(Some(right));
        assert_eq!(
            log.with_projection(
                &record.generation,
                &record.observations,
                || invoked.set(true)
            ),
            Err(Error::Denied)
        );
        assert_eq!(log.commit(record.clone()), Err(Error::Denied));
    }
    gate.0.set(Some(Right::Materialize));
    let version = log.commit(record.clone())?.version;
    assert_eq!(version, CommitVersion::new(1));
    for right in [
        Right::Read,
        Right::Contribute,
        Right::Influence,
        Right::Materialize,
    ] {
        gate.0.set(Some(right));
        assert_eq!(
            log.deliver(&record.operation, |_| {
                invoked.set(true);
                true
            }),
            Err(Error::Denied)
        );
    }
    gate.0.set(Some(Right::Read));
    assert_eq!(log.as_of(&record.question, 10, version), Err(Error::Denied));
    assert_eq!(log.commit(record.clone()), Err(Error::Denied));
    assert!(!invoked.get());
    gate.0.set(None);
    assert!(log.deliver(&record.operation, |_| false).is_err());
    log.deliver(&record.operation, |_| true)?;
    assert!(log.deliver(&record.operation, |_| false)?.replayed);
    Ok(())
}

#[test]
fn malformed_joint_or_lineage_cannot_consume_a_cut() -> Test {
    let mut log = journal(Gate::default())?;
    let p = proposal("revision", None)?;
    for change in 0..14 {
        let mut bad = p.clone();
        match change {
            0 => bad.observations.push(pin(Kind::Observation, "a")?),
            1 => bad.marginals = vec![(0, 1, 0.5)],
            2 => {
                bad.partitions.first_mut().ok_or("world")?.labels = vec![0, 2]
            },
            3 => {
                bad.partitions.last_mut().ok_or("world")?.probability =
                    f64::NAN
            },
            4 => bad.candidates.push((0, 1)),
            5 => bad.decision = Decision::Accept(2),
            6 => bad.basis.scores.first_mut().ok_or("score")?.log2_odds = -1.0,
            7 => bad.basis.evidence = vec![pin(Kind::Identity, "feedback")?],
            8 => {
                bad.basis.dependencies = vec![Ref::new(
                    "other",
                    p.operation.issuer().clone(),
                    Kind::Root,
                    "x",
                    "y",
                )?]
            },
            9 => bad.basis.providers.clear(),
            10 => bad.omitted_mass_bound = 0.2,
            11 => {
                bad.generation = Generation::new(
                    p.generation.scope().clone(),
                    p.generation.bundle().clone(),
                )?
            },
            12 => bad.previous = Some(pin(Kind::Operation, "unknown")?),
            _ => bad.valid_until = bad.valid_from,
        }
        assert!(log.commit(bad).is_err(), "case {change}");
        assert_eq!(log.version()?, CommitVersion::ZERO);
    }
    log.commit(p.clone())?;
    assert!(log.deliver(&p.operation, |_| true).is_err());
    let mut conflict = p.clone();
    conflict.basis.policy.push_str("-changed");
    assert_eq!(log.commit(conflict), Err(Error::Conflict));
    let mut refusal = proposal("exhausted", Some(&p.operation))?;
    refusal.status = Status::Truncated;
    refusal.partitions.clear();
    refusal.marginals.clear();
    refusal.omitted_mass_bound = 1.0;
    refusal.decision = Decision::Abstain;
    log.commit(refusal)?;
    Ok(())
}

#[test]
fn reverse_postings_track_effective_slices_and_definition_revisions() -> Test {
    let mut log = journal(Gate::default())?;
    let a = proposal("a", None)?;
    let mut b = proposal("b", None)?;
    b.question = pin(Kind::Identity, "q2")?;
    let mut c = proposal("c", Some(&a.operation))?;
    c.valid_from = 40;
    c.generation = generation("g2")?;
    c.basis.dependencies = vec![pin(Kind::Model, "changed")?];
    for p in [&a, &b, &c] {
        log.commit(p.clone())?;
    }
    let old_model = pin(Kind::Model, "frequency")?;
    assert_eq!(log.affected(&old_model, 11)?.len(), 2);
    assert_eq!(log.affected(&old_model, 45)?, vec![&b]);
    assert_eq!(log.affected(&pin(Kind::Model, "changed")?, 45)?, vec![&c]);
    assert!(log.affected(&old_model, 90)?.is_empty());
    assert_eq!(
        log.affected(&pin(Kind::Definition, "commit")?, 64)?.len(),
        2
    );
    let at = log.version()?;
    let export = log
        .export(&a.question, 55, at, |view| {
            assert_eq!(view.profile, "li/identity-proposal/v1");
            assert_eq!(view.revision, at);
            assert_eq!(view.proposal, &c);
            li_storage::postcard_adapter::serialize(&view)
        })?
        .ok_or("missing cut")??;
    assert!(!export.is_empty());
    let mut other = ProposalJournal::open(
        log.into_backend(),
        pin(Kind::Scope, "other")?,
        Gate::default(),
    )?;
    assert_eq!(other.version()?, CommitVersion::ZERO);
    assert_eq!(other.commit(a.clone()), Err(Error::Invalid));
    Ok(())
}

#[derive(Default)]
struct Fault {
    backend: MemoryKvBackend,
    fail: Rc<Cell<bool>>,
    events: Rc<RefCell<Vec<Vec<u8>>>>,
}

impl li_storage::KvBackend for Fault {
    fn get(
        &self,
        cf: li_storage::keys::ColumnFamily,
        key: &[u8],
    ) -> Result<Option<Vec<u8>>, StorageError> {
        self.backend.get(cf, key)
    }

    fn prefix_scan(
        &self,
        cf: li_storage::keys::ColumnFamily,
        prefix: &[u8],
    ) -> Result<Vec<li_storage::traits::KvRecord>, StorageError> {
        self.backend.prefix_scan(cf, prefix)
    }

    fn apply_transaction(
        &mut self,
        ops: &[li_storage::traits::KvOp],
    ) -> Result<(), StorageError> {
        self.backend.apply_transaction(ops)?;
        if let Some(li_storage::traits::KvOp::Put { key, .. }) = ops.first() {
            self.events.borrow_mut().push(key.clone());
        }
        if self.fail.replace(false) {
            Err(StorageError::TransactionFailed)
        } else {
            Ok(())
        }
    }
}

#[test]
fn unknown_commit_requires_recovery_and_never_redelivers_a_receipt() -> Test {
    use li_storage::KvBackend;
    let backend = Fault::default();
    let fail = backend.fail.clone();
    let scope = pin(Kind::Scope, "owner-view")?;
    let open = |b| ProposalJournal::open(b, scope.clone(), Gate::default());
    let mut log = open(backend)?;
    let mut p = proposal("merge", None)?;
    p.decision = Decision::Accept(0);
    fail.set(true);
    assert_eq!(log.commit(p.clone()), Err(Error::Storage));
    assert_eq!(log.version(), Err(Error::Storage));
    assert!(log.pending().is_err());
    let mut log = open(log.into_backend())?;
    assert!(log.commit(p.clone())?.replayed);
    assert_eq!(log.pending()?, vec![&p.operation]);
    fail.set(true);
    let calls = Cell::new(0);
    let sink = |_: &Proposal| {
        calls.set(calls.get() + 1);
        true
    };
    assert_eq!(log.deliver(&p.operation, sink), Err(Error::Storage));
    assert_eq!(log.deliver(&p.operation, sink), Err(Error::Storage));
    let mut log = open(log.into_backend())?;
    assert!(log.pending()?.is_empty());
    assert!(log.deliver(&p.operation, sink)?.replayed);
    assert_eq!(calls.get(), 1);

    let mut backend = log.into_backend();
    let key = backend
        .events
        .borrow()
        .first()
        .ok_or("missing event")?
        .clone();
    backend.backend.apply_transaction(&[
        li_storage::traits::KvOp::Delete {
            cf: li_storage::keys::ColumnFamily::ResolutionLedger,
            key,
        },
    ])?;
    assert!(matches!(open(backend), Err(Error::Storage)));
    Ok(())
}

#[cfg(feature = "rocksdb")]
#[test]
fn durable_pending_intent_survives_database_reopen() -> Test {
    use li_storage::RocksDbBackend;
    let dir = tempfile::tempdir()?;
    let mut p = proposal("merge", None)?;
    p.decision = Decision::Accept(0);
    let open = || -> Test<_> {
        Ok(ProposalJournal::open(
            RocksDbBackend::open(dir.path())?,
            p.generation.scope().clone(),
            Gate::default(),
        )?)
    };
    open()?.commit(p.clone())?;
    let mut log = open()?;
    assert_eq!(log.pending()?, vec![&p.operation]);
    log.deliver(&p.operation, |_| true)?;
    drop(log);
    assert!(open()?.pending()?.is_empty());
    Ok(())
}
