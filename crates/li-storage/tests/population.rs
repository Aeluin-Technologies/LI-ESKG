//! Full-population cold recovery, revision history, approval and isolation.
use std::cell::{Cell, RefCell};
use std::collections::BTreeSet;
use std::rc::Rc;

use li_core::partition::{Prior, Profile, Selection};
use li_core::population::{Budget, PopulationPin, Report};
use li_core::scoped::{
    DefinitionFields, DefinitionPin, Generation, Issuer, Kind, Ref,
};
use li_core::{ProviderArtifact, ProviderId, SchemaId};
use li_storage::keys::ColumnFamily;
use li_storage::ledger::population::{
    Access, Authority, Error, Journal, Manifest, Revision,
};
use li_storage::ledger::proposals::Basis;
use li_storage::traits::KvOp;
use li_storage::{KvBackend, MemoryKvBackend};

type Test<T = ()> = Result<T, Box<dyn std::error::Error>>;

#[derive(Clone, Default)]
struct Gate {
    approved: Rc<RefCell<BTreeSet<[u8; 32]>>>,
    revoked: Rc<Cell<bool>>,
}

impl Authority for Gate {
    fn with_access<T>(
        &self,
        access: Access<'_>,
        action: impl FnOnce() -> T,
    ) -> Option<T> {
        if self.revoked.get() {
            return None;
        }
        let approved = self.approved.borrow();
        match access {
            Access::Publish(_, digest) | Access::Replay(_, digest)
                if !approved.contains(&digest) =>
            {
                None
            },
            Access::Transfer(view) if !approved.contains(&view.digest) => None,
            _ => Some(action()),
        }
    }
}

fn pin(kind: Kind, key: &str) -> Test<Ref> {
    Ok(Ref::new(
        "tenant",
        Issuer::new("owner", "install", "workspace", "collection")?,
        kind,
        key,
        "r1",
    )?)
}

fn scope() -> Test<Ref> {
    pin(Kind::Scope, "research")
}

#[test]
fn three_hundred_rows_recover_independently_reviewed_worlds() -> Test {
    let gate = Gate::default();
    let mut store =
        Journal::open(MemoryKvBackend::new(), scope()?, gate.clone())?;
    let first = fixture("one")?;
    let mut invalid = first.clone();
    invalid.report.work = 1;
    assert!(invalid.digest().is_err());
    invalid = first.clone();
    invalid.report.max_gap = 0.1;
    assert!(invalid.digest().is_err());
    let key = first.manifest.operation.clone();
    let question = first.manifest.question.clone();
    assert!(matches!(store.commit(first.clone()), Err(Error::Denied)));
    gate.approved.borrow_mut().insert(first.digest()?);
    let at = store.commit(first.clone())?.version;
    assert!(store.commit(first.clone())?.replayed);
    let mut correction = fixture("correction")?;
    correction.manifest.valid_from = 15;
    *correction
        .manifest
        .assignment
        .first_mut()
        .ok_or(Error::Invalid)? = None;
    correction.unresolved.push(0);
    gate.approved.borrow_mut().insert(correction.digest()?);
    assert!(matches!(
        store.commit(correction.clone()),
        Err(Error::Stale)
    ));
    correction.manifest.previous = Some(key.clone());
    gate.approved.borrow_mut().insert(correction.digest()?);
    let now = store.commit(correction.clone())?.version;
    let backend = store.into_backend();
    assert!(matches!(
        Journal::open(backend.clone(), scope()?, Gate::default()),
        Err(Error::Denied)
    ));
    let store = Journal::open(backend, scope()?, gate.clone())?;
    assert_eq!(store.operation(&key)?.0, at);
    for (time, known, expected) in
        [(16, at, &first), (14, now, &first), (15, now, &correction)]
    {
        assert_eq!(
            store
                .as_of(&question, time, known)?
                .ok_or(Error::Stale)?
                .digest()?,
            expected.digest()?
        );
    }
    assert!(store.as_of(&question, 80, now)?.is_none());
    assert_eq!(
        store.export(&question, 15, now, |v| v.digest)?,
        Some(correction.digest()?)
    );
    gate.approved.borrow_mut().clear();
    assert!(matches!(
        store.export(&question, 15, now, |_| ()),
        Err(Error::Denied)
    ));
    assert!(matches!(store.operation(&key), Err(Error::Denied)));
    gate.revoked.set(true);
    let ran = Cell::new(false);
    assert!(matches!(
        store.with_projection(&first.manifest, || ran.set(true)),
        Err(Error::Denied)
    ));
    assert!(!ran.get());
    assert!(matches!(store.version(), Err(Error::Denied)));
    assert!(matches!(
        Journal::open(store.into_backend(), scope()?, gate),
        Err(Error::Denied)
    ));
    Ok(())
}

#[test]
fn same_operation_rejects_substituted_uncertainty_and_cross_tenant_records()
-> Test {
    let gate = Gate::default();
    let mut store =
        Journal::open(MemoryKvBackend::new(), scope()?, gate.clone())?;
    let original = fixture("alpha")?;
    gate.approved.borrow_mut().insert(original.digest()?);
    store.commit(original.clone())?;
    for key in ["alpha", "missing"] {
        let foreign_key = Ref::new(
            "other",
            scope()?.issuer().clone(),
            Kind::Operation,
            key,
            "r1",
        )?;
        assert!(matches!(store.operation(&foreign_key), Err(Error::Invalid)));
    }
    let mut edited = original.clone();
    edited.report.worlds.reverse();
    *edited
        .report
        .worlds
        .first_mut()
        .and_then(|row| row.last_mut())
        .ok_or(Error::Invalid)? = 1;
    assert_ne!(original.digest()?, edited.digest()?);
    assert!(matches!(store.commit(edited.clone()), Err(Error::Denied)));
    gate.approved.borrow_mut().insert(edited.digest()?);
    assert!(matches!(store.commit(edited), Err(Error::Conflict)));
    let mut foreign = original.clone();
    *foreign
        .manifest
        .observations
        .first_mut()
        .ok_or(Error::Invalid)? = Ref::new(
        "other",
        scope()?.issuer().clone(),
        Kind::Observation,
        "same",
        "r1",
    )?;
    assert!(matches!(
        store.with_projection(&foreign.manifest, || ()),
        Err(Error::Invalid)
    ));
    let mut invalid = original.clone();
    *invalid
        .manifest
        .assignment
        .first_mut()
        .ok_or(Error::Invalid)? = Some(17);
    assert!(matches!(invalid.digest(), Err(Error::Invalid)));
    invalid = original.clone();
    invalid
        .report
        .worlds
        .first_mut()
        .ok_or(Error::Invalid)?
        .pop()
        .ok_or(Error::Invalid)?;
    assert!(matches!(invalid.digest(), Err(Error::Invalid)));
    Ok(())
}

#[test]
fn gaps_extra_records_and_oversized_values_fail_closed() -> Test {
    let gate = Gate::default();
    let mut store =
        Journal::open(MemoryKvBackend::new(), scope()?, gate.clone())?;
    let p = fixture("one")?;
    gate.approved.borrow_mut().insert(p.digest()?);
    store.commit(p)?;
    let backend = store.into_backend();
    let cf = ColumnFamily::ResolutionLedger;
    let (key, value) = backend
        .prefix_scan(cf, b"li/population/v1/")?
        .pop()
        .ok_or(Error::Storage)?;
    let mut sparse = key.clone();
    sparse.pop();
    sparse.push(42);
    for op in [
        KvOp::Put {
            cf,
            key: sparse,
            value,
        },
        KvOp::Delete {
            cf,
            key: key.clone(),
        },
        KvOp::Put {
            cf,
            key,
            value: vec![0; (32 << 20) + 1],
        },
    ] {
        let mut bad = backend.clone();
        bad.apply_transaction(&[op])?;
        assert!(Journal::open(bad, scope()?, gate.clone()).is_err());
    }
    Ok(())
}
fn fixture(name: &str) -> Test<Revision> {
    let definition = DefinitionPin::new(DefinitionFields {
        source: pin(Kind::Definition, "commit")?,
        namespace: "private",
        ontology: "identity",
        version: "3",
        symbol_kind: "type",
        symbol_key: "Population",
        generation: "7",
        deployment: "release",
        profile: "verified",
        archive: [1; 32],
        compiled: [2; 32],
        required: 1,
        evidence: pin(Kind::Payload, "verification")?,
    })?;
    let generation = Generation::new(scope()?, pin(Kind::Generation, "g1")?)?
        .with_definition(definition, "verified", 1)?;
    let selection = Selection {
        profile: Profile::StandardEntityResolution,
        prior: Prior::MicroEp {
            lambda_ppm: 1_000_000,
            discount_ppm: 0,
        },
    };
    let model = PopulationPin::new(selection, 300)?.reference(&scope()?)?;
    Ok(Revision {
        manifest: Manifest {
            generation,
            question: pin(Kind::Identity, "q")?,
            operation: pin(Kind::Operation, name)?,
            previous: None,
            valid_from: 10,
            valid_until: 80,
            observations: (0..300)
                .map(|i| pin(Kind::Observation, &i.to_string()))
                .collect::<Test<Vec<_>>>()?,
            existing: vec![pin(Kind::Identity, "entity")?],
            assignment: vec![Some(0); 300],
            model,
            background: -1.,
            budget: Budget {
                chains: 2,
                burn: 1,
                draws: 2,
                seed: 42,
                work: 5_000_000,
                bytes: 8 << 20,
            },
        },
        candidates: vec![],
        unresolved: vec![],
        noise: vec![],
        basis: Basis {
            assumptions: "finite background".into(),
            population: "snapshot".into(),
            providers: vec![ProviderArtifact {
                provider: ProviderId(1),
                schema: SchemaId(1),
                model_version: 1,
                calibration_id: 1,
            }],
            scores: vec![],
            evidence: vec![pin(Kind::Root, "input")?],
            dependencies: vec![pin(Kind::Generation, "generation")?],
            calibration_limits: "research only".into(),
            refutation: "new evidence".into(),
            policy: "manual".into(),
        },
        report: Report {
            worlds: vec![vec![0; 300]; 4],
            log_weights: vec![-50000.; 4],
            probabilities: vec![],
            complements: vec![],
            max_gap: 0.,
            work: 554_400,
            bytes: 81_024,
        },
    })
}

#[test]
#[cfg(feature = "rocksdb")]
fn physical_reopen_requires_original_external_approval() -> Test {
    let dir = tempfile::tempdir()?;
    let gate = Gate::default();
    let original = fixture("physical")?;
    let key = original.manifest.operation.clone();
    gate.approved.borrow_mut().insert(original.digest()?);
    {
        let mut j = Journal::open(
            li_storage::RocksDbBackend::open(dir.path())?,
            scope()?,
            gate.clone(),
        )?;
        j.commit(original.clone())?;
    }
    {
        let j = Journal::open(
            li_storage::RocksDbBackend::open(dir.path())?,
            scope()?,
            gate.clone(),
        )?;
        assert_eq!(j.operation(&key)?.1, &original);
    }
    gate.approved.borrow_mut().clear();
    assert!(matches!(
        Journal::open(
            li_storage::RocksDbBackend::open(dir.path())?,
            scope()?,
            gate
        ),
        Err(Error::Denied)
    ));
    Ok(())
}
