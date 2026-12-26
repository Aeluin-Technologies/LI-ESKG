//! Exercise the real sparse sampler and the authenticated scientific journal.
use std::cell::{Cell, RefCell};
use std::collections::BTreeSet;

use li_core::partition::{Prior, Profile, Selection};
use li_core::population::{Budget, PopulationPin};
use li_core::scoped::{
    DefinitionFields, DefinitionPin, Generation, Issuer, Kind, Ref,
};
use li_core::{ProviderArtifact, ProviderId, SchemaId};
use li_runtime::population::{Inputs, Update, draft, lineage};
use li_storage::MemoryKvBackend;
use li_storage::ledger::population::{
    Access, Authority, Error, Journal, Manifest,
};
use li_storage::ledger::proposals::{Basis, PairScore};
type Test<T = ()> = Result<T, Box<dyn std::error::Error>>;

#[derive(Default)]
struct Owner {
    approvals: RefCell<BTreeSet<[u8; 32]>>,
    revoked: Cell<bool>,
    influence: Cell<bool>,
}
impl Authority for &Owner {
    fn with_access<T>(
        &self,
        access: Access<'_>,
        action: impl FnOnce() -> T,
    ) -> Option<T> {
        if self.revoked.get() {
            return None;
        }
        let allowed = match access {
            Access::Recover(_) | Access::History(_) | Access::Extract(_) => {
                true
            },
            Access::Influence(_, _) => self.influence.get(),
            Access::Replay(_, d) | Access::Publish(_, d) => {
                self.approvals.borrow().contains(&d)
            },
            Access::Transfer(view) => {
                self.approvals.borrow().contains(&view.digest)
            },
        };
        allowed.then(action)
    }
}
fn pin(kind: Kind, key: &str) -> Test<Ref> {
    Ok(Ref::new(
        "one",
        Issuer::new("owner", "host", "view", "buyers")?,
        kind,
        key,
        "r1",
    )?)
}

fn request() -> Test<Manifest> {
    let definition = DefinitionPin::new(DefinitionFields {
        source: pin(Kind::Definition, "commit")?,
        namespace: "private",
        ontology: "example.identity",
        version: "2.0.0",
        symbol_kind: "type",
        symbol_key: "Population",
        generation: "7",
        deployment: "active",
        profile: "verified",
        archive: [1; 32],
        compiled: [2; 32],
        required: 1,
        evidence: pin(Kind::Payload, "verification")?,
    })?;
    let generation = Generation::new(
        pin(Kind::Scope, "scope")?,
        pin(Kind::Generation, "bundle")?,
    )?
    .with_definition(definition, "verified", 1)?;
    let selection = Selection {
        profile: Profile::StandardEntityResolution,
        prior: Prior::MicroEp {
            lambda_ppm: 1000000,
            discount_ppm: 200000,
        },
    };
    Ok(Manifest {
        model: PopulationPin::new(selection, 504)?
            .reference(generation.scope())?,
        generation,
        operation: pin(Kind::Operation, "first")?,
        question: pin(Kind::Identity, "who")?,
        previous: None,
        observations: (0..504)
            .map(|i| pin(Kind::Observation, &i.to_string()))
            .collect::<Test<Vec<_>>>()?,
        valid_from: 10,
        valid_until: 100,
        background: -15.,
        existing: vec![pin(Kind::Identity, "P")?, pin(Kind::Identity, "Q")?],
        assignment: (0..504)
            .map(|i| match i {
                0 | 1 => Some(0),
                2 => Some(1),
                _ => None,
            })
            .collect(),
        budget: Budget {
            chains: 2,
            burn: 3,
            draws: 4,
            seed: 9,
            work: 10_000_000,
            bytes: 8 << 20,
        },
    })
}
fn inputs(edges: &[(usize, usize)]) -> Test<Inputs> {
    let id = ProviderId(1);
    Ok(Inputs {
        unresolved: vec![4, 5],
        noise: vec![5],
        basis: Basis {
            assumptions: "finite background v1".into(),
            population: "full".into(),
            policy: "hypotheses only".into(),
            providers: vec![ProviderArtifact {
                provider: id,
                schema: SchemaId(1),
                model_version: 1,
                calibration_id: 2,
            }],
            evidence: vec![pin(Kind::Root, "evidence")?],
            dependencies: vec![pin(Kind::Model, "calibration")?],
            calibration_limits: "controlled fixture".into(),
            refutation: "new observation".into(),
            scores: edges
                .iter()
                .map(|&(left, right)| PairScore {
                    left,
                    right,
                    provider: id,
                    selectors: vec![id],
                    rule: "same reference".into(),
                    prior: 0.5,
                    probability: 0.75,
                    log2_odds: 3.0_f64.log2(),
                    log_potential: 45.,
                })
                .collect(),
        },
    })
}
#[test]
fn joins_splits_late_evidence_and_assignment_only_updates() -> Test {
    let owner = Owner::default();
    let m = request()?;
    let scope = m.generation.scope().clone();
    let mut j = Journal::open(MemoryKvBackend::new(), scope.clone(), &owner)?;
    let invocations = Cell::new(0);
    let extraction = || {
        invocations.set(invocations.get() + 1);
        inputs(&[(0, 2), (0, 3), (2, 3)]).map_err(|_| Error::Invalid)
    };
    owner.revoked.set(true);
    assert!(draft(&j, m.clone(), extraction, || true).is_err());
    assert_eq!(invocations.get(), 0);
    owner.revoked.set(false);
    let polls = Cell::new(0);
    assert!(
        draft(&j, m.clone(), extraction, || {
            polls.set(polls.get() + 1);
            true
        })
        .is_err()
    );
    assert!(polls.get() <= 2);
    owner.influence.set(true);
    let (a, route) = draft(&j, m.clone(), extraction, || true)?;
    assert_eq!(route, Update::Global);
    let first = lineage(&a, 0)?;
    assert_eq!(first.merges.len(), 1);
    assert!(first.splits.contains_key(&0));
    assert_eq!(
        first.attachments.get(&3).map(AsRef::as_ref),
        Some([0, 1].as_slice())
    );
    assert!(!first.attachments.contains_key(&4));
    assert!(!first.attachments.contains_key(&5));
    assert!(j.commit(a.clone()).is_err());
    owner.approvals.borrow_mut().insert(a.digest()?);
    let v = j.commit(a.clone())?.version;
    owner.influence.set(false);
    let count = invocations.get();
    assert!(draft(&j, m.clone(), extraction, || true).is_err());
    assert_eq!(invocations.get(), count);
    owner.influence.set(true);
    let (retry, route) =
        draft(&j, m.clone(), || Err(Error::Invalid), || true)?;
    assert_eq!(route, Update::Replay);
    assert!(j.commit(retry)?.replayed);
    let mut correction = m.clone();
    correction.assignment[3] = Some(1);
    assert!(draft(&j, correction.clone(), extraction, || true).is_err());
    correction.previous = Some(m.operation.clone());
    correction.operation = pin(Kind::Operation, "change-bookkeeping")?;
    let (b, route) = draft(&j, correction.clone(), extraction, || true)?;
    assert_eq!(route, Update::Reconcile);
    assert_eq!(a.report, b.report);
    assert_ne!(a.digest()?, b.digest()?);
    owner.approvals.borrow_mut().insert(b.digest()?);
    j.commit(b)?;
    let mut late = correction.clone();
    late.operation = pin(Kind::Operation, "late")?;
    late.previous = Some(correction.operation);
    late.valid_from = 5;
    late.observations.push(pin(Kind::Observation, "late")?);
    late.assignment.push(None);
    late.observations[0] =
        Ref::new("one", scope.issuer().clone(), Kind::Observation, "0", "r2")?;
    late.model = PopulationPin::new(
        PopulationPin::read(&m.model, &scope, 504)?.selection,
        505,
    )?
    .reference(&scope)?;
    let (c, route) = draft(
        &j,
        late,
        || {
            inputs(&[(0, 1), (2, 3), (2, 504), (3, 504)])
                .map_err(|_| Error::Invalid)
        },
        || true,
    )?;
    assert_eq!(route, Update::Global);
    let last = lineage(&c, 0)?;
    assert!(last.merges.is_empty() && last.splits.is_empty());
    assert_eq!(
        last.attachments.get(&504).map(AsRef::as_ref),
        Some([1].as_slice())
    );
    owner.approvals.borrow_mut().insert(c.digest()?);
    let now = j.commit(c.clone())?.version;
    let j = Journal::open(j.into_backend(), scope, &owner)?;
    assert_eq!(j.as_of(&m.question, 12, v)?, Some(&a));
    assert_eq!(j.as_of(&m.question, 12, now)?, Some(&c));
    assert!(j.as_of(&m.question, 8, v)?.is_none());
    assert_eq!(j.as_of(&m.question, 8, now)?, Some(&c));
    Ok(())
}
