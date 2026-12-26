//! Real finite-world solve across private marker replay and correction.

use std::collections::BTreeMap;
use std::num::NonZeroU64;
use std::sync::mpsc;
use std::time::Duration;

use li_core::scoped::{Generation, Issuer, Kind, Ref, ScopeError};
use li_core::{ObservationEnvelope, ProviderArtifact, ProviderId, SchemaId};
use li_factors::admission::{
    AdmissionError, Budget, Declaration, Domain, Emission, Gate, Occurrence,
    Plan, Projection, ScopedProvider, Term,
};
use li_factors::{
    CandidateBuffer, FactorBuffer, FactorProvider, FactorTable,
    ProviderContext, ProviderError,
};
use li_runtime::sealed::collective::{
    CollectiveLane, EvidenceJournal, Limits, PrivateJournal,
};
use li_runtime::sealed::{Capabilities, Failure, Fence, SealedBatch};
use li_storage::ledger::acceptance::LocalJournal;
use smallvec::smallvec;

type Error = Box<dyn std::error::Error>;
const ID: ProviderId = ProviderId(11);
const WAIT: Duration = Duration::from_secs(3);

fn pin(kind: Kind, key: &str, rev: &str) -> Result<Ref, ScopeError> {
    Ref::new(
        "one",
        Issuer::new("owner", "local", "view", "caller")?,
        kind,
        key,
        rev,
    )
}
fn input(rev: &str) -> Result<Projection, Error> {
    scoped_input("one", "1", rev)
}
fn scoped_input(
    tenant: &str,
    scope: &str,
    rev: &str,
) -> Result<Projection, Error> {
    let pin = |kind: Kind, key: &str, revision: &str| {
        Ref::new(
            tenant,
            Issuer::new("owner", "local", "view", "caller")?,
            kind,
            key,
            revision,
        )
    };
    let generation = Generation::new(
        pin(Kind::Scope, "s", scope)?,
        pin(Kind::Generation, "g", rev)?,
    )?;
    let left = pin(Kind::Observation, "a", "1")?;
    let right = pin(Kind::Observation, "b", rev)?;
    let root = pin(Kind::Root, "pair", rev)?;
    let declaration = Declaration {
        provider: ID,
        axes: vec![left.clone(), right.clone()],
        term: Term::Energy,
        model: pin(Kind::Model, "pair", "1")?,
        roots: vec![root.clone()],
    };
    Ok(Projection {
        generation,
        observations: [right, left]
            .map(|observation| Occurrence {
                observation,
                aliases: BTreeMap::new(),
                gate: Gate::Complete,
                birth: true,
                noise: false,
            })
            .into(),
        relations: vec![],
        providers: BTreeMap::from([(ID, artifact())]),
        origins: BTreeMap::from([(root.clone(), root)]),
        declarations: BTreeMap::from([(
            pin(Kind::Factor, "pair", rev)?,
            declaration,
        )]),
    })
}
fn artifact() -> ProviderArtifact {
    ProviderArtifact {
        provider: ID,
        schema: SchemaId(7),
        model_version: 1,
        calibration_id: 1,
    }
}
#[derive(Default)]
struct Pair {
    unsupported: bool,
    first_candidate: Option<mpsc::SyncSender<std::time::Instant>>,
    block:
        Option<(mpsc::SyncSender<()>, std::sync::Mutex<mpsc::Receiver<()>>)>,
}
impl FactorProvider for Pair {
    fn artifact(&self) -> ProviderArtifact {
        artifact()
    }

    fn scoped(&self) -> Option<&dyn ScopedProvider> {
        if self.unsupported { None } else { Some(self) }
    }

    fn generate_candidates(
        &self,
        _: &[ObservationEnvelope],
        _: ProviderContext,
        _: &mut CandidateBuffer,
    ) -> Result<(), ProviderError> {
        Err(ProviderError::Provider {
            provider: ID,
            code: 1,
        })
    }

    fn emit_factors(
        &self,
        _: &[ObservationEnvelope],
        _: &CandidateBuffer,
        _: ProviderContext,
        _: &mut FactorBuffer,
    ) -> Result<(), ProviderError> {
        Err(ProviderError::Provider {
            provider: ID,
            code: 1,
        })
    }
}
impl ScopedProvider for Pair {
    fn candidates(
        &self,
        _: &Generation,
        key: &Ref,
        _: usize,
    ) -> Result<Vec<Ref>, AdmissionError> {
        if key.key() == "a" &&
            let Some(tx) = &self.first_candidate
        {
            tx.try_send(std::time::Instant::now())
                .map_err(|_| AdmissionError::Provider)?;
        }
        Ok(vec![])
    }

    fn plan(
        &self,
        g: &Generation,
        f: &Ref,
        domains: &[Domain],
    ) -> Result<Plan, AdmissionError> {
        Ok(Plan {
            generation: g.clone(),
            factor: f.clone(),
            axes: domains.iter().take(2).cloned().collect(),
        })
    }

    fn emit(&self, plan: &Plan) -> Result<Emission, AdmissionError> {
        if let Some((entered, resume)) = &self.block {
            entered.send(()).map_err(|_| AdmissionError::Provider)?;
            resume
                .lock()
                .map_err(|_| AdmissionError::Provider)?
                .recv_timeout(WAIT)
                .map_err(|_| AdmissionError::Provider)?;
        }
        let odds = if plan.factor.revision() == "1" {
            3.0_f64
        } else {
            1.0 / 3.0
        };
        let table = FactorTable::new(
            smallvec![0, 1],
            smallvec![1, 2],
            vec![odds.ln(), 0.0],
            vec![],
        )
        .map_err(|_| AdmissionError::Table)?;
        Ok(Emission {
            plan: plan.clone(),
            table,
            allowed: vec![true; 2],
        })
    }
}
struct Private;
impl Fence for Private {
    fn with_access<T>(
        &self,
        _: &SealedBatch,
        action: impl FnOnce() -> T,
    ) -> Option<T> {
        Some(action())
    }
}
fn start(
    journal: &mut PrivateJournal,
    p: Projection,
    provider: Pair,
) -> Result<CollectiveLane<'_, Private>, Failure> {
    start_with(journal, p, provider, Private)
}
fn start_with<G: Fence, J: EvidenceJournal<G>>(
    journal: &mut PrivateJournal<J>,
    p: Projection,
    provider: Pair,
    gate: G,
) -> Result<CollectiveLane<'_, G, J>, Failure> {
    CollectiveLane::start(
        p,
        BTreeMap::from([(ID, Box::new(provider) as Box<dyn FactorProvider>)]),
        journal,
        Limits {
            slots: 1,
            admission: Budget {
                proposals: 8,
                labels: 8,
                cells: 4,
                tensor_bytes: 36,
            },
            work: 1000,
        },
        gate,
    )
}
fn batch(p: &Projection, n: u64) -> Result<SealedBatch, Error> {
    Ok(SealedBatch::seal(
        p.generation.clone(),
        NonZeroU64::try_from(n)?,
        p.observations
            .iter()
            .map(|o| (p.generation.clone(), o.observation.clone()))
            .collect(),
        Capabilities::LOCAL,
    )?)
}
#[test]
fn replay_original_pair_then_correct_one_member() -> Result<(), Error> {
    let mut journal = PrivateJournal::new(LocalJournal::new(
        pin(Kind::Scope, "s", "1")?,
        2,
        2,
    )?);
    for (rev, key, expected, count) in
        [("1", 1, 0.75, 1), ("1", 1, 0.75, 1), ("2", 2, 0.25, 2)]
    {
        let p = input(rev)?;
        let lane = start(&mut journal, p.clone(), Pair::default())?;
        let op = lane.submit_batch(batch(&p, key)?)?;
        let result = lane.await_result(&op, WAIT)?;
        let [first, second] = result.as_slice() else {
            return Err("wrong membership".into());
        };
        assert!((first.value() - 1.0).abs() < 1e-12);
        assert!((second.value() - expected).abs() < 1e-12);
        assert_eq!(lane.finish()?.accepted().len(), count);
    }
    let history = journal
        .inspect()?
        .accepted()
        .map(|m| m.members.first().map(Ref::revision))
        .collect::<Vec<_>>();
    assert_eq!(history, [Some("1"), Some("2")]);
    Ok(())
}
#[test]
fn cancel_during_emission_keeps_marker_and_releases_capacity_after_cleanup()
-> Result<(), Error> {
    let p = input("1")?;
    let mut journal = PrivateJournal::new(LocalJournal::new(
        p.generation.scope().clone(),
        1,
        2,
    )?);
    let (tx, entered) = mpsc::sync_channel(1);
    let (resume, rx) = mpsc::sync_channel(1);
    let lane = start(
        &mut journal,
        p.clone(),
        Pair {
            block: Some((tx, std::sync::Mutex::new(rx))),
            ..Pair::default()
        },
    )?;
    let op = lane.submit_batch(batch(&p, 1)?)?;
    entered.recv_timeout(WAIT)?;
    lane.cancel(&op)?;
    assert!(matches!(
        lane.submit_batch(batch(&p, 2)?),
        Err(Failure::Capacity)
    ));
    resume.send(())?;
    assert_eq!(lane.await_result(&op, WAIT), Err(Failure::Cancelled));
    let full = lane.submit_batch(batch(&p, 2)?)?;
    assert_eq!(lane.await_result(&full, WAIT), Err(Failure::Capacity));
    let journal = lane.finish()?;
    assert_eq!(journal.accepted().len(), 1);
    Ok(())
}

#[test]
fn rejected_membership_and_conflicting_replay_do_not_mutate_evidence()
-> Result<(), Error> {
    let p = input("1")?;
    let mut journal = PrivateJournal::new(LocalJournal::new(
        p.generation.scope().clone(),
        2,
        2,
    )?);
    let mut reversed = p.clone();
    reversed.observations.reverse();
    let lane = start(&mut journal, p.clone(), Pair::default())?;
    let bad = lane.submit_batch(batch(&reversed, 1)?)?;
    assert_eq!(lane.await_result(&bad, WAIT), Err(Failure::Invalid));
    let valid = lane.submit_batch(batch(&p, 2)?)?;
    lane.await_result(&valid, WAIT)?;
    drop(lane);
    assert_eq!(journal.inspect()?.accepted().len(), 1);
    let corrected = input("2")?;
    let lane = start(&mut journal, corrected.clone(), Pair::default())?;
    let stale = lane.submit_batch(batch(&corrected, 2)?)?;
    assert_eq!(lane.await_result(&stale, WAIT), Err(Failure::Stale));
    assert_eq!(lane.finish()?.accepted().len(), 1);
    Ok(())
}

#[derive(Default, Clone)]
struct Revocable(std::sync::Arc<std::sync::Mutex<bool>>);
impl Fence for Revocable {
    fn with_access<T>(
        &self,
        _: &SealedBatch,
        action: impl FnOnce() -> T,
    ) -> Option<T> {
        let denied = self.0.lock().ok()?;
        (!*denied).then(action)
    }
}

#[test]
fn revoked_emission_cannot_release_or_resume_through_a_narrower_view()
-> Result<(), Error> {
    let p = input("1")?;
    let mut journal = PrivateJournal::new(LocalJournal::new(
        p.generation.scope().clone(),
        1,
        2,
    )?);
    let gate = Revocable::default();
    let (tx, entered) = mpsc::sync_channel(1);
    let (resume, rx) = mpsc::sync_channel(1);
    let lane = start_with(
        &mut journal,
        p.clone(),
        Pair {
            block: Some((tx, std::sync::Mutex::new(rx))),
            ..Pair::default()
        },
        gate.clone(),
    )?;
    let op = lane.submit_batch(batch(&p, 1)?)?;
    entered.recv_timeout(WAIT)?;
    *gate.0.lock().map_err(|_| Failure::Closed)? = true;
    resume.send(())?;
    assert_eq!(lane.await_result(&op, WAIT), Err(Failure::Denied));
    assert_eq!(lane.finish()?.accepted().len(), 1);
    let lane = start_with(&mut journal, p.clone(), Pair::default(), gate)?;
    assert!(matches!(
        lane.submit_batch(batch(&p, 1)?),
        Err(Failure::Denied)
    ));
    drop(lane);
    let mut narrower = p;
    narrower.generation = Generation::new(
        pin(Kind::Scope, "s", "limited")?,
        narrower.generation.bundle().clone(),
    )?;
    let lane = start(&mut journal, narrower.clone(), Pair::default())?;
    let op = lane.submit_batch(batch(&narrower, 1)?)?;
    assert_eq!(lane.await_result(&op, WAIT), Err(Failure::Denied));
    assert_eq!(lane.finish()?.accepted().len(), 1);
    Ok(())
}

mod replay;

#[test]
fn malformed_lineage_and_incompatible_roster_leave_no_marker()
-> Result<(), Error> {
    let p = input("1")?;
    let mut journal = PrivateJournal::new(LocalJournal::new(
        p.generation.scope().clone(),
        1,
        2,
    )?);
    let mut copied = p.clone();
    copied.origins.clear();
    assert!(matches!(
        start(&mut journal, copied, Pair::default()),
        Err(Failure::Invalid)
    ));
    let mut drift = p.clone();
    drift
        .providers
        .get_mut(&ID)
        .ok_or("provider")?
        .model_version = 3;
    for (projection, provider, expected) in [
        (drift, Pair::default(), Failure::Stale),
        (
            p,
            Pair {
                unsupported: true,
                ..Pair::default()
            },
            Failure::Unsupported,
        ),
    ] {
        let lane = start(&mut journal, projection.clone(), provider)?;
        let op = lane.submit_batch(batch(&projection, 1)?)?;
        assert_eq!(lane.await_result(&op, WAIT), Err(expected));
        assert_eq!(lane.finish()?.accepted().len(), 0);
    }
    Ok(())
}

#[test]
fn owned_lane_keeps_credit_through_timeout_and_running_cancel()
-> Result<(), Error> {
    let (tx, entered) = mpsc::sync_channel(1);
    let (resume, rx) = mpsc::sync_channel(1);
    let provider = Pair {
        block: Some((tx, std::sync::Mutex::new(rx))),
        ..Default::default()
    };
    let p = input("1")?;
    let lane = li_runtime::sealed::collective::in_memory(
        p.clone(),
        BTreeMap::from([(ID, Box::new(provider) as Box<dyn FactorProvider>)]),
        Limits {
            slots: 1,
            admission: Budget {
                proposals: 8,
                labels: 8,
                cells: 4,
                tensor_bytes: 36,
            },
            work: 1000,
        },
        Private,
    )?;
    let op = lane.submit_batch(batch(&p, 1)?)?;
    entered.recv_timeout(WAIT)?;
    assert_eq!(
        lane.await_result(&op, Duration::ZERO),
        Err(Failure::Timeout)
    );
    lane.cancel(&op)?;
    assert!(matches!(
        lane.submit_batch(batch(&p, 2)?),
        Err(Failure::Capacity)
    ));
    resume.send(())?;
    assert_eq!(lane.await_result(&op, WAIT), Err(Failure::Cancelled));
    let next = lane.submit_batch(batch(&p, 2)?)?;
    entered.recv_timeout(WAIT)?;
    assert_eq!(
        lane.await_result(&next, Duration::ZERO),
        Err(Failure::Timeout)
    );
    resume.send(())?;
    assert_eq!(lane.await_result(&next, WAIT)?.len(), 2);
    Ok(())
}
