use std::num::NonZeroU64;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use li_core::Probability;
use li_core::scoped::{Generation, Issuer, Kind, Ref, ScopeError};
use li_runtime::sealed::*;

type Test = Result<(), Box<dyn std::error::Error>>;

fn pin(
    tenant: &str,
    installation: &str,
    kind: Kind,
    revision: &str,
) -> Result<Ref, ScopeError> {
    Ref::new(
        tenant,
        Issuer::new("host", installation, "w", "c")?,
        kind,
        "7",
        revision,
    )
}
fn generation(tenant: &str, rev: &str) -> Result<Generation, ScopeError> {
    Generation::new(
        pin(tenant, "a", Kind::Scope, "s")?,
        pin(tenant, "a", Kind::Generation, rev)?,
    )
}
fn batch(
    g: &Generation,
    n: u64,
) -> Result<SealedBatch, Box<dyn std::error::Error>> {
    let members = ["b", "a"]
        .map(|i| pin(g.scope().tenant(), i, Kind::Observation, "r"))
        .into_iter()
        .map(|r| r.map(|o| (g.clone(), o)))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(SealedBatch::seal(
        g.clone(),
        NonZeroU64::try_from(n)?,
        members,
        Capabilities::LOCAL,
    )?)
}
#[derive(Clone, Default)]
struct Gate(Arc<Mutex<bool>>);
impl Fence for Gate {
    fn with_access<T>(
        &self,
        _: &SealedBatch,
        action: impl FnOnce() -> T,
    ) -> Option<T> {
        let denied = self.0.lock().ok()?;
        (!*denied).then(action)
    }
}
fn paired(b: &SealedBatch, _: &Cancellation) -> Result<Reply, Failure> {
    let members = b
        .members()
        .iter()
        .rev()
        .map(|o| {
            (
                o.clone(),
                if o.issuer().parts().1 == "a" {
                    Probability::ONE
                } else {
                    Probability::ZERO
                },
            )
        })
        .collect();
    Ok(Reply {
        generation: b.generation().clone(),
        operation: b.operation(),
        members,
    })
}

#[test]
fn rejects_mixed_cuts_duplicate_revisions_and_unsupported_modes() -> Test {
    let g = generation("t", "1")?;
    let o = pin("t", "a", Kind::Observation, "1")?;
    let seal = |members, caps| {
        SealedBatch::seal(g.clone(), NonZeroU64::MIN, members, caps)
    };
    let valid = (g.clone(), o.clone());
    for invalid in [
        (generation("t", "2")?, o),
        (g.clone(), pin("t", "a", Kind::Observation, "2")?),
        (g.clone(), pin("foreign", "b", Kind::Observation, "1")?),
    ] {
        assert!(matches!(
            seal(vec![valid.clone(), invalid], Capabilities::LOCAL),
            Err(Failure::Invalid)
        ));
    }
    assert!(matches!(
        seal(
            vec![valid],
            Capabilities {
                required: 128,
                ..Capabilities::LOCAL
            }
        ),
        Err(Failure::Unsupported)
    ));
    Ok(())
}

#[test]
fn unread_result_does_not_block_foreign_progress() -> Test {
    let a = generation("a", "1")?;
    let b = generation("b", "1")?;
    let first = Lane::start(a.clone(), 1, Gate::default(), paired)?;
    let other = Lane::start(b.clone(), 1, Gate::default(), paired)?;
    let pending = first.submit_batch(batch(&a, 1)?)?;
    assert!(matches!(
        first.submit_batch(batch(&a, 2)?),
        Err(Failure::Capacity)
    ));
    let op = other.submit_batch(batch(&b, 1)?)?;
    assert_eq!(
        other.await_result(&op, Duration::from_secs(2))?,
        [Probability::ZERO, Probability::ONE]
    );
    assert_eq!(
        first.await_result(&pending, Duration::from_secs(2))?,
        [Probability::ZERO, Probability::ONE]
    );
    Ok(())
}

#[test]
fn cancel_during_callback_and_queued_sibling_keep_credits_until_consumed()
-> Test {
    let g = generation("t", "1")?;
    let (started, signal) = std::sync::mpsc::sync_channel(1);
    let (release, wait) = std::sync::mpsc::sync_channel(1);
    let lane = Lane::start(g.clone(), 2, Gate::default(), move |b, c| {
        started.send(b.operation()).map_err(|_| Failure::Provider)?;
        wait.recv_timeout(Duration::from_secs(3))
            .map_err(|_| Failure::Provider)?;
        paired(b, c)
    })?;
    let running = lane.submit_batch(batch(&g, 1)?)?;
    assert_eq!(
        signal.recv_timeout(Duration::from_secs(1))?,
        NonZeroU64::MIN
    );
    let queued = lane.submit_batch(batch(&g, 2)?)?;
    assert_eq!(lane.status(&queued)?, Status::Queued);
    lane.cancel(&running)?;
    lane.cancel(&queued)?;
    assert_eq!(
        lane.await_result(&running, Duration::ZERO),
        Err(Failure::Timeout)
    );
    assert!(matches!(
        lane.submit_batch(batch(&g, 3)?),
        Err(Failure::Capacity)
    ));
    release.send(())?;
    for op in [running, queued] {
        assert_eq!(
            lane.await_result(&op, Duration::from_secs(2)),
            Err(Failure::Cancelled)
        );
        assert_eq!(lane.status(&op), Err(Failure::Denied));
    }
    assert!(signal.try_recv().is_err());
    Ok(())
}

#[test]
fn revocation_in_callback_prevents_release() -> Test {
    let g = generation("t", "1")?;
    let gate = Gate::default();
    let revoke = gate.clone();
    let lane = Lane::start(g.clone(), 1, gate.clone(), move |b, c| {
        if b.operation().get() == 1 {
            *revoke.0.lock().map_err(|_| Failure::Provider)? = true;
        }
        paired(b, c)
    })?;
    let op = lane.submit_batch(batch(&g, 1)?)?;
    assert_eq!(
        lane.await_result(&op, Duration::from_secs(2)),
        Err(Failure::Denied)
    );
    assert_eq!(lane.status(&op), Err(Failure::Denied));
    *gate.0.lock().map_err(|_| Failure::Closed)? = false;
    assert_eq!(lane.await_result(&op, Duration::ZERO), Err(Failure::Denied));
    Ok(())
}

#[test]
fn denial_after_settlement_discards_output_and_reclaims_slot() -> Test {
    let g = generation("t", "1")?;
    let gate = Gate::default();
    let lane = Lane::start(g.clone(), 1, gate.clone(), paired)?;
    let op = lane.submit_batch(batch(&g, 1)?)?;
    let start = std::time::Instant::now();
    while lane.status(&op)? != Status::Ready {
        assert!(start.elapsed() < Duration::from_secs(2));
        std::thread::yield_now();
    }
    *gate.0.lock().map_err(|_| Failure::Closed)? = true;
    assert_eq!(lane.await_result(&op, Duration::ZERO), Err(Failure::Denied));
    *gate.0.lock().map_err(|_| Failure::Closed)? = false;
    assert_eq!(lane.await_result(&op, Duration::ZERO), Err(Failure::Denied));
    let next = lane.submit_batch(batch(&g, 2)?)?;
    assert_eq!(lane.await_result(&next, Duration::from_secs(2))?.len(), 2);
    Ok(())
}

#[test]
fn bad_reply_and_foreign_lane_cannot_release_members() -> Test {
    let g = generation("t", "1")?;
    let other = Lane::start(g.clone(), 1, Gate::default(), paired)?;
    let lane = Lane::start(g.clone(), 1, Gate::default(), move |b, c| {
        let mut reply = paired(b, c)?;
        match b.operation().get() {
            1 => reply.members.fill((
                b.members().first().ok_or(Failure::Provider)?.clone(),
                Probability::ONE,
            )),
            2 => {
                reply.generation = generation("foreign", "1")
                    .map_err(|_| Failure::Provider)?
            },
            3 => reply.operation = NonZeroU64::MIN,
            _ => reply.members.clear(),
        }
        Ok(reply)
    })?;
    for i in 1..=4 {
        let op = lane.submit_batch(batch(&g, i)?)?;
        assert_eq!(other.status(&op), Err(Failure::Denied));
        assert_eq!(
            lane.await_result(&op, Duration::from_secs(2)),
            Err(Failure::Provider)
        );
        assert!(matches!(
            lane.submit_batch(batch(&g, i)?),
            Err(Failure::Stale)
        ));
    }
    Ok(())
}

#[test]
fn credit_conservation_under_seeded_submission_and_consumption() -> Test {
    let g = generation("t", "1")?;
    let lane = Lane::start(g.clone(), 4, Gate::default(), paired)?;
    let mut model = Vec::new();
    let mut seed = 0x5eed_u32;
    for i in 1..=256 {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        if seed.is_multiple_of(3) && !model.is_empty() {
            let op = model.swap_remove(seed as usize % model.len());
            if seed.is_multiple_of(2) {
                lane.cancel(&op)?;
            }
            let result = lane.await_result(&op, Duration::from_secs(1));
            if seed.is_multiple_of(2) {
                assert_eq!(result, Err(Failure::Cancelled));
            } else {
                assert_eq!(result?.len(), 2);
            }
        } else {
            let result = lane.submit_batch(batch(&g, i)?);
            if model.len() == 4 {
                assert!(matches!(result, Err(Failure::Capacity)));
            } else {
                model.push(result?);
            }
        }
    }
    Ok(())
}

#[test]
fn same_source_with_changed_deployment_or_downgrade_never_calls_provider()
-> Test {
    use li_core::scoped::{DefinitionFields, DefinitionPin};
    let g = generation("t", "1")?;
    let make = |deployment, profile| {
        DefinitionPin::new(DefinitionFields {
            source: pin("t", "approved", Kind::Definition, "src")?,
            namespace: "n",
            ontology: "o",
            version: "3",
            symbol_kind: "type",
            symbol_key: "s",
            generation: "g",
            deployment,
            profile,
            archive: [1; 32],
            compiled: [2; 32],
            required: 1,
            evidence: pin("t", "approved", Kind::Payload, "evidence")?,
        })
    };
    let approved = make("d", "strict")?;
    assert!(
        g.clone()
            .with_definition(make("d", "weak")?, "strict", 1)
            .is_err()
    );
    assert!(
        g.clone()
            .with_definition(approved.clone(), "strict", 0)
            .is_err()
    );
    let trusted = g.clone().with_definition(approved, "strict", 1)?;
    let alternate =
        g.with_definition(make("other", "strict")?, "strict", 1)?;
    let (tx, rx) = std::sync::mpsc::sync_channel(1);
    let lane = Lane::start(trusted, 1, Gate::default(), move |b, c| {
        tx.send(()).map_err(|_| Failure::Provider)?;
        paired(b, c)
    })?;
    assert!(matches!(
        lane.submit_batch(batch(&alternate, 1)?),
        Err(Failure::Stale)
    ));
    drop(lane);
    assert!(rx.try_recv().is_err());
    Ok(())
}
