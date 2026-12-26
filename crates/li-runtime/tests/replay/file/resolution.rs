//! Real L/2.2 restart and whole-history authorization witnesses.

use super::*;
use li_core::CommitVersion;
use li_runtime::sealed::collective::resolution::{
    Access, ResolutionFence, ResolutionLane, Store,
};

impl ResolutionFence for Revocable {
    fn with_history<T>(
        &self,
        _: Access<'_>,
        action: impl FnOnce() -> T,
    ) -> Option<T> {
        let denied = self.0.lock().ok()?;
        (!*denied).then(action)
    }
}

struct Fixture {
    projection: Projection,
    head: Head,
    file: tempfile::NamedTempFile,
    gate: Revocable,
}
impl Fixture {
    fn new() -> Result<Self, Error> {
        let mut projection = input("1")?;
        projection.generation = pinned("active")?;
        let head = Head(Arc::new(Mutex::new(Anchor::initial_resolutions(
            projection.generation.clone(),
            NonZeroU64::MIN,
        )?)));
        Ok(Self {
            projection,
            head,
            file: tempfile::NamedTempFile::new()?,
            gate: Revocable::default(),
        })
    }
    fn open(
        &self,
        pair: Pair,
    ) -> Result<ResolutionLane<Head, Revocable>, Failure> {
        self.open_as(pair, self.head.clone(), self.gate.clone())
    }
    fn open_as<A: AnchorStore + Send + 'static, G: ResolutionFence>(
        &self,
        pair: Pair,
        owner: A,
        gate: G,
    ) -> Result<ResolutionLane<A, G>, Failure> {
        ResolutionLane::open(
            self.projection.clone(),
            BTreeMap::from([(ID, Box::new(pair) as Box<dyn FactorProvider>)]),
            Limits {
                slots: 2,
                admission: Budget {
                    proposals: 8,
                    labels: 8,
                    cells: 4,
                    tensor_bytes: 36,
                },
                work: 1000,
            },
            Store {
                file: self.file.reopen().map_err(|_| Failure::Closed)?,
                owner,
                limits: FileLimits {
                    records: 16,
                    members: 2,
                    bytes: 65536,
                },
            },
            gate,
        )
    }
    fn sequence(&self) -> Result<u64, Error> {
        Ok(self.head.load(self.projection.generation.scope())?.sequence)
    }
    fn op(&self, key: &str) -> Result<Ref, ScopeError> {
        pin(Kind::Operation, key, "co-reference-first-v1")
    }
    fn deny(&self, value: bool) -> Result<(), Error> {
        *self.gate.0.lock().map_err(|_| Failure::Closed)? = value;
        Ok(())
    }
}

#[test]
fn resolved_restart_bypasses_providers_and_fences_historical_reads()
-> Result<(), Error> {
    let f = Fixture::new()?;
    let p = &f.projection;
    let lane = f.open(Pair::default())?;
    let op = lane.submit_batch(batch(p, 1)?)?;
    let result = lane.await_result(&op, WAIT)?;
    assert_eq!(f.sequence()?, 2);
    drop(lane);
    let bytes = std::fs::read(f.file.path())?;
    f.deny(true)?;
    assert!(matches!(f.open(Pair::default()), Err(Failure::Denied)));
    f.deny(false)?;
    let lane = f.open(Pair {
        unsupported: true,
        ..Pair::default()
    })?;
    let op = lane.submit_batch(batch(p, 1)?)?;
    assert_eq!(lane.await_result(&op, WAIT)?, result);
    assert_eq!(std::fs::read(f.file.path())?, bytes);
    let first = f.op("1")?;
    let prior = lane
        .as_of(&first, CommitVersion::new(2))?
        .ok_or("lost result")?;
    assert_eq!(
        prior
            .members
            .iter()
            .map(|(_, value)| *value)
            .collect::<Vec<_>>(),
        result
    );
    assert!(prior.influences.contains(&pin(Kind::Factor, "pair", "1")?));
    assert!(prior.influences.contains(&pin(Kind::Root, "pair", "1")?));
    assert_eq!(
        lane.affected(&pin(Kind::Root, "absent", "1")?)?,
        [CommitVersion::new(1), CommitVersion::new(2)]
    );
    f.deny(true)?;
    assert!(matches!(
        lane.as_of(&first, CommitVersion::new(2)),
        Err(Failure::Denied)
    ));
    assert!(matches!(lane.affected(&first), Err(Failure::Denied)));
    assert!(matches!(
        lane.submit_batch(batch(p, 2)?),
        Err(Failure::Denied)
    ));
    Ok(())
}

struct LostResponse(Head);
impl AnchorStore for LostResponse {
    fn load(&self, scope: &Ref) -> Result<Anchor, FrameError> {
        self.0.load(scope)
    }
    fn advance(
        &mut self,
        expected: &Anchor,
        next: &Anchor,
    ) -> Result<(), FrameError> {
        self.0.advance(expected, next)?;
        if next.sequence == 2 {
            return Err(FrameError::File);
        }
        Ok(())
    }
}

#[test]
fn lost_resolution_ack_requires_recovery_before_releasing_answer()
-> Result<(), Error> {
    let f = Fixture::new()?;
    let lane = f.open_as(
        Pair::default(),
        LostResponse(f.head.clone()),
        f.gate.clone(),
    )?;
    let op = lane.submit_batch(batch(&f.projection, 1)?)?;
    assert_eq!(lane.await_result(&op, WAIT), Err(Failure::UnknownCommit));
    assert_eq!(f.sequence()?, 2);
    drop(lane);
    let lane = f.open(Pair {
        unsupported: true,
        ..Pair::default()
    })?;
    let resumed = lane.submit_batch(batch(&f.projection, 1)?)?;
    assert_eq!(lane.await_result(&resumed, WAIT)?.len(), 2);
    assert_eq!(f.sequence()?, 2);
    Ok(())
}

use li_runtime::sealed::Status;
use li_storage::ledger::frame::Correction;

#[test]
fn administrative_successor_retires_unread_result_and_preserves_history()
-> Result<(), Error> {
    let f = Fixture::new()?;
    let p = &f.projection;
    let lane = f.open(Pair::default())?;
    let op = lane.submit_batch(batch(p, 1)?)?;
    let start = std::time::Instant::now();
    while lane.status(&op)? != Status::Ready {
        assert!(start.elapsed() < WAIT);
        std::thread::yield_now();
    }
    let link = Correction {
        predecessor: f.op("1")?,
        basis: pin(Kind::Payload, "review", "1")?,
    };
    let next = batch(p, 2)?;
    f.deny(true)?;
    assert_eq!(lane.correct(&next, &link), Err(Failure::Denied));
    assert_eq!(f.sequence()?, 2);
    f.deny(false)?;
    assert_eq!(lane.correct(&next, &link)?, CommitVersion::new(4));
    assert_eq!(lane.await_result(&op, WAIT), Err(Failure::Denied));
    drop(lane);
    let reopened = f.open(Pair {
        unsupported: true,
        ..Pair::default()
    })?;
    assert_eq!(reopened.correct(&next, &link)?, CommitVersion::new(4));
    assert!(matches!(
        reopened.submit_batch(batch(p, 1)?),
        Err(Failure::Denied)
    ));
    let old = reopened
        .as_of(&link.predecessor, CommitVersion::new(3))?
        .ok_or("lost predecessor")?;
    assert!(
        reopened
            .as_of(&link.predecessor, CommitVersion::new(4))?
            .is_none()
    );
    let corrected = reopened
        .as_of(&f.op("2")?, CommitVersion::new(4))?
        .ok_or("missing successor")?;
    assert_eq!(old.members, corrected.members);
    assert_eq!(old.influences, corrected.influences);
    assert_eq!(
        reopened.direct_mentions(&link.basis)?,
        [CommitVersion::new(3), CommitVersion::new(4)]
    );
    assert_eq!(f.sequence()?, 4);
    Ok(())
}

#[test]
fn cancel_during_emission_retains_acceptance_then_resumes_once()
-> Result<(), Error> {
    let f = Fixture::new()?;
    let (tx, entered) = mpsc::sync_channel(1);
    let (resume, rx) = mpsc::sync_channel(1);
    let lane = f.open(Pair {
        block: Some((tx, Mutex::new(rx))),
        ..Pair::default()
    })?;
    let op = lane.submit_batch(batch(&f.projection, 1)?)?;
    entered.recv_timeout(WAIT)?;
    lane.cancel(&op)?;
    resume.send(())?;
    assert_eq!(lane.await_result(&op, WAIT), Err(Failure::Cancelled));
    drop(lane);
    assert_eq!(f.sequence()?, 1);
    let lane = f.open(Pair::default())?;
    let op = lane.submit_batch(batch(&f.projection, 1)?)?;
    assert_eq!(lane.await_result(&op, WAIT)?.len(), 2);
    assert_eq!(f.sequence()?, 2);
    let next = lane.submit_batch(batch(&f.projection, 2)?)?;
    assert_eq!(lane.await_result(&next, WAIT)?.len(), 2);
    assert_eq!(f.sequence()?, 4);
    Ok(())
}

struct RevokePublication;
impl ResolutionFence for RevokePublication {
    fn with_history<T>(
        &self,
        access: Access<'_>,
        action: impl FnOnce() -> T,
    ) -> Option<T> {
        (!matches!(access, Access::Publish(..))).then(action)
    }
}
#[test]
fn revocation_at_publish_never_installs_a_resolution() -> Result<(), Error> {
    let f = Fixture::new()?;
    let lane =
        f.open_as(Pair::default(), f.head.clone(), RevokePublication)?;
    let op = lane.submit_batch(batch(&f.projection, 1)?)?;
    assert_eq!(lane.await_result(&op, WAIT), Err(Failure::Denied));
    assert_eq!(f.sequence()?, 1);
    assert!(lane.as_of(&f.op("1")?, CommitVersion::new(1))?.is_none());
    Ok(())
}
