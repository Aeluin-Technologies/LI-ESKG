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
                owner: self.head.clone(),
                limits: FileLimits {
                    records: 16,
                    members: 2,
                    bytes: 65536,
                },
            },
            self.gate.clone(),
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
