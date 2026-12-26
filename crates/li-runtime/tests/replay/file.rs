//! Exercise the real acceptance log using an independent in-memory anchor.

use std::sync::{Arc, Mutex};

use li_runtime::sealed::collective::{JournalAccess, JournalFence};
use li_storage::ledger::frame::{
    Anchor, AnchorStore, FileJournal, FrameError, Limits as FileLimits,
};

use super::super::*;

#[derive(Clone)]
struct Head(Arc<Mutex<Anchor>>);
impl AnchorStore for Head {
    fn load(&self, scope: &Ref) -> Result<Anchor, FrameError> {
        let current = self.0.lock().map_err(|_| FrameError::Untrusted)?;
        if &current.scope != scope {
            return Err(FrameError::Untrusted);
        }
        Ok(current.clone())
    }

    fn advance(
        &mut self,
        expected: &Anchor,
        next: &Anchor,
    ) -> Result<(), FrameError> {
        let mut current = self.0.lock().map_err(|_| FrameError::Untrusted)?;
        if *current != *expected {
            return Err(FrameError::Untrusted);
        }
        *current = next.clone();
        Ok(())
    }
}

impl JournalFence for Revocable {
    fn with_journal_access<T>(
        &self,
        _: JournalAccess<'_>,
        action: impl FnOnce() -> T,
    ) -> Option<T> {
        let denied = self.0.lock().ok()?;
        (!*denied).then(action)
    }
}

fn reopen(
    path: &tempfile::NamedTempFile,
    head: &Head,
    gate: &Revocable,
    scope: &Ref,
) -> Result<PrivateJournal<FileJournal<Head>>, Failure> {
    PrivateJournal::open_file(
        path.reopen().map_err(|_| Failure::Closed)?,
        scope.clone(),
        head.clone(),
        FileLimits {
            records: 2,
            members: 2,
            bytes: 8192,
        },
        gate,
    )
}

#[test]
fn cancel_after_sync_reopen_and_recompute_exactly_once_per_attempt()
-> Result<(), Error> {
    let p = input("1")?;
    let scope = p.generation.scope();
    let head = Head(Arc::new(Mutex::new(Anchor::initial(
        scope.clone(),
        NonZeroU64::MIN,
    )?)));
    let gate = Revocable::default();
    let file = tempfile::NamedTempFile::new()?;
    let mut journal = reopen(&file, &head, &gate, scope)?;
    let (tx, entered) = mpsc::sync_channel(1);
    let (resume, rx) = mpsc::sync_channel(1);
    let lane = start_with(
        &mut journal,
        p.clone(),
        Pair {
            block: Some((tx, Mutex::new(rx))),
            ..Pair::default()
        },
        gate.clone(),
    )?;
    let op = lane.submit_batch(batch(&p, 1)?)?;
    entered.recv_timeout(WAIT)?;
    assert_eq!(head.load(scope)?.sequence, 1);
    lane.cancel(&op)?;
    resume.send(())?;
    assert_eq!(lane.await_result(&op, WAIT), Err(Failure::Cancelled));
    drop(lane);
    drop(journal);
    let anchor = head.load(scope)?;
    let bytes = std::fs::read(file.path())?;
    *gate.0.lock().map_err(|_| Failure::Closed)? = true;
    assert!(matches!(
        reopen(&file, &head, &gate, scope),
        Err(Failure::Denied)
    ));
    assert_eq!(anchor, head.load(scope)?);
    *gate.0.lock().map_err(|_| Failure::Closed)? = false;
    let mut outputs = Vec::new();
    for _ in 0..2 {
        let mut journal = reopen(&file, &head, &gate, scope)?;
        let lane = start_with(
            &mut journal,
            p.clone(),
            Pair::default(),
            gate.clone(),
        )?;
        let op = lane.submit_batch(batch(&p, 1)?)?;
        let result = lane.await_result(&op, WAIT)?;
        let [first, second] = result.as_slice() else {
            return Err("missing joint member".into());
        };
        assert!((second.value() - 0.75).abs() < 1e-12);
        outputs.push((first.value().to_bits(), second.value().to_bits()));
        assert_eq!(head.load(scope)?.sequence, 1);
        assert_eq!(std::fs::read(file.path())?, bytes);
    }
    assert!(matches!(outputs.as_slice(),[a,b] if a==b));
    Ok(())
}

#[test]
fn superseded_anchor_blocks_emission_before_any_file_append()
-> Result<(), Error> {
    let p = input("1")?;
    let scope = p.generation.scope();
    let head = Head(Arc::new(Mutex::new(Anchor::initial(
        scope.clone(),
        NonZeroU64::MIN,
    )?)));
    let gate = Revocable::default();
    let file = tempfile::NamedTempFile::new()?;
    let mut journal = reopen(&file, &head, &gate, scope)?;
    let (tx, entered) = mpsc::sync_channel(1);
    let (_resume, rx) = mpsc::sync_channel(1);
    let lane = start_with(
        &mut journal,
        p.clone(),
        Pair {
            block: Some((tx, Mutex::new(rx))),
            ..Pair::default()
        },
        gate,
    )?;
    head.0.lock().map_err(|_| Failure::Closed)?.epoch += 1;
    let op = lane.submit_batch(batch(&p, 1)?)?;
    assert_eq!(lane.await_result(&op, WAIT), Err(Failure::UnknownCommit));
    drop(lane);
    assert!(entered.try_recv().is_err());
    assert_eq!(file.as_file().metadata()?.len(), 0);
    assert_eq!(head.load(scope)?.sequence, 0);
    Ok(())
}

fn pinned(deployment: &str) -> Result<Generation, Error> {
    use li_core::scoped::{DefinitionFields, DefinitionPin};
    let definition = DefinitionPin::new(DefinitionFields {
        source: pin(Kind::Definition, "type", "src")?,
        namespace: "images",
        ontology: "images",
        version: "1",
        symbol_kind: "type",
        symbol_key: "portrait",
        generation: "1",
        deployment,
        profile: "strict",
        archive: [1; 32],
        compiled: [2; 32],
        required: 1,
        evidence: pin(Kind::Payload, "evidence", "1")?,
    })?;
    Ok(input("1")?
        .generation
        .with_definition(definition, "strict", 1)?)
}

#[test]
fn generation_bound_replay_refuses_changed_deployment_and_unbound_open()
-> Result<(), Error> {
    let mut p = input("1")?;
    p.generation = pinned("active")?;
    let head = Head(Arc::new(Mutex::new(Anchor::initial_bound(
        p.generation.clone(),
        NonZeroU64::MIN,
    )?)));
    let gate = Revocable::default();
    let file = tempfile::NamedTempFile::new()?;
    let open = |generation: Generation| {
        PrivateJournal::open_bound_file(
            file.reopen().map_err(|_| Failure::Closed)?,
            generation,
            head.clone(),
            FileLimits {
                records: 1,
                members: 2,
                bytes: 8192,
            },
            &gate,
        )
    };
    let resolve = || -> Result<Vec<u64>, Error> {
        let mut journal = open(p.generation.clone())?;
        let lane = start_with(
            &mut journal,
            p.clone(),
            Pair::default(),
            gate.clone(),
        )?;
        let op = lane.submit_batch(batch(&p, 1)?)?;
        Ok(lane
            .await_result(&op, WAIT)?
            .iter()
            .map(|value| value.value().to_bits())
            .collect())
    };
    let original = resolve()?;
    let committed = head.load(p.generation.scope())?;
    assert_eq!(committed.sequence, 1);
    assert!(matches!(open(pinned("retired")?), Err(Failure::Denied)));
    assert!(matches!(
        reopen(&file, &head, &gate, p.generation.scope()),
        Err(Failure::Denied)
    ));
    *gate.0.lock().map_err(|_| Failure::Closed)? = true;
    assert!(matches!(open(p.generation.clone()), Err(Failure::Denied)));
    assert_eq!(head.load(p.generation.scope())?, committed);
    *gate.0.lock().map_err(|_| Failure::Closed)? = false;
    assert_eq!(resolve()?, original);
    assert_eq!(head.load(p.generation.scope())?.sequence, 1);
    Ok(())
}

mod resolution;
