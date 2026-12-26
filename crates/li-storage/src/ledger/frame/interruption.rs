//! Process-only failure injection with a dedicated test binary and private
//! files.
use std::cell::Cell;
use std::path::{Path, PathBuf};
use std::process::Command;

use li_core::Probability;
use li_core::scoped::{DefinitionFields, DefinitionPin, Issuer, ScopeError};

use super::*;

type TestResult<T = ()> = Result<T, Box<dyn std::error::Error>>;
const CHILD: &str = "LI_STORAGE_TEST_INTERRUPTION";
const STOPPED: i32 = 86;
thread_local! {static TARGET: Cell<Option<u8>> = const { Cell::new(None) };}

pub(super) fn visit(stage: u8) {
    if TARGET.get() == Some(stage) {
        std::process::exit(STOPPED);
    }
}

fn pin(kind: Kind, key: &str) -> Result<Ref, ScopeError> {
    Ref::new("t", Issuer::new("o", "i", "w", "purpose")?, kind, key, "1")
}

fn generation() -> TestResult<Generation> {
    let rule = DefinitionPin::new(DefinitionFields {
        source: pin(Kind::Definition, "rule")?,
        namespace: "ns",
        ontology: "id",
        version: "1",
        symbol_kind: "type",
        symbol_key: "object",
        generation: "g",
        deployment: "d",
        profile: "verified",
        archive: [1; 32],
        compiled: [2; 32],
        required: 1,
        evidence: pin(Kind::Payload, "evidence")?,
    })?;
    Ok(
        Generation::new(pin(Kind::Scope, "s")?, pin(Kind::Generation, "g")?)?
            .with_definition(rule, "verified", 1)?,
    )
}

fn operation() -> TestResult<Ref> {
    Ok(Ref::new(
        "t",
        generation()?.scope().issuer().clone(),
        Kind::Operation,
        "1",
        "co-reference-first-v1",
    )?)
}
fn answer() -> TestResult<Outcome> {
    Ok(Outcome {
        members: Box::new([(pin(Kind::Observation, "a")?, Probability::ONE)]),
        influences: Box::new([pin(Kind::Root, "origin")?]),
        correction: None,
    })
}

// Synthetic fixture. Static fields come from the independent test manifest.
// The journal lock serializes this owner. No production trust or durability.
struct Owner(PathBuf);

impl Owner {
    fn save(&self, name: &str, head: &Anchor) -> TestResult {
        let mut file = tempfile::NamedTempFile::new_in(&self.0)?;
        file.write_all(&head.epoch.to_be_bytes())?;
        file.write_all(&head.sequence.to_be_bytes())?;
        file.write_all(&head.digest)?;
        file.as_file().sync_all()?;
        file.persist(self.0.join(name))?;
        Ok(())
    }

    fn read(&self, name: &str, scope: &Ref) -> Result<Anchor, FrameError> {
        let generation = generation().map_err(|_| FrameError::Invalid)?;
        if generation.scope() != scope {
            return Err(FrameError::Invalid);
        }
        let mut head =
            Anchor::initial_resolutions(generation, NonZeroU64::MIN)?;
        let mut file = File::open(self.0.join(name))?;
        let mut bytes = [0; 8];
        file.read_exact(&mut bytes)?;
        head.epoch = u64::from_be_bytes(bytes);
        file.read_exact(&mut bytes)?;
        head.sequence = u64::from_be_bytes(bytes);
        file.read_exact(&mut head.digest)?;
        if file.read(&mut [0])? != 0 {
            return Err(FrameError::Invalid);
        }
        Ok(head)
    }
}

impl AnchorStore for Owner {
    fn load(&self, scope: &Ref) -> Result<Anchor, FrameError> {
        self.read("anchor", scope)
    }

    fn retain_proposal(
        &mut self,
        current: &Anchor,
        proposed: &Anchor,
        frame: &[u8],
    ) -> Result<(), FrameError> {
        if &self.load(&current.scope)? != current ||
            !frame.ends_with(&proposed.digest)
        {
            return Err(FrameError::Untrusted);
        }
        self.save("previous", current)
            .map_err(|_| FrameError::File)?;
        self.save("proposal", proposed)
            .map_err(|_| FrameError::File)
    }

    fn advance(
        &mut self,
        expected: &Anchor,
        next: &Anchor,
    ) -> Result<(), FrameError> {
        if &self.load(&expected.scope)? != expected {
            return Err(FrameError::Untrusted);
        }
        self.save("anchor", next).map_err(|_| FrameError::File)
    }
}
// Synthetic one-use approval, explicitly granted separately from retention.
struct Approval<'a> {
    owner: &'a mut Owner,
    live: bool,
}
impl AnchorStore for Approval<'_> {
    fn load(&self, scope: &Ref) -> Result<Anchor, FrameError> {
        self.owner.load(scope)
    }

    fn advance(&mut self, _: &Anchor, _: &Anchor) -> Result<(), FrameError> {
        Err(FrameError::Untrusted)
    }
}
impl TailAuthority for Approval<'_> {
    fn approved_tail(&self, head: &Anchor) -> Result<Anchor, FrameError> {
        if !self.live || &self.owner.read("previous", &head.scope)? != head {
            return Err(FrameError::Untrusted);
        }
        self.owner.read("proposal", &head.scope)
    }

    fn confirm(
        &mut self,
        head: &Anchor,
        approved: &Anchor,
        next: &Anchor,
    ) -> Result<(), FrameError> {
        if &self.approved_tail(head)? != approved {
            return Err(FrameError::Untrusted);
        }
        self.live = false;
        self.owner.advance(head, next)
    }
}

fn limits() -> Limits {
    Limits {
        records: 2,
        members: 1,
        bytes: 4096,
    }
}

fn open(dir: &Path) -> TestResult<ResolutionJournal<Owner>> {
    let file = File::options()
        .read(true)
        .write(true)
        .open(dir.join("log"))?;
    Ok(ResolutionJournal::open(
        file,
        generation()?,
        Owner(dir.to_owned()),
        limits(),
    )?)
}

#[test]
fn process_interruptions() -> TestResult {
    if let Some(value) = std::env::var_os(CHILD) {
        let stage = value.to_str().ok_or("stage")?.parse::<u8>()?;
        let mut log = open(Path::new("."))?;
        let op = operation()?;
        if stage < 4 {
            TARGET.set(Some(stage));
        }
        log.accept(
            &log.head()?,
            &op,
            &generation()?,
            &[pin(Kind::Observation, "a")?],
        )?;
        if stage >= 4 {
            TARGET.set(Some(stage - 4));
        }
        log.resolve(&log.head()?, &op, answer()?)?;
        return Err("interruption hook was missed".into());
    }
    for stage in 0..8 {
        let dir = tempfile::tempdir()?;
        let mut owner = Owner(dir.path().to_owned());
        owner.save(
            "anchor",
            &Anchor::initial_resolutions(generation()?, NonZeroU64::MIN)?,
        )?;
        let path = dir.path().join("log");
        File::create_new(&path)?;
        let status = Command::new(std::env::current_exe()?)
            .args([
                "--exact",
                "ledger::frame::interruption::process_interruptions",
            ])
            .env(CHILD, stage.to_string())
            .current_dir(dir.path())
            .status()?;
        assert_eq!(status.code(), Some(STOPPED));
        let head = owner.load(generation()?.scope())?;
        let cut = stage % 4;
        assert_eq!(head.sequence, u64::from(stage >= 4) + u64::from(cut == 3));
        let before = std::fs::read(&path)?;
        let mut recovered = open(dir.path());
        let approved = owner.read("proposal", generation()?.scope())?;
        assert_eq!(approved.sequence, u64::from(stage >= 4) + 1);
        if matches!(cut, 1 | 2) {
            assert!(recovered.is_err());
            assert_eq!(owner.load(generation()?.scope())?, head);
            assert_eq!(std::fs::read(&path)?, before);
            let mut permit = Approval {
                owner: &mut owner,
                live: false,
            };
            let confirm = |permit: &mut Approval<'_>| -> TestResult {
                let file =
                    File::options().read(true).write(true).open(&path)?;
                reconcile_tail(file, &generation()?, permit, limits())?;
                Ok(())
            };
            assert!(confirm(&mut permit).is_err());
            assert_eq!(permit.load(generation()?.scope())?, head);
            permit.live = true;
            confirm(&mut permit)?;
            assert!(!permit.live);
            assert!(confirm(&mut permit).is_err());
            assert_eq!(
                permit.load(generation()?.scope())?.digest,
                approved.digest
            );
            assert_eq!(std::fs::read(&path)?, before);
            recovered = open(dir.path());
        }
        let mut log = recovered?;
        let current = owner.load(generation()?.scope())?;
        let expired = Approval {
            owner: &mut owner,
            live: true,
        };
        assert!(expired.approved_tail(&current).is_err());
        let confirmed = u64::from(matches!(cut, 1 | 2));
        assert_eq!(current.sequence, head.sequence + confirmed);
        assert_eq!(current.epoch, head.epoch + confirmed + 1);
        let op = operation()?;
        assert_eq!(log.current(&op)?.is_some(), current.sequence == 2);
        let accepted = log.accept(
            &log.head()?,
            &op,
            &generation()?,
            &[pin(Kind::Observation, "a")?],
        )?;
        assert_eq!(accepted.replayed, current.sequence >= 1);
        let resolved = log.resolve(&log.head()?, &op, answer()?)?;
        assert_eq!(resolved.replayed, current.sequence == 2);
        assert_eq!(owner.load(generation()?.scope())?.sequence, 2);
    }
    Ok(())
}
