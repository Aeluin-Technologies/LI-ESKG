//! Restart checks with an independent test anchor and a real local file.

use std::cell::RefCell;
use std::fs::File;
use std::num::NonZeroU64;
use std::rc::Rc;

use li_core::scoped::{Generation, Issuer, Kind, Ref, ScopeError};
use li_storage::ledger::frame::{
    Anchor, AnchorStore, FileJournal, FrameError, Limits,
};

type TestResult<T = ()> = Result<T, Box<dyn std::error::Error>>;

#[derive(Clone, Default)]
struct Owner(Rc<RefCell<Option<Anchor>>>);

impl AnchorStore for Owner {
    fn load(&self, _: &Ref) -> Result<Anchor, FrameError> {
        self.0.borrow().clone().ok_or(FrameError::Untrusted)
    }

    fn advance(
        &mut self,
        expected: &Anchor,
        next: &Anchor,
    ) -> Result<(), FrameError> {
        let mut current = self.0.borrow_mut();
        if current.as_ref() != Some(expected) {
            return Err(FrameError::Untrusted);
        }
        *current = Some(next.clone());
        Ok(())
    }
}

fn pin(kind: Kind, key: &str) -> Result<Ref, ScopeError> {
    Ref::new("t", Issuer::new("o", "i", "w", "c")?, kind, key, "1")
}

fn scope() -> Result<Ref, ScopeError> {
    pin(Kind::Scope, "s")
}

fn generation() -> Result<Generation, ScopeError> {
    Generation::new(scope()?, pin(Kind::Generation, "g")?)
}

fn limits() -> Limits {
    Limits {
        records: 5,
        members: 8,
        bytes: 4096,
    }
}

fn owner() -> TestResult<Owner> {
    let owner = Owner::default();
    *owner.0.borrow_mut() = Some(Anchor::initial(scope()?, NonZeroU64::MIN)?);
    Ok(owner)
}

fn open(file: File, owner: Owner) -> Result<FileJournal<Owner>, FrameError> {
    FileJournal::open(
        file,
        scope().map_err(|_| FrameError::Invalid)?,
        owner,
        limits(),
    )
}

#[test]
fn sync_reopen_and_retry_preserve_one_operation_across_writer_epochs()
-> TestResult {
    let path = tempfile::NamedTempFile::new()?;
    let owner = owner()?;
    let operation = pin(Kind::Operation, "p")?;
    let members = [pin(Kind::Observation, "a")?];
    let mut log = open(path.reopen()?, owner.clone())?;
    assert!(open(path.reopen()?, owner.clone()).is_err());
    let old = log.head();
    let first = log.accept(&old, &operation, &generation()?, &members)?;
    assert!(!first.replayed);
    drop(log);
    let mut log = open(path.reopen()?, owner.clone())?;
    assert!(
        log.accept(&old, &operation, &generation()?, &members)
            .is_err()
    );
    let replay =
        log.accept(&log.head(), &operation, &generation()?, &members)?;
    assert!(replay.replayed);
    assert_eq!(first.version, replay.version);
    assert!(
        log.accept(
            &log.head(),
            &operation,
            &generation()?,
            &[pin(Kind::Observation, "b")?]
        )
        .is_err()
    );
    log.accept(
        &log.head(),
        &pin(Kind::Operation, "q")?,
        &generation()?,
        &members,
    )?;
    drop(log);
    let log = open(path.reopen()?, owner.clone())?;
    assert_eq!(owner.load(&scope()?)?.sequence, 2);
    drop(log);
    Ok(())
}

#[test]
fn missing_anchor_truncation_reordering_corruption_and_duplicate_are_refused()
-> TestResult {
    let path = tempfile::NamedTempFile::new()?;
    assert!(matches!(
        open(path.reopen()?, Owner::default()),
        Err(FrameError::Untrusted)
    ));
    let owner = owner()?;
    let mut log = open(path.reopen()?, owner.clone())?;
    let members = [pin(Kind::Observation, "a")?];
    log.accept(
        &log.head(),
        &pin(Kind::Operation, "p")?,
        &generation()?,
        &members,
    )?;
    let first = std::fs::read(path.path())?;
    log.accept(
        &log.head(),
        &pin(Kind::Operation, "q")?,
        &generation()?,
        &members,
    )?;
    drop(log);
    let full = std::fs::read(path.path())?;
    let second = full.get(first.len()..).ok_or("short frame")?;
    let unchanged = owner.load(&scope()?)?;
    for bytes in [
        Vec::new(),
        first.clone(),
        [second, &first].concat(),
        [first.as_slice(), &first].concat(),
        [full.as_slice(), &[0]].concat(),
    ] {
        std::fs::write(path.path(), bytes)?;
        assert!(open(path.reopen()?, owner.clone()).is_err());
        assert_eq!(owner.load(&scope()?)?, unchanged);
    }
    for offset in 0..full.len() {
        let mut modified = full.clone();
        *modified.get_mut(offset).ok_or("offset")? ^= 1;
        std::fs::write(path.path(), modified)?;
        assert!(open(path.reopen()?, owner.clone()).is_err());
    }
    assert_eq!(owner.load(&scope()?)?, unchanged);
    Ok(())
}

// Constructed independently with big-endian struct.pack and fixed tags.
fn golden() -> TestResult<Vec<u8>> {
    let hex = concat!(
        "000000924c4941460200000174000000000000000100000000000000010000000000000001",
        "0000000000000000000000000000000000000000000000000000000000000000",
        "0000004d0100016f000169000177000163000170000131",
        "00016f00016900017700016300017300013100016f000169000177000163000167000131",
        "0000000100016f000169000177000163000161000131"
    );
    finish_fixture(hex)
}

fn finish_fixture(hex: &str) -> TestResult<Vec<u8>> {
    let mut bytes = Vec::new();
    for pair in hex.as_bytes().as_chunks::<2>().0 {
        bytes.push(u8::from_str_radix(std::str::from_utf8(pair)?, 16)?);
    }
    let digest = blake3::hash(&bytes);
    bytes.extend_from_slice(digest.as_bytes());
    Ok(bytes)
}

#[test]
fn golden_frame_matches_writer_and_round_trips() -> TestResult {
    let path = tempfile::NamedTempFile::new()?;
    let owner = owner()?;
    let mut log = open(path.reopen()?, owner.clone())?;
    log.accept(
        &log.head(),
        &pin(Kind::Operation, "p")?,
        &generation()?,
        &[pin(Kind::Observation, "a")?],
    )?;
    drop(log);
    assert_eq!(std::fs::read(path.path())?, golden()?);
    open(path.reopen()?, owner)?;
    Ok(())
}

#[test]
fn malformed_frames_rejected_even_with_matching_digests() -> TestResult {
    let path = tempfile::NamedTempFile::new()?;
    let owner = owner()?;
    // Canonical fixture offsets: size, schema, tenant, incarnation, sequence,
    // epoch, predecessor, payload length, tag, issuer, member count and UTF-8.
    for (offset, value) in [
        (0, 0xff),
        (8, 3),
        (9, 1),
        (12, b'u'),
        (20, 2),
        (28, 2),
        (36, 0),
        (36, 2),
        (37, 1),
        (69, 0xff),
        (73, 2),
        (74, 0xff),
        (76, 0),
        (128, 0xff),
        (131, 0),
        (149, 0xff),
    ] {
        let mut bytes = golden()?;
        bytes.truncate(150);
        *bytes.get_mut(offset).ok_or("offset")? = value;
        let digest = *blake3::hash(&bytes).as_bytes();
        bytes.extend_from_slice(&digest);
        std::fs::write(path.path(), bytes)?;
        let head = Anchor {
            epoch: 1,
            sequence: 1,
            digest,
            ..Anchor::initial(scope()?, NonZeroU64::MIN)?
        };
        *owner.0.borrow_mut() = Some(head.clone());
        assert!(
            open(path.reopen()?, owner.clone()).is_err(),
            "offset {offset}"
        );
        assert_eq!(owner.load(&scope()?)?, head);
    }
    Ok(())
}

#[test]
fn repeated_client_key_at_a_new_valid_sequence_is_corruption() -> TestResult {
    let path = tempfile::NamedTempFile::new()?;
    let owner = owner()?;
    let first = golden()?;
    let mut next = first.clone();
    next.truncate(150);
    *next.get_mut(28).ok_or("sequence")? = 2;
    next.get_mut(37..69)
        .ok_or("predecessor")?
        .copy_from_slice(first.get(150..).ok_or("digest")?);
    let digest = *blake3::hash(&next).as_bytes();
    next.extend_from_slice(&digest);
    std::fs::write(path.path(), [first, next].concat())?;
    *owner.0.borrow_mut() = Some(Anchor {
        epoch: 1,
        sequence: 2,
        digest,
        ..Anchor::initial(scope()?, NonZeroU64::MIN)?
    });
    assert!(matches!(
        open(path.reopen()?, owner),
        Err(FrameError::Invalid)
    ));
    Ok(())
}

struct Interrupted {
    owner: Owner,
    after_commit: bool,
}

impl AnchorStore for Interrupted {
    fn load(&self, scope: &Ref) -> Result<Anchor, FrameError> {
        self.owner.load(scope)
    }

    fn advance(
        &mut self,
        expected: &Anchor,
        next: &Anchor,
    ) -> Result<(), FrameError> {
        if next.sequence == 0 {
            return self.owner.advance(expected, next);
        }
        if self.after_commit {
            self.owner.advance(expected, next)?;
        }
        Err(FrameError::Untrusted)
    }
}

#[test]
fn uncertain_append_fences_writer_and_only_acknowledged_tail_recovers()
-> TestResult {
    for after_commit in [false, true] {
        let path = tempfile::NamedTempFile::new()?;
        let owner = owner()?;
        let mut log = FileJournal::open(
            path.reopen()?,
            scope()?,
            Interrupted {
                owner: owner.clone(),
                after_commit,
            },
            limits(),
        )?;
        let operation = pin(Kind::Operation, "p")?;
        let members = [pin(Kind::Observation, "a")?];
        for _ in 0..2 {
            assert!(matches!(
                log.accept(&log.head(), &operation, &generation()?, &members),
                Err(FrameError::Untrusted)
            ));
        }
        drop(log);
        assert_eq!(std::fs::read(path.path())?, golden()?);
        let recovered = open(path.reopen()?, owner);
        if after_commit {
            let mut session = recovered?;
            assert!(
                session
                    .accept(
                        &session.head(),
                        &operation,
                        &generation()?,
                        &members
                    )?
                    .replayed
            );
        } else {
            assert!(matches!(recovered, Err(FrameError::Untrusted)));
        }
    }
    Ok(())
}

#[test]
fn scope_anchor_and_budget_mismatches_publish_nothing() -> TestResult {
    let path = tempfile::NamedTempFile::new()?;
    let owner = owner()?;
    let other = pin(Kind::Scope, "narrow")?;
    assert!(matches!(
        FileJournal::open(path.reopen()?, other, owner.clone(), limits()),
        Err(FrameError::Untrusted)
    ));
    let mut log = FileJournal::open(
        path.reopen()?,
        scope()?,
        owner.clone(),
        Limits {
            bytes: 181,
            ..limits()
        },
    )?;
    let operation = pin(Kind::Operation, "p")?;
    let members = [pin(Kind::Observation, "a")?];
    assert!(matches!(
        log.accept(&log.head(), &operation, &generation()?, &members),
        Err(FrameError::Limit)
    ));
    let head = owner.load(&scope()?)?;
    assert_eq!(head.sequence, 0);
    *owner.0.borrow_mut() = Some(Anchor { epoch: 2, ..head });
    assert!(matches!(
        log.accept(&log.head(), &operation, &generation()?, &members),
        Err(FrameError::Untrusted)
    ));
    assert_eq!(path.as_file().metadata()?.len(), 0);
    Ok(())
}

#[test]
fn same_length_alternative_history_fails_the_independent_anchor() -> TestResult
{
    let path = tempfile::NamedTempFile::new()?;
    let owner = owner()?;
    let mut log = open(path.reopen()?, owner.clone())?;
    log.accept(
        &log.head(),
        &pin(Kind::Operation, "q")?,
        &generation()?,
        &[pin(Kind::Observation, "a")?],
    )?;
    drop(log);
    std::fs::write(path.path(), golden()?)?;
    assert!(matches!(
        open(path.reopen()?, owner),
        Err(FrameError::Untrusted)
    ));
    Ok(())
}

#[test]
fn reject_oversized_body_before_reading_past_file_budget() -> TestResult {
    let path = tempfile::NamedTempFile::new()?;
    let owner = owner()?;
    *owner.0.borrow_mut() = Some(Anchor {
        epoch: 1,
        sequence: 1,
        ..Anchor::initial(scope()?, NonZeroU64::MIN)?
    });
    std::fs::write(path.path(), 1_048_576_u32.to_be_bytes())?;
    assert!(matches!(
        open(path.reopen()?, owner),
        Err(FrameError::Limit)
    ));
    Ok(())
}

#[test]
fn every_torn_tail_is_refused_without_rewriting_the_file() -> TestResult {
    let path = tempfile::NamedTempFile::new()?;
    let owner = owner()?;
    let mut log = open(path.reopen()?, owner.clone())?;
    log.accept(
        &log.head(),
        &pin(Kind::Operation, "p")?,
        &generation()?,
        &[pin(Kind::Observation, "a")?],
    )?;
    drop(log);
    let frame = golden()?;
    let head = owner.load(&scope()?)?;
    for end in 0..frame.len() {
        let prefix = frame.get(..end).ok_or("offset")?;
        std::fs::write(path.path(), prefix)?;
        assert!(open(path.reopen()?, owner.clone()).is_err());
        assert_eq!(owner.load(&scope()?)?, head);
        assert_eq!(std::fs::read(path.path())?, prefix);
    }
    Ok(())
}

#[test]
fn failed_write_fences_the_handle_and_preserves_the_claimed_head() -> TestResult
{
    let path = tempfile::NamedTempFile::new()?;
    let owner = owner()?;
    let mut log = open(File::open(path.path())?, owner.clone())?;
    let claim = owner.load(&scope()?)?;
    let op = pin(Kind::Operation, "p")?;
    let members = [pin(Kind::Observation, "a")?];
    assert!(matches!(
        log.accept(&log.head(), &op, &generation()?, &members),
        Err(FrameError::File)
    ));
    assert!(matches!(
        log.accept(&log.head(), &op, &generation()?, &members),
        Err(FrameError::Untrusted)
    ));
    assert_eq!(owner.load(&scope()?)?, claim);
    drop(log);
    let mut recovered = open(path.reopen()?, owner)?;
    assert!(
        !recovered
            .accept(&recovered.head(), &op, &generation()?, &members)?
            .replayed
    );
    Ok(())
}

fn bound(deployment: &str) -> TestResult<Generation> {
    use li_core::scoped::{DefinitionFields, DefinitionPin};
    let definition = DefinitionPin::new(DefinitionFields {
        source: pin(Kind::Definition, "rule")?,
        namespace: "ns",
        ontology: "identity",
        version: "3.1",
        symbol_kind: "type",
        symbol_key: "object",
        generation: "g1",
        deployment,
        profile: "verified",
        archive: [1; 32],
        compiled: [2; 32],
        required: 1,
        evidence: pin(Kind::Payload, "verification")?,
    })?;
    Ok(generation()?.with_definition(definition, "verified", 1)?)
}

#[test]
fn legacy_acceptance_profile_never_drops_definition_bindings() -> TestResult {
    let path = tempfile::NamedTempFile::new()?;
    let owner = owner()?;
    let mut log = open(path.reopen()?, owner.clone())?;
    let claim = owner.load(&scope()?)?;
    assert!(matches!(
        log.accept(
            &log.head(),
            &pin(Kind::Operation, "p")?,
            &bound("approved")?,
            &[pin(Kind::Observation, "a")?]
        ),
        Err(FrameError::Invalid)
    ));
    assert_eq!(owner.load(&scope()?)?, claim);
    assert_eq!(path.as_file().metadata()?.len(), 0);
    Ok(())
}

fn pinned_owner(trusted: Generation) -> TestResult<Owner> {
    let owner = Owner::default();
    *owner.0.borrow_mut() =
        Some(Anchor::initial_bound(trusted, NonZeroU64::MIN)?);
    Ok(owner)
}

#[test]
fn bound_store_requires_the_same_approved_generation_even_at_genesis()
-> TestResult {
    let path = tempfile::NamedTempFile::new()?;
    let trusted = bound("approved")?;
    let owner = pinned_owner(trusted.clone())?;
    assert!(Anchor::initial_bound(generation()?, NonZeroU64::MIN).is_err());
    assert!(open(path.reopen()?, owner.clone()).is_err());
    assert!(
        FileJournal::open_bound(
            path.reopen()?,
            trusted.clone(),
            self::owner()?,
            limits()
        )
        .is_err()
    );
    assert!(
        FileJournal::open_bound(
            path.reopen()?,
            bound("different")?,
            owner.clone(),
            limits()
        )
        .is_err()
    );
    let mut log = FileJournal::open_bound(
        path.reopen()?,
        trusted.clone(),
        owner.clone(),
        limits(),
    )?;
    let operation = pin(Kind::Operation, "p")?;
    let members = [pin(Kind::Observation, "a")?];
    assert!(
        log.accept(&log.head(), &operation, &generation()?, &members)
            .is_err()
    );
    assert!(
        log.accept(&log.head(), &operation, &bound("different")?, &members)
            .is_err()
    );
    assert_eq!(path.as_file().metadata()?.len(), 0);
    log.accept(&log.head(), &operation, &trusted, &members)?;
    drop(log);
    assert!(open(path.reopen()?, owner.clone()).is_err());
    let mut log = FileJournal::open_bound(
        path.reopen()?,
        trusted.clone(),
        owner.clone(),
        limits(),
    )?;
    assert!(
        log.accept(&log.head(), &operation, &trusted, &members)?
            .replayed
    );
    assert!(
        log.accept(&log.head(), &operation, &generation()?, &members)
            .is_err()
    );
    assert_eq!(owner.load(&scope()?)?.sequence, 1);
    Ok(())
}

#[test]
fn changed_definition_rejected_with_matching_frame_and_head_digest()
-> TestResult {
    let trusted = bound("approved")?;
    let operation = pin(Kind::Operation, "p")?;
    let members = [pin(Kind::Observation, "a")?];
    for variant in ["deployment", "evidence", "mask", "compiled", "archive"] {
        let mut fields = trusted.definition().ok_or("missing pin")?.fields();
        match variant {
            "deployment" => fields.deployment = "changed",
            "evidence" => fields.evidence = pin(Kind::Payload, "other")?,
            "mask" => fields.required = 0,
            "compiled" => fields.compiled = [8; 32],
            "archive" => fields.archive = [9; 32],
            _ => return Err("invalid case".into()),
        }
        let changed = generation()?.with_definition(
            li_core::scoped::DefinitionPin::new(fields)?,
            "verified",
            1,
        )?;
        let path = tempfile::NamedTempFile::new()?;
        let owner = pinned_owner(changed.clone())?;
        let mut log = FileJournal::open_bound(
            path.reopen()?,
            changed.clone(),
            owner.clone(),
            limits(),
        )?;
        log.accept(&log.head(), &operation, &changed, &members)?;
        drop(log);
        let mut anchor = owner.load(&scope()?)?;
        anchor.generation = Some(trusted.clone());
        *owner.0.borrow_mut() = Some(anchor);
        assert!(
            FileJournal::open_bound(
                path.reopen()?,
                trusted.clone(),
                owner,
                limits()
            )
            .is_err(),
            "{variant}"
        );
    }
    Ok(())
}

#[test]
fn bound_golden_vector_includes_the_complete_definition() -> TestResult {
    let fixture = finish_fixture(concat!(
        "000001454c494146020100017400000000000000010000000000000001000000",
        "0000000001000000000000000000000000000000000000000000000000000000",
        "0000000000000001000100016f00016900017700016300017000013100016f00",
        "016900017700016300017300013100016f000169000177000163000167000131",
        "00016f000169000177000163000472756c6500013100026e7300086964656e74",
        "6974790003332e3100047479706500066f626a65637400026731000861707072",
        "6f76656400087665726966696564010101010101010101010101010101010101",
        "0101010101010101010101010101020202020202020202020202020202020202",
        "0202020202020202020202020202000000000000000100016f00016900017700",
        "0163000c766572696669636174696f6e0001310000000100016f000169000177",
        "000163000161000131",
    ))?;
    let path = tempfile::NamedTempFile::new()?;
    let trusted = bound("approved")?;
    let owner = pinned_owner(trusted.clone())?;
    let mut log = FileJournal::open_bound(
        path.reopen()?,
        trusted.clone(),
        owner,
        limits(),
    )?;
    log.accept(
        &log.head(),
        &pin(Kind::Operation, "p")?,
        &trusted,
        &[pin(Kind::Observation, "a")?],
    )?;
    drop(log);
    assert_eq!(std::fs::read(path.path())?, fixture);
    Ok(())
}
mod history;
