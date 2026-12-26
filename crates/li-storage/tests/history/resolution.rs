//! Single-generation resolution and administrative revisions.
use li_core::{CommitVersion, Probability};
use li_storage::ledger::acceptance::AdmissionError;
use li_storage::ledger::frame::{Correction, Outcome, ResolutionJournal};

use super::super::*;

fn store() -> TestResult<(tempfile::NamedTempFile, Generation, Owner)> {
    let path = tempfile::NamedTempFile::new()?;
    let generation = bound("approved")?;
    let owner = Owner::default();
    *owner.0.borrow_mut() = Some(Anchor::initial_resolutions(
        generation.clone(),
        NonZeroU64::MIN,
    )?);
    Ok((path, generation, owner))
}
fn members() -> TestResult<[Ref; 2]> {
    Ok([pin(Kind::Observation, "a")?, pin(Kind::Observation, "b")?])
}
fn answer() -> TestResult<Outcome> {
    let [a, b] = members()?;
    Ok(Outcome {
        members: Box::new([
            (a, Probability::ONE),
            (b, Probability::try_new(0.25)?),
        ]),
        influences: Box::new([
            pin(Kind::Root, "origin")?,
            pin(Kind::Model, "solver")?,
            pin(Kind::Root, "origin")?,
        ]),
        correction: None,
    })
}
fn operation(key: &str) -> TestResult<Ref> {
    Ok(Ref::new(
        "t",
        scope()?.issuer().clone(),
        Kind::Operation,
        key,
        "co-reference-first-v1",
    )?)
}
#[test]
fn resolution_and_supersession_survive_each_restart() -> TestResult {
    let (path, generation, owner) = store()?;
    let recover = || -> TestResult<_> {
        Ok(ResolutionJournal::open(
            path.reopen()?,
            generation.clone(),
            owner.clone(),
            limits(),
        )?)
    };
    let first = operation("1")?;
    let second = operation("2")?;
    let mut log = recover()?;
    log.accept(&log.head()?, &first, &generation, &members()?)?;
    drop(log);
    let mut log = recover()?;
    assert!(log.current(&first)?.is_none());
    log.resolve(&log.head()?, &first, answer()?)?;
    drop(log);
    let mut log = recover()?;
    assert!(log.resolve(&log.head()?, &first, answer()?)?.replayed);
    assert_eq!(log.current(&first)?.ok_or("missing")?.outcome, answer()?);
    let link = Correction {
        predecessor: first.clone(),
        basis: pin(Kind::Payload, "review")?,
    };
    log.accept_correction(
        &log.head()?,
        &second,
        &generation,
        &members()?,
        link.clone(),
    )?;
    drop(log);
    let mut log = recover()?;
    let correction = Outcome {
        correction: Some(link.clone()),
        ..answer()?
    };
    log.resolve(&log.head()?, &second, correction.clone())?;
    drop(log);
    let mut log = recover()?;
    assert!(matches!(
        log.current(&first),
        Err(FrameError::Admission(AdmissionError::Stale))
    ));
    assert!(
        log.accept(&log.head()?, &first, &generation, &members()?)
            .is_err()
    );
    assert_eq!(log.current(&second)?.ok_or("missing")?.outcome, correction);
    for cut in 0..=4 {
        let version = CommitVersion::new(cut);
        assert_eq!(
            log.as_of(&first, version)?.is_some(),
            (2..4).contains(&cut)
        );
        assert_eq!(log.as_of(&second, version)?.is_some(), cut == 4);
    }
    assert_eq!(
        log.direct_mentions(&pin(Kind::Root, "origin")?)?,
        [2, 4].map(CommitVersion::new)
    );
    assert_eq!(
        log.direct_mentions(&link.basis)?,
        [3, 4].map(CommitVersion::new)
    );
    assert_eq!(
        log.affected(&pin(Kind::Root, "empty")?)?,
        [1, 2, 3, 4].map(CommitVersion::new)
    );
    Ok(())
}
#[test]
fn refusal_does_not_consume_a_cut_or_publish_a_partial_answer() -> TestResult {
    let (path, generation, owner) = store()?;
    assert!(
        FileJournal::open_bound(
            path.reopen()?,
            generation.clone(),
            owner.clone(),
            limits()
        )
        .is_err()
    );
    let mut log = ResolutionJournal::open(
        path.reopen()?,
        generation.clone(),
        owner.clone(),
        limits(),
    )?;
    let first = operation("1")?;
    let stale = log.head()?;
    assert!(log.resolve(&stale, &first, answer()?).is_err());
    for key in ["0", "01", "-1", "name"] {
        assert!(
            log.accept(&stale, &operation(key)?, &generation, &members()?)
                .is_err()
        );
    }
    log.accept(&stale, &first, &generation, &members()?)?;
    assert!(log.resolve(&stale, &first, answer()?).is_err());
    let cut = owner.load(&scope()?)?;
    let mut swapped = answer()?;
    swapped.members.reverse();
    let foreign = Outcome {
        influences: Box::new([Ref::new(
            "other",
            first.issuer().clone(),
            Kind::Root,
            "x",
            "1",
        )?]),
        ..answer()?
    };
    let unlinked = Outcome {
        correction: Some(Correction {
            predecessor: operation("2")?,
            basis: pin(Kind::Payload, "review")?,
        }),
        ..answer()?
    };
    for outcome in [swapped, foreign, unlinked] {
        assert!(log.resolve(&log.head()?, &first, outcome).is_err());
        assert_eq!(owner.load(&scope()?)?, cut);
        assert!(log.current(&first)?.is_none());
    }
    let mut noise = answer()?;
    noise.members.first_mut().ok_or("missing")?.1 =
        Probability::try_new(0.625)?;
    log.resolve(&log.head()?, &first, noise)?;
    assert!(log.resolve(&log.head()?, &first, answer()?).is_err());
    *owner.0.borrow_mut() = None;
    assert!(log.current(&first).is_err());
    assert!(log.as_of(&first, CommitVersion::new(1)).is_err());
    assert!(log.direct_mentions(&first).is_err());
    assert!(log.affected(&first).is_err());
    Ok(())
}

// Independent big-endian struct.pack fixture. Only the predecessor digest
// and integrity trailers depend on the pinned BLAKE3 implementation.
fn fixture() -> TestResult<(Vec<u8>, Vec<u8>)> {
    let first = finish_fixture(concat!(
        "0000016c4c494146020200017400000000000000010000000000000001000000",
        "0000000001000000000000000000000000000000000000000000000000000000",
        "0000000000000001270100016f0001690001770001630001310015636f2d7265",
        "666572656e63652d66697273742d763100016f00016900017700016300017300",
        "013100016f00016900017700016300016700013100016f000169000177000163",
        "000472756c6500013100026e7300086964656e746974790003332e3100047479",
        "706500066f626a656374000267310008617070726f7665640008766572696669",
        "6564010101010101010101010101010101010101010101010101010101010101",
        "0101020202020202020202020202020202020202020202020202020202020202",
        "0202000000000000000100016f000169000177000163000c7665726966696361",
        "74696f6e0001310000000200016f00016900017700016300016100013100016f",
        "00016900017700016300016200013100",
    ))?;
    let mut second = finish_fixture(concat!(
        "000001c84c494146020200017400000000000000010000000000000002000000",
        "0000000001000000000000000000000000000000000000000000000000000000",
        "0000000000000001830200016f0001690001770001630001310015636f2d7265",
        "666572656e63652d66697273742d763100016f00016900017700016300017300",
        "013100016f00016900017700016300016700013100016f000169000177000163",
        "000472756c6500013100026e7300086964656e746974790003332e3100047479",
        "706500066f626a656374000267310008617070726f7665640008766572696669",
        "6564010101010101010101010101010101010101010101010101010101010101",
        "0101020202020202020202020202020202020202020202020202020202020202",
        "0202000000000000000100016f000169000177000163000c7665726966696361",
        "74696f6e0001310000000200016f00016900017700016300016100013100016f",
        "000169000177000163000162000131003ff00000000000003fd0000000000000",
        "000000030300016f00016900017700016300066f726967696e0001310800016f",
        "0001690001770001630006736f6c7665720001310300016f0001690001770001",
        "6300066f726967696e000131",
    ))?;
    second.truncate(460);
    second
        .get_mut(37..69)
        .ok_or("offset")?
        .copy_from_slice(first.get(368..).ok_or("digest")?);
    Ok((first, second))
}

#[test]
fn golden_history_and_invalid_rehashed_outcomes() -> TestResult {
    let (path, generation, owner) = store()?;
    let (first, second) = fixture()?;
    let op = operation("1")?;
    let mut log = ResolutionJournal::open(
        path.reopen()?,
        generation.clone(),
        owner.clone(),
        limits(),
    )?;
    log.accept(&log.head()?, &op, &generation, &members()?)?;
    assert_eq!(std::fs::read(path.path())?, first);
    log.resolve(&log.head()?, &op, answer()?)?;
    drop(log);
    let digest = blake3::hash(&second);
    assert_eq!(
        std::fs::read(path.path())?,
        [first.as_slice(), second.as_slice(), digest.as_bytes()].concat()
    );
    let probability = 368;
    let mut invalid = Vec::new();
    for value in [-0.0_f64, -1.0, 1.1, f64::INFINITY, f64::NAN] {
        let mut frame = second.clone();
        frame
            .get_mut(probability..probability + 8)
            .ok_or("probability")?
            .copy_from_slice(&value.to_be_bytes());
        invalid.push(frame);
    }
    for (offset, byte) in [
        (9, 1),
        (73, 3),
        (probability - 1, 2),
        (probability - 2, b'2'),
        (probability + 16, 255),
        (probability + 20, 0),
        (probability + 20, 255),
    ] {
        let mut frame = second.clone();
        *frame.get_mut(offset).ok_or("offset")? = byte;
        invalid.push(frame);
    }
    for frame in invalid {
        let digest = blake3::hash(&frame);
        std::fs::write(
            path.path(),
            [first.as_slice(), frame.as_slice(), digest.as_bytes()].concat(),
        )?;
        let mut head = owner.load(&scope()?)?;
        head.digest = *digest.as_bytes();
        *owner.0.borrow_mut() = Some(head.clone());
        assert!(
            ResolutionJournal::open(
                path.reopen()?,
                generation.clone(),
                owner.clone(),
                limits()
            )
            .is_err()
        );
        assert_eq!(owner.load(&scope()?)?, head);
    }
    Ok(())
}

struct FailResolution(Interrupted);
impl AnchorStore for FailResolution {
    fn load(&self, scope: &Ref) -> Result<Anchor, FrameError> {
        self.0.load(scope)
    }

    fn advance(
        &mut self,
        expected: &Anchor,
        next: &Anchor,
    ) -> Result<(), FrameError> {
        if next.sequence < 2 {
            self.0.owner.advance(expected, next)
        } else {
            self.0.advance(expected, next)
        }
    }
}

#[test]
fn ambiguous_resolution_blocks_inspection_until_trusted_replay() -> TestResult
{
    for after_commit in [false, true] {
        let (path, generation, owner) = store()?;
        let fault = FailResolution(Interrupted {
            owner: owner.clone(),
            after_commit,
        });
        let mut log = ResolutionJournal::open(
            path.reopen()?,
            generation.clone(),
            fault,
            limits(),
        )?;
        let op = operation("1")?;
        log.accept(&log.head()?, &op, &generation, &members()?)?;
        assert!(log.resolve(&log.head()?, &op, answer()?).is_err());
        assert!(log.current(&op).is_err());
        assert!(log.head().is_err());
        assert!(log.affected(&op).is_err());
        drop(log);
        let recovered = ResolutionJournal::open(
            path.reopen()?,
            generation,
            owner,
            limits(),
        );
        if after_commit {
            let mut reopened = recovered?;
            assert_eq!(
                reopened.current(&op)?.ok_or("missing")?.outcome,
                answer()?
            );
            assert!(
                reopened
                    .resolve(&reopened.head()?, &op, answer()?)?
                    .replayed
            );
        } else {
            assert!(matches!(recovered, Err(FrameError::Untrusted)));
        }
    }
    Ok(())
}

#[test]
fn corrections_must_preserve_basis_answers_and_predecessor_currency()
-> TestResult {
    let (path, generation, owner) = store()?;
    let mut log = ResolutionJournal::open(
        path.reopen()?,
        generation.clone(),
        owner.clone(),
        limits(),
    )?;
    let op = operation("1")?;
    let next = operation("2")?;
    let rival = operation("3")?;
    let review = Correction {
        predecessor: op.clone(),
        basis: pin(Kind::Payload, "review")?,
    };
    let alternate = Correction {
        predecessor: op.clone(),
        basis: pin(Kind::Payload, "other")?,
    };
    log.accept(&log.head()?, &op, &generation, &members()?)?;
    assert!(
        log.accept_correction(
            &log.head()?,
            &next,
            &generation,
            &members()?,
            review.clone()
        )
        .is_err()
    );
    log.resolve(&log.head()?, &op, answer()?)?;
    log.accept_correction(
        &log.head()?,
        &next,
        &generation,
        &members()?,
        review.clone(),
    )?;
    assert!(
        log.accept_correction(
            &log.head()?,
            &rival,
            &generation,
            &members()?,
            review.clone()
        )
        .is_err()
    );
    log.accept_correction(
        &log.head()?,
        &rival,
        &generation,
        &members()?,
        alternate.clone(),
    )?;
    let correct = Outcome {
        correction: Some(review),
        ..answer()?
    };
    let mut changed = correct.clone();
    changed.members.first_mut().ok_or("missing")?.1 = Probability::ZERO;
    let mut changed_reads = correct.clone();
    changed_reads.influences = Box::new([]);
    let wrong = Outcome {
        correction: Some(alternate),
        ..answer()?
    };
    for invalid in [changed, changed_reads, wrong.clone(), answer()?] {
        assert!(log.resolve(&log.head()?, &next, invalid).is_err());
    }
    log.resolve(&log.head()?, &next, correct.clone())?;
    assert!(log.resolve(&log.head()?, &next, correct)?.replayed);
    assert!(log.resolve(&log.head()?, &rival, wrong).is_err());
    drop(log);
    let recovered =
        ResolutionJournal::open(path.reopen()?, generation, owner, limits())?;
    assert!(matches!(
        recovered.current(&rival),
        Err(FrameError::Admission(AdmissionError::Stale))
    ));
    assert!(recovered.as_of(&next, CommitVersion::new(6)).is_err());
    Ok(())
}

#[test]
fn exhausted_resolution_limits_do_not_publish_indexes() -> TestResult {
    for quota in [
        Limits {
            records: 1,
            ..limits()
        },
        Limits {
            bytes: 891,
            ..limits()
        },
    ] {
        let (path, generation, owner) = store()?;
        let mut log = ResolutionJournal::open(
            path.reopen()?,
            generation.clone(),
            owner.clone(),
            quota,
        )?;
        let op = operation("1")?;
        log.accept(&log.head()?, &op, &generation, &members()?)?;
        let large = Outcome {
            influences: vec![pin(Kind::Model, "m")?; 4097].into_boxed_slice(),
            ..answer()?
        };
        for candidate in [large, answer()?] {
            assert!(log.resolve(&log.head()?, &op, candidate).is_err());
            assert!(log.current(&op)?.is_none());
            assert_eq!(log.direct_mentions(&op)?, [CommitVersion::new(1)]);
        }
        assert_eq!(owner.load(&scope()?)?.sequence, 1);
    }
    Ok(())
}

#[test]
fn same_order_is_deterministic_across_keys_and_restart() -> TestResult {
    for restart in [false, true] {
        let (path, generation, owner) = store()?;
        let quota = Limits {
            records: 6,
            ..limits()
        };
        let recover = || -> TestResult<_> {
            Ok(ResolutionJournal::open(
                path.reopen()?,
                generation.clone(),
                owner.clone(),
                quota,
            )?)
        };
        let mut log = recover()?;
        let first = operation("1")?;
        let second = operation("2")?;
        let reversed = operation("3")?;
        // Acceptance order must not select the canonical answer.
        for key in [&second, &first] {
            log.accept(&log.head()?, key, &generation, &members()?)?;
        }
        let empty = Outcome {
            influences: Box::new([]),
            ..answer()?
        };
        assert!(log.resolve(&log.head()?, &first, empty).is_err());
        log.resolve(&log.head()?, &first, answer()?)?;
        if restart {
            drop(log);
            log = recover()?;
        }
        let cut = owner.load(&scope()?)?;
        let mut changed = answer()?;
        changed.members.last_mut().ok_or("pair")?.1 =
            Probability::try_new(0.75)?;
        let mut reordered = answer()?;
        reordered.influences.swap(0, 1);
        for outcome in [changed.clone(), reordered] {
            assert!(matches!(
                log.resolve(&log.head()?, &second, outcome),
                Err(FrameError::Admission(AdmissionError::Conflict))
            ));
            assert_eq!(owner.load(&scope()?)?, cut);
            assert!(log.current(&second)?.is_none());
        }
        log.resolve(&log.head()?, &second, answer()?)?;
        let [a, b] = members()?;
        log.accept(&log.head()?, &reversed, &generation, &[b, a])?;
        changed.members.reverse();
        log.resolve(&log.head()?, &reversed, changed.clone())?;
        drop(log);
        let mut log = recover()?;
        assert_eq!(log.current(&reversed)?.ok_or("missing")?.outcome, changed);
        assert!(log.resolve(&log.head()?, &second, answer()?)?.replayed);
        assert!(
            log.accept(
                &log.head()?,
                &operation("4")?,
                &generation,
                &members()?
            )
            .is_err()
        );
        assert_eq!(owner.load(&scope()?)?.sequence, 6);
    }
    Ok(())
}

#[test]
fn replay_rejects_different_answer_under_new_key_even_if_digest_matches()
-> TestResult {
    let (path, generation, owner) = store()?;
    let mut log = ResolutionJournal::open(
        path.reopen()?,
        generation.clone(),
        owner.clone(),
        limits(),
    )?;
    for key in ["1", "2"] {
        let op = operation(key)?;
        log.accept(&log.head()?, &op, &generation, &members()?)?;
        log.resolve(&log.head()?, &op, answer()?)?;
    }
    drop(log);
    let mut bytes = std::fs::read(path.path())?;
    let (first, second) = fixture()?;
    let frame_start = first.len() * 2 + second.len() + 32;
    let last = bytes.get_mut(frame_start..).ok_or("missing frame")?;
    last.get_mut(376..384)
        .ok_or("probability")?
        .copy_from_slice(&0.75_f64.to_be_bytes());
    let (body, trailer) = last
        .split_at_mut_checked(second.len())
        .ok_or("short frame")?;
    let digest = *blake3::hash(body).as_bytes();
    trailer.copy_from_slice(&digest);
    std::fs::write(path.path(), bytes)?;
    let mut head = owner.load(&scope()?)?;
    head.digest = digest;
    *owner.0.borrow_mut() = Some(head.clone());
    assert!(matches!(
        ResolutionJournal::open(
            path.reopen()?,
            generation,
            owner.clone(),
            limits()
        ),
        Err(FrameError::Admission(AdmissionError::Conflict))
    ));
    assert_eq!(owner.load(&scope()?)?, head);
    Ok(())
}

mod reconciliation;
