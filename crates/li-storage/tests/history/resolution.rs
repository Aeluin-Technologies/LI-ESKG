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
