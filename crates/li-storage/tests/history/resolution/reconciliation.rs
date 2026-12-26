//! Approval comes from an independently captured proposed transition.
use li_storage::ledger::frame::{
    TailAuthority, inspect_import, reconcile_tail,
};

use super::*;

struct Permit {
    owner: Owner,
    candidate: Anchor,
    cancelled: bool,
    lost_ack: bool,
    calls: usize,
}

impl AnchorStore for Permit {
    fn load(&self, scope: &Ref) -> Result<Anchor, FrameError> {
        self.owner.load(scope)
    }

    fn advance(&mut self, _: &Anchor, _: &Anchor) -> Result<(), FrameError> {
        Err(FrameError::Untrusted)
    }
}

impl TailAuthority for Permit {
    fn approved_tail(&self, _: &Anchor) -> Result<Anchor, FrameError> {
        Ok(self.candidate.clone())
    }

    fn confirm(
        &mut self,
        expected: &Anchor,
        approved: &Anchor,
        next: &Anchor,
    ) -> Result<(), FrameError> {
        self.calls += 1;
        if self.cancelled || approved != &self.candidate {
            return Err(FrameError::Untrusted);
        }
        self.owner.advance(expected, next)?;
        if self.lost_ack {
            return Err(FrameError::Untrusted);
        }
        Ok(())
    }
}

fn staged() -> TestResult<(tempfile::NamedTempFile, Generation, Permit)> {
    let (path, generation, owner) = store()?;
    let op = operation("1")?;
    let mut log = ResolutionJournal::open(
        path.reopen()?,
        generation.clone(),
        owner.clone(),
        limits(),
    )?;
    log.accept(&log.head()?, &op, &generation, &members()?)?;
    let previous = owner.load(generation.scope())?;
    log.resolve(&log.head()?, &op, answer()?)?;
    drop(log);
    let candidate = owner.load(generation.scope())?;
    *owner.0.borrow_mut() = Some(previous);
    Ok((
        path,
        generation,
        Permit {
            owner,
            candidate,
            cancelled: false,
            lost_ack: false,
            calls: 0,
        },
    ))
}

#[test]
fn one_exact_successor_can_be_confirmed_once_even_after_lost_reply()
-> TestResult {
    for lost in [false, true] {
        let (path, generation, mut permit) = staged()?;
        let old = permit.load(generation.scope())?;
        let bytes = std::fs::read(path.path())?;
        assert!(
            inspect_import(
                File::open(path.path())?,
                &generation,
                &permit,
                limits()
            )
            .is_err()
        );
        permit.lost_ack = lost;
        assert_eq!(
            reconcile_tail(path.reopen()?, &generation, &mut permit, limits())
                .is_err(),
            lost
        );
        let head = permit.load(generation.scope())?;
        assert_eq!(head.epoch, old.epoch + 1);
        assert_eq!(head.sequence, old.sequence + 1);
        assert_eq!(head.digest, permit.candidate.digest);
        assert!(
            reconcile_tail(path.reopen()?, &generation, &mut permit, limits())
                .is_err()
        );
        assert_eq!(permit.calls, 1);
        let inspection = inspect_import(
            File::open(path.path())?,
            &generation,
            &permit,
            limits(),
        )?;
        assert_eq!(
            (
                inspection.accepted,
                inspection.resolved,
                inspection.superseded
            ),
            (1, 1, 0)
        );
        assert_eq!(permit.load(generation.scope())?, head);
        assert_eq!(std::fs::read(path.path())?, bytes);
        let mut recovered = ResolutionJournal::open(
            path.reopen()?,
            generation,
            permit.owner,
            limits(),
        )?;
        assert!(
            recovered
                .resolve(&recovered.head()?, &operation("1")?, answer()?)?
                .replayed
        );
    }
    Ok(())
}

#[test]
fn stale_cancelled_or_mismatched_tail_cannot_advance() -> TestResult {
    for case in [
        "prefix",
        "fork",
        "epoch",
        "scope",
        "generation",
        "profile",
        "overflow",
        "gap",
        "cancel",
        "suffix",
        "last_writer",
    ] {
        let (path, generation, mut permit) = staged()?;
        let mut original = permit.load(generation.scope())?;
        match case {
            "prefix" => original.digest = [0; 32],
            "fork" => {
                permit.candidate.incarnation =
                    NonZeroU64::new(2).ok_or("incarnation")?
            },
            "epoch" => permit.candidate.epoch += 1,
            "last_writer" => {
                original.epoch += 1;
                permit.candidate.epoch += 1;
            },
            "scope" => permit.candidate.scope = pin(Kind::Scope, "other")?,
            "generation" => {
                permit.candidate.generation = Some(bound("different")?)
            },
            "profile" => permit.candidate.resolutions = false,
            "overflow" => {
                original.epoch = u64::MAX;
                permit.candidate.epoch = u64::MAX;
            },
            "gap" => permit.candidate.sequence += 1,
            "cancel" => permit.cancelled = true,
            "suffix" => {
                let mut b = std::fs::read(path.path())?;
                b.push(0);
                std::fs::write(path.path(), b)?;
            },
            _ => return Err("unknown".into()),
        }
        *permit.owner.0.borrow_mut() = Some(original.clone());
        let bytes = std::fs::read(path.path())?;
        assert!(
            reconcile_tail(path.reopen()?, &generation, &mut permit, limits())
                .is_err(),
            "{case}"
        );
        assert_eq!(permit.load(generation.scope())?, original);
        assert_eq!(permit.calls, usize::from(case == "cancel"));
        assert_eq!(std::fs::read(path.path())?, bytes);
    }
    Ok(())
}
