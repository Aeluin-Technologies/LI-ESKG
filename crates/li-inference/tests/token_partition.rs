//! F4 private conditional probabilities and reservations.
use std::cell::Cell;

use li_inference::finite::SolveError;
use li_inference::population::general::token::{
    Arm, Design, Problem, Report, Strength, partition_score,
};

type Test = Result<(), Box<dyn std::error::Error>>;

fn row(a: &str) -> Report {
    [Some(vec![a.to_owned()]), Some(vec![])]
}

#[test]
fn reservation_and_cancellation() -> Test {
    let a = [row("a"), row("a"), row("b"), row("b")];
    let mut p = Problem {
        training: &a,
        groups: &[0, 0, 1, 1],
        design: Design::All,
        rows: &a,
        arm: Arm::Joint,
        work: 1_000_000_000_000,
        bytes: 536870912,
    };
    let design = [vec![0, 1, 2, 3], vec![3, 0, 2, 1], vec![0, 1, 2, 3]];
    let labels = [0, 0, 1, 1];
    let polls = Cell::new(0);
    let r = partition_score(&p, Strength::Unit, &labels, &design, || {
        polls.set(polls.get() + 1);
        true
    })?;
    assert_eq!(
        r.work,
        16384 * 64 + 65536 * 8 + 65536 + 256 * 3 * 16 + 65536
    );
    assert_eq!(r.bytes, 16384 * 8 + 16 * 12 + 1048576 + 64 * 3 * 4 + 65536);
    p.work = r.work;
    p.bytes = r.bytes;
    assert_eq!(
        partition_score(&p, Strength::Unit, &labels, &design, || true)?,
        r
    );
    assert!(polls.get() > 32);
    for stop in 1..=polls.get() {
        let counter = Cell::new(0);
        assert_eq!(
            partition_score(&p, Strength::Unit, &labels, &design, || {
                counter.set(counter.get() + 1);
                counter.get() < stop
            }),
            Err(SolveError::Cancelled)
        );
    }
    p.work -= 1;
    assert_eq!(
        partition_score(&p, Strength::Unit, &labels, &design, || true),
        Err(SolveError::Budget)
    );
    p.work += 1;
    p.bytes -= 1;
    assert_eq!(
        partition_score(&p, Strength::Unit, &labels, &design, || true),
        Err(SolveError::Budget)
    );
    p.bytes += 1;
    for invalid in [
        vec![],
        vec![vec![0, 1, 2]],
        vec![vec![0, 1, 2, 2]],
        vec![vec![0, 1, 2, usize::MAX]],
        vec![vec![0, 1, 2, 3]; 101],
    ] {
        assert_eq!(
            partition_score(&p, Strength::Unit, &labels, &invalid, || true),
            Err(SolveError::Invalid)
        );
    }
    for bad in [&[0, 1, 0][..], &[0, 1, 3, 1], &[1, 0, 0, 1]] {
        assert_eq!(
            partition_score(&p, Strength::Unit, bad, &design, || true),
            Err(SolveError::Invalid)
        );
    }
    p.arm = Arm::Equality;
    assert_eq!(
        partition_score(&p, Strength::Unit, &labels, &design, || true),
        Err(SolveError::Invalid)
    );
    Ok(())
}
