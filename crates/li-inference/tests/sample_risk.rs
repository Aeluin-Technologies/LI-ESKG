//! Bounds, zero support and tie vetoes for the private empirical decision
//! oracle.
use std::cell::Cell;

use li_inference::finite::SolveError;
use li_inference::population::general::subset::empirical::{Sample, minimize};
type Test = Result<(), Box<dyn std::error::Error>>;

fn sample(draws: &[Vec<usize>]) -> Sample<'_> {
    Sample {
        draws,
        merge_cost: 2.,
        split_cost: 1.,
        work: 1_000_000_000_000,
        bytes: 536870912,
    }
}

#[test]
fn same_draws_different_losses_and_cancellation() -> Test {
    let draws = [vec![0, 0], vec![0, 1]];
    let mut p = sample(&draws);
    let polls = Cell::new(0);
    let r = minimize(&p, || {
        polls.set(polls.get() + 1);
        true
    })?;
    assert_eq!(r.minimum, [0.5; 3]);
    assert_eq!(r.runner_up, [0.5, 1., 0.5]);
    assert_eq!(r.labels, [None, Some(vec![0, 1]), None]);
    p.work = r.work;
    p.bytes = r.bytes;
    assert_eq!(minimize(&p, || true)?, r);
    assert!(polls.get() > 15);
    for stop in 1..=polls.get() {
        let count = Cell::new(0);
        let result = minimize(&p, || {
            count.set(count.get() + 1);
            count.get() < stop
        });
        assert_eq!(result, Err(SolveError::Cancelled));
    }
    p.work -= 1;
    assert_eq!(minimize(&p, || true), Err(SolveError::Budget));
    p.work = r.work;
    p.bytes -= 1;
    assert_eq!(minimize(&p, || true), Err(SolveError::Budget));
    Ok(())
}

#[test]
fn extremes_and_numerical_ties() -> Test {
    let draws = [vec![0, 0], vec![0, 1]];
    let mut p = sample(&draws);
    p.merge_cost = 1000.;
    for (delta, expected) in
        [(0., None), (1e-12, None), (3e-12, Some(vec![0, 1]))]
    {
        p.split_cost = 1000. - delta;
        let [_, labels, _] = minimize(&p, || true)?.labels;
        assert_eq!(labels, expected);
    }
    let all = vec![vec![0; 12]; 8192];
    let mut q = sample(&all);
    q.merge_cost = 0.001;
    let r = minimize(&q, || true)?;
    assert_eq!(r.minimum, [0.; 3]);
    assert!(
        r.labels
            .iter()
            .all(|l| l.as_deref() == Some([0; 12].as_slice()))
    );
    assert_eq!((r.work, r.bytes), (3_928_769_280, 8_651_264));
    Ok(())
}

#[test]
fn malformed_draws_and_costs_are_rejected() {
    for draws in [
        vec![],
        vec![vec![0]],
        vec![vec![0; 13]],
        vec![vec![1, 0]],
        vec![vec![0, usize::MAX]],
        vec![vec![0, 0], vec![0, 1, 1]],
        vec![vec![0, 1]; 8193],
    ] {
        assert_eq!(
            minimize(&sample(&draws), || true),
            Err(SolveError::Invalid)
        );
    }
    let draws = [vec![0, 0]];
    let mut p = sample(&draws);
    for c in [f64::NAN, f64::INFINITY, 0., 0.0009, 1000.1] {
        p.merge_cost = c;
        assert_eq!(minimize(&p, || true), Err(SolveError::Invalid));
    }
}
