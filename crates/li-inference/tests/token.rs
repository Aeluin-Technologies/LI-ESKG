//! Boundaries of the private text likelihood. No production authorization.
use std::cell::Cell;

use li_inference::finite::SolveError;
use li_inference::population::general::token::{
    Arm, Design, Problem, Report, channel,
};
type Test = Result<(), Box<dyn std::error::Error>>;

fn row(a: &str, b: &str) -> Report {
    [Some(vec![a.to_owned()]), Some(vec![b.to_owned()])]
}
fn request<'a>(train: &'a [Report], rows: &'a [Report]) -> Problem<'a> {
    Problem {
        training: train,
        groups: &[0, 0, 1, 1],
        design: Design::All,
        rows,
        arm: Arm::Joint,
        work: 1_000_000_000_000,
        bytes: 536870912,
    }
}
fn training() -> [Report; 4] {
    [
        row("aa", "α"),
        row("aa", "β"),
        row("cc", "γ"),
        row("dd", "γ"),
    ]
}

#[test]
fn empty_present_missing_budgets_and_cancellation() -> Test {
    let train = training();
    let rows = [[None, None], [Some(vec![]), None], row("x", "β")];
    let mut p = request(&train, &rows);
    let polls = Cell::new(0);
    let r = channel(&p, || {
        polls.set(polls.get() + 1);
        true
    })?;
    assert!(r.log_root.is_finite() && r.log_root < 0.);
    assert_eq!((r.linked, r.unlinked), (2, 4));
    assert_eq!(r.ratios.len(), 6);
    for idx in [0, 1, 2, 4] {
        assert_eq!(r.ratios.get(idx), Some(&1.));
    }
    assert!(r.ratios.iter().all(|v| v.is_normal() && *v > 0.));
    p.bytes = r.bytes;
    p.work = r.work;
    assert_eq!(channel(&p, || true)?, r);
    assert!(polls.get() > 32);
    for stop in 1..=polls.get() {
        let count = Cell::new(0);
        assert_eq!(
            channel(&p, || {
                count.set(count.get() + 1);
                count.get() < stop
            }),
            Err(SolveError::Cancelled)
        );
    }
    p.work -= 1;
    assert_eq!(channel(&p, || true), Err(SolveError::Budget));
    p.work += 1;
    p.bytes -= 1;
    assert_eq!(channel(&p, || true), Err(SolveError::Budget));
    Ok(())
}

#[test]
fn normalized_joint_strength_only() -> Test {
    use li_inference::population::general::token::{Strength, joint_channel};
    let train = training();
    let rare = Some(vec!["♢".repeat(8); 5]);
    let rows = [
        [rare.clone(), rare.clone()],
        [rare.clone(), rare],
        [None, None],
        row("x", "β"),
    ];
    let mut p = request(&train, &rows);
    assert_eq!(
        channel(&p, || true)?,
        joint_channel(&p, Strength::Unit, || true)?
    );
    for strength in [
        Strength::Half,
        Strength::Unit,
        Strength::ThreeHalves,
        Strength::Double,
    ] {
        let c = joint_channel(&p, strength, || true)?;
        assert!(c.log_root < -2000. && c.log_root.is_finite());
        assert!(c.ratios.iter().all(|v| v.is_normal() && *v > 0.));
        assert_eq!(c.ratios.get(6..9), Some([1.; 3].as_slice()));
        assert_eq!(
            joint_channel(&p, strength, || false),
            Err(SolveError::Cancelled)
        );
    }
    p.arm = Arm::Overlap;
    assert_eq!(
        joint_channel(&p, Strength::Unit, || true),
        Err(SolveError::Invalid)
    );
    Ok(())
}

#[test]
fn source_restriction_only_limits_training() -> Test {
    let train = training();
    let mut p = request(&train, &train);
    p.design = Design::Cross(&[0, 1, 1, 0]);
    for arm in [Arm::Equality, Arm::Overlap, Arm::Joint] {
        p.arm = arm;
        let r = channel(&p, || true)?;
        assert_eq!((r.linked, r.unlinked, r.ratios.len()), (2, 2, 12));
    }
    for sources in [&[0, 0, 0, 0][..], &[0, 1, 2, 0], &[0], &[0, 0, 1, 1]] {
        p.design = Design::Cross(sources);
        assert_eq!(channel(&p, || true), Err(SolveError::Invalid));
    }
    Ok(())
}

#[test]
fn validate_tokens_and_canonical_training_before_fit() {
    let train = training();
    for v in [
        vec![String::new()],
        vec![" ".into()],
        vec!["ααααααααα".into()],
        vec!["x y".into()],
        vec!["a".into(); 6],
    ] {
        let rows = [[Some(v), None], row("a", "b")];
        assert_eq!(
            channel(&request(&train, &rows), || true),
            Err(SolveError::Invalid)
        );
        let mut p = request(&rows, &train);
        p.groups = &[0, 1];
        assert_eq!(channel(&p, || true), Err(SolveError::Invalid));
    }
    let mut p = request(&train, &train);
    for labels in [
        &[0, 0, 2, 2][..],
        &[0, 0, 1],
        &[0, 1, 2, 3],
        &[0, 0, 0, 0],
        &[1, 1, 0, 0],
    ] {
        p.groups = labels;
        assert_eq!(channel(&p, || true), Err(SolveError::Invalid));
    }
    let rows = vec![row("a", "b"); 513];
    assert_eq!(
        channel(&request(&train, &rows), || true),
        Err(SolveError::Invalid)
    );
}

#[test]
fn two_rare_fields_must_not_lose_mass() -> Test {
    let train = training();
    let rare = Some(vec!["♢".repeat(8); 5]);
    let rows = [[rare.clone(), rare.clone()], [rare.clone(), rare]];
    let r = channel(&request(&train, &rows), || true)?;
    assert!(r.log_root < -2000. && r.log_root.is_finite());
    assert!(r.ratios.iter().all(|v| v.is_normal() && *v > 0.));
    Ok(())
}
