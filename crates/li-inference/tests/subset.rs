//! Independent boundary checks for the private subset reference.
use std::cell::Cell;

use li_core::dependence::{Projection, wire};
use li_core::partition::{Prior, Profile, Selection};
use li_inference::finite::SolveError;
use li_inference::population::general::subset::{Problem, reference};
type Test = Result<(), Box<dyn std::error::Error>>;

fn data() -> Result<Projection, li_core::dependence::ModelError> {
    wire::decode(
        r#"{
        "classes":[0],"states":[{"versions":[{"since":0,"fields":[{"Category":0}]}]}],
        "scenarios":[{"weight":1.0,"prior":[1.0],
          "channel_scenario":{"documents":[0],"sources":[{"bad":0,"stale":0,"error":[0.1],"absence":[0.1]}]}}],
        "observations":{"schema":[{"kind":{"Category":{"mass":[1.0]}},"mask":{"Mcar":{"absent":0.1}}}],
          "rows":[{"source":0,"time":0,"document":0,"fields":[null]},
                  {"source":0,"time":0,"document":0,"fields":[{"Category":0}]}]}
    }"#,
    )
}

fn problem(projection: &Projection) -> Problem<'_> {
    Problem {
        projection,
        selection: Selection {
            profile: Profile::StandardEntityResolution,
            prior: Prior::MicroEp {
                lambda_ppm: 500_000,
                discount_ppm: 0,
            },
        },
        actions: &[],
        merge_cost: 2.,
        split_cost: 1.,
        work: 1_000_000_000_000,
        bytes: 536870912,
    }
}

#[test]
fn exact_ties_budgets_and_revocation_at_every_poll() -> Test {
    let input = data()?;
    let mut p = problem(&input);
    let actions = [vec![0, 0], vec![0, 1]];
    p.actions = &actions;
    let polls = Cell::new(0);
    let result = reference(&p, || {
        polls.set(polls.get() + 1);
        true
    })?;
    assert_eq!(result.probabilities, vec![0.5]);
    assert_eq!(result.complements, vec![0.5]);
    assert_eq!(result.minimum, [0.5; 3]);
    assert_eq!(result.runner_up, [0.5, 1., 0.5]);
    assert_eq!(result.risks, [[0.5, 1., 0.5], [0.5; 3]]);
    assert!((result.log_evidence - 0.09f64.ln()).abs() < 1e-10);
    p.work = result.work;
    p.bytes = result.bytes;
    assert_eq!(result, reference(&p, || true)?);
    assert!(polls.get() > 20);
    for stop in 1..=polls.get() {
        let count = Cell::new(0);
        let outcome = reference(&p, || {
            count.set(count.get() + 1);
            count.get() < stop
        });
        assert!(matches!(outcome, Err(SolveError::Cancelled)));
    }
    p.bytes -= 1;
    assert_eq!(reference(&p, || true), Err(SolveError::Budget));
    p.bytes += 1;
    p.work -= 1;
    assert_eq!(reference(&p, || true), Err(SolveError::Budget));
    Ok(())
}

#[test]
fn reserved_domain_rejects_noncanonical_actions_and_invalid_costs() -> Test {
    let input = data()?;
    let mut p = problem(&input);
    for x in [0., f64::INFINITY, f64::NAN, -1., 1001.] {
        p.split_cost = x;
        assert_eq!(reference(&p, || true), Err(SolveError::Invalid));
    }
    p.split_cost = 1.;
    let actions = [vec![0, usize::MAX]];
    p.actions = &actions;
    assert_eq!(reference(&p, || true), Err(SolveError::Invalid));
    Ok(())
}
