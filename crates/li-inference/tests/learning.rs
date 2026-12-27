//! Training admission, cancellation and information isolation.
use std::cell::Cell;

use li_core::dependence::{Projection, wire};
use li_core::partition::{Prior, Profile, Selection};
use li_core::population::Budget;
use li_inference::finite::SolveError;
use li_inference::population::general::learning::{
    Panel, Prediction, Review, learn_predict,
};
use li_inference::population::general::{Method, Request};

type Test = Result<(), Box<dyn std::error::Error>>;

fn request() -> Request<'static> {
    Request {
        selection: Selection {
            profile: Profile::StandardEntityResolution,
            prior: Prior::MicroEp {
                lambda_ppm: 1_000_000,
                discount_ppm: 0,
            },
        },
        method: Method::Exact,
        queries: &[(0, 1)],
        guides: &[],
        budget: Budget {
            chains: 4,
            burn: 1,
            draws: 2,
            seed: 1,
            work: 100_000_000_000,
            bytes: 536_870_912,
        },
    }
}

fn projection() -> Result<Projection, li_core::dependence::ModelError> {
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

fn run(
    p: Projection,
    req: &Request<'_>,
    live: impl Fn() -> bool,
) -> Result<Prediction, SolveError> {
    let rows = p.observations.rows.clone();
    learn_predict(
        p,
        &[Panel {
            size: 2,
            reviews: Vec::new(),
        }],
        rows,
        req,
        live,
    )
}

#[test]
fn malformed_forecasts_fail_before_contradictory_training() -> Test {
    let mut training = projection()?;
    let rows = training.observations.rows.clone();
    training
        .observations
        .rows
        .push(rows.first().ok_or("missing fixture")?.clone());
    let review = |left, right, positive| Review {
        left,
        right,
        positive,
        sensitivity_ppm: 1_000_000,
        false_positive_ppm: 0,
    };
    let panel = Panel {
        size: 3,
        reviews: vec![
            review(0, 1, true),
            review(0, 2, false),
            review(1, 2, true),
        ],
    };
    let evaluate = |forecast| {
        learn_predict(
            training.clone(),
            std::slice::from_ref(&panel),
            forecast,
            &request(),
            || true,
        )
    };
    assert!(matches!(
        evaluate(rows.clone()),
        Err(SolveError::Infeasible)
    ));
    for fault in 0..3 {
        let mut malformed = rows.clone();
        let row = malformed.last_mut().ok_or("missing fixture")?;
        match fault {
            0 => row.fields.clear(),
            1 => row.source = 1,
            _ => row.document = 1,
        }
        assert!(matches!(evaluate(malformed), Err(SolveError::Invalid)));
    }
    Ok(())
}

#[test]
fn every_revocation_including_last_poll_withholds_prediction() -> Test {
    let count = Cell::new(0);
    let req = request();
    let result = run(projection()?, &req, || {
        count.set(count.get() + 1);
        true
    })?;
    assert_eq!(result.weights, vec![1.]);
    assert!((result.training_log_mass - 0.09f64.ln()).abs() < 1e-10);
    assert!(
        (result.prediction_log_mass - result.training_log_mass).abs() < 1e-10
    );
    assert!(count.get() > 10);
    for stop in 1..=count.get() {
        let polls = Cell::new(0);
        let outcome = run(projection()?, &req, || {
            polls.set(polls.get() + 1);
            polls.get() < stop
        });
        assert!(matches!(outcome, Err(SolveError::Cancelled)));
    }
    Ok(())
}

#[test]
fn joint_limits_are_inclusive_and_nonexact_requests_are_rejected() -> Test {
    let mut req = request();
    let result = run(projection()?, &req, || true)?;
    req.budget.work = result.run.report.work;
    req.budget.bytes = result.run.report.bytes;
    let repeated = run(projection()?, &req, || true)?;
    assert_eq!(result.run, repeated.run);
    let mut short = req;
    short.budget.bytes -= 1;
    assert!(matches!(
        run(projection()?, &short, || true),
        Err(SolveError::Budget)
    ));
    short = req;
    short.budget.work -= 1;
    assert!(matches!(
        run(projection()?, &short, || true),
        Err(SolveError::Budget)
    ));
    req.method = Method::Auxiliary;
    assert!(matches!(
        run(projection()?, &req, || true),
        Err(SolveError::Invalid)
    ));
    Ok(())
}
