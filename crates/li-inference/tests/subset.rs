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

// X3 reuses the typed neutral fixture without changing X1.
use li_inference::population::general::subset::condition::{
    Observation, integrate,
};

#[test]
fn remove_and_restore_both_endpoints_preserves_fixed_prior() -> Test {
    for n in [2, 3, 8, 12, 13, 64, 864] {
        let mut input = data()?;
        let row = input.observations.rows.first().ok_or("row")?.clone();
        input.observations.rows.resize(n, row);
        let draws = [
            vec![0; n],
            (0..n).collect(),
            (0..n).map(|i| i / 3).collect(),
        ];
        let queries = if n == 2 {
            vec![(0, 1)]
        } else {
            vec![(0, 1), (1, n - 1)]
        };
        let mut p = Observation {
            projection: &input,
            selection: problem(&input).selection,
            draws: &draws,
            queries: &queries,
            work: 1_000_000_000_000,
            bytes: 536870912,
        };
        let polls = Cell::new(0);
        let result = integrate(&p, || {
            polls.set(polls.get() + 1);
            true
        })?;
        let theta = 0.5 * n as f64;
        assert_eq!(result.tails.len(), draws.len() * queries.len());
        // Conditional Chinese restaurant probabilities. The denominator
        // uses the reduced count, the concentration uses the full roster.
        let m = (n - 2) as f64;
        let normalizer = (m + theta) * (m + theta + 1.);
        let mut tails = result.tails.iter();
        for draw in &draws {
            for &(i, j) in &queries {
                let mut counts = std::collections::BTreeMap::new();
                for (idx, id) in draw.iter().enumerate() {
                    if idx != i && idx != j {
                        *counts.entry(id).or_insert(0usize) += 1;
                    }
                }
                let squares =
                    counts.values().map(|s| s * s).sum::<usize>() as f64;
                let (yes, no) = tails.next().ok_or("short series")?;
                assert!(
                    (yes - (theta + squares + m) / normalizer).abs() < 1e-10
                );
                assert!(
                    (no - (theta * (theta + 2. * m) + m * m - squares) /
                        normalizer)
                        .abs() <
                        1e-10
                );
            }
        }
        let count = polls.get();
        assert!(count > 10);
        let stops = if n == 3 || n == 13 {
            (1..=count).collect::<Vec<_>>()
        } else {
            vec![1, count / 2, count]
        };
        for stop in stops {
            let seen = Cell::new(0);
            let outcome = integrate(&p, || {
                seen.set(seen.get() + 1);
                seen.get() < stop
            });
            assert_eq!(outcome, Err(SolveError::Cancelled));
        }
        p.work = result.work;
        p.bytes = result.bytes;
        assert_eq!(integrate(&p, || true)?, result);
        p.work -= 1;
        assert_eq!(integrate(&p, || true), Err(SolveError::Budget));
        p.work += 1;
        p.bytes -= 1;
        assert_eq!(integrate(&p, || true), Err(SolveError::Budget));
    }
    Ok(())
}

#[test]
fn only_complete_canonical_draws_and_unique_pairs() -> Test {
    let input = data()?;
    let p = Observation {
        projection: &input,
        selection: problem(&input).selection,
        draws: &[vec![0, 1]],
        queries: &[(0, 1)],
        work: 1_000_000_000_000,
        bytes: 536870912,
    };
    for queries in [
        vec![],
        vec![(0, 0)],
        vec![(0, 2)],
        vec![(1, 0)],
        vec![(0, 1), (0, 1)],
    ] {
        assert!(
            integrate(
                &Observation {
                    queries: &queries,
                    ..p
                },
                || true
            )
            .is_err()
        );
    }
    for draws in [
        vec![],
        vec![vec![0]],
        vec![vec![0, 2]],
        vec![vec![0, 0], vec![1, 0]],
        vec![vec![0, 1]; 8193],
    ] {
        assert!(
            integrate(&Observation { draws: &draws, ..p }, || true).is_err()
        );
    }
    Ok(())
}

#[test]
fn typed_underflow_is_not_a_schema_failure() -> Test {
    // Same 16-field schema, two opposing reports and eleven missing rows
    // as X3's rare(13,16). Change only the source corruption rate.
    let repeat = |value: &str| [value; 16].join(",");
    let record = |fields: &str| {
        format!(r#"{{"source":0,"document":0,"time":0,"fields":[{fields}]}}"#)
    };
    let zero = repeat(r#"{"Category":0}"#);
    let one = repeat(r#"{"Category":1}"#);
    let missing = record(&repeat("null"));
    let rows = std::iter::once(record(&zero))
        .chain(std::iter::once(record(&one)))
        .chain(std::iter::repeat_n(missing, 11))
        .collect::<Vec<_>>()
        .join(",");
    let schema = repeat(
        r#"{"kind":{"Category":{"mass":[1e-12,1e-12,0.999999999998]}},"mask":{"Mcar":{"absent":0.1}}}"#,
    );
    for (rate, representable) in [("1e-6", true), ("1e-12", false)] {
        let text=r#"{
          "classes":[0,1],"states":[{"versions":[{"since":0,"fields":[ZERO]}]},{"versions":[{"since":0,"fields":[ONE]}]}],
          "observations":{"schema":[SCHEMA],"rows":[ROWS]},
          "scenarios":[{"prior":[0.5,0.5],"weight":1.0,"channel_scenario":{"documents":[0.0],
              "sources":[{"bad":0.0,"stale":0.0,"error":[RATES],"absence":[ABSENCE]}]}}]
        }"#.replace("ZERO",&zero).replace("ONE",&one).replace("SCHEMA",&schema)
           .replace("ROWS",&rows).replace("RATES",&repeat(rate)).replace("ABSENCE",&repeat("0.1"));
        let projection: Projection = wire::decode(&text)?;
        assert_eq!(projection.compile()?.size(), 13);
        let p = Observation {
            projection: &projection,
            selection: Selection {
                profile: Profile::CustomPartitionModel,
                prior: Prior::EwensPitman {
                    theta_ppm: 1_000_000,
                    discount_ppm: 0,
                },
            },
            draws: &[(0..13).collect()],
            queries: &[(0, 1)],
            work: 1_000_000_000_000,
            bytes: 536870912,
        };
        let result = integrate(&p, || true);
        if representable {
            let value = result?.tails.first().ok_or("short series")?.0;
            let hit = (1. - 1e-6_f64 + 1e-18).powi(16);
            let miss = 1e-18_f64.powi(16);
            let a = 23. * hit * miss;
            let b = 133. * ((hit + miss) * 0.5).powi(2);
            assert!((value / (a / (a + b)) - 1.).abs() < 1e-10);
        } else {
            assert_eq!(result, Err(SolveError::Numeric));
        }
    }
    Ok(())
}
