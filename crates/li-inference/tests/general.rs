//! Shared-scenario generative inference under finite mixtures.
use li_core::dependence::{Law, Scenario};
use li_core::partition::{Prior, Profile, Selection};
use li_core::population::Budget;
use li_inference::finite::SolveError;
use li_inference::population::general::{Method, Request, infer};

type Test = Result<(), Box<dyn std::error::Error>>;

fn fixture(n: usize, offset: f64) -> Result<Law, SolveError> {
    let scenarios = [0.25, 0.75]
        .into_iter()
        .map(|weight| Scenario {
            weight,
            prior: vec![0.25; 4],
            log_mass: (0..n)
                .map(|i| {
                    (0..4)
                        .map(|h| offset - (i % 2 + h) as f64 * weight)
                        .collect()
                })
                .collect(),
        })
        .collect();
    Law::new(vec![0, 0, 1, 1], scenarios).map_err(|_| SolveError::Invalid)
}

fn request() -> Request<'static> {
    Request {
        method: Method::Exact,
        selection: Selection {
            profile: Profile::CustomPartitionModel,
            prior: Prior::MicroEp {
                lambda_ppm: 1_000_000,
                discount_ppm: 0,
            },
        },
        queries: &[(0, 1)],
        guides: &[],
        budget: Budget {
            chains: 4,
            burn: 64,
            draws: 1024,
            work: 100_000_000_000,
            bytes: 536_870_912,
            seed: 20261227,
        },
    }
}

#[test]
fn identify_unattainable_link_probabilities_before_sampling() -> Test {
    use li_inference::population::general::feasibility::pair_limit;

    let mut r = request();
    for n in 2..=8 {
        let law = fixture(n, -1.)?;
        let limit = pair_limit(&law, r.selection)?.ok_or("missing ceiling")?;
        assert!((limit.maximum() - 1. / (1. + 0.25 * n as f64)).abs() < 1e-12);
        assert_eq!(limit.symmetric_binder_singletons(), n > 4);
        let exact = infer(&law, &r, || true)?;
        assert!(
            exact
                .report
                .probabilities
                .iter()
                .all(|&p| p <= limit.maximum() + 1e-10)
        );
    }
    let law = fixture(4096, -1.)?;
    let limit =
        pair_limit(&law, r.selection)?.ok_or("missing large ceiling")?;
    assert!((limit.maximum() - 1. / 1025.).abs() < 1e-12);
    r.selection.prior = Prior::EwensPitman {
        theta_ppm: 1_000_000,
        discount_ppm: 0,
    };
    let limit = pair_limit(&law, r.selection)?.ok_or("missing DP ceiling")?;
    assert!((limit.maximum() - 0.8).abs() < 1e-12);
    assert!(!limit.symmetric_binder_singletons());

    let rare = Law::new(
        vec![0, 0],
        vec![
            Scenario {
                weight: 0.99999,
                prior: vec![0.5, 0.5],
                log_mass: vec![vec![-1., -1.]; 2],
            },
            Scenario {
                weight: 0.00001,
                prior: vec![0.99, 0.01],
                log_mass: vec![vec![-1., -1.]; 2],
            },
        ],
    )
    .map_err(|_| SolveError::Invalid)?;
    let limit = pair_limit(&rare, r.selection)?.ok_or("missing rare state")?;
    assert!((limit.maximum() - 1. / 1.01).abs() < 1e-12);

    for other in [
        Prior::EwensPitman {
            theta_ppm: 1_000_000,
            discount_ppm: 1,
        },
        Prior::MicroEp {
            lambda_ppm: 1_000_000,
            discount_ppm: 1,
        },
        Prior::Esc { success_ppm: 1 },
    ] {
        r.selection.prior = other;
        assert!(pair_limit(&law, r.selection)?.is_none());
    }
    r.selection.profile = Profile::GeneralClustering;
    assert!(matches!(
        pair_limit(&law, r.selection),
        Err(SolveError::Invalid)
    ));
    Ok(())
}

#[test]
fn literal_cancellation_withholds_partial_traces() {
    use std::cell::Cell;

    use li_inference::population::general::study::{Observation, run};

    let rows = [
        [Some(String::from("a")), None],
        [None, Some(String::from("b"))],
    ];
    let mut r = request();
    r.method = Method::Collapsed;
    // Withdraw during admission, compilation, warmup and retained sampling.
    for stop in [0, 2, 4, 36, 400] {
        let polls = Cell::new(0);
        let result =
            run(Observation::LiteralUrnV1(&rows, &rows), &r, &[0], || {
                let count = polls.get();
                polls.set(count + 1);
                count < stop
            });
        assert!(matches!(result, Err(SolveError::Cancelled)));
        assert_eq!(polls.get(), stop + 1);
    }
}

#[test]
fn exhaustive_worlds_and_common_offsets() -> Test {
    for (n, bell) in (2..=8).zip([2, 5, 15, 52, 203, 877, 4140]) {
        let run = infer(&fixture(n, -1.)?, &request(), || true)?;
        let shifted = infer(&fixture(n, -1e8)?, &request(), || true)?;
        assert_eq!(run.report.worlds.len(), bell);
        assert!(run.scenarios.is_empty());
        assert!((run.masses.iter().sum::<f64>() - 1.).abs() < 1e-10);
        assert_eq!(run.masses, shifted.masses);
        assert_eq!(run.report.worlds, shifted.report.worlds);
        assert!(run.report.worlds.windows(2).all(|p| p.first() < p.last()));
    }
    Ok(())
}

#[test]
fn all_five_moves_and_indexed_collapse_target_the_same_mixture() -> Test {
    let law = fixture(4, -4.)?;
    let mut r = request();
    r.queries = &[(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];
    let target = infer(&law, &r, || true)?;
    for method in [
        Method::Auxiliary,
        Method::Partial,
        Method::Collapsed,
        Method::UniformSplit,
        Method::GuidedSplit,
        Method::IndexedCollapsed,
    ] {
        r.method = method;
        if method == Method::GuidedSplit {
            r.guides = &[(1, 2)];
        }
        let run = infer(&law, &r, || true)?;
        assert_eq!(run, infer(&law, &r, || true)?);
        assert_eq!(run.masses, vec![1. / 4096.; 4096]);
        assert_eq!(run.scenarios.len(), 4096);
        if method == Method::IndexedCollapsed {
            use li_inference::population::general::decision::{
                Posterior, compare,
            };
            let actions = compare(
                Posterior {
                    worlds: &run.report.worlds,
                    masses: &run.masses,
                    scores: &run.report.log_weights,
                    exact: false,
                },
                2.,
                1.,
                || true,
            )?;
            assert!(!actions.is_empty());
        }
        for ((&(i, j), &p), &est) in r
            .queries
            .iter()
            .zip(&target.report.probabilities)
            .zip(&run.report.probabilities)
        {
            let yes = run
                .report
                .worlds
                .iter()
                .filter(|w| w.get(i) == w.get(j))
                .count();
            assert!((yes as f64 / 4096. - p).abs() < 0.06);
            assert!((est - p).abs() < 0.06);
        }
        if matches!(method, Method::UniformSplit | Method::GuidedSplit) {
            assert_eq!(run.proposed_splits + run.proposed_merges, 4 * 1088);
            assert!(run.accepted_merges > 0 && run.accepted_splits > 0);
        }
    }
    Ok(())
}

#[test]
fn refuse_overruns_invalid_edges_and_withdrawal() -> Test {
    let law = fixture(4, -1.)?;
    assert!(infer(&fixture(9, -1.)?, &request(), || true).is_err());
    for method in [Method::Exact, Method::Collapsed] {
        let mut r = request();
        r.method = method;
        let checks = std::cell::Cell::new(0);
        assert_eq!(
            infer(&law, &r, || {
                checks.set(checks.get() + 1);
                checks.get() < 3
            }),
            Err(SolveError::Cancelled)
        );
        for pairs in [&[(0, 1), (0, 1)][..], &[(0, 4)], &[(1, 0)]] {
            r.guides = pairs;
            assert!(infer(&law, &r, || true).is_err());
        }
        r.guides = &[];
        r.budget.work = 1;
        assert_eq!(infer(&law, &r, || true), Err(SolveError::Budget));
        r.budget = request().budget;
        r.budget.bytes = 1;
        assert_eq!(infer(&law, &r, || true), Err(SolveError::Budget));
    }
    Ok(())
}

#[test]
fn empty_guides_fall_back_to_the_uniform_tape() -> Test {
    let law = fixture(3, -1.)?;
    let mut r = request();
    r.method = Method::GuidedSplit;
    r.budget.draws = 64;
    let guided = infer(&law, &r, || true)?;
    r.method = Method::UniformSplit;
    assert_eq!(guided, infer(&law, &r, || true)?);
    Ok(())
}

#[test]
fn opposing_scenario_offsets_must_not_erase_prior_odds() -> Test {
    let law = Law::new(
        vec![0],
        vec![
            Scenario {
                weight: 0.5,
                prior: vec![1.],
                log_mass: vec![vec![-1e9], vec![0.]],
            },
            Scenario {
                weight: 0.5,
                prior: vec![1.],
                log_mass: vec![vec![0.], vec![-1e9]],
            },
        ],
    )
    .map_err(|_| "law")?;
    let mut r = request();
    r.selection.prior = Prior::EwensPitman {
        theta_ppm: 1_100_000,
        discount_ppm: 0,
    };
    for method in [Method::Collapsed, Method::IndexedCollapsed] {
        let q = Request { method, ..r };
        assert_eq!(infer(&law, &q, || true), Err(SolveError::Numeric));
    }
    let training = li_core::dependence::Training {
        groups: vec![0, 1],
        responses: None,
        features: vec![],
        betas: vec![vec![], vec![]],
        penalty: 0.,
    };
    assert!(matches!(
        law.fit(&training),
        Err(li_core::dependence::ModelError::Mass)
    ));
    match infer(&law, &r, || true) {
        Err(SolveError::Numeric) => (),
        Ok(run) => assert!(
            (run.report.probabilities.first().ok_or("pair")? - 1. / 2.1).abs() <
                1e-10
        ),
        Err(other) => return Err(other.into()),
    }
    Ok(())
}

#[test]
fn reseating_distinguishes_shared_truth_from_shared_identity() -> Test {
    let law = Law::new(
        vec![0],
        vec![Scenario {
            weight: 1.,
            prior: vec![1.],
            log_mass: vec![vec![-2.]; 8],
        }],
    )
    .map_err(|_| SolveError::Invalid)?;
    let mut r = request();
    r.method = Method::TrajectoryReseat;
    r.queries = &[(0, 1), (0, 7), (3, 5)];
    let run = infer(&law, &r, || true)?;
    assert_eq!(run, infer(&law, &r, || true)?);
    assert_eq!(run.report.worlds.len(), 4096);
    for (&p, &q) in
        run.report.probabilities.iter().zip(&run.report.complements)
    {
        assert!((p - 1. / 9.).abs() < 1e-12 && (q - 8. / 9.).abs() < 1e-12);
    }
    assert!(run.report.worlds.iter().any(|w| w.first() == w.last()));
    assert!(run.report.worlds.iter().any(|w| w.first() != w.last()));
    r.budget.work = run.report.work - 1;
    assert!(matches!(infer(&law, &r, || true), Err(SolveError::Budget)));
    r.budget.work += 1;
    r.budget.bytes = run.report.bytes - 1;
    assert!(matches!(infer(&law, &r, || true), Err(SolveError::Budget)));
    r.budget.bytes += 1;
    let polls = std::cell::Cell::new(0);
    assert!(matches!(
        infer(&law, &r, || {
            polls.set(polls.get() + 1);
            polls.get() < 128
        }),
        Err(SolveError::Cancelled)
    ));
    r.selection.prior = Prior::EwensPitman {
        theta_ppm: 1_000_000,
        discount_ppm: 1,
    };
    assert!(matches!(infer(&law, &r, || true), Err(SolveError::Invalid)));
    Ok(())
}
