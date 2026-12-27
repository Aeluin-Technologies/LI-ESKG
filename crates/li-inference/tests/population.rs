//! End-to-end comparisons with the independent exhaustive solver.
use li_core::partition::{Prior, Profile, Selection};
use li_core::population::Budget;
use li_inference::finite::SolveError;
use li_inference::partitions::{Problem, Search};
use li_inference::population::sample;
use li_inference::registry::{Registered, infer};

type Test = Result<(), Box<dyn std::error::Error>>;
const DP: Prior = Prior::EwensPitman {
    theta_ppm: 1_000_000,
    discount_ppm: 0,
};
const B: Budget = Budget {
    chains: 4,
    burn: 32,
    draws: 1024,
    seed: 259,
    work: 100_000_000_000,
    bytes: 536_870_912,
};
fn model(prior: Prior) -> Selection {
    Selection {
        profile: Profile::CustomPartitionModel,
        prior,
    }
}

#[test]
fn disconnected_graph_has_cross_links_and_matches_global_law() -> Test {
    for prior in [
        DP,
        Prior::EwensPitman {
            theta_ppm: 1_000_000,
            discount_ppm: 400_000,
        },
        Prior::MicroEp {
            lambda_ppm: 300_000,
            discount_ppm: 300_000,
        },
        Prior::Esc {
            success_ppm: 400_000,
        },
        Prior::Kolchin {
            rate_ppm: 300_000,
            success_ppm: 400_000,
        },
    ] {
        let selection = model(prior);
        let edges = [(0, 1, 1.3), (2, 3, -0.5)];
        let queries = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];
        let sampled =
            sample(selection, 4, -0.15, &edges, &queries, B, || true)?;
        let exact = infer(
            &Problem {
                size: 4,
                pairs: queries
                    .iter()
                    .map(|&(i, j)| {
                        (
                            i,
                            j,
                            edges
                                .iter()
                                .find(|&&(u, v, _)| (i, j) == (u, v))
                                .map_or(-0.15, |&(_, _, w)| w),
                        )
                    })
                    .collect(),
                ..Problem::default()
            },
            &Registered::new(selection, 4)?,
            Search::Exact { work: 10_000 },
            || true,
        )?;
        assert_eq!(sampled.worlds.len(), 4096);
        assert_eq!(sampled.log_weights.len(), 4096);
        assert_eq!(sampled.probabilities.len(), queries.len());
        assert_eq!(sampled.complements.len(), queries.len());
        for ((&(i, j), &p), &q) in queries
            .iter()
            .zip(&sampled.probabilities)
            .zip(&sampled.complements)
        {
            let r = exact
                .marginals
                .iter()
                .find(|&&(a, b, _)| (i, j) == (a, b))
                .ok_or("pair")?
                .2;
            assert!(
                p > 0. &&
                    q > 0. &&
                    (p + q - 1.).abs() < 1e-12 &&
                    (p - r).abs() < 0.04
            );
        }
        let mut common = None;
        for (z, w) in sampled.worlds.iter().zip(sampled.log_weights) {
            let shift = w - exact
                .partitions
                .iter()
                .find(|p| &p.labels == z)
                .ok_or("canonical world")?
                .probability
                .ln();
            assert!((shift - *common.get_or_insert(shift)).abs() < 1e-11);
        }
    }
    Ok(())
}

#[test]
fn sparse_budget_replay_and_query_independence() -> Test {
    let b = Budget {
        chains: 2,
        burn: 2,
        draws: 4,
        ..B
    };
    let run = |queries: &[(usize, usize)], budget| {
        sample(model(DP), 504, 0., &[], queries, budget, || true)
    };
    let r = run(&[], b)?;
    let q = run(&[(0, 503)], b)?;
    assert_eq!(r.worlds, q.worlds);
    assert!(q.valid(504, 1, b));
    let mut forged = q.clone();
    forged.probabilities.fill(0.);
    forged.complements.fill(1.);
    assert!(!forged.valid(504, 1, b));
    assert_eq!(q.probabilities, run(&[(0, 503)], b)?.probabilities);
    assert!(r.worlds.iter().all(|z| z.len() == 504));
    assert!(q.probabilities.first().is_some_and(|p| *p > 0.));
    assert!(r.bytes < 504 * 503 * 4);
    for limited in [
        Budget {
            work: r.work - 1,
            ..b
        },
        Budget {
            bytes: r.bytes - 1,
            ..b
        },
    ] {
        assert!(run(&[], limited).is_err());
    }
    assert!(run(&[(0, 504)], b).is_err());
    assert!(run(&[(2, 3), (2, 3)], b).is_err());
    Ok(())
}

#[test]
fn rejects_bad_inputs_and_stops_without_partial_result() -> Test {
    let run = |edges: &[(usize, usize, f64)]| {
        sample(model(DP), 2, 0., edges, &[(0, 1)], B, || true)
    };
    for bad in [
        vec![(0, 1, 1.), (0, 1, 2.)],
        vec![(1, 0, 1.)],
        vec![(1, 1, 1.)],
        vec![(0, 2, 1.)],
        vec![(0, 1, f64::INFINITY)],
        vec![(0, 1, 1e10)],
    ] {
        assert!(run(&bad).is_err());
    }
    let tails = run(&[(0, 1, 50.)])?;
    assert!(
        tails
            .complements
            .first()
            .is_some_and(|q| (*q * 50_f64.exp() - 1.).abs() < 1e-11)
    );
    let polls = std::cell::Cell::new(0);
    assert!(matches!(
        sample(model(DP), 4, 0., &[], &[], B, || {
            polls.set(polls.get() + 1);
            polls.get() <= 5
        }),
        Err(SolveError::Cancelled)
    ));
    Ok(())
}
