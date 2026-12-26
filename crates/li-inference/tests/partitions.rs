//! Joint probabilities, support constraints and bounded search diagnostics.
use std::cell::Cell;

use li_inference::finite::SolveError;
use li_inference::partitions::{
    Effect, Pattern, Problem, Search, Status, solve,
};

type Error = Box<dyn std::error::Error>;

const EXACT: Search = Search::Exact { work: 2_000_000 };

fn beam(width: usize, tolerance: f64) -> Search {
    Search::Beam {
        work: 2_000_000,
        width,
        tolerance,
    }
}

fn empty(size: usize) -> Problem {
    Problem {
        size,
        ..Problem::default()
    }
}

#[test]
fn bell_numbers_are_counted_once_and_missing_edges_are_unknown()
-> Result<(), Error> {
    for (size, count) in (1..).zip([1, 2, 5, 15, 52, 203, 877, 4140]) {
        let report = solve(&empty(size), EXACT, || true)?;
        assert_eq!(report.status, Status::Exact);
        assert_eq!(report.partitions.len(), count);
        assert_eq!(report.marginals.len(), size * (size - 1) / 2);
        assert_eq!(report.omitted_mass_bound, 0.0);
        let mut previous = None;
        for row in &report.partitions {
            assert!((row.probability * count as f64 - 1.0).abs() < 1e-12);
            assert!(previous.is_none_or(|labels| labels < &row.labels));
            previous = Some(&row.labels);
        }
    }
    let report = solve(&empty(3), EXACT, || true)?;
    for (_, _, p) in report.marginals {
        assert!((p - 0.4).abs() < 1e-12);
    }
    Ok(())
}

#[test]
fn hard_exclusions_dominate_chain_and_revisions() -> Result<(), Error> {
    let mut problem = Problem {
        pairs: vec![(0, 1, 9.0), (1, 2, 9.0)],
        cannot_link: vec![(2, 0)],
        ..empty(3)
    };
    let report = solve(&problem, EXACT, || true)?;
    assert_eq!(report.partitions.len(), 3);
    assert!(report.partitions.iter().all(|row| row.probability < 0.5));
    assert!(report.marginals.contains(&(0, 2, 0.0)));
    problem.must_link = vec![(0, 1), (2, 1)];
    assert_eq!(
        solve(&problem, EXACT, || true).err(),
        Some(SolveError::Infeasible)
    );
    problem.cannot_link.clear();
    let joined = solve(&problem, EXACT, || true)?;
    assert_eq!(joined.partitions.len(), 1);
    assert!(joined.marginals.iter().all(|(_, _, p)| *p == 1.0));
    Ok(())
}

#[test]
fn event_time_order_is_independent_of_ingestion_order() -> Result<(), Error> {
    let mut problem = Problem {
        patterns: vec![Pattern {
            axes: vec![2, 0, 1],
            labels: vec![0, 1, 0],
            effect: Effect::Energy(3f64.ln()),
        }],
        log_block_weight: 2f64.ln(),
        ..empty(3)
    };
    let report = solve(&problem, EXACT, || true)?;
    // AAA, AAB, ABA, ABB, ABC have masses 2, 4, 4, 12, 8.
    let top = report.partitions.first().ok_or("missing maximum")?;
    assert_eq!(top.labels, [0, 1, 1]);
    assert!((top.probability - 0.4).abs() < 1e-12);
    assert!(
        (report.marginals.last().ok_or("missing pair")?.2 - 14.0 / 30.0).abs() <
            1e-12
    );
    problem
        .patterns
        .first_mut()
        .ok_or("missing pattern")?
        .effect = Effect::Forbid;
    let revised = solve(&problem, EXACT, || true)?;
    assert_eq!(revised.partitions.len(), 4);
    assert!(
        revised
            .partitions
            .iter()
            .all(|row| row.labels != top.labels)
    );
    Ok(())
}

#[test]
fn cancellation_and_budget_never_leak_partial_results() -> Result<(), Error> {
    let problem = empty(6);
    let count = Cell::new(0);
    assert_eq!(
        solve(&problem, EXACT, || {
            count.set(count.get() + 1);
            count.get() <= 4
        })
        .err(),
        Some(SolveError::Cancelled)
    );
    for search in [
        Search::Exact { work: 1 },
        Search::Beam {
            work: 5,
            width: 1,
            tolerance: 0.01,
        },
    ] {
        let report = solve(&problem, search, || true)?;
        assert_eq!(report.status, Status::Truncated);
        assert_eq!(report.omitted_mass_bound, 1.0);
        assert!(report.partitions.is_empty() && report.marginals.is_empty());
    }
    Ok(())
}

#[test]
fn lost_support_does_not_prove_infeasibility() -> Result<(), Error> {
    let problem = Problem {
        pairs: vec![(0, 1, 1.0)],
        must_link: vec![(0, 2)],
        cannot_link: vec![(1, 2)],
        ..empty(3)
    };
    let report = solve(&problem, beam(1, 0.1), || true)?;
    assert_eq!(report.status, Status::Abstained);
    assert!(report.partitions.is_empty() && report.marginals.is_empty());
    assert_eq!(solve(&problem, EXACT, || true)?.partitions.len(), 1);
    Ok(())
}

#[test]
fn a_concentrated_approximation_is_never_called_exact() -> Result<(), Error> {
    let problem = Problem {
        pairs: vec![(0, 1, 45.0)],
        ..empty(2)
    };
    let report = solve(&problem, beam(1, 1e-6), || true)?;
    assert_eq!(report.status, Status::ApproximateConverged);
    assert!(
        report.omitted_mass_bound > 0.0 && report.omitted_mass_bound <= 1e-6
    );
    let broad = solve(&empty(2), beam(1, 0.1), || true)?;
    assert_eq!(broad.status, Status::ApproximateUnconverged);
    assert!(broad.omitted_mass_bound >= 0.5);
    Ok(())
}

#[test]
fn seeded_beams_bound_missing_mass_and_all_pair_errors() -> Result<(), Error> {
    let mut seed = 0x87ed_u32;
    for _ in 0..40 {
        let mut problem = empty(6);
        for i in 0..6 {
            for j in i + 1..6 {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                let energy = f64::from(seed % 31) - 15.0;
                problem.pairs.push((i, j, energy));
            }
        }
        let exact = solve(&problem, EXACT, || true)?;
        for width in [1, 8, 201, 203] {
            let report = solve(&problem, beam(width, 0.001), || true)?;
            let bound = report.omitted_mass_bound;
            assert_eq!(report.status == Status::Exact, width == 203);
            let kept: std::collections::BTreeSet<_> =
                report.partitions.iter().map(|p| &p.labels).collect();
            let omitted: f64 = exact
                .partitions
                .iter()
                .filter(|p| !kept.contains(&p.labels))
                .map(|p| p.probability)
                .sum();
            assert!(omitted <= bound + 1e-12);
            for (a, b) in report.marginals.iter().zip(&exact.marginals) {
                assert_eq!((a.0, a.1), (b.0, b.1));
                assert!((a.2 - b.2).abs() <= bound + 1e-12);
            }
        }
    }
    Ok(())
}

#[test]
fn rejects_bad_indices_recycled_votes_and_noncanonical_patterns() {
    for problem in [
        empty(0),
        empty(257),
        Problem {
            pairs: vec![(1, 0, 0.0), (0, 1, 0.0)],
            ..empty(2)
        },
        Problem {
            pairs: vec![(0, 1, f64::NAN)],
            ..empty(2)
        },
        Problem {
            must_link: vec![(0, 2)],
            ..empty(2)
        },
        Problem {
            cannot_link: vec![(1, 1)],
            ..empty(2)
        },
        Problem {
            log_block_weight: f64::INFINITY,
            ..empty(2)
        },
        Problem {
            patterns: vec![Pattern {
                axes: vec![0, 1, 2],
                labels: vec![0, 2, 0],
                effect: Effect::Forbid,
            }],
            ..empty(3)
        },
        Problem {
            patterns: vec![Pattern {
                axes: vec![0, 1, 1],
                labels: vec![0, 1, 0],
                effect: Effect::Forbid,
            }],
            ..empty(3)
        },
    ] {
        assert_eq!(
            solve(&problem, EXACT, || true).err(),
            Some(SolveError::Invalid)
        );
    }
    for search in [beam(0, 0.1), beam(1, f64::NAN), beam(2, 1.0)] {
        assert_eq!(
            solve(&empty(2), search, || true).err(),
            Some(SolveError::Invalid)
        );
    }
    let extreme = Problem {
        pairs: vec![(0, 1, 1000.0)],
        ..empty(2)
    };
    assert_eq!(
        solve(&extreme, EXACT, || true).err(),
        Some(SolveError::Numeric)
    );
}

#[test]
fn a_must_link_has_unit_mass_over_fifty_two_alternatives() -> Result<(), Error>
{
    let problem = Problem {
        must_link: vec![(0, 5)],
        ..empty(6)
    };
    let report = solve(&problem, EXACT, || true)?;
    assert_eq!(report.partitions.len(), 52);
    assert!(report.marginals.contains(&(0, 5, 1.0)));
    Ok(())
}

#[test]
fn bounded_beam_handles_full_cohort_without_collapsing_uncertainty()
-> Result<(), Error> {
    let n = 256;
    let problem = Problem {
        pairs: (1..n).map(|i| (i - 1, i, 1.0)).collect(),
        ..empty(n)
    };
    let report = solve(&problem, beam(2, 0.01), || true)?;
    assert_eq!(report.status, Status::ApproximateUnconverged);
    assert_eq!(report.partitions.len(), 2);
    assert_eq!(report.marginals.len(), n * (n - 1) / 2);
    assert_eq!(report.omitted_mass_bound, 1.0);
    assert_eq!(
        solve(&problem, beam(4097, 0.01), || true).err(),
        Some(SolveError::Invalid)
    );
    Ok(())
}

#[test]
fn shared_block_prior_cannot_erase_the_only_discriminating_term()
-> Result<(), Error> {
    let mut problem = Problem {
        size: 3,
        cannot_link: vec![(0, 1)],
        patterns: vec![Pattern {
            axes: vec![0, 1, 2],
            labels: vec![0, 1, 2],
            effect: Effect::Forbid,
        }],
        pairs: vec![(0, 2, 3f64.ln())],
        log_block_weight: 1e17,
        ..Problem::default()
    };
    // Only 010 and 011 survive. A common two-block prior must cancel.
    for search in [EXACT, beam(1, 0.1)] {
        assert_eq!(
            solve(&problem, search, || true).err(),
            Some(SolveError::Numeric)
        );
    }
    for prior in [-100.0, 0.0, 100.0] {
        problem.log_block_weight = prior;
        let report = solve(&problem, EXACT, || true)?;
        assert_eq!(report.status, Status::Exact);
        assert_eq!(report.partitions.len(), 2);
        let top = report.partitions.first().ok_or("missing maximum")?;
        assert_eq!(top.labels, [0, 1, 0]);
        assert!((top.probability - 0.75).abs() < 1e-12);
    }
    Ok(())
}

#[test]
fn opposite_large_terms_and_aggregate_roundoff_require_readmission() {
    let mut problem = Problem {
        size: 3,
        pairs: vec![(0, 2, 1e17), (1, 2, -1e17)],
        ..Problem::default()
    };
    assert_eq!(
        solve(&problem, EXACT, || true).err(),
        Some(SolveError::Numeric)
    );
    problem.pairs.clear();
    problem.patterns.push(Pattern {
        axes: vec![0, 1, 2],
        labels: vec![0, 0, 0],
        effect: Effect::Energy(-1e17),
    });
    assert_eq!(
        solve(&problem, EXACT, || true).err(),
        Some(SolveError::Numeric)
    );

    // No single coefficient is large. The layer depth still matters.
    problem = empty(64);
    for j in 1..problem.size {
        for i in 0..j {
            problem.pairs.push((i, j, 2.0));
        }
    }
    assert_eq!(
        solve(&problem, beam(1, 0.1), || true).err(),
        Some(SolveError::Numeric)
    );
}
