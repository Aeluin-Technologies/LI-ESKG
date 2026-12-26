//! Equivalent representations, point decisions and support diagnostics.

use std::time::Instant;

use li_core::{AssociationOutcome, BoundaryTreatment, SolverStoppingReason};
use li_factors::{CandidateBuffer, FactorTable};
use li_inference::partitions::{Problem, Search, Status, solve};
use li_inference::{SolverScratch, SumProductConfig, SumProductSolver};
use smallvec::smallvec;

type Error = Box<dyn std::error::Error>;

#[test]
fn a_four_cell_cycle_can_converge_to_a_biased_marginal() -> Result<(), Error> {
    let mut candidates = CandidateBuffer::with_capacity(2, 0);
    candidates.reset(2);
    for i in 0..2 {
        candidates.push_observation(i, 2, [])?;
    }
    let solver = SumProductSolver::new(SumProductConfig {
        solver_version: 2,
        max_iterations: 256,
        tolerance: 1e-12,
        damping: 0.0,
        candidate_log_prior: 0.0,
        new_log_prior: 0.0,
        noise_log_prior: -1.0,
        boundary_treatment: BoundaryTreatment::Global,
    })?;
    let table = |penalty| {
        FactorTable::new(
            smallvec![0, 1],
            smallvec![2, 2],
            vec![0.0, penalty, penalty, 0.0],
            Vec::new(),
        )
    };
    // Two variables. Their unnormalized weights in row-major order are
    // 1, exp(-7), exp(-7), exp(-2) under either factorization.
    let cross = (-7f64).exp();
    let oracle = (1.0 + cross) / (1.0 + 2.0 * cross + (-2f64).exp());
    for (tree, factors) in [
        (true, vec![table(-6.0)?]),
        (false, vec![table(-3.0)?, table(-3.0)?]),
    ] {
        let start = Instant::now();
        let posterior = solver.solve(
            &candidates,
            &factors,
            &mut SolverScratch::default(),
        )?;
        let ns = start.elapsed().as_nanos();
        let p = posterior
            .distributions
            .first()
            .ok_or("missing variable")?
            .probability(&AssociationOutcome::New)
            .ok_or("missing state")?
            .value();
        let error = (oracle - p).abs();
        let d = posterior.diagnostics;
        println!(
            "method=bp tree={tree} iterations={} oracle={oracle} estimate={p} error={error} ns={ns}",
            d.iterations
        );
        if tree {
            assert_eq!(d.stopping_reason, SolverStoppingReason::Exact);
            assert!(error < 1e-12);
        } else {
            assert_eq!(d.stopping_reason, SolverStoppingReason::Converged);
            assert!(d.residual <= d.tolerance);
            assert!(error > 0.01);
        }
    }
    Ok(())
}

#[test]
fn signed_disagreements_recover_the_map_but_discard_tied_worlds()
-> Result<(), Error> {
    // All five equivalence relations on three observations. Columns
    // indicate co-reference for AB, BC, AC, respectively.
    let events = [
        [true, true, true],
        [true, false, false],
        [false, true, false],
        [false, false, true],
        [false, false, false],
    ];
    let levels = [-2.0_f64, -1.0, 0.0, 1.0, 2.0];
    for a in levels {
        for b in levels {
            for c in levels {
                let costs =
                    events.map(|same| {
                        same.into_iter()
                            .zip([a, b, c])
                            .map(|(linked, w)| {
                                if linked == (w > 0.0) { 0.0 } else { w.abs() }
                            })
                            .sum::<f64>()
                    });
                let best = costs.into_iter().fold(f64::INFINITY, f64::min);
                let tied = costs.iter().filter(|cost| **cost == best).count();
                let z =
                    costs.into_iter().map(|x| (best - x).exp()).sum::<f64>();
                let report = solve(
                    &Problem {
                        size: 3,
                        pairs: vec![(0, 1, a), (1, 2, b), (0, 2, c)],
                        ..Problem::default()
                    },
                    Search::Exact { work: 1000 },
                    || true,
                )?;
                assert_eq!(report.status, Status::Exact);
                let top = report.partitions.first().ok_or("missing MAP")?;
                let [x, y, z_label] = top.labels.as_slice() else {
                    return Err("wrong label dimension".into());
                };
                let pos = events
                    .iter()
                    .position(|v| *v == [x == y, y == z_label, x == z_label])
                    .ok_or("intransitive partition")?;
                assert_eq!(costs.get(pos), Some(&best));
                assert!((top.probability - 1.0 / z).abs() < 1e-12);
                assert_eq!(
                    report
                        .partitions
                        .iter()
                        .filter(|p| (p.probability - top.probability).abs() <
                            1e-12)
                        .count(),
                    tied
                );
            }
        }
    }
    Ok(())
}

#[test]
fn measure_search_cost_and_error_on_the_same_eight_births() -> Result<(), Error>
{
    let problem = Problem {
        size: 8,
        pairs: (1..8).map(|i| (i - 1, i, 1.25)).collect(),
        ..Problem::default()
    };
    let work = 2_000_000;
    let start = Instant::now();
    let exact = solve(&problem, Search::Exact { work }, || true)?;
    let ns = start.elapsed().as_nanos();
    assert_eq!(exact.status, Status::Exact);
    assert_eq!(exact.partitions.len(), 4140);
    println!(
        "method=exact worlds={} work={} ns={ns}",
        exact.partitions.len(),
        exact.work
    );
    for width in [4, 32, 256, 8192] {
        let start = Instant::now();
        let report = solve(
            &problem,
            Search::Beam {
                work,
                width,
                tolerance: 0.01,
            },
            || true,
        )?;
        let ns = start.elapsed().as_nanos();
        assert_eq!(report.marginals.len(), exact.marginals.len());
        let mut error = 0.0_f64;
        for ((i, j, p), (x, y, q)) in
            report.marginals.iter().zip(&exact.marginals)
        {
            assert_eq!((i, j), (x, y));
            error = error.max((p - q).abs());
        }
        assert!(error <= report.omitted_mass_bound + 1e-12);
        assert_eq!(report.status == Status::Exact, width >= 4140);
        println!(
            "method=beam width={width} worlds={} work={} error={error} bound={} ns={ns}",
            report.partitions.len(),
            report.work,
            report.omitted_mass_bound
        );
    }
    Ok(())
}
