//! Exercise the sparse ceiling with the materialized public API on Linux.
use li_core::partition::{Prior, Profile, Selection};
use li_core::population::Budget;
use li_inference::finite::SolveError;
use li_inference::population::sample;

#[test]
fn sparse_resource_frontier() -> Result<(), SolveError> {
    for n in [256, 504, 1024, 2048, 4096] {
        let edges = (0..n - 1).map(|i| (i, i + 1, 0.5)).collect::<Vec<_>>();
        let queries = [(0, n - 1)];
        let prior = Selection {
            profile: Profile::default(),
            prior: Prior::MicroEp {
                lambda_ppm: 1_000_000,
                discount_ppm: 250_000,
            },
        };
        let mut budget = Budget {
            chains: 2,
            burn: 1,
            draws: 2,
            seed: 75,
            work: 110_000_000,
            bytes: 2 << 20,
        };
        let run = |b| sample(prior, n, -0.1, &edges, &queries, b, || true);
        let start = std::time::Instant::now();
        let r = run(budget)?;
        let elapsed = start.elapsed().as_micros();
        assert_eq!(r.worlds.len(), 4);
        assert!(r.worlds.iter().all(|world| world.len() == n));
        assert!(r.probabilities.first().is_some_and(|p| *p > 0.));
        assert!(r.bytes < 400 * n as u64);
        budget.work = r.work;
        budget.bytes = r.bytes;
        assert_eq!(run(budget)?, r);
        assert_eq!(
            run(Budget {
                bytes: r.bytes - 1,
                ..budget
            }),
            Err(SolveError::Budget)
        );
        assert_eq!(
            run(Budget {
                work: r.work - 1,
                ..budget
            }),
            Err(SolveError::Budget)
        );
        println!(
            "SCALE n={n} edges={} queries=1 draws=4 work={} bytes={} elapsed_us={elapsed}",
            edges.len(),
            r.work,
            r.bytes
        );
    }
    Ok(())
}
