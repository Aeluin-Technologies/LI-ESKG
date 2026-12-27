//! For every partition of four rows, condition on the equivalence
//! relation remaining after one removal. Compare both pair tails with
//! a sum over all compatible exhaustive worlds.
use li_core::partition::{Profile, Selection};

use super::*;
use crate::partitions::{Problem, Search};
use crate::population::incident;
use crate::registry::{Registered, infer};

fn restricted(a: &[usize], b: &[usize], skip: usize) -> bool {
    a.iter().zip(b).enumerate().all(|(i, (x, y))| {
        i == skip
            || a.iter()
                .zip(b)
                .enumerate()
                .all(|(j, (u, v))| j == skip || (x == u) == (y == v))
    })
}

#[test]
fn every_conditional_matches_exhaustive_disintegration()
-> Result<(), SolveError> {
    let graph = Graph {
        background: -0.25,
        edges: incident(4, [(0, 1, 1.25), (2, 3, -0.75)].into_iter())?,
        queries: Vec::new(),
    };
    let problem = Problem {
        size: 4,
        pairs: vec![
            (0, 1, 1.),
            (0, 2, -0.25),
            (0, 3, -0.25),
            (1, 2, -0.25),
            (1, 3, -0.25),
            (2, 3, -1.),
        ],
        ..Problem::default()
    };
    for prior in [
        Prior::EwensPitman {
            theta_ppm: 800_000,
            discount_ppm: 0,
        },
        Prior::EwensPitman {
            theta_ppm: 800_000,
            discount_ppm: 500_000,
        },
        Prior::MicroEp {
            lambda_ppm: 500_000,
            discount_ppm: 500_000,
        },
        Prior::Esc {
            success_ppm: 650_000,
        },
        Prior::Kolchin {
            rate_ppm: 800_000,
            success_ppm: 200_000,
        },
    ] {
        let selection = Selection {
            prior,
            profile: Profile::CustomPartitionModel,
        };
        let exact = infer(
            &problem,
            &Registered::new(selection, 4)?,
            Search::Exact { work: 10_000 },
            || true,
        )?;
        assert_eq!(exact.partitions.len(), 15);
        let rates = Rates::new(prior, 4)?;
        for z in &exact.partitions {
            for i in 0..4 {
                let mut state = State::new(4, 1, &mut Stream(0))?;
                state.labels.clone_from(&z.labels);
                state.sizes.fill(0);
                for &l in &state.labels {
                    *at_mut(&mut state.sizes, l)? += 1;
                }
                state.occupied =
                    state.sizes.iter().filter(|&&s| s > 0).count();
                let mut other = State::new(4, 1, &mut Stream(0))?;
                other.labels.clone_from(&state.labels);
                other.sizes.clone_from(&state.sizes);
                other.occupied = state.occupied;
                let mut bins = grouped::Bins::new(&other)?;
                let aggregate =
                    bins.conditional(&mut other, i, &graph, &rates)?;
                let dist = state.conditional(i, &graph, &rates)?;
                for j in (0..4).filter(|&j| j != i) {
                    let slot = at(&state.labels, j)?;
                    let (p, q) = dist.tails(slot, at(&state.mass, slot)?);
                    let (u, v) =
                        aggregate.tails(slot, bins.weight(&other, slot)?);
                    assert!((u - p).abs() < 1e-14 && (v - q).abs() < 1e-14);
                    let mut together = 0.;
                    let mut apart = 0.;
                    for candidate in &exact.partitions {
                        let labels = &candidate.labels;
                        if restricted(&z.labels, labels, i) {
                            if at(labels, i)? == at(labels, j)? {
                                together += candidate.probability;
                            } else {
                                apart += candidate.probability;
                            }
                        }
                    }
                    assert!((p - together / (together + apart)).abs() < 1e-12);
                    assert!((q - apart / (together + apart)).abs() < 1e-12);
                }
            }
        }
    }
    Ok(())
}
