//! Exact marginal and joint checks against independent finite summation.
use li_core::likelihood::{Channel, Observations};
use li_core::partition::{Prior, Profile, Selection};
use li_core::population::Budget;
use li_inference::population::latent::{Method, experiment};

const B: Budget = Budget {
    chains: 4,
    burn: 64,
    draws: 1024,
    seed: 479,
    work: 100_000_000_000,
    bytes: 536_870_912,
};
const PRIOR: Selection = Selection {
    profile: Profile::CustomPartitionModel,
    prior: Prior::EwensPitman {
        theta_ppm: 1_000_000,
        discount_ppm: 0,
    },
};

#[test]
fn same_target_across_all_kernels() -> Result<(), Box<dyn std::error::Error>> {
    let obs = Observations::new(
        vec![0, 1, 1, 0],
        vec![
            Channel {
                levels: 3,
                redraw_ppm: vec![350_000, 500_000],
                values: vec![Some(0), Some(1), Some(1), Some(2)],
            },
            Channel {
                levels: 2,
                redraw_ppm: vec![450_000, 300_000],
                values: vec![None, Some(0), Some(1), Some(1)],
            },
        ],
    )?;
    let mut exact = std::collections::BTreeMap::new();
    for a in 0..=1 {
        for b in 0..=a + 1 {
            for c in 0..=a.max(b) + 1 {
                let w = vec![0, a, b, c];
                let prior = (0..4)
                    .map(|k| {
                        let s = w.iter().filter(|&&id| id == k).count();
                        (1..s).product::<usize>()
                    })
                    .product::<usize>();
                let mass = prior as f64 * obs.log_likelihood(&w)?.exp();
                exact.insert(w, mass);
            }
        }
    }
    assert_eq!(exact.len(), 15);
    let z = exact.values().sum::<f64>();
    for method in [
        Method::Auxiliary,
        Method::Partial,
        Method::Collapsed,
        Method::UniformSplit,
        Method::GuidedSplit,
    ] {
        let run = experiment(PRIOR, &obs, method, B, || true)?;
        let r = &run.report;
        assert!(r.valid(4, 6, B));
        let mut frequencies = std::collections::BTreeMap::new();
        for (w, log) in r.worlds.iter().zip(&r.log_weights) {
            let ratio = exact.get(w).ok_or("world")? * (3.0_f64.powi(4) * 8.);
            assert!((ratio.ln() - log).abs() < 1e-10);
            *frequencies.entry(w.clone()).or_insert(0usize) += 1;
        }
        let tv = 0.5
            * exact
                .iter()
                .map(|(w, p)| {
                    (p / z
                        - frequencies.get(w).copied().unwrap_or_default()
                            as f64
                            / 4096.)
                        .abs()
                })
                .sum::<f64>();
        assert!(tv < 0.09, "{method:?} TV {tv}");
        let mut iter = r.probabilities.iter();
        for i in 0..4 {
            for j in i + 1..4 {
                let truth = exact
                    .iter()
                    .filter(|(w, _)| w.get(i) == w.get(j))
                    .map(|(_, x)| x)
                    .sum::<f64>()
                    / z;
                assert!((truth - iter.next().ok_or("short")?).abs() < 0.045);
            }
        }
        assert!(
            experiment(
                PRIOR,
                &obs,
                method,
                Budget {
                    work: r.work - 1,
                    ..B
                },
                || true
            )
            .is_err()
        );
        assert!(
            experiment(
                PRIOR,
                &obs,
                method,
                Budget {
                    bytes: r.bytes - 1,
                    ..B
                },
                || true
            )
            .is_err()
        );
        assert!(experiment(PRIOR, &obs, method, B, || false).is_err());
        if matches!(method, Method::UniformSplit | Method::GuidedSplit) {
            assert!(run.accepted_splits > 0 && run.accepted_merges > 0);
        }
    }
    Ok(())
}
