//! Direct totals and rare tails against independent slot reductions.
use super::*;

#[test]
fn log_forest_matches_scans_and_resets() -> Fallible<()> {
    for n in 2..=19 {
        let mut forest = Tree::new(n, 3);
        let mut leaves = vec![[ZERO; 3]; n];
        for step in 0..n * 3 {
            let slot = step % n;
            let row = at_mut(&mut leaves, slot)?;
            *row = if step >= 2 * n {
                [ZERO; 3]
            } else {
                [-(step as f64), -4000. - slot as f64, (step % 3) as f64]
            };
            forest.set(slot, row)?;
            for h in 0..3 {
                for (i, leaf) in leaves.iter().enumerate() {
                    let direct = leaves
                        .iter()
                        .enumerate()
                        .filter(|(k, _)| *k != i)
                        .map(|(_, x)| at(x, h))
                        .collect::<Fallible<Vec<_>>>()?;
                    let expected = direct.iter().copied().fold(ZERO, plus);
                    let (yes, no) = forest.tails(i, h)?;
                    assert_eq!(yes, at(leaf, h)?);
                    assert!(no == expected || (no - expected).abs() < 1e-10);
                }
            }
        }
    }
    Ok(())
}

#[test]
fn all_destination_tails_include_the_birth() -> Fallible<()> {
    use li_core::dependence::Scenario;
    use li_core::partition::Prior;
    let law = Law::new(
        vec![0, 1],
        vec![Scenario {
            weight: 1.,
            prior: vec![0.3, 0.7],
            log_mass: vec![
                vec![-1., -5.],
                vec![-4., -1.],
                vec![-1., -3.],
                vec![-2., -2.],
            ],
        }],
    )
    .map_err(|_| Invalid)?;
    let rates = Rates::new(
        Prior::MicroEp {
            lambda_ppm: 1_000_000,
            discount_ppm: 200_000,
        },
        4,
    )?;
    let mut rng = Stream(55);
    let mut state = Index::new(&law, 1, &mut rng)?;
    state.labels = vec![0, 0, 1, 2];
    state.rebuild(&law, &rates, 0)?;
    for (i, old) in [(0, 0), (2, 1), (3, 2)] {
        state.change(&law, &rates, i, old, false)?;
        let birth = state.prepare(&law, &rates, i)?;
        for j in (0..4).filter(|&j| j != i) {
            let slot = at(&state.labels, j)?;
            let (yes, no) = state.probability(slot, birth)?;
            let mut sum = (0., 0.);
            let mut destinations = state
                .sizes
                .iter()
                .enumerate()
                .filter(|(_, s)| **s > 0)
                .map(|(k, _)| k)
                .collect::<Vec<_>>();
            destinations.push(*state.free.last().ok_or(Invalid)?);
            for k in destinations {
                let mut x = state.labels.clone();
                *at_mut(&mut x, i)? = k;
                let weight = super::super::score(&law, &x, &rates)?.exp();
                if k == slot {
                    sum.0 += weight
                } else {
                    sum.1 += weight
                }
            }
            assert!((yes - sum.0 / (sum.0 + sum.1)).abs() < 1e-10);
            assert!((no - sum.1 / (sum.0 + sum.1)).abs() < 1e-10);
        }
        let dest = if at(&state.sizes, old)? == 0 {
            state.free.pop().ok_or(Invalid)?
        } else {
            old
        };
        state.change(&law, &rates, i, dest, true)?;
    }
    Ok(())
}

#[test]
fn removal_recovers_the_small_log_evidence_in_both_tails() -> Fallible<()> {
    use li_core::dependence::Scenario;
    use li_core::partition::Prior;
    let law = Law::new(
        vec![0, 1],
        vec![Scenario {
            weight: 1.,
            prior: vec![0.4, 0.6],
            log_mass: vec![vec![-9e8, 0.], vec![-0.13, 0.], vec![0., -0.2]],
        }],
    )
    .map_err(|_| Invalid)?;
    let rates = Rates::new(
        Prior::MicroEp {
            lambda_ppm: 1_000_000,
            discount_ppm: 0,
        },
        3,
    )?;
    let mut state = Index::new(&law, 1, &mut Stream(32))?;
    state.labels = vec![0, 0, 1];
    state.rebuild(&law, &rates, 0)?;
    for _ in 0..100 {
        state.change(&law, &rates, 0, 0, false)?;
        let birth = state.prepare(&law, &rates, 0)?;
        let (p, q) = state.probability(0, birth)?;
        let z = 0.4 * (-0.13_f64).exp() + 0.6;
        let numer = 0.6 / z;
        let other =
            3. * 0.6 + 0.6 * (-0.2_f64).exp() / (0.4 + 0.6 * (-0.2_f64).exp());
        assert!((p - numer / (numer + other)).abs() < 1e-10);
        assert!((q - other / (numer + other)).abs() < 1e-10);
        state.change(&law, &rates, 0, 0, true)?;
    }
    Ok(())
}
