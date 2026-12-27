//! Independent finite checks for prior changes, projectivity and evidence
//! reuse.
use li_core::partition::{Evolution, Prior, Profile, Selection};
use li_inference::ordered::Law;
use li_inference::partitions::{Problem, Search, Status};
use li_inference::registry::{PartitionPrior, Registered, infer};

type Test = Result<(), Box<dyn std::error::Error>>;
const DP: Prior = Prior::EwensPitman {
    theta_ppm: 1_000_000,
    discount_ppm: 0,
};
const ME: Prior = Prior::MicroEp {
    lambda_ppm: 1_000_000,
    discount_ppm: 0,
};
const ESC: Prior = Prior::Esc {
    success_ppm: 500_000,
};
const KP: Prior = Prior::Kolchin {
    rate_ppm: 1_000_000,
    success_ppm: 500_000,
};

fn select(prior: Prior) -> Selection {
    Selection {
        profile: if prior == DP {
            Profile::GeneralClustering
        } else {
            Profile::default()
        },
        prior,
    }
}

#[test]
fn matched_pairs_and_append_contracts() -> Test {
    for (prior, expected) in [(DP, 0.5), (ME, 1. / 3.), (ESC, 0.5), (KP, 0.5)]
    {
        let selection = select(prior);
        let law = Registered::new(selection, 2)?;
        let two = infer(
            &Problem {
                size: 2,
                ..Problem::default()
            },
            &law,
            Search::Exact { work: 500 },
            || true,
        )?;
        assert_eq!(two.status, Status::Exact);
        let p = two.marginals.first().ok_or("pair")?.2;
        assert!((p - expected).abs() < 1e-12);
        let three = infer(
            &Problem {
                size: 3,
                ..Problem::default()
            },
            &Registered::new(selection, 3)?,
            Search::Exact { work: 1000 },
            || true,
        )?;
        let q = three.marginals.first().ok_or("pair")?.2;
        if prior == DP {
            assert_eq!(
                law.properties().evolution,
                Evolution::ProjectiveAppend
            );
            assert!((p - q).abs() < 1e-12);
        } else {
            assert_eq!(
                law.properties().evolution,
                Evolution::NonProjectiveRosterUpdate
            );
            assert!((p - q).abs() > 1e-3);
        }
        if prior == ME {
            assert!((q - 0.25).abs() < 1e-12);
        }
        let evidence = Problem {
            size: 2,
            pairs: vec![(0, 1, 4.0_f64.ln())],
            ..Problem::default()
        };
        let r = infer(&evidence, &law, Search::Exact { work: 100 }, || true)?;
        assert!(
            (r.marginals.first().ok_or("pair")?.2 - 4. * p / (1. + 3. * p))
                .abs() <
                1e-12
        );
    }
    Ok(())
}

#[test]
fn conditional_ordered_law_remains_exactly_the_historical_law() -> Test {
    let old = Law::new(vec![vec![], vec![2.], vec![3., 4.]])?;
    let prior: &dyn PartitionPrior = &old;
    assert_eq!(prior.properties().evolution, Evolution::OrderSensitive);
    let r = infer(
        &Problem {
            size: 3,
            ..Problem::default()
        },
        prior,
        Search::Exact { work: 500 },
        || true,
    )?;
    for world in r.partitions {
        assert!(
            (world.probability - old.log_mass(&world.labels)?.exp()).abs() <
                1e-13
        );
    }
    Ok(())
}

#[test]
fn three_record_weights_and_actions_are_independent() -> Test {
    use li_inference::partitions::review::{Loss, review};
    for (prior, ratio) in [(DP, 2.), (ME, 2. / 9.), (ESC, 1.), (KP, 6. / 9.)] {
        let law = Registered::new(select(prior), 3)?;
        let mass = |l: &[usize]| law.log_weight(l);
        assert!(
            ((mass(&[0, 0, 0])? - mass(&[0, 1, 2])?).exp() - ratio).abs() <
                1e-12
        );
        assert!((mass(&[0, 0, 1])? - mass(&[0, 1, 1])?).abs() < 1e-12);
        assert!(mass(&[0, 2, 1]).is_err());
    }
    let law = Registered::new(select(DP), 2)?;
    let r = infer(
        &Problem {
            size: 2,
            pairs: vec![(0, 1, 2.0_f64.ln())],
            ..Problem::default()
        },
        &law,
        Search::Exact { work: 100 },
        || true,
    )?;
    assert_eq!(review(&r, Loss::Binder, 1., &[])?.forced, [(0, 1)]);
    assert!(
        review(&r, Loss::AsymmetricBinder { merge_cost: 4 }, 1., &[])?
            .forced
            .is_empty()
    );
    assert!(
        review(&r, Loss::AsymmetricBinder { merge_cost: 0 }, 1., &[]).is_err()
    );
    Ok(())
}

#[test]
fn invalid_selections_never_fall_back_or_mix_priors() -> Test {
    assert!(
        Registered::new(
            Selection {
                profile: Profile::default(),
                prior: DP
            },
            3
        )
        .is_err()
    );
    for prior in [
        Prior::Esc { success_ppm: 0 },
        Prior::MicroEp {
            lambda_ppm: 1,
            discount_ppm: 1_000_000,
        },
        Prior::Ordered,
    ] {
        assert!(Registered::new(select(prior), 3).is_err());
    }
    let search = Search::Exact { work: 200 };
    let law = Registered::new(select(ME), 3)?;
    assert!(
        infer(
            &Problem {
                size: 2,
                ..Problem::default()
            },
            &law,
            search,
            || true
        )
        .is_err()
    );
    assert!(
        infer(
            &Problem {
                size: 3,
                log_block_weight: 1.,
                ..Problem::default()
            },
            &law,
            search,
            || true
        )
        .is_err()
    );
    let seq = Law::new(vec![vec![], vec![2.]])?;
    assert!(
        infer(
            &Problem {
                size: 2,
                pairs: vec![(0, 1, 2.)],
                ..Problem::default()
            },
            &seq,
            search,
            || true
        )
        .is_err()
    );
    Ok(())
}

#[test]
fn reuse_requires_an_unchanged_projective_law_and_frozen_prefix() -> Test {
    for prior in [DP, ME, ESC, KP] {
        let old = Registered::new(select(prior), 2)?;
        let new = Registered::new(select(prior), 3)?;
        let extended = new.append_log_ratio(&old, &[0, 0, 1])?;
        assert_eq!(extended.is_some(), prior == DP);
        if let Some(delta) = extended {
            assert!(
                (old.log_weight(&[0, 0])? + delta -
                    new.log_weight(&[0, 0, 1])?)
                .abs() <
                    1e-12
            );
        }
        let changed = Registered::new(
            Selection {
                profile: Profile::GeneralClustering,
                prior: Prior::EwensPitman {
                    theta_ppm: 2_000_000,
                    discount_ppm: 0,
                },
            },
            3,
        )?;
        assert_eq!(changed.append_log_ratio(&old, &[0, 0, 1])?, None);
    }
    let old = Law::new(vec![vec![], vec![2.]])?;
    assert!(
        Law::new(vec![vec![], vec![2.], vec![3., 4.]])?.preserves_prefix(&old)
    );
    assert!(
        !Law::new(vec![vec![], vec![3.], vec![3., 4.]])?
            .preserves_prefix(&old)
    );
    Ok(())
}

#[test]
fn plans_preserve_equality_under_relabeling_and_bound_beam_error() -> Test {
    for prior in [DP, ME, ESC, KP] {
        let law = Registered::new(select(prior), 5)?;
        let problem = Problem {
            size: 5,
            pairs: vec![(0, 1, 1.), (1, 2, -0.5), (1, 4, 0.2)],
            cannot_link: vec![(0, 2)],
            ..Problem::default()
        };
        let full =
            infer(&problem, &law, Search::Exact { work: 10_000 }, || true)?;
        let reversed = Problem {
            size: 5,
            pairs: vec![(4, 3, 1.), (3, 2, -0.5), (3, 0, 0.2)],
            cannot_link: vec![(4, 2)],
            ..Problem::default()
        };
        let reordered =
            infer(&reversed, &law, Search::Exact { work: 10_000 }, || true)?;
        for &(i, j, p) in &full.marginals {
            let (_, _, q) = reordered
                .marginals
                .iter()
                .find(|&&(u, v, _)| (u, v) == (4 - j, 4 - i))
                .ok_or("missing pair")?;
            assert!((p - q).abs() < 1e-12);
        }
        let approximate = infer(
            &problem,
            &law,
            Search::Beam {
                width: 3,
                work: 10_000,
                tolerance: 1e-6,
            },
            || true,
        )?;
        let retained = full
            .partitions
            .iter()
            .filter(|w| {
                approximate.partitions.iter().any(|a| a.labels == w.labels)
            })
            .map(|w| w.probability)
            .sum::<f64>();
        assert!(1. - retained <= approximate.omitted_mass_bound + 1e-12);
        assert!(
            infer(&problem, &law, Search::Exact { work: 10_000 }, || false)
                .is_err()
        );
    }
    Ok(())
}
