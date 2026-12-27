//! Independent, exhaustive checks of the finite reporting law.
use super::{
    Atom, Channel, Epoch, Feature, Missing, Projection, Regime, Row,
    Trajectory, Version, VersionId,
};
use crate::dependence::{Law, ModelError};

type Check = Result<(), Box<dyn std::error::Error>>;

fn clean(missing: Missing) -> Channel {
    Channel {
        sensitivity: 0.8,
        specificity: 0.9,
        omission: 0.25,
        introduction: 0.2,
        missing,
    }
}

fn degraded(missing: Missing) -> Channel {
    Channel {
        sensitivity: 0.6,
        specificity: 0.6,
        omission: 0.5,
        introduction: 0.5,
        missing,
    }
}

fn experiment(rows: Vec<Row>) -> Projection {
    let first = Missing::Mnar {
        rates: [0.15, 0.55],
    };
    let second = Missing::Mar { rates: [0.1, 0.4] };
    let epoch = Epoch {
        since: 0,
        shock: 0.25,
        clean: vec![clean(first.clone()), clean(second.clone())],
        degraded: vec![degraded(first), degraded(second)],
    };
    let a = Version {
        since: 0,
        values: vec![vec![0], vec![1]],
    };
    let b = Version {
        since: 0,
        values: vec![vec![0, 1], vec![1]],
    };
    Projection {
        version: VersionId::SetTrajectoryV1,
        known_at: 8,
        domains: vec![2, 2],
        classes: vec![0, 1],
        states: vec![
            Trajectory { versions: vec![a] },
            Trajectory { versions: vec![b] },
        ],
        scenarios: vec![Regime {
            weight: 1.,
            prior: vec![0.5, 0.5],
            features: Vec::new(),
            sources: vec![vec![epoch]],
        }],
        rows,
    }
}

fn record() -> Row {
    Row {
        source: 0,
        valid_at: 2,
        observed_at: 4,
        recorded_at: 6,
        context: false,
        reports: vec![None, None],
    }
}

fn mass(law: &Law, i: usize, h: usize) -> Result<f64, ModelError> {
    law.row(0, i)
        .and_then(|row| row.get(h))
        .map(|x| x.exp())
        .ok_or(ModelError::Design)
}

fn binary(code: usize, absence: f64, p: f64, q: f64) -> f64 {
    let checked = match code {
        0 => return absence,
        1 => (1. - p) * (1. - q),
        2 => p * (1. - q),
        3 => (1. - p) * q,
        _ => p * q,
    };
    (1. - absence) * checked
}

#[test]
fn every_report_including_empty_missing_and_contradiction() -> Check {
    let options = [
        None,
        Some(vec![]),
        Some(vec![0]),
        Some(vec![1]),
        Some(vec![0, 1]),
    ];
    for context in [false, true] {
        let mut rows = Vec::new();
        for x in &options {
            for y in &options {
                rows.push(Row {
                    reports: vec![x.clone(), y.clone()],
                    context,
                    ..record()
                });
            }
        }
        let law = experiment(rows).compile()?;
        for h in 0..2 {
            let mut total = 0.;
            for index in 0..25 {
                let observed = mass(&law, index, h)?;
                let a = if h == 0 { 0.15 } else { 0.55 };
                let b = if context { 0.4 } else { 0.1 };
                let conditional = |hit: f64, false_positive: f64| {
                    let other = if h == 0 { false_positive } else { hit };
                    binary(index / 5, a, hit, other) *
                        binary(index % 5, b, false_positive, hit)
                };
                let expected = 0.75 * conditional(0.6, 0.28) +
                    0.25 * conditional(0.3, 0.7);
                assert!((observed - expected).abs() < 1e-12);
                total += observed;
            }
            assert!((total - 1.).abs() < 1e-12);
        }
    }
    Ok(())
}

#[test]
fn event_time_selects_truth_and_observation_time_selects_instrument() -> Check
{
    let row = Row {
        reports: vec![Some(vec![0, 1]), None],
        ..record()
    };
    let mut p = experiment(vec![
        Row {
            observed_at: 3,
            ..row.clone()
        },
        row.clone(),
        Row {
            valid_at: 4,
            ..row.clone()
        },
        Row {
            valid_at: 4,
            source: 1,
            ..row
        },
    ]);
    p.states.first_mut().ok_or("state")?.versions.push(Version {
        since: 4,
        values: vec![vec![0, 1], vec![0]],
    });
    let source = |since, shock| Epoch {
        since,
        shock,
        clean: vec![clean(Missing::Mcar { rate: 0.1 }); 2],
        degraded: vec![degraded(Missing::Mcar { rate: 0.1 }); 2],
    };
    let regime = p.scenarios.first_mut().ok_or("scenario")?;
    regime.sources =
        vec![vec![source(0, 0.), source(4, 1.)], vec![source(0, 0.)]];
    regime.features = vec![Feature {
        at: 4,
        left: Atom { field: 0, value: 1 },
        right: Some(Atom { field: 1, value: 0 }),
        log_weight: 3_f64.ln(),
    }];
    let law = p.compile()?;
    for (i, pair) in [0.6 * 0.28, 0.3 * 0.7, 0.3 * 0.3, 0.6 * 0.6]
        .into_iter()
        .enumerate()
    {
        assert!((mass(&law, i, 0)? - 0.09 * pair).abs() < 1e-12);
    }
    assert!(
        (law.log_prior(0)
            .and_then(|xs| xs.first())
            .ok_or("prior")?
            .exp() -
            0.75)
            .abs() <
            1e-12
    );
    Ok(())
}

#[test]
fn simultaneous_options_are_not_an_average_of_alternatives() -> Check {
    let mut p = experiment(vec![Row {
        reports: vec![Some(vec![0, 1]), None],
        ..record()
    }]);
    let regime = p.scenarios.first_mut().ok_or("scenario")?;
    let epoch = regime
        .sources
        .first_mut()
        .and_then(|s| s.first_mut())
        .ok_or("epoch")?;
    epoch.shock = 0.;
    epoch.clean = vec![clean(Missing::Mcar { rate: 0.1 }); 2];
    let alternative = Trajectory {
        versions: vec![Version {
            since: 0,
            values: vec![vec![1], vec![1]],
        }],
    };
    regime.prior = vec![0.25, 0.5, 0.25];
    p.states.push(alternative);
    p.classes.push(0);
    let law = p.compile()?;
    let mixture = 0.5 * (mass(&law, 0, 0)? + mass(&law, 0, 2)?);
    assert!((mixture - 0.09 * 0.6 * 0.28).abs() < 1e-12);
    assert!(mass(&law, 0, 1)? > mixture);
    Ok(())
}

#[test]
fn closed_wire_and_temporal_refusals() -> Check {
    let p = experiment(vec![record()]);
    let mut input = serde_json::to_value(&p)?;
    assert_eq!(input["version"], "set_trajectory_v1");
    assert_eq!(
        input["scenarios"][0]["sources"][0][0]["clean"][0]["missing"]["kind"],
        "mnar"
    );
    input["rows"][0]["trusted"] = serde_json::json!(true);
    assert!(serde_json::from_value::<Projection>(input).is_err());
    for row in [
        Row {
            valid_at: 5,
            ..record()
        },
        Row {
            observed_at: 7,
            ..record()
        },
        Row {
            recorded_at: 9,
            ..record()
        },
        Row {
            valid_at: -1,
            ..record()
        },
        Row {
            source: 1,
            ..record()
        },
    ] {
        assert!(experiment(vec![row]).compile().is_err());
    }
    for values in [vec![0, 0], vec![0, 2], vec![1, 0]] {
        let row = Row {
            reports: vec![Some(values), None],
            ..record()
        };
        assert!(experiment(vec![row]).compile().is_err());
    }
    assert!(matches!(
        p.compile_checked(|| false),
        Err(ModelError::Cancelled)
    ));
    Ok(())
}

#[test]
fn long_histories_remain_in_log_space_and_can_be_cancelled() -> Check {
    let mut p = experiment(vec![
        Row {
            reports: vec![Some(Vec::new()), None],
            ..record()
        };
        512
    ]);
    p.domains = vec![64, 2];
    let state = p.states.first_mut().ok_or("state")?;
    state.versions = vec![Version {
        since: 0,
        values: vec![(0..64).collect(), vec![1]],
    }];
    let epoch = p
        .scenarios
        .first_mut()
        .and_then(|r| r.sources.first_mut())
        .and_then(|s| s.first_mut())
        .ok_or("epoch")?;
    epoch.shock = 0.;
    let channel = epoch.clean.first_mut().ok_or("channel")?;
    channel.sensitivity = 1. - 1e-10;
    channel.omission = 1e-10;
    let law = p.compile()?;
    let log = *law.row(0, 511).and_then(|x| x.first()).ok_or("emission")?;
    assert!(log.is_finite() && log < -1000.);
    let mut checks = 0;
    assert!(matches!(
        p.compile_checked(|| {
            checks += 1;
            checks < 4
        }),
        Err(ModelError::Cancelled)
    ));
    Ok(())
}
#[test]
fn refuse_duplicate_histories_and_unsupported_designs() -> Check {
    let mut p = experiment(vec![record()]);
    let initial = p.states.first().ok_or("state")?.clone();
    *p.states.last_mut().ok_or("state")? = initial;
    assert!(matches!(p.compile(), Err(ModelError::Design)));
    let mut p = experiment(vec![record()]);
    let regime = p.scenarios.first_mut().ok_or("scenario")?;
    let same = Atom { field: 0, value: 1 };
    regime.features.push(Feature {
        at: 0,
        left: same,
        right: Some(same),
        log_weight: 1.,
    });
    assert!(p.compile().is_err());
    let mut p = experiment(vec![record()]);
    let state = p.states.first_mut().ok_or("state")?;
    state.versions.push(Version {
        since: 9,
        values: vec![vec![0, 1], vec![0]],
    });
    assert!(p.compile().is_err());
    let mut p = experiment(vec![record()]);
    let regime = p.scenarios.first_mut().ok_or("scenario")?;
    regime
        .sources
        .first_mut()
        .and_then(|s| s.first_mut())
        .ok_or("epoch")?
        .since = 5;
    assert!(p.compile().is_err());
    let mut p = experiment(vec![record()]);
    let regime = p.scenarios.first_mut().ok_or("scenario")?;
    regime.features.push(Feature {
        at: 0,
        left: Atom { field: 0, value: 1 },
        right: None,
        log_weight: 2_f64.ln(),
    });
    let law = p.compile()?;
    assert!(
        (law.log_prior(0)
            .and_then(|v| v.last())
            .ok_or("prior")?
            .exp() -
            2. / 3.)
            .abs() <
            1e-12
    );
    Ok(())
}

#[test]
fn preflight_enforces_product_limit() -> Check {
    let mut p = experiment(vec![record(); 4096]);
    p.domains = vec![64, 64];
    p.classes = vec![0; 64];
    p.states = (0..64)
        .map(|h| Trajectory {
            versions: vec![Version {
                since: 0,
                values: vec![vec![h], vec![0]],
            }],
        })
        .collect();
    let regime = p.scenarios.first_mut().ok_or("scenario")?;
    regime.prior = vec![1. / 64.; 64];
    regime.weight = 0.5;
    let other = regime.clone();
    p.scenarios.push(other);
    assert!(matches!(p.compile(), Err(ModelError::Design)));
    Ok(())
}
