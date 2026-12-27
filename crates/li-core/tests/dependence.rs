//! Independent tests of finite mixtures and the bounded research adapter.
use li_core::dependence::{Law, ModelError, Scenario, Training, wire};
use serde::Deserialize;

fn example(weight: f64, p: f64, events: &[bool]) -> Scenario {
    Scenario {
        weight,
        prior: vec![p, 1. - p],
        log_mass: events
            .iter()
            .map(|&x| {
                if x {
                    vec![0.9f64.ln(), 0.1f64.ln()]
                } else {
                    vec![0.1f64.ln(), 0.9f64.ln()]
                }
            })
            .collect(),
    }
}

#[test]
fn one_scenario_per_population_one_path_per_entity() -> Result<(), ModelError>
{
    let mut total = 0.;
    for code in 0..8 {
        let observations = [code & 1 != 0, code & 2 != 0, code & 4 != 0];
        let law = Law::new(
            vec![0, 1],
            vec![
                example(0.25, 0.2, &observations),
                example(0.75, 0.8, &observations),
            ],
        )?;
        let p = law.integrated(&[4, 4, 91])?.exp();
        total += p;
        if code == 7 {
            let group_low = 0.2 * 0.81 + 0.8 * 0.01;
            let group_high = 0.8 * 0.81 + 0.2 * 0.01;
            let expected = 0.25 * group_low * 0.26 + 0.75 * group_high * 0.74;
            assert!((p - expected).abs() < 1e-12);
            assert!(
                (p - (0.25 * group_low + 0.75 * group_high) *
                    (0.25 * 0.26 + 0.75 * 0.74))
                    .abs() >
                    0.01
            );
            assert!((law.block(1, &[1, 0])?.exp() - group_high).abs() < 1e-12);
            assert_eq!(law.block(1, &[])?, 0.);
            assert!(law.block(2, &[]).is_err());
            assert!(law.block(0, &[1, 1]).is_err());
            assert!(law.block(0, &[3]).is_err());
            assert!(law.world(0, &[0, 0]).is_err());
        }
    }
    assert!((total - 1.).abs() < 1e-12);
    Ok(())
}

#[test]
fn latent_interaction_learns_from_independent_response()
-> Result<(), ModelError> {
    let scenario = Scenario {
        weight: 0.5,
        prior: vec![0.25; 4],
        log_mass: vec![vec![0.; 4]; 2],
    };
    let law = Law::new(vec![0, 0, 1, 1], vec![scenario.clone(), scenario])?;
    let mut design = Training {
        groups: vec![0, 1],
        responses: Some(vec![vec![0., 0., 0., 1.]; 2]),
        features: vec![vec![0, 0, 0, 1]],
        betas: vec![vec![0.], vec![3f64.ln()]],
        penalty: 0.,
    };
    let fit = law.fit(&design)?;
    assert!((fit.weights[1] - 0.8).abs() < 1e-12);
    let p = &fit.priors[1];
    assert!((p[0] * p[3] / (p[1] * p[2]) - 3.).abs() < 1e-12);
    assert!((fit.mean_beta[0] - 0.8 * 3f64.ln()).abs() < 1e-12);
    design.responses = None;
    assert!((law.fit(&design)?.weights[1] - 0.5).abs() < 1e-12);
    design.penalty = 2.;
    assert!(law.fit(&design)?.weights[1] < 0.5);
    assert!(law.fit_checked(&design, || false).is_err());
    design.features.push(vec![1, 1, 1, 0]);
    for beta in &mut design.betas {
        beta.push(1.);
    }
    assert!(law.fit(&design).is_err());
    design.features.pop();
    for beta in &mut design.betas {
        beta.pop();
    }
    design.groups = vec![0, usize::MAX];
    assert!(law.fit(&design).is_err());
    Ok(())
}

#[test]
fn reject_invalid_models_and_lost_mass() -> Result<(), ModelError> {
    let mut valid = example(1., 0.4, &[true, false]);
    assert!(Law::new(vec![0, 2], vec![valid.clone()]).is_err());
    valid.log_mass[0][0] = f64::NAN;
    assert!(Law::new(vec![0, 1], vec![valid.clone()]).is_err());
    valid.log_mass = vec![vec![-5000., -1000.], vec![-1000., -5000.]];
    let law = Law::new(vec![0, 0], vec![valid])?;
    assert!((law.integrated(&[0, 0])? + 6000.).abs() < 1e-10);
    let training = Training {
        groups: vec![0, 1],
        responses: None,
        features: vec![vec![0, 1]],
        betas: vec![vec![-2000.]],
        penalty: 1.,
    };
    assert!(law.fit(&training).is_err());
    Ok(())
}

#[derive(Deserialize)]
struct Unchecked {
    x: usize,
}

#[test]
fn preflight_uses_decoded_keys_and_refuses_deep_inputs()
-> Result<(), ModelError> {
    assert_eq!(wire::decode::<Unchecked>(r#"{"x":42}"#)?.x, 42);
    assert!(
        wire::decode::<Unchecked>(r#"{"x":0,"nested":{"a":1,"\u0061":0}}"#)
            .is_err()
    );
    let deeply_nested = format!("{}0{}", "[".repeat(33), "]".repeat(33));
    assert!(wire::decode::<serde_json::Value>(&deeply_nested).is_err());
    assert!(wire::decode::<usize>("1 2").is_err());
    assert!(wire::decode::<f64>("1e-9999").is_err());
    assert_eq!(wire::encode(&vec![1, 2])?, "[1,2]");
    Ok(())
}
