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
fn updating_the_mixture_preserves_the_compiled_observations()
-> Result<(), ModelError> {
    let events = &[true, false, false];
    let law = Law::new(
        vec![0, 1],
        vec![example(0.25, 0.2, events), example(0.75, 0.8, events)],
    )?;
    for invalid in [&[1.][..], &[0., 1.], &[0.2, 0.7], &[f64::NAN, 1.]] {
        assert!(law.clone().with_scenario_weights(invalid).is_err());
    }
    let updated = law.with_scenario_weights(&[0.6, 0.4])?;
    let reference = Law::new(
        vec![0, 1],
        vec![example(0.6, 0.2, events), example(0.4, 0.8, events)],
    )?;
    for z in [[0, 0, 0], [0, 0, 1], [0, 1, 2]] {
        assert_eq!(updated.integrated(&z)?, reference.integrated(&z)?);
    }
    Ok(())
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

#[test]
fn typed_fit_refuses_document_transfer_and_interruption()
-> Result<(), ModelError> {
    let mut projection: li_core::dependence::Projection = wire::decode(
        r#"{
        "classes":[0,1],
        "states":[{"versions":[{"since":0,"fields":[{"Category":0}]}]},
                  {"versions":[{"since":0,"fields":[{"Category":1}]}]}],
        "scenarios":[{"weight":1.0,"prior":[0.25,0.75],"channel_scenario":{
            "documents":[0.0],"sources":[{"bad":0.0,"stale":0.0,"error":[0.2],"absence":[0.1]}]}}],
        "observations":{"schema":[{"kind":{"Category":{"mass":[0.5,0.5]}},
            "mask":{"Mcar":{"absent":0.1}}}],
            "rows":[{"document":0,"source":0,"time":1,"fields":[{"Category":0}]}]}
    }"#,
    )?;
    let single = projection.compile()?;
    assert!((single.integrated(&[0])?.exp() - 0.27).abs() < 1e-12);
    let mut calls = 0;
    assert!(
        projection
            .compile_checked(|| {
                calls += 1;
                calls < 3
            })
            .is_err()
    );
    let mut second = projection.scenarios[0].clone();
    second.weight = 0.5;
    second.channel_scenario.documents = vec![0.9];
    projection.scenarios[0].weight = 0.5;
    projection.scenarios.push(second);
    let design = Training {
        groups: vec![0],
        responses: None,
        features: Vec::new(),
        betas: vec![vec![], vec![]],
        penalty: 0.,
    };
    assert!(projection.compile().is_ok());
    assert!(projection.fit_checked(&design, || true).is_err());
    projection.scenarios[1].channel_scenario.documents = vec![0.0];
    assert!(
        (projection.fit_checked(&design, || true)?.weights[0] - 0.5).abs() <
            1e-12
    );
    Ok(())
}

#[test]
fn centering_preserves_differences_under_large_offsets()
-> Result<(), ModelError> {
    let mut scenario = Scenario {
        weight: 1.,
        prior: vec![0.3, 0.7],
        log_mass: vec![vec![0., -1.], vec![-2., 0.]],
    };
    let original = Law::new(vec![0, 1], vec![scenario.clone()])?;
    for row in &mut scenario.log_mass {
        for x in row {
            *x -= 900_000_000.;
        }
    }
    let shifted = Law::new(vec![0, 1], vec![scenario])?;
    for labels in [[0, 0], [1, 0]] {
        assert_eq!(
            original.centered_integrated(&labels)?,
            shifted.centered_integrated(&labels)?
        );
    }
    assert_eq!(shifted.total_offset(), -1_800_000_000.);
    Ok(())
}

#[test]
fn bounded_shapes_and_numeric_refusals() -> Result<(), ModelError> {
    let good = example(1., 0.5, &[true]);
    let mut bad = good.clone();
    bad.log_mass = vec![vec![0., 0.]; 4097];
    assert!(Law::new(vec![0, 1], vec![bad]).is_err());
    assert!(Law::new(vec![0; 65], vec![good.clone()]).is_err());
    let mut bad = good.clone();
    bad.weight = 0.2;
    assert!(Law::new(vec![0, 1], vec![bad; 5]).is_err());
    let law = Law::new(vec![0, 1], vec![good])?;
    let mut training = Training {
        groups: vec![0],
        responses: Some(vec![vec![0., 0.]]),
        features: vec![vec![0, 1]],
        betas: vec![vec![0.]],
        penalty: 0.,
    };
    assert!(law.fit(&training).is_err());
    training.responses = None;
    training.betas = vec![vec![1024.]];
    assert!(law.fit(&training).is_err());
    let oversized = " ".repeat(wire::MAX_INPUT + 1);
    assert!(wire::decode::<usize>(&oversized).is_err());
    Ok(())
}

#[test]
fn stricter_wire_limit_preserves_exact_boundary() -> Result<(), ModelError> {
    let payload = vec!["λ", "x"];
    let result = wire::encode(&payload)?;
    assert_eq!(wire::encode_bounded(&payload, result.len())?, result);
    assert_eq!(
        wire::encode_bounded(&payload, result.len() - 1),
        Err(ModelError::Wire)
    );
    Ok(())
}
