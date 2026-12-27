//! Independent finite-alphabet checks of the typed channel compiler.
use li_core::channels::{Observations, Scenario, Trajectory};
use serde_json::{Value, json};

type Check = Result<(), Box<dyn std::error::Error>>;

fn source(n: usize, bad: f64, noise: f64) -> Value {
    json!({"bad":bad,"stale":0.0,"error":vec![noise;n],"absence":vec![0.1;n]})
}

fn measure(
    schema: Vec<Value>,
    truth: Vec<Value>,
    reports: Vec<Vec<Value>>,
    s: Value,
) -> Result<Vec<f64>, Box<dyn std::error::Error>> {
    let states: Vec<Trajectory> = serde_json::from_value(
        json!([{"versions":[{"since":0,"fields":truth}]}]),
    )?;
    let rows: Vec<_> = reports
        .into_iter()
        .map(
            |fields| json!({"source":0,"time":0,"document":0,"fields":fields}),
        )
        .collect();
    let data: Observations =
        serde_json::from_value(json!({"schema":schema,"rows":rows}))?;
    let params: Scenario =
        serde_json::from_value(json!({"sources":[s],"documents":[0.0]}))?;
    assert!(data.compile_checked(&states, &params, || false).is_err());
    Ok(data
        .compile(&states, &params)?
        .into_iter()
        .flatten()
        .collect())
}

fn field(kind: Value) -> Value {
    json!({"kind":kind,"mask":{"Mcar":{"absent":0.2}}})
}

#[test]
fn dependent_masks_under_distinct_sources_and_shared_document() -> Check {
    let cat = json!({"Category":{"mass":[0.8,0.2]}});
    let schema = json!([
        {"kind":cat,"mask":{"Mnar":{"equals":{"Category":1},"absent":0.85}}},
        {"kind":cat,"mask":{"Mar":{"driver":0,"equals":{"Category":0},"absent":0.4}}}
    ]);
    let states: Vec<Trajectory> =
        serde_json::from_value(json!([{"versions":[
            {"since":0,"fields":[{"Category":0},{"Category":0}]},
            {"since":2,"fields":[{"Category":1},{"Category":0}]}
        ]}]))?;
    let mut second = source(2, 0.6, 0.3);
    second["stale"] = json!(0.7);
    let params: Scenario = serde_json::from_value(
        json!({"sources":[source(2,0.2,0.05),second],"documents":[0.3]}),
    )?;
    let alphabet = [Value::Null, json!({"Category":0}), json!({"Category":1})];
    let mut rows = Vec::new();
    for s in 0..2 {
        for x in &alphabet {
            for y in &alphabet {
                rows.push(
                    json!({"fields":[x,y],"source":s,"document":0,"time":2}),
                );
            }
        }
    }
    let mut data: Observations =
        serde_json::from_value(json!({"schema":schema,"rows":rows}))?;
    let logs = data.compile(&states, &params)?;
    let mut totals = Vec::new();
    for part in logs.as_chunks::<9>().0 {
        let terms: Vec<_> = part.iter().flatten().map(|x| x.exp()).collect();
        assert!((terms.iter().sum::<f64>() - 1.).abs() < 1e-12);
        assert!((terms.iter().take(3).sum::<f64>() - 0.85).abs() < 1e-12);
        totals.push(terms.iter().skip(3).take(3).sum::<f64>());
    }
    assert!(totals.last() > totals.first());
    data.rows.first_mut().ok_or("missing")?.time = -1;
    assert!(data.compile(&states, &params).is_err());
    Ok(())
}

#[test]
fn identical_margins_do_not_imply_identical_joint_errors() -> Check {
    let schema = field(json!({"Category":{"mass":[0.5,0.5]}}));
    let zero = json!({"Category":0});
    let one = json!({"Category":1});
    for (bad, e) in [(0.0, 0.1925), (0.3, 0.05)] {
        let p = measure(
            vec![schema.clone(); 2],
            vec![zero.clone(); 2],
            vec![vec![one.clone(), Value::Null], vec![one.clone(); 2]],
            source(2, bad, e),
        )?;
        let expected =
            (1.0 - bad) * (0.4 * e).powi(2) + bad * (0.2 * (1.0 + e)).powi(2);
        assert!(
            (p.first().ok_or("missing")?.exp() - 0.2 * 0.4 * 0.1925).abs() <
                1e-12
        );
        assert!((p.last().ok_or("missing")?.exp() - expected).abs() < 1e-12);
    }
    Ok(())
}

#[test]
fn string_collisions_and_background() -> Check {
    let kind = field(json!({"Text":{"aliases":[["aa","a"]]}}));
    let input = json!({"Text":"aa"});
    let reports = ["a".to_owned(), String::new(), "𐅂".repeat(256)]
        .into_iter()
        .map(|t| vec![json!({"Text":t})])
        .collect();
    let log = measure(
        vec![kind.clone()],
        vec![input],
        reports,
        source(1, 0., 0.25),
    )?;
    let expected = 0.8 * 0.25 / 5. * (1. + 1. + 0.5 + 0.25 / 1112064.);
    assert!((log.first().ok_or("missing")?.exp() - expected).abs() < 1e-12);
    assert!((log.get(1).ok_or("missing")?.exp() - 0.04).abs() < 1e-12);
    assert!(
        (log.last().ok_or("missing")? -
            (0.04_f64.ln() - 256. * (2. * 1112064_f64).ln()))
        .abs() <
            1e-10
    );
    let empty = json!({"Text":""});
    let p = measure(
        vec![kind],
        vec![empty.clone()],
        vec![vec![empty]],
        source(1, 0., 0.25),
    )?;
    assert!((p.first().ok_or("empty")?.exp() - 0.78).abs() < 1e-12);
    Ok(())
}

#[test]
fn finite_channels_with_censoring_and_prototypes() -> Check {
    let cases = [
        (
            json!({"Numeric":{"origin":-3,"width":2,"bins":3,"decay":0.75}}),
            json!({"Numeric":0}),
            vec![
                json!({"Numeric":-3}),
                json!({"Numeric":-1}),
                json!({"Numeric":1}),
            ],
        ),
        (
            json!({"Time":{"origin":0,"width":1,"bins":1,"decay":0.5,"offset":15}}),
            json!({"Time":2}),
            vec![json!({"Time":0})],
        ),
        (
            json!({"Geographic":{"width":2,"height":2,"decay":0.3}}),
            json!({"Geographic":[0,1]}),
            vec![
                json!({"Geographic":[0,0]}),
                json!({"Geographic":[0,1]}),
                json!({"Geographic":[1,0]}),
                json!({"Geographic":[1,1]}),
            ],
        ),
        (
            json!({"Set":{"size":2}}),
            json!({"Set":[1]}),
            vec![
                json!({"Set":[]}),
                json!({"Set":[0]}),
                json!({"Set":[1]}),
                json!({"Set":[0,1]}),
            ],
        ),
        (
            json!({"Relation":{"mass":[0.1,0.9]}}),
            json!({"Relation":1}),
            vec![json!({"Relation":0}), json!({"Relation":1})],
        ),
        (
            json!({"Multimodal":{"matrix":[[0.2,0.8],[0.9,0.1]]}}),
            json!({"Multimodal":0}),
            vec![json!({"Multimodal":0}), json!({"Multimodal":1})],
        ),
    ];
    for (kind, truth, mut alphabet) in cases {
        alphabet.push(Value::Null);
        let scores = measure(
            vec![field(kind)],
            vec![truth],
            alphabet.into_iter().map(|x| vec![x]).collect(),
            source(1, 0.42, 0.12),
        )?;
        assert!(
            (scores.iter().map(|v| v.exp()).sum::<f64>() - 1.).abs() < 1e-12
        );
    }
    Ok(())
}

#[test]
fn reject_malformed_design_even_for_missing_fields() {
    for kind in [
        json!({"Text":{"aliases":[["a","b"],["a","c"]]}}),
        json!({"Category":{"mass":[0.9,0.3]}}),
        json!({"Set":{"size":80}}),
    ] {
        assert!(
            measure(
                vec![field(kind)],
                vec![json!({"Category":0})],
                vec![vec![Value::Null]],
                source(1, 0., 0.1)
            )
            .is_err()
        );
    }
    let cyclic = json!({"kind":{"Category":{"mass":[0.5,0.5]}},"mask":{"Mar":{"driver":0,"equals":{"Category":1},"absent":0.3}}});
    assert!(
        measure(
            vec![cyclic],
            vec![json!({"Category":0})],
            vec![vec![Value::Null]],
            source(1, 0., 0.1)
        )
        .is_err()
    );
}
