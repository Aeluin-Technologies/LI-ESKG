//! Test-only feature interface. Reference annotations stay with the evaluator.
use super::super::*;
#[test]
fn qualification_panel() -> Result<(), Error> {
    let entry = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)?
        .as_nanos();
    let setup = Instant::now();
    let baseline = backdrop()?.model()?;
    let prior = solve(&baseline, 40_000, || true)?;
    let setup_ns = setup.elapsed().as_nanos();
    let warmup = Instant::now();
    let smoke = measure(&prior, 0, "3 1 0.5 0.5 0.5 0.5 0.5 0.5")?;
    assert_eq!(smoke.action, "xxx");
    assert!((smoke.pairs.first().ok_or("pair")? - 0.2).abs() < 1e-12);
    if std::env::var_os("LI_D1_PANEL").is_some() {
        let warmup_ns = warmup.elapsed().as_nanos();
        let stream = Instant::now();
        for (index, line) in std::io::stdin().lines().take(4096).enumerate() {
            let measured = measure(&prior, index + 1, &line?)?;
            let mut fields = vec![format!("LI-D1,{index}")];
            fields.extend(measured.times.iter().map(u128::to_string));
            fields.push(measured.action);
            fields.extend(measured.pairs.iter().map(f64::to_string));
            fields.extend(measured.hits.iter().map(usize::to_string));
            println!("{}", fields.join(","));
        }
        let stream_ns = stream.elapsed().as_nanos();
        eprintln!("LI-PHASE,{entry},{setup_ns},{warmup_ns},{stream_ns}");
    }
    Ok(())
}

use std::time::Instant;

use li_inference::finite::Posterior;

struct Measured {
    times: [u128; 5],
    action: String,
    pairs: Vec<f64>,
    hits: Vec<usize>,
}

fn backdrop() -> Result<Fixture, Error> {
    let mut batch = Fixture::new("defghijk", false)?;
    let left = pin(Kind::Identity, "left")?;
    let right = pin(Kind::Identity, "right")?;
    for item in &mut batch.projection.observations {
        item.gate = Gate::Complete;
        item.noise = false;
        item.aliases = BTreeMap::from([
            (left.clone(), left.clone()),
            (right.clone(), right.clone()),
        ]);
    }
    for i in 0..7 {
        batch.add(
            &format!("edge-{i}"),
            binary([i, i + 1], [1.0; 4])?,
            Some(vec![true, false, false, false]),
        )?;
    }
    Ok(batch)
}

struct PanelTape(Ref, u64);
impl DrawTape for PanelTape {
    fn reference(&self) -> &Ref {
        &self.0
    }

    fn word(&self, key: DrawKey<'_>) -> Result<u64, SolveError> {
        let component = match key.component.key() {
            "a" => 5,
            "d" => 131,
            _ => return Err(SolveError::Invalid),
        };
        let mut x = (self.1 << 16) | (u64::from(key.ordinal) << 8) | component;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
        Ok(x ^ (x >> 31))
    }
}

fn features(line: &str, index: usize) -> Result<(Model, usize), Error> {
    let mut fields = line.split_whitespace();
    let n = fields.next().ok_or("size")?.parse::<usize>()?;
    let noise = match fields.next() {
        Some("0") => false,
        Some("1") => true,
        _ => return Err("noise".into()),
    };
    if !(1..=3).contains(&n) {
        return Err("size".into());
    }
    let mut next = || -> Result<f64, Error> {
        let p = fields.next().ok_or("feature")?.parse::<f64>()?;
        if !(p > 0.0 && p < 1.0) {
            return Err("score".into());
        }
        Ok(p)
    };
    let mut batch = backdrop()?;
    let mut offsets = Vec::new();
    for (key, (t, m)) in &batch.tables {
        let axes = t
            .variables()
            .iter()
            .map(|&v| {
                u32::try_from(n)
                    .ok()
                    .and_then(|k| k.checked_add(v))
                    .ok_or("offset")
            })
            .collect::<Result<Vec<_>, _>>()?;
        offsets.push((
            key.clone(),
            FactorTable::new(
                axes.into_iter().collect(),
                smallvec![2, 2],
                vec![0.0; 4],
                vec![],
            )?,
            m.clone(),
        ));
    }
    for (key, table, mask) in offsets {
        batch.tables.insert(key, (table, mask));
    }
    let mut prefix = Fixture::new("abc".get(..n).ok_or("prefix")?, true)?
        .projection
        .observations;
    for o in &mut prefix {
        o.noise = noise;
    }
    prefix.append(&mut batch.projection.observations);
    batch.projection.observations = prefix;
    next_cut(&mut batch, &format!("row-{index}"))?;
    let width = |i: usize| i + 1 + usize::from(noise);
    if noise {
        for i in 0..n {
            let p = next()?;
            let mut scores = vec![(1.0 - p).ln(); i + 1];
            scores.push(p.ln());
            batch.add(
                &format!("noise-{index}-{i}"),
                FactorTable::new(
                    smallvec![u32::try_from(i)?],
                    smallvec![u16::try_from(width(i))?],
                    scores,
                    vec![],
                )?,
                None,
            )?;
        }
    }
    for i in 0..n {
        for j in i + 1..n {
            let p = next()?;
            let mut scores = Vec::new();
            for a in 0..width(i) {
                for b in 0..width(j) {
                    scores.push(if a == b && a <= i && b <= j {
                        p.ln()
                    } else {
                        (1.0 - p).ln()
                    });
                }
            }
            batch.add(
                &format!("pair-{index}-{i}-{j}"),
                FactorTable::new(
                    smallvec![u32::try_from(i)?, u32::try_from(j)?],
                    smallvec![
                        u16::try_from(width(i))?,
                        u16::try_from(width(j))?
                    ],
                    scores,
                    vec![],
                )?,
                None,
            )?;
        }
    }
    if fields.next().is_some() {
        return Err("trailing".into());
    }
    Ok((batch.model()?, n))
}

fn measure(
    prior: &Posterior<'_>,
    index: usize,
    line: &str,
) -> Result<Measured, Error> {
    let start = Instant::now();
    let (model, n) = features(line, index)?;
    let admission = start.elapsed().as_nanos();
    let cold = || {
        let t = Instant::now();
        let posterior = solve(&model, 40_000, || true);
        (posterior, t.elapsed().as_nanos())
    };
    let warm = || {
        let t = Instant::now();
        let posterior = prior.refresh(&model, 40_000, |_| true, |_, _| true);
        (posterior, t.elapsed().as_nanos())
    };
    let ((a, tc), (b, tw)) = if index.is_multiple_of(2) {
        (cold(), warm())
    } else {
        let first = warm();
        (cold(), first)
    };
    let (a, b) = (a?, b?);
    let tape = PanelTape(
        pin(Kind::Payload, "panel-splitmix-v1")?,
        u64::try_from(index)?,
    );
    let started = Instant::now();
    let sampled = b.draws(32, 100_000, &tape, || true)?;
    let draws = started.elapsed().as_nanos();
    let started = Instant::now();
    assert_eq!(a.components(), b.components());
    assert_eq!(
        sampled.samples(),
        a.draws(32, 100_000, &tape, || true)?.samples()
    );
    let action = |result: &Posterior<'_>| -> Result<String, Error> {
        let Some(plan) = result.action() else {
            return Ok("x".repeat(n));
        };
        let mut result = String::new();
        for domain in model.domains().iter().take(n) {
            if plan.noise.contains(&&domain.variable) {
                result.push('N');
            } else {
                let (&ordinal, _) = plan
                    .births
                    .iter()
                    .find(|(_, group)| group.contains(&&domain.variable))
                    .ok_or("missing")?;
                result.push(
                    char::from_digit(u32::from(ordinal), 10)
                        .ok_or("bad birth")?,
                );
            }
        }
        Ok(result)
    };
    let selected = action(&b)?;
    assert_eq!(selected, action(&a)?);
    let mut pairs = Vec::new();
    let mut hits = Vec::new();
    for i in 0..n {
        for j in i + 1..n {
            let left = &model.domains().get(i).ok_or("first")?.variable;
            let right = &model.domains().get(j).ok_or("second")?.variable;
            pairs.push(b.co_reference(left, right)?);
            let mut count = 0;
            for draw in sampled.samples() {
                let x = draw.assignments.get(i).ok_or("missing")?.1;
                let y = draw.assignments.get(j).ok_or("missing")?.1;
                count += usize::from(x == y && matches!(x, Value::Birth(_)));
            }
            hits.push(count);
        }
    }
    Ok(Measured {
        times: [admission, tc, tw, draws, started.elapsed().as_nanos()],
        action: selected,
        pairs,
        hits,
    })
}
