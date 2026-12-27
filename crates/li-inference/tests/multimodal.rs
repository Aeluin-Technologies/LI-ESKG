//! Joint score, origin and symmetry regressions.
use li_factors::multimodal::JointLaw;
const SAME: [u32; 8] = [5, 10, 5, 50, 10, 100, 20, 800];
const OTHER: [u32; 8] = [450, 100, 150, 100, 100, 30, 50, 20];
#[test]
fn rejects_empty_cells() {
    assert!(JointLaw::new(SAME, OTHER).is_ok());
    assert!(JointLaw::new([0; 8], OTHER).is_err());
    assert!(JointLaw::new(SAME, [0, 1, 1, 1, 1, 1, 1, 1]).is_err());
}

use std::collections::BTreeMap;

use li_core::scoped::{Generation, Issuer, Kind, Ref, ScopeError};
use li_core::{ProviderArtifact, ProviderId, SchemaId, Timestamp};
use li_factors::admission::{
    AdmissionError, Budget, Declaration, Gate, Model, Occurrence, Projection,
    Term, Value,
};
use li_factors::multimodal::{Caption, Capture, admit_pair};
use li_inference::finite::{SolveError, solve};

type Error = Box<dyn std::error::Error>;

fn pin(kind: Kind, key: &str) -> Result<Ref, ScopeError> {
    Ref::new(
        "one",
        Issuer::new("sensor", "local", "pair", "captures")?,
        kind,
        key,
        "1",
    )
}

fn evidence(bits: u8, mask: u8) -> Result<[Capture; 2], Error> {
    let left = std::array::from_fn(|i| if i < 32 { 0 } else { 240 });
    let right = if bits & 1 == 1 {
        left
    } else {
        left.map(|v| 240 - v)
    };
    let pair = [
        Capture {
            observation: pin(Kind::Observation, "a")?,
            root: pin(Kind::Root, "left")?,
            luma: Some(left),
            caption: Some(Caption::new("North camera")?),
            utc: Some(Timestamp::UNIX_EPOCH),
        },
        Capture {
            observation: pin(Kind::Observation, "b")?,
            root: pin(Kind::Root, "right")?,
            luma: (mask & 1 != 0).then_some(right),
            caption: (mask & 2 != 0).then_some(Caption::new(
                if bits & 2 != 0 {
                    "camera, NORTH"
                } else {
                    "different"
                },
            )?),
            utc: (mask & 4 != 0).then_some(Timestamp::from_secs(
                if bits & 4 != 0 { 3600 } else { 3601 },
            )),
        },
    ];
    Ok(pair)
}

fn projection(pair: &[Capture; 2]) -> Result<Projection, Error> {
    let id = ProviderId(1);
    let observations = pair
        .iter()
        .map(|c| Occurrence {
            observation: c.observation.clone(),
            aliases: BTreeMap::new(),
            birth: true,
            noise: true,
            gate: Gate::Complete,
        })
        .collect();
    let roots: BTreeMap<_, _> = pair
        .iter()
        .map(|c| (c.root.clone(), c.root.clone()))
        .collect();
    let declaration = Declaration {
        provider: id,
        axes: pair.iter().map(|c| c.observation.clone()).collect(),
        term: Term::Ratio,
        model: pin(Kind::Model, "joint-v1")?,
        roots: roots.keys().cloned().collect(),
    };
    Ok(Projection {
        generation: Generation::new(
            pin(Kind::Scope, "view")?,
            pin(Kind::Generation, "pair")?,
        )?,
        providers: BTreeMap::from([(
            id,
            ProviderArtifact {
                provider: id,
                schema: SchemaId(1),
                model_version: 1,
                calibration_id: 1,
            },
        )]),
        declarations: BTreeMap::from([(
            pin(Kind::Factor, "pair")?,
            declaration,
        )]),
        origins: roots,
        observations,
        relations: Vec::new(),
    })
}

fn admit(
    projection: Projection,
    pair: [Capture; 2],
) -> Result<Model, AdmissionError> {
    admit_pair(
        projection,
        pair,
        JointLaw::new(SAME, OTHER)?,
        Budget {
            proposals: 16,
            labels: 16,
            cells: 64,
            tensor_bytes: 576,
        },
        || true,
    )
}

fn probability(pair: [Capture; 2]) -> Result<f64, Error> {
    let model = admit(projection(&pair)?, pair)?;
    let result = solve(&model, 1000, || true)?;
    Ok(result.co_reference(
        &pin(Kind::Observation, "a")?,
        &pin(Kind::Observation, "b")?,
    )?)
}

#[test]
fn masked_joint_law_matches_every_synthetic_world_and_is_symmetric()
-> Result<(), Error> {
    for mask in 0..8u8 {
        for bits in 0..8u8 {
            let compatible = |i: usize| {
                u8::try_from(i).is_ok_and(|v| v & mask == bits & mask)
            };
            let sum = |rows: [u32; 8]| {
                rows.into_iter()
                    .enumerate()
                    .filter(|(i, _)| compatible(*i))
                    .map(|(_, n)| n)
                    .sum::<u32>()
            };
            let expected =
                f64::from(sum(SAME)) / f64::from(sum(SAME) + 4 * sum(OTHER));
            let mut pair = evidence(bits, mask)?;
            let direct = probability(pair.clone())?;
            pair.reverse();
            assert!((direct - expected).abs() < 1e-12);
            assert_eq!(direct, probability(pair)?);
        }
    }
    Ok(())
}

#[test]
fn no_candidates_or_low_support_never_force_a_link() -> Result<(), Error> {
    let mut missing = evidence(0, 0)?;
    let [a, b] = &mut missing;
    a.luma = Some([0; 64]);
    b.luma = Some([255; 64]);
    let model = admit(projection(&missing)?, missing)?;
    let posterior = solve(&model, 1000, || true)?;
    assert!(posterior.action().is_none());
    assert_eq!(
        posterior.components().first().ok_or("pair")?.worlds().len(),
        5
    );
    let pair = evidence(7, 7)?;
    let mut no_noise = projection(&pair)?;
    for item in &mut no_noise.observations {
        item.noise = false;
    }
    assert_eq!(
        admit(no_noise, pair.clone()).err(),
        Some(AdmissionError::Projection)
    );
    let mut outside = projection(&pair)?;
    for item in &mut outside.observations {
        item.gate = Gate::WithOutside;
        item.birth = false;
    }
    let unresolved = admit(outside, pair)?;
    let open = solve(&unresolved, 1000, || true)?;
    assert!(open.action().is_none());
    assert_eq!(open.complete().err(), Some(SolveError::Unresolved));
    assert_eq!(
        open.marginal(&pin(Kind::Observation, "a")?, &Value::Outside)?,
        0.5
    );
    Ok(())
}

#[test]
fn joint_capture_closure_cannot_gain_an_ocr_vote_or_drop_a_dependency()
-> Result<(), Error> {
    let pair = evidence(7, 7)?;
    let mut manifest = projection(&pair)?;
    let original = pin(Kind::Root, "left")?;
    manifest
        .origins
        .insert(pin(Kind::Root, "right")?, original.clone());
    assert_eq!(
        admit(manifest.clone(), pair.clone()).err(),
        Some(AdmissionError::Lineage)
    );
    manifest
        .declarations
        .values_mut()
        .next()
        .ok_or("declaration")?
        .roots = vec![original];
    let grouped = admit(manifest, pair.clone())?;
    let result = solve(&grouped, 1000, || true)?;
    assert_eq!(
        result.co_reference(
            &pin(Kind::Observation, "a")?,
            &pin(Kind::Observation, "b")?
        )?,
        probability(pair.clone())?
    );
    let mut missing = projection(&pair)?;
    for declaration in missing.declarations.values_mut() {
        declaration.roots.truncate(1);
    }
    assert_eq!(admit(missing, pair).err(), Some(AdmissionError::Lineage));
    Ok(())
}

#[test]
fn named_candidates_survive_symmetry_and_time_overflow() -> Result<(), Error> {
    let mut pair = evidence(3, 7)?;
    let [a, b] = &mut pair;
    a.utc = Some(Timestamp::MAX);
    b.utc = Some(Timestamp::MIN);
    assert_eq!(probability(pair.clone())?, probability(evidence(3, 7)?)?);
    let mut manifest = projection(&pair)?;
    let id = pin(Kind::Identity, "known")?;
    for occurrence in &mut manifest.observations {
        occurrence.aliases.insert(id.clone(), id.clone());
    }
    let model = admit(manifest.clone(), pair.clone())?;
    let result = solve(&model, 1000, || true)?;
    manifest.observations.reverse();
    for declaration in manifest.declarations.values_mut() {
        declaration.axes.reverse();
    }
    pair.reverse();
    let reversed = admit(manifest, pair)?;
    assert_eq!(
        result.components(),
        solve(&reversed, 1000, || true)?.components()
    );
    assert!(
        result
            .marginal(&pin(Kind::Observation, "a")?, &Value::Existing(id))? >
            0.0
    );
    assert!(Caption::new("!").is_err());
    assert!(Caption::new(&"a".repeat(4097)).is_err());
    Ok(())
}

#[derive(Default)]
struct Score {
    tp: u32,
    fp: u32,
    tn: u32,
    fneg: u32,
    loss: f64,
    brier: f64,
}

impl Score {
    fn record(&mut self, truth: bool, p: f64, n: u32) {
        let count = match (truth, p > 0.5) {
            (true, true) => &mut self.tp,
            (false, true) => &mut self.fp,
            (true, false) => &mut self.fneg,
            (false, false) => &mut self.tn,
        };
        *count += n;
        let correct = if truth { p } else { 1.0 - p };
        self.loss -= f64::from(n) * correct.ln();
        self.brier += f64::from(n) * (1.0 - correct).powi(2);
    }

    fn report(&self, panel: &str, mask: u8, expected: u32) {
        let n = self.tp + self.fp + self.tn + self.fneg;
        assert_eq!(n, expected);
        assert!(self.loss.is_finite() && self.brier.is_finite());
        println!(
            "metric,{panel},{mask},{n},{},{},{},{},{:.12},{:.12}",
            self.tp,
            self.fp,
            self.tn,
            self.fneg,
            self.brier / f64::from(n),
            self.loss / f64::from(n)
        );
    }
}

#[test]
fn score_exact_population() -> Result<(), Error> {
    for mask in [1, 2, 4, 7] {
        let mut score = Score::default();
        for (i, (positive, negative)) in
            SAME.into_iter().zip(OTHER).enumerate()
        {
            let p = probability(evidence(u8::try_from(i)?, mask)?)?;
            score.record(true, p, positive);
            score.record(false, p, 4 * negative);
            println!(
                "score,synthetic,{mask},{i},{positive},{},{p:.12}",
                4 * negative
            );
        }
        score.report("synthetic", mask, 5000);
    }
    Ok(())
}

struct Frame<'a> {
    mode: &'a str,
    key: &'a str,
    seconds: i64,
    grid: [u8; 64],
    caption: Caption,
}

impl<'a> Frame<'a> {
    fn parse(line: &'a str) -> Result<Self, Error> {
        let fields = line.split('\t').collect::<Vec<_>>();
        let [mode, key, seconds, caption, hex, digest] = fields.as_slice()
        else {
            return Err("frame".into());
        };
        if digest.len() != 64 || hex.len() != 128 {
            return Err("digest or shape".into());
        }
        let mut grid = [0u8; 64];
        for (output, byte) in
            grid.iter_mut().zip(hex.as_bytes().as_chunks::<2>().0)
        {
            *output = u8::from_str_radix(std::str::from_utf8(byte)?, 16)?;
        }
        Ok(Self {
            mode,
            key,
            seconds: seconds.parse()?,
            grid,
            caption: Caption::new(caption)?,
        })
    }

    fn capture(&self, slot: &str, mask: u8) -> Result<Capture, Error> {
        Ok(Capture {
            observation: pin(Kind::Observation, slot)?,
            // One common archive source for every pair. No answer-specific
            // key or provenance overlap enters the inference path.
            root: pin(Kind::Root, "archive-day")?,
            luma: (mask & 1 != 0).then_some(self.grid),
            caption: (mask & 2 != 0).then_some(self.caption.clone()),
            utc: (mask & 4 != 0).then_some(Timestamp::from_secs(self.seconds)),
        })
    }
}

#[test]
fn score_public_epic_frames() -> Result<(), Error> {
    let frames = include_str!("multimodal/epic.tsv")
        .lines()
        .map(Frame::parse)
        .collect::<Result<Vec<_>, _>>()?;
    for mask in [1, 2, 4, 7] {
        let mut score = Score::default();
        for (i, a) in frames.iter().filter(|x| x.mode == "natural").enumerate()
        {
            for (j, b) in
                frames.iter().filter(|x| x.mode == "enhanced").enumerate()
            {
                let mut pair = [a.capture("a", mask)?, b.capture("b", mask)?];
                let p = probability(pair.clone())?;
                pair.reverse();
                assert_eq!(p, probability(pair)?);
                score.record(a.key == b.key, p, 1);
                println!(
                    "score,epic,{mask},{i}-{j},{},{},{p:.12}",
                    u8::from(a.key == b.key),
                    u8::from(a.key != b.key)
                );
            }
        }
        score.report("epic", mask, 16);
        assert_eq!(score.tp + score.fneg, 4);
    }
    Ok(())
}
