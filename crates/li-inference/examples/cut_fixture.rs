//! Offline, synthetic-only η=0 qualification. No downstream inputs.
//! The fixed profile defines the scoped projection, support and tape.
//! An emitted transcript grants no authority to read or publish data.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::io::Write as _;

use li_core::scoped::{Generation, Issuer, Kind, Ref, ScopeError};
use li_core::{ObservationEnvelope, ProviderArtifact, ProviderId, SchemaId};
use li_factors::admission::{
    AdmissionError, Budget, Declaration, Domain, Emission, Gate, Model,
    Occurrence, Plan, Projection, ScopedProvider, Term, Value, admit,
};
use li_factors::{
    CandidateBuffer, FactorBuffer, FactorProvider, FactorTable,
    ProviderContext, ProviderError,
};
use li_inference::finite::{DrawKey, DrawTape, SolveError, solve};
use smallvec::smallvec;

type Error = Box<dyn std::error::Error>;
const ID: ProviderId = ProviderId(1);
const NAMES: [&str; 4] = ["A0", "A1", "B0", "B1"];
const TAPE: &str = "splitmix64-42-cdf52-v1";
const SCOPE: &str = "local-synthetic";
const STRUCTURE: &str = "bijection-v1";
const MODEL: &str = "match-v1";
const DRAWS: usize = 1024;
const BUDGET: Budget = Budget {
    proposals: 0,
    labels: 10,
    cells: 48,
    tensor_bytes: 432,
};

fn pin(kind: Kind, key: &str) -> Result<Ref, ScopeError> {
    Ref::new(
        SCOPE,
        Issuer::new("LI", "offline", "cut", "v1")?,
        kind,
        key,
        "1",
    )
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Run {
    revision: u8,
    generation: &'static str,
    predecessor: &'static str,
    root: &'static str,
    factor: &'static str,
    straight: u32,
    crossed: u32,
}

const FIRST: Run = Run {
    revision: 1,
    generation: "g1",
    predecessor: "none",
    root: "X1",
    factor: "match1",
    straight: 3,
    crossed: 1,
};
const CORRECTION: Run = Run {
    revision: 2,
    generation: "g2",
    predecessor: "1",
    root: "X2",
    factor: "match2",
    straight: 1,
    crossed: 3,
};

impl Run {
    fn projection(self) -> Result<Projection, Error> {
        let generation = Generation::new(
            pin(Kind::Scope, SCOPE)?,
            pin(Kind::Generation, self.generation)?,
        )?;
        let axes = NAMES
            .iter()
            .map(|name| pin(Kind::Observation, name))
            .collect::<Result<Vec<_>, _>>()?;
        let observations = axes
            .iter()
            .map(|r| Occurrence {
                observation: r.clone(),
                aliases: BTreeMap::new(),
                gate: Gate::Complete,
                birth: true,
                noise: false,
            })
            .collect();
        let root = pin(Kind::Root, self.root)?;
        let declarations = BTreeMap::from([
            (
                pin(Kind::Factor, STRUCTURE)?,
                Declaration {
                    provider: ID,
                    axes: axes.clone(),
                    term: Term::Constraint,
                    model: pin(Kind::Model, STRUCTURE)?,
                    roots: vec![],
                },
            ),
            (
                pin(Kind::Factor, self.factor)?,
                Declaration {
                    provider: ID,
                    axes,
                    term: Term::Likelihood,
                    model: pin(Kind::Model, MODEL)?,
                    roots: vec![root.clone()],
                },
            ),
        ]);
        Ok(Projection {
            generation,
            observations,
            relations: vec![],
            providers: BTreeMap::from([(ID, self.artifact())]),
            origins: BTreeMap::from([(root.clone(), root)]),
            declarations,
        })
    }

    fn model(&self, live: impl Fn() -> bool) -> Result<Model, Error> {
        let providers = BTreeMap::from([(ID, self as &dyn FactorProvider)]);
        Ok(admit(self.projection()?, &providers, BUDGET, live)?)
    }
}

impl FactorProvider for Run {
    fn artifact(&self) -> ProviderArtifact {
        ProviderArtifact {
            provider: ID,
            schema: SchemaId(1),
            model_version: 1,
            calibration_id: 1,
        }
    }

    fn scoped(&self) -> Option<&dyn ScopedProvider> {
        Some(self)
    }

    fn generate_candidates(
        &self,
        _: &[ObservationEnvelope],
        _: ProviderContext,
        _: &mut CandidateBuffer,
    ) -> Result<(), ProviderError> {
        Err(ProviderError::Provider {
            provider: ID,
            code: 1,
        })
    }

    fn emit_factors(
        &self,
        _: &[ObservationEnvelope],
        _: &CandidateBuffer,
        _: ProviderContext,
        _: &mut FactorBuffer,
    ) -> Result<(), ProviderError> {
        Err(ProviderError::Provider {
            provider: ID,
            code: 1,
        })
    }
}

impl ScopedProvider for Run {
    fn candidates(
        &self,
        _: &Generation,
        _: &Ref,
        _: usize,
    ) -> Result<Vec<Ref>, AdmissionError> {
        Ok(Vec::new())
    }

    fn plan(
        &self,
        generation: &Generation,
        factor: &Ref,
        domains: &[Domain],
    ) -> Result<Plan, AdmissionError> {
        if domains.iter().map(|d| d.variable.key()).ne(NAMES) ||
            generation.bundle().key() != self.generation
        {
            return Err(AdmissionError::Projection);
        }
        Ok(Plan {
            generation: generation.clone(),
            factor: factor.clone(),
            axes: domains.to_vec(),
        })
    }

    fn emit(&self, plan: &Plan) -> Result<Emission, AdmissionError> {
        let structural = plan.factor.key() == STRUCTURE;
        if !structural && plan.factor.key() != self.factor {
            return Err(AdmissionError::Projection);
        }
        let mut allowed = Vec::with_capacity(24);
        let mut scores = Vec::with_capacity(24);
        // Restricted growth fixes A0=0. Each list must occupy the same
        // two distinct blocks. Only X contributes likelihood.
        for b in 0..2 {
            for c in 0..3 {
                for d in 0..4 {
                    let bijective = b != 0 &&
                        c != d &&
                        [c, d].contains(&0) &&
                        [c, d].contains(&b);
                    allowed.push(!structural || bijective);
                    let likelihood =
                        if c == 0 { self.straight } else { self.crossed };
                    scores.push(if structural {
                        0.0
                    } else {
                        f64::from(likelihood).ln()
                    });
                }
            }
        }
        let table = FactorTable::new(
            smallvec![0, 1, 2, 3],
            smallvec![1, 2, 3, 4],
            scores,
            vec![],
        )
        .map_err(|_| AdmissionError::Table)?;
        Ok(Emission {
            plan: plan.clone(),
            table,
            allowed,
        })
    }
}

struct Tape {
    pin: Ref,
    generation: Generation,
    component: Ref,
}

impl DrawTape for Tape {
    fn reference(&self) -> &Ref {
        &self.pin
    }

    fn word(&self, key: DrawKey<'_>) -> Result<u64, SolveError> {
        if key.generation != &self.generation ||
            key.component != &self.component ||
            DrawKey::PROFILE != "li/finite/joint-cdf52/v1"
        {
            return Err(SolveError::Invalid);
        }
        let mut z = 42u64.wrapping_add(
            (u64::from(key.ordinal) + 1).wrapping_mul(0x9e3779b97f4a7c15),
        );
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        Ok(z ^ (z >> 31))
    }
}

fn partition<'a>(
    values: impl Iterator<Item = &'a Value>,
) -> Result<String, Error> {
    let mut labels = String::new();
    for state in values {
        match state {
            Value::Birth(0) => labels.push('0'),
            Value::Birth(1) => labels.push('1'),
            _ => return Err("nonpartition".into()),
        }
    }
    if !matches!(labels.as_str(), "0101" | "0110") {
        return Err("not a bijection".into());
    }
    Ok(labels)
}

fn stage(
    output: &mut String,
    run: Run,
    check: impl Fn() -> bool,
) -> Result<(), Error> {
    let model = run.model(&check)?;
    let result = solve(&model, 336, &check)?;
    let [component] = result.complete()? else {
        return Err("component".into());
    };
    if component.variables().iter().map(|r| r.key()).ne(NAMES) {
        return Err("membership".into());
    }
    let mut support = BTreeMap::new();
    for world in component.worlds() {
        let key = partition(world.values.iter().copied())?;
        if support.insert(key, world.weight).is_some() {
            return Err("duplicate".into());
        }
    }
    // Independent two-permutation oracle. Only publish canonical dyadic
    // masses after comparing the complete computed law and pair mean.
    let p = match run {
        FIRST => 0.75,
        CORRECTION => 0.25,
        _ => return Err("unknown revision".into()),
    };
    let mean = result.co_reference(
        &pin(Kind::Observation, "A0")?,
        &pin(Kind::Observation, "B0")?,
    )?;
    if support.len() != 2 || !mean.is_finite() || (mean - p).abs() > 1e-12 {
        return Err("mean".into());
    }
    writeln!(
        output,
        "run {} {} {} {} {} {MODEL} {} {} finite-exhaustive 1e-12 0",
        run.revision,
        run.generation,
        run.predecessor,
        run.root,
        run.factor,
        run.straight,
        run.crossed
    )?;
    for (name, target) in [("0101", p), ("0110", 1.0 - p)] {
        let weight = *support.get(name).ok_or("missing partition")?;
        if !weight.is_finite() || (weight - target).abs() > 1e-12 {
            return Err("weight".into());
        }
        writeln!(output, "support {name} {target}")?;
    }
    let tape = Tape {
        pin: pin(Kind::Payload, TAPE)?,
        generation: model.projection().generation.clone(),
        component: pin(Kind::Observation, "A0")?,
    };
    let samples = result.draws(DRAWS, 11272, &tape, &check)?;
    if samples.samples().len() != DRAWS {
        return Err("count".into());
    }
    for (ordinal, draw) in samples.samples().iter().enumerate() {
        if usize::try_from(draw.ordinal)? != ordinal ||
            draw.weight != 1.0 / 1024.0 ||
            draw.assignments.iter().map(|(r, _)| r.key()).ne(NAMES)
        {
            return Err("invalid draw".into());
        }
        let name =
            partition(draw.assignments.iter().map(|(_, value)| *value))?;
        writeln!(output, "draw {ordinal} {name} {}", draw.weight)?;
    }
    Ok(())
}

fn transcript(authorized: impl Fn(&[Run]) -> bool) -> Result<String, Error> {
    let runs = [FIRST, CORRECTION];
    let mut output = format!(
        "li-cut-fixture-v1 0 {SCOPE} A0 A1 B0 B1 states-none {TAPE}\n"
    );
    for run in runs {
        stage(&mut output, run, || authorized(&runs))?;
    }
    if !authorized(&runs) {
        return Err("stale".into());
    }
    Ok(output)
}

fn main() -> Result<(), Error> {
    if std::env::args_os().nth(1).is_some() {
        return Err("fixed fixture accepts no arguments".into());
    }
    let output = transcript(|revisions| revisions == [FIRST, CORRECTION])?;
    std::io::stdout().lock().write_all(output.as_bytes())?;
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_replacement_and_same_tape_replay() -> Result<(), Error> {
        let data = transcript(|_| true)?;
        assert_eq!(data, transcript(|_| true)?);
        assert!(data.ends_with('\n'));
        assert_eq!(data.lines().count(), 2055);
        assert!(data.contains("run 1 g1 none X1 match1 match-v1 3 1 finite-exhaustive 1e-12 0\nsupport 0101 0.75\nsupport 0110 0.25\n"));
        assert!(data.contains("run 2 g2 1 X2 match2 match-v1 1 3 finite-exhaustive 1e-12 0\nsupport 0101 0.25\nsupport 0110 0.75\n"));
        Ok(())
    }

    #[test]
    fn each_draw_matches_integer_permutation_oracle_and_total_mass()
    -> Result<(), Error> {
        let data = transcript(|_| true)?;
        let mut lines = data.lines();
        assert_eq!(
            lines.next(),
            Some(
                "li-cut-fixture-v1 0 local-synthetic A0 A1 B0 B1 states-none splitmix64-42-cdf52-v1"
            )
        );
        for (quarters, expected) in [(3u64, 771), (1, 279)] {
            let mut state = 42u64;
            let mut mass = 0.0;
            let mut straight = 0;
            for _ in 0..3 {
                lines.next().ok_or("truncated")?;
            }
            for ordinal in 0..1024 {
                // A separate stateful recurrence and integer comparator
                // avoid the producer's indexed and floating CDF path.
                state = state.wrapping_add(11400714819323198485);
                let mut z = state;
                z = (z ^ (z >> 30)).wrapping_mul(13787848793156543929);
                z = (z ^ (z >> 27)).wrapping_mul(10723151780598845931);
                let direct = (z ^ (z >> 31)) >> 62 < quarters;
                straight += i32::from(direct);
                let name = if direct { "0101" } else { "0110" };
                let expected_row =
                    format!("draw {ordinal} {name} 0.0009765625");
                assert_eq!(lines.next(), Some(expected_row.as_str()));
                mass += 1.0 / 1024.0;
            }
            assert_eq!(straight, expected);
            assert_eq!(mass, 1.0);
        }
        assert_eq!(lines.next(), None);
        Ok(())
    }

    struct Boundary(Ref, u64);
    impl DrawTape for Boundary {
        fn reference(&self) -> &Ref {
            &self.0
        }

        fn word(&self, _: DrawKey<'_>) -> Result<u64, SolveError> {
            Ok(self.1)
        }
    }

    #[test]
    fn thresholds_are_left_closed_and_right_open() -> Result<(), Error> {
        for (run, bound) in [(FIRST, 3u64 << 62), (CORRECTION, 1u64 << 62)] {
            let model = run.model(|| true)?;
            let result = solve(&model, 336, || true)?;
            for (word, expected) in [
                (0, "0101"),
                (bound - 1, "0101"),
                (bound, "0110"),
                (u64::MAX, "0110"),
            ] {
                let tape = Boundary(pin(Kind::Payload, "test")?, word);
                let draws = result.draws(1, 19, &tape, || true)?;
                let draw = draws.samples().first().ok_or("draw")?;
                assert_eq!(
                    partition(draw.assignments.iter().map(|(_, x)| *x))?,
                    expected
                );
            }
        }
        Ok(())
    }

    #[test]
    fn refuse_corrupt_overlap_invalid_credit_and_late_loss_of_authority()
    -> Result<(), Error> {
        let mut projection = CORRECTION.projection()?;
        let root = pin(Kind::Root, CORRECTION.root)?;
        assert_eq!(projection.origins.len(), 1);
        assert_eq!(projection.origins.get(&root), Some(&root));
        let copy = projection
            .declarations
            .get(&pin(Kind::Factor, CORRECTION.factor)?)
            .ok_or("factor")?
            .clone();
        projection
            .declarations
            .insert(pin(Kind::Factor, FIRST.factor)?, copy);
        assert_eq!(projection.validate(), Err(AdmissionError::Lineage));
        let model = FIRST.model(|| true)?;
        assert_eq!(
            solve(&model, 335, || true).err(),
            Some(SolveError::Budget)
        );
        let partial = [
            Value::Outside,
            Value::Birth(1),
            Value::Birth(0),
            Value::Birth(1),
        ];
        assert!(partition(partial.iter()).is_err());
        let polls = std::cell::Cell::new(0);
        transcript(|_| {
            polls.set(polls.get() + 1);
            true
        })?;
        let mut_remaining = std::cell::Cell::new(polls.get());
        assert!(
            transcript(|_| {
                let n = mut_remaining.get();
                mut_remaining.set(n - 1);
                n > 1
            })
            .is_err()
        );
        assert_eq!(mut_remaining.get(), 0);
        Ok(())
    }
}
