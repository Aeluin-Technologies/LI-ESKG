//! Finite-world regression vectors and independent tree comparisons.
use std::collections::BTreeMap;

use li_core::scoped::{Generation, Issuer, Kind, Ref, ScopeError};
use li_core::{ObservationEnvelope, ProviderArtifact, ProviderId, SchemaId};
use li_factors::admission::{
    AdmissionError, Budget, Declaration, Domain, Emission, Gate, Model,
    Occurrence, Plan, Projection, ScopedProvider, Term, admit,
};
use li_factors::{
    CandidateBuffer, FactorBuffer, FactorProvider, FactorTable,
    ProviderContext, ProviderError,
};
use li_inference::finite::{SolveError, solve};
use smallvec::smallvec;

type Error = Box<dyn std::error::Error>;

fn pin(kind: Kind, key: &str) -> Result<Ref, ScopeError> {
    Ref::new(
        "one",
        Issuer::new("li", "local", "view", "images")?,
        kind,
        key,
        "1",
    )
}

#[derive(Clone)]
struct Fixture {
    projection: Projection,
    tables: BTreeMap<Ref, (FactorTable, Vec<bool>)>,
}

impl Fixture {
    fn new(observations: &str, birth: bool) -> Result<Self, Error> {
        let observations = observations
            .chars()
            .map(|name| {
                Ok(Occurrence {
                    observation: pin(Kind::Observation, &name.to_string())?,
                    aliases: BTreeMap::new(),
                    birth,
                    noise: !birth,
                    gate: if birth {
                        Gate::Complete
                    } else {
                        Gate::WithOutside
                    },
                })
            })
            .collect::<Result<Vec<_>, ScopeError>>()?;
        Ok(Self {
            projection: Projection {
                generation: Generation::new(
                    pin(Kind::Scope, "view")?,
                    pin(Kind::Generation, "test")?,
                )?,
                observations,
                relations: vec![],
                providers: BTreeMap::from([(ID, artifact())]),
                origins: BTreeMap::new(),
                declarations: BTreeMap::new(),
            },
            tables: BTreeMap::new(),
        })
    }

    fn add(
        &mut self,
        key: &str,
        table: FactorTable,
        support: Option<Vec<bool>>,
    ) -> Result<(), Error> {
        let factor = pin(Kind::Factor, key)?;
        let mut variables: Vec<_> = self
            .projection
            .observations
            .iter()
            .map(|o| &o.observation)
            .collect();
        variables.sort();
        variables
            .extend(self.projection.relations.iter().map(|r| &r.variable));
        let axes = table
            .variables()
            .iter()
            .map(|&index| {
                let i = usize::try_from(index)?;
                Ok((*variables.get(i).ok_or("axis")?).clone())
            })
            .collect::<Result<Vec<_>, Error>>()?;
        let root = pin(Kind::Root, key)?;
        self.projection.origins.insert(root.clone(), root.clone());
        self.projection.declarations.insert(
            factor.clone(),
            Declaration {
                provider: ID,
                model: pin(Kind::Model, "model")?,
                axes,
                term: if support.is_some() {
                    Term::Constraint
                } else {
                    Term::Energy
                },
                roots: vec![root],
            },
        );
        let mask = support
            .unwrap_or_else(|| vec![true; table.log_potentials().len()]);
        self.tables.insert(factor, (table, mask));
        Ok(())
    }

    fn model(&self) -> Result<Model, AdmissionError> {
        let provider: &dyn FactorProvider = self;
        admit(
            self.projection.clone(),
            &BTreeMap::from([(ID, provider)]),
            Budget {
                proposals: 100,
                cells: 1000,
                labels: 1000,
                tensor_bytes: 9000,
            },
            || true,
        )
    }
}
const ID: ProviderId = ProviderId(1);
fn artifact() -> ProviderArtifact {
    ProviderArtifact {
        provider: ID,
        schema: SchemaId(1),
        model_version: 1,
        calibration_id: 1,
    }
}
impl FactorProvider for Fixture {
    fn artifact(&self) -> ProviderArtifact {
        artifact()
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
impl ScopedProvider for Fixture {
    fn candidates(
        &self,
        _: &Generation,
        obs: &Ref,
        _: usize,
    ) -> Result<Vec<Ref>, AdmissionError> {
        let item = self
            .projection
            .observations
            .iter()
            .find(|o| o.observation == *obs)
            .ok_or(AdmissionError::Projection)?;
        Ok(item.aliases.keys().cloned().collect())
    }

    fn plan(
        &self,
        generation: &Generation,
        factor: &Ref,
        domains: &[Domain],
    ) -> Result<Plan, AdmissionError> {
        let declaration = self
            .projection
            .declarations
            .get(factor)
            .ok_or(AdmissionError::Table)?;
        let axes = declaration
            .axes
            .iter()
            .map(|r| {
                domains
                    .iter()
                    .find(|d| d.variable == *r)
                    .cloned()
                    .ok_or(AdmissionError::Table)
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Plan {
            generation: generation.clone(),
            factor: factor.clone(),
            axes,
        })
    }

    fn emit(&self, plan: &Plan) -> Result<Emission, AdmissionError> {
        let (table, allowed) = self
            .tables
            .get(&plan.factor)
            .ok_or(AdmissionError::Table)?
            .clone();
        Ok(Emission {
            plan: plan.clone(),
            table,
            allowed,
        })
    }
}

#[test]
fn shared_birth_has_two_worlds_and_one_creation() -> Result<(), Error> {
    let mut batch = Fixture::new("ba", true)?;
    batch.add(
        "common",
        FactorTable::new(
            smallvec![0, 1],
            smallvec![1, 2],
            vec![3f64.ln(), 0.0],
            vec![],
        )?,
        None,
    )?;
    let model = batch.model()?;
    let posterior = solve(&model, 1000, || true)?;
    let component = posterior.complete()?.first().ok_or("component")?;
    assert_eq!(component.worlds().len(), 2);
    let p = posterior.co_reference(
        &pin(Kind::Observation, "a")?,
        &pin(Kind::Observation, "b")?,
    )?;
    assert!((p - 0.75).abs() < 1e-12);
    let plan = posterior.action().ok_or("expected unique plan")?;
    assert_eq!(plan.births.len(), 1);
    assert_eq!(plan.births.get(&0).map(Vec::len), Some(2));
    Ok(())
}

#[test]
fn odd_inequality_cycle_has_no_world() -> Result<(), Error> {
    let mut batch = Fixture::new("abc", false)?;
    for (a, b) in [(0, 1), (1, 2), (2, 0)] {
        batch.add(
            &format!("{a}"),
            FactorTable::new(
                smallvec![a, b],
                smallvec![2, 2],
                vec![0.0; 4],
                vec![],
            )?,
            Some(vec![false, true, true, false]),
        )?;
    }
    let model = batch.model()?;
    assert_eq!(solve(&model, 1, || true).err(), Some(SolveError::Budget));
    assert_eq!(
        solve(&model, 1000, || true).err(),
        Some(SolveError::Infeasible)
    );
    Ok(())
}

use li_core::{AssociationOutcome, BoundaryTreatment};
use li_factors::admission::{Relation, Value};
use li_inference::{SolverScratch, SumProductConfig, SumProductSolver};

fn binary(axes: [u32; 2], weights: [f64; 4]) -> Result<FactorTable, Error> {
    Ok(FactorTable::new(
        axes.into_iter().collect(),
        smallvec![2, 2],
        weights.into_iter().map(f64::ln).collect(),
        vec![],
    )?)
}

fn unary(axis: u32, scores: [f64; 2]) -> Result<FactorTable, Error> {
    Ok(FactorTable::new(
        smallvec![axis],
        smallvec![2],
        scores.to_vec(),
        vec![],
    )?)
}

#[test]
fn seeded_trees_match_existing_sum_product_with_both_axis_orders()
-> Result<(), Error> {
    let solver = SumProductSolver::new(SumProductConfig {
        solver_version: 1,
        max_iterations: 10,
        tolerance: 1e-12,
        damping: 0.25,
        candidate_log_prior: 0.0,
        new_log_prior: 0.0,
        noise_log_prior: 0.0,
        boundary_treatment: BoundaryTreatment::Global,
    })?;
    let mut candidates = CandidateBuffer::default();
    candidates.reset(3);
    for i in 0..3 {
        candidates.push_observation(i, 3, [])?;
    }
    let mut scratch = SolverScratch::default();
    let mut seed = 0x5eed_u32;
    for _ in 0..64 {
        let mut next = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            f64::from(1 + ((seed >> 16) % 31))
        };
        let [a, b, c, d] = [next(), next(), next(), next()];
        let second = binary([1, 2], [next(), next(), next(), next()])?;
        let first = binary([0, 1], [a, b, c, d])?;
        let baseline = solver.solve(
            &candidates,
            &[first.clone(), second.clone()],
            &mut scratch,
        )?;
        assert_eq!(baseline.complete().err(), Some(SolveError::MarginalOnly));
        for table in [first, binary([1, 0], [a, c, b, d])?] {
            let mut batch = Fixture::new("cab", false)?;
            batch.add("image", table, None)?;
            batch.add("text", second.clone(), None)?;
            let model = batch.model()?;
            let result = solve(&model, 1000, || true)?;
            // Compare matching numeric axes only. New has no inverse in LI/2.
            for (name, distribution) in
                ["a", "b", "c"].iter().zip(&baseline.distributions)
            {
                let p = distribution
                    .probability(&AssociationOutcome::Noise)
                    .ok_or("noise")?
                    .value();
                let q = result
                    .marginal(&pin(Kind::Observation, name)?, &Value::Noise)?;
                assert!((p - q).abs() < 1e-12);
            }
        }
    }
    Ok(())
}

#[test]
fn late_modality_reverses_neighbor_without_changing_disconnected_cycle()
-> Result<(), Error> {
    let mut batch = Fixture::new("abcde", false)?;
    let agreement = [9.0, 1.0, 1.0, 9.0];
    batch.add("image", binary([0, 1], agreement)?, None)?;
    for (a, b) in [(2, 3), (3, 4), (4, 2)] {
        batch.add(&format!("{a}"), binary([a, b], agreement)?, None)?;
    }
    let b = pin(Kind::Observation, "b")?;
    let initial = batch.model()?;
    let first = solve(&initial, 1000, || true)?;
    assert_eq!(first.components().len(), 2);
    assert!((first.marginal(&b, &Value::Noise)? - 0.5).abs() < 1e-12);
    let triangle = first.components().last().ok_or("cycle")?;
    let agreement_mass: f64 = triangle
        .worlds()
        .iter()
        .filter(|w| w.values.first() == w.values.get(1))
        .map(|w| w.weight)
        .sum();
    assert!((agreement_mass - 41.0 / 42.0).abs() < 1e-12);
    for (key, scores, expected) in [
        ("caption", [0.0, 9f64.ln()], 0.82),
        ("swap", [9f64.ln(), 0.0], 0.18),
    ] {
        let mut successor = batch.clone();
        successor.projection.generation = Generation::new(
            pin(Kind::Scope, "view")?,
            pin(Kind::Generation, key)?,
        )?;
        successor.add(key, unary(0, scores)?, None)?;
        let model = successor.model()?;
        let result = solve(&model, 150, || true)?;
        assert!(
            (result.marginal(&b, &Value::Noise)? - expected).abs() < 1e-12
        );
        assert!(
            triangle.worlds().iter().map(|w| w.weight).eq(result
                .components()
                .last()
                .ok_or("triangle")?
                .worlds()
                .iter()
                .map(|w| w.weight))
        );
    }
    assert!((first.marginal(&b, &Value::Noise)? - 0.5).abs() < 1e-12);
    assert_eq!(first.complete().err(), Some(SolveError::Unresolved));
    assert_eq!(
        first.co_reference(&b, &b).err(),
        Some(SolveError::Unresolved)
    );
    assert!(first.action().is_none());
    Ok(())
}

#[test]
fn supported_rows_survive_opposing_factors_and_hard_zeros() -> Result<(), Error>
{
    let mut batch = Fixture::new("a", false)?;
    batch.add("penalty", unary(0, [-1000.0, 0.0])?, None)?;
    let underflow = batch.model()?;
    assert_eq!(
        solve(&underflow, 100, || true).err(),
        Some(SolveError::Numeric)
    );
    batch.add("reward", unary(0, [1001.0, 0.0])?, None)?;
    let soft = batch.model()?;
    let a = pin(Kind::Observation, "a")?;
    assert!(solve(&soft, 100, || true)?.marginal(&a, &Value::Outside)? > 0.7);
    batch.add("ban", unary(0, [0.0; 2])?, Some(vec![false, true]))?;
    let hard = batch.model()?;
    let solved = solve(&hard, 100, || true)?;
    assert_eq!(solved.marginal(&a, &Value::Outside)?, 0.0);
    assert_eq!(solved.action().ok_or("noise")?.noise, vec![&a]);
    let calls = std::cell::Cell::new(0);
    let cancelled = solve(&hard, 100, || {
        calls.set(calls.get() + 1);
        calls.get() < 8
    });
    assert_eq!(cancelled.err(), Some(SolveError::Cancelled));
    Ok(())
}

#[test]
fn bijection_preserves_dependence_and_abstains_on_tied_actions()
-> Result<(), Error> {
    let mut batch = Fixture::new("ab", false)?;
    let left = pin(Kind::Identity, "left")?;
    let right = pin(Kind::Identity, "right")?;
    for item in &mut batch.projection.observations {
        item.gate = Gate::Complete;
        item.noise = false;
        item.aliases = BTreeMap::from([
            (left.clone(), left.clone()),
            (right.clone(), right.clone()),
            (pin(Kind::Identity, "alias")?, right.clone()),
        ]);
    }
    batch.add(
        "unique",
        binary([0, 1], [1.0; 4])?,
        Some(vec![false, true, true, false]),
    )?;
    let model = batch.model()?;
    let result = solve(&model, 100, || true)?;
    let a = pin(Kind::Observation, "a")?;
    let b = pin(Kind::Observation, "b")?;
    assert_eq!(result.marginal(&a, &Value::Existing(left))?, 0.5);
    assert_eq!(result.co_reference(&a, &b)?, 0.0);
    assert_eq!(
        result
            .complete()?
            .first()
            .ok_or("bijection")?
            .worlds()
            .len(),
        2
    );
    assert!(result.action().is_none());
    Ok(())
}

#[test]
fn three_births_and_a_relation_have_five_partitions_and_ten_worlds()
-> Result<(), Error> {
    let mut batch = Fixture::new("acb", true)?;
    let relation = pin(Kind::Relation, "similar")?;
    batch.projection.relations.push(Relation {
        variable: relation.clone(),
        predicate: pin(Kind::Definition, "similar")?,
        roles: vec![
            pin(Kind::Observation, "a")?,
            pin(Kind::Observation, "b")?,
        ],
    });
    batch.add("relation", unary(3, [0.0, 9f64.ln()])?, None)?;
    let model = batch.model()?;
    let result = solve(&model, 100, || true)?;
    assert_eq!(
        result.complete()?.first().ok_or("worlds")?.worlds().len(),
        10
    );
    assert!(
        (result.marginal(&relation, &Value::Relation(true))? - 0.9).abs() <
            1e-12
    );
    assert!(
        (result.co_reference(
            &pin(Kind::Observation, "a")?,
            &pin(Kind::Observation, "b")?
        )? - 0.4)
            .abs() <
            1e-12
    );
    assert!(result.action().is_none());
    Ok(())
}

#[test]
fn birth_subset_labels_skip_nonbirths_and_never_unify_outside()
-> Result<(), Error> {
    let mut batch = Fixture::new("bac", true)?;
    for item in &mut batch.projection.observations {
        item.gate = Gate::WithOutside;
        item.noise = true;
    }
    let model = batch.model()?;
    let result = solve(&model, 1000, || true)?;
    // Sum choose(3,j) Bell(j) 2^(3-j) across birth subset sizes.
    let component = result.components().first().ok_or("component")?;
    assert_eq!(component.worlds().len(), 8 + 12 + 12 + 5);
    assert_eq!(result.complete().err(), Some(SolveError::Unresolved));
    assert!(result.action().is_none());
    Ok(())
}

#[test]
fn independent_roots_reinforce_without_duplicating_candidates()
-> Result<(), Error> {
    let mut batch = Fixture::new("ab", false)?;
    let id = pin(Kind::Identity, "known")?;
    for item in &mut batch.projection.observations {
        item.gate = Gate::Complete;
        item.aliases.insert(id.clone(), id.clone());
    }
    batch.add("photo", unary(0, [9f64.ln(), 0.0])?, None)?;
    let model = batch.model()?;
    let result = solve(&model, 100, || true)?;
    let a = pin(Kind::Observation, "a")?;
    let b = pin(Kind::Observation, "b")?;
    assert!((result.co_reference(&a, &b)? - 0.45).abs() < 1e-12);
    batch.projection.generation = Generation::new(
        pin(Kind::Scope, "view")?,
        pin(Kind::Generation, "replicate")?,
    )?;
    batch.add("independent", unary(0, [9f64.ln(), 0.0])?, None)?;
    let replicated = batch.model()?;
    let posterior = solve(&replicated, 100, || true)?;
    assert!(
        (posterior.marginal(&a, &Value::Existing(id))? - 81.0 / 82.0).abs() <
            1e-12
    );
    Ok(())
}

fn next_cut(batch: &mut Fixture, cut: &str) -> Result<(), Error> {
    batch.projection.generation = Generation::new(
        pin(Kind::Scope, "view")?,
        pin(Kind::Generation, cut)?,
    )?;
    Ok(())
}

#[test]
fn refresh_matches_cold_through_insertions_bridges_and_retractions()
-> Result<(), Error> {
    let mut baseline = Fixture::new("abcdef", false)?;
    for (x, y) in [(0, 1), (2, 3), (4, 5)] {
        baseline.add(
            &format!("edge-{x}"),
            binary([x, y], [9.0, 1.0, 1.0, 9.0])?,
            None,
        )?;
    }
    let models = (0..32)
        .map(|i| {
            let mut batch = baseline.clone();
            let key = format!("cut-{i}");
            next_cut(&mut batch, &key)?;
            if i % 4 == 1 || i % 4 == 2 {
                batch.add(
                    "bridge",
                    binary([1, 2], [4.0, 1.0, 1.0, 4.0])?,
                    None,
                )?;
            }
            if i % 3 != 0 {
                batch.add(&key, unary(0, [f64::from(i).ln(), 0.0])?, None)?;
            }
            if i % 5 == 1 {
                batch.add(
                    "exclude",
                    binary([2, 3], [1.0; 4])?,
                    Some(vec![false, true, true, false]),
                )?;
            }
            Ok(batch.model()?)
        })
        .collect::<Result<Vec<_>, Error>>()?;
    let first = models.first().ok_or("missing")?;
    let mut current = solve(first, 1000, || true)?;
    for next in models.iter().skip(1) {
        current = current.refresh(next, 1000, |_| true, |_, _| true)?;
        let cold = solve(next, 1000, || true)?;
        assert_eq!(current.components(), cold.components());
        assert!(std::ptr::eq(next, current.model()));
    }
    Ok(())
}

#[test]
fn refresh_honors_scope_live_authority_and_cold_budget() -> Result<(), Error> {
    let batch = Fixture::new("abc", true)?;
    let first = batch.model()?;
    let before = solve(&first, 100, || true)?;
    let mut successor = batch.clone();
    next_cut(&mut successor, "second")?;
    let next = successor.model()?;
    assert_eq!(
        before.refresh(&next, 1, |_| true, |_, _| true).err(),
        Some(SolveError::Budget)
    );
    assert_eq!(
        before.refresh(&next, 100, |_| false, |_, _| true).err(),
        Some(SolveError::Cancelled)
    );
    let calls = std::cell::Cell::new(0);
    let stale = before.refresh(
        &next,
        100,
        |g| {
            if g == &next.projection().generation {
                calls.set(calls.get() + 1);
                return calls.get() < 4;
            }
            true
        },
        |_, _| true,
    );
    assert_eq!(stale.err(), Some(SolveError::Cancelled));
    successor.projection.generation = Generation::new(
        pin(Kind::Scope, "other-principal")?,
        pin(Kind::Generation, "other")?,
    )?;
    let changed = successor.model()?;
    let fresh = before.refresh(
        &changed,
        100,
        |g| g == &changed.projection().generation,
        |_, _| false,
    )?;
    assert_eq!(
        fresh.components(),
        solve(&changed, 100, || true)?.components()
    );
    Ok(())
}

#[test]
fn refresh_skips_enumerating_an_unchanged_ten_bit_component()
-> Result<(), Error> {
    use std::cell::Cell;
    use std::time::Instant;
    let mut batch = Fixture::new("abcdefghijk", false)?;
    for i in 0..9 {
        batch.add(
            &format!("edge-{i}"),
            binary([i, i + 1], [2.0, 1.0, 1.0, 2.0])?,
            None,
        )?;
    }
    let old = batch.model()?;
    let prior = solve(&old, 40_000, || true)?;
    let mut warm = Vec::new();
    let mut cold = Vec::new();
    for i in 1..=31 {
        let mut changed = batch.clone();
        let key = format!("revision-{i}");
        next_cut(&mut changed, &key)?;
        changed.add(&key, unary(10, [0.0, f64::from(i).ln()])?, None)?;
        let next = changed.model()?;
        let cold_calls = Cell::new(0);
        let warm_calls = Cell::new(0);
        let run_cold = || {
            let start = Instant::now();
            let result = solve(&next, 40_000, || {
                cold_calls.set(cold_calls.get() + 1);
                true
            });
            (result, start.elapsed())
        };
        let run_warm = || {
            let start = Instant::now();
            let result = prior.refresh(
                &next,
                40_000,
                |_| {
                    warm_calls.set(warm_calls.get() + 1);
                    true
                },
                |_, _| true,
            );
            (result, start.elapsed())
        };
        let ((expected, full), (incremental, local)) = if i % 2 == 0 {
            (run_cold(), run_warm())
        } else {
            let updated = run_warm();
            (run_cold(), updated)
        };
        assert_eq!(expected?.components(), incremental?.components());
        // Rebinding each row polls both authorities, but skips the scoring
        // and normalization passes for the unchanged component.
        assert!(warm_calls.get() < cold_calls.get());
        cold.push(full);
        warm.push(local);
    }
    for (name, mut samples) in [("cold", cold), ("refresh", warm)] {
        samples.sort_unstable();
        eprintln!(
            "{name} synthetic solver-only n=31 p50={:?} p95={:?} p99={:?}",
            samples.get(15),
            samples.get(29),
            samples.last()
        );
    }
    Ok(())
}

#[test]
fn refresh_rechecks_outputs_of_unchanged_provider_pins_and_empty_gates()
-> Result<(), Error> {
    let mut batch = Fixture::new("ab", false)?;
    batch.add("measurement", unary(0, [0.0, 1.0])?, None)?;
    let old = batch.model()?;
    let prior = solve(&old, 100, || true)?;
    next_cut(&mut batch, "rescored")?;
    batch.add("measurement", unary(0, [1.0, 0.0])?, None)?;
    let b = batch.projection.observations.last_mut().ok_or("missing")?;
    let identity = pin(Kind::Identity, "newly-visible")?;
    b.aliases.insert(identity.clone(), identity);
    let next = batch.model()?;
    let cold = solve(&next, 100, || true)?;
    for (allow_old, pins_ok) in [(true, true), (false, true), (true, false)] {
        let updated = prior.refresh(
            &next,
            100,
            |g| allow_old || g == &next.projection().generation,
            |_, _| pins_ok,
        )?;
        assert_eq!(updated.components(), cold.components());
    }
    assert_ne!(prior.components(), cold.components());
    Ok(())
}

use li_inference::finite::{DrawKey, DrawTape};

struct Tape {
    pin: Ref,
    reads: std::cell::Cell<usize>,
}
impl Tape {
    fn new() -> Result<Self, Error> {
        Ok(Self {
            pin: pin(Kind::Payload, "test-tape-v1")?,
            reads: std::cell::Cell::new(0),
        })
    }
}
impl DrawTape for Tape {
    fn reference(&self) -> &Ref {
        &self.pin
    }

    fn word(&self, key: DrawKey<'_>) -> Result<u64, SolveError> {
        self.reads.set(self.reads.get() + 1);
        let seed = match key.component.key() {
            "a" => 5,
            "c" => 131,
            _ => return Err(SolveError::Invalid),
        };
        // SplitMix64 finalizer for reproducible fixture words only.
        let mut x = (u64::from(key.ordinal) << 8) | seed;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
        Ok(x ^ (x >> 31))
    }
}

#[test]
fn keyed_joint_draws_replay_bijections_and_independent_components()
-> Result<(), Error> {
    let mut batch = Fixture::new("cba", false)?;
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
    batch.add(
        "unique",
        binary([0, 1], [1.0; 4])?,
        Some(vec![false, true, true, false]),
    )?;
    batch.add("third", unary(2, [3f64.ln(), 0.0])?, None)?;
    let model = batch.model()?;
    let posterior = solve(&model, 100, || true)?;
    let tape = Tape::new()?;
    let draws = posterior.draws(16384, 500_000, &tape, || true)?;
    assert_eq!(draws.samples().len(), 16384);
    assert_eq!(draws.tape(), &tape.pin);
    assert!(std::ptr::eq(draws.model(), &model));
    let mut counts = [0usize; 4];
    let yes = Value::Existing(left);
    for draw in draws.samples() {
        let [(_, a), (_, b), (_, c)] = draw.assignments.as_slice() else {
            return Err("incomplete".into());
        };
        assert_ne!(a, b);
        let bin = 2 * usize::from(**a == yes) + usize::from(**c == yes);
        *counts.get_mut(bin).ok_or("bin")? += 1;
        assert_eq!(draw.weight, 1.0 / 16384.0);
    }
    for (count, expected) in counts.into_iter().zip([2048, 6144, 2048, 6144]) {
        assert!(count.abs_diff(expected) < 328);
    }
    let warm = posterior.refresh(&model, 100, |_| true, |_, _| true)?;
    assert_eq!(
        warm.draws(16384, 500_000, &tape, || true)?.samples(),
        draws.samples()
    );
    Ok(())
}

#[test]
fn draw_support_preserves_birth_blocks_and_their_relation() -> Result<(), Error>
{
    let mut batch = Fixture::new("ab", true)?;
    let relation = pin(Kind::Relation, "paired")?;
    batch.projection.relations.push(Relation {
        variable: relation.clone(),
        predicate: pin(Kind::Definition, "paired")?,
        roles: vec![
            pin(Kind::Observation, "a")?,
            pin(Kind::Observation, "b")?,
        ],
    });
    batch.add(
        "pair",
        binary([1, 2], [1.0; 4])?,
        Some(vec![false, true, true, false]),
    )?;
    batch.add("measurement", unary(1, [3f64.ln(), 0.0])?, None)?;
    let model = batch.model()?;
    let posterior = solve(&model, 100, || true)?;
    let tape = Tape::new()?;
    let draws = posterior.draws(4096, 100_000, &tape, || true)?;
    let mut grouped = 0usize;
    for draw in draws.samples() {
        let [(_, a), (_, b), (name, value)] = draw.assignments.as_slice()
        else {
            return Err("missing label".into());
        };
        assert_eq!(**name, relation);
        assert_eq!(**value, Value::Relation(a == b));
        grouped += usize::from(a == b);
    }
    assert!(grouped.abs_diff(3072) < 123);
    Ok(())
}

#[test]
fn draw_errors_never_return_partial_samples() -> Result<(), Error> {
    let tape = Tape::new()?;
    let batch = Fixture::new("ab", false)?;
    let unresolved = batch.model()?;
    let outside = solve(&unresolved, 100, || true)?;
    assert_eq!(
        outside.draws(1, 100, &tape, || true).err(),
        Some(SolveError::Unresolved)
    );
    let mut births = Fixture::new("ab", true)?;
    let model = births.model()?;
    let posterior = solve(&model, 100, || true)?;
    assert_eq!(
        posterior.draws(0, 100, &tape, || true).err(),
        Some(SolveError::Invalid)
    );
    assert_eq!(
        posterior.draws(1, 1, &tape, || true).err(),
        Some(SolveError::Budget)
    );
    assert_eq!(
        posterior
            .draws(usize::MAX, usize::MAX, &tape, || true)
            .err(),
        Some(SolveError::Budget)
    );
    births.add("extreme", unary(1, [0.0, -100.0])?, None)?;
    let small = births.model()?;
    let unrepresentable = solve(&small, 100, || true)?;
    assert_eq!(
        unrepresentable.draws(1, 100, &tape, || true).err(),
        Some(SolveError::Numeric)
    );
    let other = Tape {
        pin: Ref::new(
            "two",
            tape.pin.issuer().clone(),
            Kind::Payload,
            "test-tape-v1",
            "1",
        )?,
        reads: std::cell::Cell::new(0),
    };
    assert_eq!(
        posterior.draws(1, 100, &other, || true).err(),
        Some(SolveError::Invalid)
    );
    assert_eq!(other.reads.get(), 0);
    assert_eq!(tape.reads.get(), 0);
    assert_eq!(
        posterior
            .draws(2, 100, &tape, || tape.reads.get() < 2)
            .err(),
        Some(SolveError::Cancelled)
    );
    assert_eq!(tape.reads.get(), 2);
    Ok(())
}

#[test]
fn old_only_revocation_discards_attempt_and_restarts_current_cold()
-> Result<(), Error> {
    let prior = Fixture::new("abc", true)?.model()?;
    let old = solve(&prior, 100, || true)?;
    for names in ["abc", "xyz"] {
        let mut batch = Fixture::new(names, true)?;
        next_cut(&mut batch, "current")?;
        let next = batch.model()?;
        let checks = std::cell::Cell::new(0);
        let result = old.refresh(
            &next,
            100,
            |g| {
                if g == &prior.projection().generation {
                    checks.set(checks.get() + 1);
                    return checks.get() < 8;
                }
                true
            },
            |_, _| true,
        )?;
        assert_eq!(checks.get(), 8);
        assert_eq!(
            result.components(),
            solve(&next, 100, || true)?.components()
        );
    }
    Ok(())
}

mod qualification;

#[test]
fn sparse_partition_search_matches_admitted_dense_birth_law()
-> Result<(), Error> {
    use li_inference::partitions::{Problem, Search, solve as partitions};

    // Compare the entire normalized law, independent of world ordering.
    for seed in 1..=16 {
        let mut batch = Fixture::new("dcba", true)?;
        let mut problem = Problem {
            size: 4,
            ..Problem::default()
        };
        for a in 0..4u16 {
            for b in a + 1..4u16 {
                let score = f64::from((seed * (a + 3) + b) % 17) - 8.0;
                problem.pairs.push((usize::from(a), usize::from(b), score));
                batch.add(
                    &format!("pair-{a}-{b}"),
                    FactorTable::new(
                        smallvec![u32::from(a), u32::from(b)],
                        smallvec![a + 1, b + 1],
                        (0..=a)
                            .flat_map(|x| {
                                (0..=b).map(
                                    move |y| if x == y { score } else { 0.0 },
                                )
                            })
                            .collect(),
                        vec![],
                    )?,
                    None,
                )?;
            }
        }
        let model = batch.model()?;
        let reference = solve(&model, 10_000, || true)?;
        let worlds = reference
            .complete()?
            .first()
            .ok_or("missing component")?
            .worlds();
        let report =
            partitions(&problem, Search::Exact { work: 10_000 }, || true)?;
        assert_eq!(worlds.len(), report.partitions.len());
        for world in worlds {
            let labels = world
                .values
                .iter()
                .map(|v| match v {
                    Value::Birth(label) => Ok(usize::from(*label)),
                    _ => Err("unexpected domain"),
                })
                .collect::<Result<Vec<_>, _>>()?;
            let actual = report
                .partitions
                .iter()
                .find(|row| row.labels == labels)
                .ok_or("missing world")?;
            assert!((actual.probability - world.weight).abs() < 1e-12);
        }
    }
    Ok(())
}

#[test]
fn certain_events_stay_in_range_over_all_fifty_two_birth_worlds()
-> Result<(), Error> {
    let model = Fixture::new("abcde", true)?.model()?;
    let posterior = solve(&model, 1000, || true)?;
    let worlds = posterior.complete()?.first().ok_or("component")?.worlds();
    assert_eq!(worlds.len(), 52);
    let first = pin(Kind::Observation, "a")?;
    assert_eq!(posterior.marginal(&first, &Value::Birth(0))?, 1.0);
    assert_eq!(posterior.co_reference(&first, &first)?, 1.0);
    Ok(())
}

#[test]
fn canonical_prefixes_save_work_on_eight_unconstrained_births()
-> Result<(), Error> {
    use li_inference::partitions::{Problem, Search, solve as partitions};

    let model = Fixture::new("abcdefgh", true)?.model()?;
    let problem = Problem {
        size: 8,
        ..Problem::default()
    };
    let work = 200_000;
    // The dense oracle charges 8 * 8! visits before support filtering.
    assert_eq!(solve(&model, work, || true).err(), Some(SolveError::Budget));
    let report = partitions(&problem, Search::Exact { work }, || true)?;
    let dense = solve(&model, 8 * 40_320, || true)?;
    let rows = dense.complete()?.first().ok_or("component")?.worlds();
    assert_eq!(report.partitions.len(), rows.len());
    assert_eq!(report.work, 160_877);
    assert_eq!(report.marginals.len(), 28);
    Ok(())
}
