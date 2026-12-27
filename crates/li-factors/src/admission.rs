//! Opt-in finite model admission on a host-authorized projection.
//!
//! The host authenticates the complete selector, transformation and obligation
//! closure behind each pin. Only flattened independent innovations are
//! accepted. Dependent channels must be modeled together in one table. This
//! boundary cannot confine arbitrary callbacks or authorize publication.

#![deny(missing_docs)]

mod ancestry;

use std::collections::{BTreeMap, BTreeSet};

pub use ancestry::admit_with_ancestry;
use li_core::scoped::{Generation, Kind, Ref};
use li_core::{ProviderArtifact, ProviderId};
use thiserror::Error;

use crate::{FactorProvider, FactorTable};

/// Stable rejection categories without provider output or sensitive IDs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum AdmissionError {
    /// The authorized batch, provider set or candidate coverage is
    /// inconsistent.
    #[error("bad projection")]
    Projection,
    /// The requested capability is missing.
    #[error("unsupported provider")]
    Unsupported,
    /// The provider failed or emitted an unexpected factor.
    #[error("invalid provider response")]
    Provider,
    /// Missing, conflicting or recycled innovation.
    #[error("invalid lineage")]
    Lineage,
    /// Invalid tensor layout, semantics or support.
    #[error("invalid table")]
    Table,
    /// Checked allocation or work bound exceeded.
    #[error("admission budget exceeded")]
    Budget,
    /// The host invalidated this generation or cancelled work.
    #[error("cancelled")]
    Cancelled,
}

/// Aggregate bounds on proposals before deduplication and dense data.
/// Host confinement must separately bound metadata and callback allocations.
#[derive(Clone, Copy, Debug)]
pub struct Budget {
    /// Raw identity suggestions.
    pub proposals: usize,
    /// Total labels across variable domains, including birth ordinals.
    pub labels: usize,
    /// Total cells across all tables.
    pub cells: usize,
    /// Bytes for log potentials and one support byte per cell.
    pub tensor_bytes: usize,
}

impl Budget {
    /// Returns the checked cell count or refuses zero axes and excess cost.
    pub fn check_shape(&self, shape: &[u16]) -> Result<usize, AdmissionError> {
        if shape.is_empty() || shape.contains(&0) {
            return Err(AdmissionError::Table);
        }
        let count = shape.iter().try_fold(1usize, |n, &k| {
            n.checked_mul(usize::from(k)).ok_or(AdmissionError::Budget)
        })?;
        let mut available = *self;
        available.reserve(count)?;
        Ok(count)
    }

    fn reserve(&mut self, count: usize) -> Result<(), AdmissionError> {
        let bytes = count
            .checked_mul(size_of::<f64>() + size_of::<bool>())
            .ok_or(AdmissionError::Budget)?;
        self.cells = self
            .cells
            .checked_sub(count)
            .ok_or(AdmissionError::Budget)?;
        self.tensor_bytes = self
            .tensor_bytes
            .checked_sub(bytes)
            .ok_or(AdmissionError::Budget)?;
        Ok(())
    }
}

/// Caller-approved representation of gate misses.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Gate {
    /// The host has certified exhaustive coverage.
    Complete,
    /// Misses are retained as an explicit aggregate with unresolved
    /// allocation.
    WithOutside,
}

/// Occurrence-level alternatives and authorized, time-valid alias map.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Occurrence {
    /// Stable observation revision.
    pub observation: Ref,
    /// Approved proposal to canonical identity mapping.
    pub aliases: BTreeMap<Ref, Ref>,
    /// Coverage contract.
    pub gate: Gate,
    /// Permit membership in a new identity block.
    pub birth: bool,
    /// Permit no referent.
    pub noise: bool,
}

/// A binary, hypothetical predicate over ordered observation roles.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Relation {
    /// Scoped relation revision binding validity and role ordinals.
    pub variable: Ref,
    /// Pinned predicate definition.
    pub predicate: Ref,
    /// Ordered endpoints, preserving repeated occurrences.
    pub roles: Vec<Ref>,
}

/// Statistical interpretation of the table.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Term {
    /// Hard support only. No numerical vote.
    Constraint,
    /// Explicit finite-world prior.
    Prior,
    /// Evidence likelihood.
    Likelihood,
    /// Evidence likelihood ratio.
    Ratio,
    /// Conditional compatibility energy.
    Energy,
    /// A reviewed posterior transform removing the source prior.
    PosteriorTransform,
}

/// Independently pinned contract for one table.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Declaration {
    /// Provider authorized for this factor.
    pub provider: ProviderId,
    /// Ordered variable references, last varying fastest.
    pub axes: Vec<Ref>,
    /// Mode of use of the evidence.
    pub term: Term,
    /// Reviewed model revision binding conditioning, calibration, validity,
    /// assumptions, transforms, selection dependencies and obligations.
    pub model: Ref,
    /// Complete non-feedback innovation closure including prior summaries.
    pub roots: Vec<Ref>,
}

/// Trusted generation input, containing only permitted resources.
/// The caller authenticates pins and excludes causal feedback before entry.
#[derive(Clone, Debug)]
pub struct Projection {
    /// Pinned generation including selectors, policies and budgets.
    pub generation: Generation,
    /// Exactly one entry per sealed occurrence.
    pub observations: Vec<Occurrence>,
    /// Optional binary relation variables.
    pub relations: Vec<Relation>,
    /// Required provider artifacts, including candidate-only providers.
    /// All four provenance fields must be nonzero for ledger acceptance.
    pub providers: BTreeMap<ProviderId, ProviderArtifact>,
    /// Host-authenticated root selector to original innovation. Each original
    /// maps to itself. Copies under other issuers must map to that original.
    /// The host flattens transforms with multiple inputs into distinct roots
    /// and excludes feedback before submitting this projection.
    pub origins: BTreeMap<Ref, Ref>,
    /// All required factors and their trusted lineage.
    pub declarations: BTreeMap<Ref, Declaration>,
}

/// A local value. Birth ordinals have meaning only within one canonical world.
#[derive(Debug, Clone, Eq, PartialEq)]
pub enum Value {
    /// One authorized reference.
    Existing(Ref),
    /// Restricted growth label, starting at zero.
    Birth(u16),
    /// Omitted allocation, never an identity label.
    Outside,
    /// No relevant referent.
    Noise,
    /// Absence or presence of a hypothetical predicate.
    Relation(bool),
}

/// A frozen, ordered axis. Equality compares full references and values.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct Domain {
    /// Observation or relation.
    pub variable: Ref,
    /// Exact state order.
    pub values: Vec<Value>,
}

/// Provider sizing request, echoed by the actual response.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct Plan {
    /// Generation of the input.
    pub generation: Generation,
    /// Pinned factor declaration.
    pub factor: Ref,
    /// Actual domain order, including all labels.
    pub axes: Vec<Domain>,
}

/// Realized values and Boolean support remain distinct.
#[derive(Debug)]
pub struct Emission {
    /// Exact declared layout.
    pub plan: Plan,
    /// Dense row-major log weights.
    pub table: FactorTable,
    /// Allowed cells in the same order.
    pub allowed: Vec<bool>,
}

/// Opt-in provider protocol. The driver visits each occurrence and factor
/// exactly once. A missing group must be reported as a failure.
pub trait ScopedProvider: Send + Sync {
    /// Propose only approved aliases. An empty group is explicit.
    fn candidates(
        &self,
        generation: &Generation,
        observation: &Ref,
        remaining: usize,
    ) -> Result<Vec<Ref>, AdmissionError>;
    /// Declare axes before allocating any dense cells.
    fn plan(
        &self,
        generation: &Generation,
        factor: &Ref,
        domains: &[Domain],
    ) -> Result<Plan, AdmissionError>;
    /// Emit one previously accepted plan.
    fn emit(&self, plan: &Plan) -> Result<Emission, AdmissionError>;
}

/// Checked, immutable manifest retaining all component influences.
#[derive(Debug)]
pub struct Model {
    projection: Projection,
    domains: Vec<Domain>,
    factors: Vec<Emission>,
    proposals: BTreeMap<(ProviderId, Ref), Vec<Ref>>,
}

impl Model {
    /// Complete authenticated inputs, including nonincident dependencies.
    pub fn projection(&self) -> &Projection {
        &self.projection
    }

    /// Canonical occurrence order followed by relation order.
    pub fn domains(&self) -> &[Domain] {
        &self.domains
    }

    /// Realized tables ordered by factor reference.
    pub fn factors(&self) -> &[Emission] {
        &self.factors
    }

    /// Provider groups before alias collapse, including empty selections.
    pub fn proposals(&self) -> &BTreeMap<(ProviderId, Ref), Vec<Ref>> {
        &self.proposals
    }
}

impl Projection {
    /// Check the sealed projection before journal acceptance or callbacks.
    /// This checks the roster, occurrence and factor references, canonical
    /// aliases and innovation ownership. The host still authenticates the
    /// generation and authorizes every input. [admit] repeats these checks
    /// and validates the realized provider responses and budgets.
    ///
    /// # Errors
    ///
    /// Returns [AdmissionError::Projection] for malformed membership or pins,
    /// or [AdmissionError::Lineage] for invalid or overlapping innovations.
    pub fn validate(&self) -> Result<(), AdmissionError> {
        let tenant = self.generation.scope().tenant();
        let scoped = |r: &Ref, kind| r.kind() == kind && r.tenant() == tenant;
        let mut keys = BTreeSet::new();
        let mut variables = BTreeSet::new();
        let mut canonical = BTreeMap::new();
        if self.observations.is_empty() || self.providers.is_empty() {
            return Err(AdmissionError::Projection);
        }
        for (&id, artifact) in &self.providers {
            if id != artifact.provider ||
                id.0 == 0 ||
                artifact.schema.0 == 0 ||
                artifact.model_version == 0 ||
                artifact.calibration_id == 0
            {
                return Err(AdmissionError::Projection);
            }
        }
        for item in &self.observations {
            let r = &item.observation;
            if !scoped(r, Kind::Observation) ||
                !keys.insert((r.issuer(), r.key()))
            {
                return Err(AdmissionError::Projection);
            }
            variables.insert(r);
            for (alias, target) in &item.aliases {
                for id in [alias, target] {
                    if !scoped(id, Kind::Identity) ||
                        canonical
                            .insert((id.issuer(), id.key()), (id, target))
                            .is_some_and(|previous| {
                                previous != (id, target)
                            })
                    {
                        return Err(AdmissionError::Projection);
                    }
                }
            }
        }
        keys.clear();
        for relation in &self.relations {
            let r = &relation.variable;
            if !scoped(r, Kind::Relation) ||
                !keys.insert((r.issuer(), r.key())) ||
                !scoped(&relation.predicate, Kind::Definition) ||
                relation.roles.is_empty() ||
                relation.roles.iter().any(|id| {
                    id.kind() != Kind::Observation || !variables.contains(id)
                })
            {
                return Err(AdmissionError::Projection);
            }
            variables.insert(r);
        }
        keys.clear();
        for (selector, original) in &self.origins {
            if !scoped(selector, Kind::Root) ||
                !keys.insert((selector.issuer(), selector.key())) ||
                self.origins.get(original) != Some(original)
            {
                return Err(AdmissionError::Lineage);
            }
        }
        let mut consumed = BTreeSet::new();
        keys.clear();
        for (factor, declaration) in &self.declarations {
            if !scoped(factor, Kind::Factor) ||
                !keys.insert((factor.issuer(), factor.key())) ||
                !scoped(&declaration.model, Kind::Model) ||
                !self.providers.contains_key(&declaration.provider) ||
                declaration.axes.is_empty() ||
                declaration.axes.iter().any(|r| !variables.contains(r)) ||
                declaration.axes.iter().collect::<BTreeSet<_>>().len() !=
                    declaration.axes.len()
            {
                return Err(AdmissionError::Projection);
            }
            if declaration.roots.is_empty() &&
                !matches!(declaration.term, Term::Prior | Term::Constraint)
            {
                return Err(AdmissionError::Lineage);
            }
            for root in &declaration.roots {
                let original =
                    self.origins.get(root).ok_or(AdmissionError::Lineage)?;
                if !crate::checks::independent(
                    !consumed.insert(original),
                    false,
                ) {
                    return Err(AdmissionError::Lineage);
                }
            }
        }
        Ok(())
    }
}

fn live(check: &impl Fn() -> bool) -> Result<(), AdmissionError> {
    if check() {
        Ok(())
    } else {
        Err(AdmissionError::Cancelled)
    }
}

/// Validate a complete batch, collect canonical proposals, size every tensor,
/// then emit and revalidate. No partial model escapes on failure.
/// This flat path trusts the host to exclude feedback and verify ancestry.
/// Use [admit_with_ancestry] to validate attested predecessor lists locally.
/// The host must fence publication separately and confine provider execution.
pub fn admit(
    mut projection: Projection,
    providers: &BTreeMap<ProviderId, &dyn FactorProvider>,
    mut budget: Budget,
    check: impl Fn() -> bool,
) -> Result<Model, AdmissionError> {
    live(&check)?;
    projection.validate()?;
    if providers.keys().ne(projection.providers.keys()) {
        return Err(AdmissionError::Projection);
    }
    let mut scoped = BTreeMap::new();
    for (&id, provider) in providers {
        live(&check)?;
        let artifact = provider.artifact();
        if projection.providers.get(&id) != Some(&artifact) {
            return Err(AdmissionError::Projection);
        }
        scoped
            .insert(id, provider.scoped().ok_or(AdmissionError::Unsupported)?);
    }
    projection
        .observations
        .sort_by(|a, b| a.observation.cmp(&b.observation));
    projection
        .relations
        .sort_by(|a, b| a.variable.cmp(&b.variable));
    let mut proposals = BTreeMap::new();
    let mut domains = Vec::new();
    let mut birth_count = 0u16;
    budget.labels = projection
        .relations
        .len()
        .checked_mul(2)
        .and_then(|n| budget.labels.checked_sub(n))
        .ok_or(AdmissionError::Budget)?;
    for item in &projection.observations {
        let mut identities = BTreeSet::new();
        for (&id, provider) in &scoped {
            live(&check)?;
            let group = provider.candidates(
                &projection.generation,
                &item.observation,
                budget.proposals,
            )?;
            budget.proposals = budget
                .proposals
                .checked_sub(group.len())
                .ok_or(AdmissionError::Budget)?;
            for alias in &group {
                identities.insert(
                    item.aliases
                        .get(alias)
                        .ok_or(AdmissionError::Projection)?,
                );
            }
            proposals.insert((id, item.observation.clone()), group);
        }
        if item.gate == Gate::Complete &&
            item.aliases.values().any(|r| !identities.contains(r))
        {
            return Err(AdmissionError::Projection);
        }
        let births = if item.birth {
            birth_count =
                birth_count.checked_add(1).ok_or(AdmissionError::Budget)?;
            birth_count
        } else {
            0
        };
        let other = usize::from(births) +
            usize::from(item.noise) +
            usize::from(item.gate == Gate::WithOutside);
        budget.labels = budget
            .labels
            .checked_sub(identities.len())
            .and_then(|n| n.checked_sub(other))
            .ok_or(AdmissionError::Budget)?;
        let mut values: Vec<_> = identities
            .into_iter()
            .cloned()
            .map(Value::Existing)
            .collect();
        values.extend((0..births).map(Value::Birth));
        if item.gate == Gate::WithOutside {
            values.push(Value::Outside);
        }
        if item.noise {
            values.push(Value::Noise);
        }
        if values.is_empty() || values.len() > usize::from(u16::MAX) {
            return Err(AdmissionError::Table);
        }
        domains.push(Domain {
            variable: item.observation.clone(),
            values,
        });
    }
    domains.extend(projection.relations.iter().map(|r| Domain {
        variable: r.variable.clone(),
        values: vec![Value::Relation(false), Value::Relation(true)],
    }));
    let mut plans = Vec::new();
    for (factor, declaration) in &projection.declarations {
        live(&check)?;
        let provider = scoped
            .get(&declaration.provider)
            .ok_or(AdmissionError::Projection)?;
        let plan = provider.plan(&projection.generation, factor, &domains)?;
        if plan.generation != projection.generation ||
            plan.factor != *factor ||
            plan.axes.iter().map(|d| &d.variable).ne(&declaration.axes)
        {
            return Err(AdmissionError::Table);
        }
        let mut variables = Vec::new();
        let mut shape = Vec::new();
        for axis in &plan.axes {
            let index = domains
                .iter()
                .position(|d| d == axis)
                .ok_or(AdmissionError::Table)?;
            variables.push(
                u32::try_from(index).map_err(|_| AdmissionError::Budget)?,
            );
            shape.push(
                u16::try_from(axis.values.len())
                    .map_err(|_| AdmissionError::Budget)?,
            );
        }
        let cells = budget.check_shape(&shape)?;
        budget.reserve(cells)?;
        plans.push((
            provider,
            plan,
            variables,
            shape,
            cells,
            declaration.term,
        ));
    }
    let mut factors = Vec::new();
    for (provider, plan, variables, shape, cells, term) in plans {
        live(&check)?;
        let emission = provider.emit(&plan)?;
        let table = &emission.table;
        if emission.plan != plan ||
            table.variables() != variables ||
            table.cardinalities() != shape ||
            emission.allowed.len() != cells ||
            !table.contributions().is_empty() ||
            (term == Term::Constraint &&
                table.log_potentials().iter().any(|&v| v != 0.0)) ||
            (term != Term::Constraint && emission.allowed.contains(&false))
        {
            return Err(AdmissionError::Table);
        }
        factors.push(emission);
    }
    live(&check)?;
    Ok(Model {
        projection,
        domains,
        factors,
        proposals,
    })
}
