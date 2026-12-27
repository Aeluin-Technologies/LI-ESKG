//! Exact finite worlds for admitted, closed factor graphs.
//!
//! The reference measure is counting measure over canonical worlds. A
//! nonuniform prior (including partition normalization by birth subset)
//! must be supplied as explicit factors. Every cross-variable dependency
//! except canonical birth numbering must appear in a declared table.
//! No hidden state, approximate boundary or sampling capability is implied.

#![deny(unsafe_code, missing_docs)]

mod draws;
mod enumerate;
pub(crate) mod mass;
mod reuse;

use std::collections::BTreeMap;

pub use draws::{Draw, DrawKey, DrawTape, Draws};
use li_core::scoped::{Kind, Ref};
use li_factors::admission::{Model, Value};
use thiserror::Error;

use self::mass::Mass;
use crate::BatchPosterior;

/// Failures of the finite profile.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Error)]
pub enum SolveError {
    /// A complete search proved that support is empty.
    #[error("infeasible")]
    Infeasible,
    /// Arithmetic or work bounds precluded a complete search.
    #[error("work limit")]
    Budget,
    /// A permitted weight cannot be represented.
    #[error("unrepresentable weight")]
    Numeric,
    /// The caller stopped work or invalidated the generation.
    #[error("cancelled")]
    Cancelled,
    /// A manifest reference, query or offset is inconsistent.
    #[error("invalid reference")]
    Invalid,
    /// Outside mass prevents a complete partition.
    #[error("unresolved allocation")]
    Unresolved,
    /// Marginals do not specify dependence.
    #[error("marginal result")]
    MarginalOnly,
}

/// A possible assignment in the order of its component's variables.
#[derive(Debug, PartialEq)]
pub struct World<'a> {
    /// Component-local row before hard exclusions, last axis fastest.
    pub ordinal: usize,
    /// Local values. Birth labels must never be compared across worlds.
    pub values: Vec<&'a Value>,
    /// Normalized within this component.
    pub weight: f64,
}

/// Exact component distribution. Components multiply independently.
#[derive(Debug, PartialEq)]
pub struct Component<'a> {
    members: Vec<usize>,
    factors: Vec<usize>,
    variables: Vec<&'a Ref>,
    worlds: Vec<World<'a>>,
}

impl<'a> Component<'a> {
    /// Ordered variable references.
    pub fn variables(&self) -> &[&'a Ref] {
        &self.variables
    }

    /// Canonical supported alternatives, including relation states.
    pub fn worlds(&self) -> &[World<'a>] {
        &self.worlds
    }
}

/// A private staged result. The host must fence any release separately.
#[derive(Debug)]
pub struct Posterior<'a> {
    model: &'a Model,
    components: Vec<Component<'a>>,
}

/// Feasible identity proposal only, without allocation or relation promotion.
#[derive(Debug, Default)]
pub struct Action<'a> {
    /// One fresh identity is required per block.
    pub births: BTreeMap<u16, Vec<&'a Ref>>,
    /// Occurrence to represented reference.
    pub assignments: BTreeMap<&'a Ref, &'a Ref>,
    /// Occurrences classified as noise.
    pub noise: Vec<&'a Ref>,
}

impl BatchPosterior {
    /// Legacy marginals cannot be inverted into a joint distribution.
    pub fn complete(&self) -> Result<&[Component<'_>], SolveError> {
        Err(SolveError::MarginalOnly)
    }
}

impl<'a> Posterior<'a> {
    /// Realized tables, generation and all dependency pins.
    pub fn model(&self) -> &'a Model {
        self.model
    }

    /// Joint law in product form. Outside values are unresolved.
    pub fn components(&self) -> &[Component<'a>] {
        &self.components
    }

    /// Refuse a complete partition if any positive mass remains outside.
    pub fn complete(&self) -> Result<&[Component<'a>], SolveError> {
        if self
            .components
            .iter()
            .flat_map(|c| &c.worlds)
            .any(|w| w.values.contains(&&Value::Outside))
        {
            return Err(SolveError::Unresolved);
        }
        Ok(&self.components)
    }

    fn locate(
        &self,
        variable: &Ref,
    ) -> Result<(&Component<'a>, usize), SolveError> {
        self.components
            .iter()
            .find_map(|component| {
                component
                    .variables
                    .iter()
                    .position(|v| *v == variable)
                    .map(|i| (component, i))
            })
            .ok_or(SolveError::Invalid)
    }

    /// Sum supported worlds matching a single named state.
    pub fn marginal(
        &self,
        variable: &Ref,
        value: &Value,
    ) -> Result<f64, SolveError> {
        let (component, i) = self.locate(variable)?;
        if !self
            .model
            .domains()
            .iter()
            .any(|d| d.variable == *variable && d.values.contains(value))
        {
            return Err(SolveError::Invalid);
        }
        let mut event = Mass::default();
        for world in &component.worlds {
            if world.values.get(i) == Some(&value) {
                event.add(world.weight);
            }
        }
        event.probability()
    }

    /// Duplicate probability, treating noise as having no referent.
    /// No duplicate claim is derived from shared Outside markers.
    pub fn co_reference(
        &self,
        left: &Ref,
        right: &Ref,
    ) -> Result<f64, SolveError> {
        if left.kind() != Kind::Observation ||
            right.kind() != Kind::Observation
        {
            return Err(SolveError::Invalid);
        }
        let (a, i) = self.locate(left)?;
        let (b, j) = self.locate(right)?;
        let mut event = Mass::default();
        if std::ptr::eq(a, b) {
            for w in &a.worlds {
                let x = w.values.get(i).ok_or(SolveError::Invalid)?;
                let y = w.values.get(j).ok_or(SolveError::Invalid)?;
                if matches!(x, Value::Outside) || matches!(y, Value::Outside) {
                    return Err(SolveError::Unresolved);
                }
                if x == y && !matches!(x, Value::Noise) {
                    event.add(w.weight);
                }
            }
        } else {
            // Birth-capable occurrences are always in one component.
            let mut mass = BTreeMap::<_, Mass>::new();
            for w in &a.worlds {
                match w.values.get(i).ok_or(SolveError::Invalid)? {
                    Value::Outside => return Err(SolveError::Unresolved),
                    Value::Existing(id) => {
                        mass.entry(id).or_default().add(w.weight);
                    },
                    _ => (),
                }
            }
            for w in &b.worlds {
                match w.values.get(j).ok_or(SolveError::Invalid)? {
                    Value::Outside => return Err(SolveError::Unresolved),
                    Value::Existing(id) => {
                        if let Some(p) = mass.get(id) {
                            let contribution = p.probability()? * w.weight;
                            if contribution == 0.0 {
                                return Err(SolveError::Numeric);
                            }
                            event.add(contribution);
                        }
                    },
                    _ => (),
                }
            }
        }
        event.probability()
    }

    /// Whole-assignment 0/1 loss with abstention cost 1/2. Sum over
    /// hypothetical relations before choosing. Abstain on ties, unavailable
    /// allocations or a numerical margin within 1e-10 of the threshold.
    pub fn action(&self) -> Option<Action<'a>> {
        let mut action = Action::default();
        let mut joint = 1.0;
        for component in self.complete().ok()? {
            let count = component
                .variables
                .iter()
                .take_while(|r| r.kind() == Kind::Observation)
                .count();
            // The assignment prefix is contiguous in lexical world order.
            let mut rows = component.worlds.iter().peekable();
            let mut best = None;
            let mut maximum = 0.0;
            while let Some(row) = rows.next() {
                let identity = row.values.get(..count)?;
                let mut mass = row.weight;
                while rows
                    .peek()
                    .is_some_and(|r| r.values.get(..count) == Some(identity))
                {
                    mass += rows.next()?.weight;
                }
                if mass > maximum {
                    best = Some(identity);
                    maximum = mass;
                }
            }
            joint *= maximum;
            if joint <= 0.5 + 1e-10 {
                return None;
            }
            for (&reference, value) in component.variables.iter().zip(best?) {
                match value {
                    Value::Birth(label) => action
                        .births
                        .entry(*label)
                        .or_default()
                        .push(reference),
                    Value::Existing(id) => {
                        action.assignments.insert(reference, id);
                    },
                    Value::Noise => action.noise.push(reference),
                    _ => return None,
                }
            }
        }
        Some(action)
    }
}

/// Solve exactly or refuse. Work is charged per Cartesian row for each
/// variable, factor and table axis. The sum of row widths bounds retained
/// value references. The host bounds admitted metadata separately.
pub fn solve(
    model: &Model,
    work: usize,
    check: impl Fn() -> bool,
) -> Result<Posterior<'_>, SolveError> {
    enumerate::solve(model, work, check, None)
}
