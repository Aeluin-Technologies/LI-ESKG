//! Draw one whole supported row per independent component, never one label
//! per occurrence. Version 1 uses the high 52 bits of a keyed uniform word.

use li_core::scoped::{Generation, Kind, Ref};
use li_factors::admission::{Model, Value};

use super::enumerate::live;
use super::{Posterior, SolveError};

/// Stream coordinate supplied to the approved tape implementation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DrawKey<'a> {
    /// Private generation binding, for validation of the authorized tape.
    pub generation: &'a Generation,
    /// First canonical variable of this permitted component, not a queue ID.
    pub component: &'a Ref,
    /// Zero-based sample coordinate, shared across independent components.
    pub ordinal: u32,
}

impl DrawKey<'_> {
    /// Domain separator and algorithm revision for stream derivation.
    pub const PROFILE: &'static str = "li/finite/joint-cdf52/v1";
}

/// Host-approved randomness. The host pins a payload reference to the tape,
/// generator and derivation version in the generation, and supplies
/// independent uniform words per profile, permitted component key and sample
/// ordinal. Private counters and epochs must never seed the visible stream.
pub trait DrawTape {
    /// Scoped replay reference, never raw entropy or credential material.
    fn reference(&self) -> &Ref;
    /// Return the deterministic word for this stream or fail closed.
    fn word(&self, key: DrawKey<'_>) -> Result<u64, SolveError>;
}

/// One coherent complete assignment, retaining birth blocks and relation
/// values.
#[derive(Debug, PartialEq)]
pub struct Draw<'a> {
    /// Zero-based position within this draw set.
    pub ordinal: u32,
    /// Equal sample weight 1/N. The row posterior is already in the sampling
    /// law.
    pub weight: f64,
    /// Canonical occurrence order followed by relation order.
    pub assignments: Vec<(&'a Ref, &'a Value)>,
}

/// Staged draws bound to all source and control dependencies of their parent.
pub struct Draws<'a> {
    model: &'a Model,
    tape: &'a Ref,
    samples: Vec<Draw<'a>>,
}

impl<'a> Draws<'a> {
    /// Parent manifest including run revision, domains and realized factors.
    pub fn model(&self) -> &'a Model {
        self.model
    }

    /// Exact tape revision used with [DrawKey::PROFILE].
    pub fn tape(&self) -> &'a Ref {
        self.tape
    }

    /// Complete draws, returned only after all components and checks succeed.
    pub fn samples(&self) -> &[Draw<'a>] {
        &self.samples
    }
}

impl Posterior<'_> {
    /// Stage complete joint draws, rejecting Outside mass and unrepresentable
    /// bins. Charge one scan of every supported assignment, then searches
    /// and assignments per sample. Counts must fit a positive u32.
    ///
    /// The finite uniform grid perturbs each cumulative cutoff by less than
    /// 2^-52 relative to the computed floating-point CDF. This is separate
    /// from summation, Monte Carlo, calibration and candidate-coverage error.
    /// The host checks the tape binding and fences release against revocation.
    pub fn draws<'a>(
        &'a self,
        count: usize,
        work: usize,
        tape: &'a impl DrawTape,
        check: impl Fn() -> bool,
    ) -> Result<Draws<'a>, SolveError> {
        live(&check)?;
        let n = u32::try_from(count).map_err(|_| SolveError::Budget)?;
        if n == 0 {
            return Err(SolveError::Invalid);
        }
        self.check_draw_budget(count, work)?;
        let generation = &self.model.projection().generation;
        let reference = tape.reference();
        if reference.kind() != Kind::Payload ||
            reference.tenant() != generation.scope().tenant()
        {
            return Err(SolveError::Invalid);
        }
        let mut distributions = Vec::with_capacity(self.components.len());
        for component in &self.components {
            let mut cdf = Vec::with_capacity(component.worlds.len());
            let mut sum = 0.0;
            let mut previous = 0.0;
            for (index, world) in component.worlds.iter().enumerate() {
                live(&check)?;
                if world.values.contains(&&Value::Outside) {
                    return Err(SolveError::Unresolved);
                }
                sum += world.weight;
                let bound = if index + 1 == component.worlds.len() {
                    1.0
                } else {
                    sum
                };
                // Refuse to silently erase even one positive-support row.
                let cutoff = (bound / f64::EPSILON).ceil() * f64::EPSILON;
                if cutoff <= previous || cutoff > 1.0 {
                    return Err(SolveError::Numeric);
                }
                cdf.push(cutoff);
                previous = cutoff;
            }
            distributions.push(cdf);
        }
        let mut samples = Vec::new();
        samples
            .try_reserve_exact(count)
            .map_err(|_| SolveError::Budget)?;
        let mut labels = vec![None; self.model.domains().len()];
        for ordinal in 0..n {
            for (component, cdf) in self.components.iter().zip(&distributions)
            {
                live(&check)?;
                let key = DrawKey {
                    generation,
                    component: component
                        .variables
                        .first()
                        .ok_or(SolveError::Invalid)?,
                    ordinal,
                };
                let word = tape.word(key)?;
                let unit =
                    f64::from_bits(1.0_f64.to_bits() | (word >> 12)) - 1.0;
                let row = cdf.partition_point(|&cutoff| cutoff <= unit);
                let world =
                    component.worlds.get(row).ok_or(SolveError::Invalid)?;
                for (&index, &value) in
                    component.members.iter().zip(&world.values)
                {
                    let label =
                        labels.get_mut(index).ok_or(SolveError::Invalid)?;
                    if label.replace(value).is_some() {
                        return Err(SolveError::Invalid);
                    }
                }
            }
            let mut assignments = Vec::with_capacity(labels.len());
            for (domain, label) in self.model.domains().iter().zip(&mut labels)
            {
                assignments.push((
                    &domain.variable,
                    label.take().ok_or(SolveError::Invalid)?,
                ));
            }
            samples.push(Draw {
                ordinal,
                weight: 1.0 / f64::from(n),
                assignments,
            });
        }
        live(&check)?;
        Ok(Draws {
            model: self.model,
            tape: reference,
            samples,
        })
    }

    fn check_draw_budget(
        &self,
        count: usize,
        mut remaining: usize,
    ) -> Result<(), SolveError> {
        for component in &self.components {
            let width = component.members.len();
            let rows = component.worlds.len();
            let search = usize::try_from(
                rows.checked_ilog2().ok_or(SolveError::Invalid)?,
            )
            .map_err(|_| SolveError::Budget)?;
            let scan = rows.checked_mul(width).ok_or(SolveError::Budget)?;
            remaining = width
                .checked_mul(2)
                .and_then(|n| n.checked_add(search + 2))
                .and_then(|n| n.checked_mul(count))
                .and_then(|n| n.checked_add(scan))
                .and_then(|n| remaining.checked_sub(n))
                .ok_or(SolveError::Budget)?;
        }
        Ok(())
    }
}
