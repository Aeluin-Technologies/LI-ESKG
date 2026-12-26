//! Reuse only independently normalized components with the same full inputs.
//! The outgoing result borrows only from the newly admitted model.

use std::cell::Cell;
use std::collections::BTreeMap;

use li_core::scoped::{Generation, Kind, Ref};
use li_factors::admission::{Domain, Model};

use super::{Component, Posterior, SolveError, World, enumerate};

impl Posterior<'_> {
    /// Update an exact posterior after a fresh admission. The host checks
    /// live authority on each generation and attests unchanged external
    /// conditioning (writer roster, selection grants, selectors including
    /// empty reads, index, definitions, numerical profile and dependencies
    /// outside the realized tables). Authorization checks and their counts
    /// are private host operations, never externally visible events.
    ///
    /// A different scope, inaccessible predecessor or incompatible pins
    /// force a cold solve. If only predecessor rights lapse, discard the
    /// attempt and restart cold once with fresh current authorization. Loss
    /// of current authority always cancels. Charge the cold work bound per
    /// attempt and reserve for one restart when enabling this method.
    /// The caller still fences publication and discards revoked results.
    pub fn refresh<'n>(
        &self,
        next: &'n Model,
        work: usize,
        authorized: impl Fn(&Generation) -> bool,
        compatible: impl Fn(&Generation, &Generation) -> bool,
    ) -> Result<Posterior<'n>, SolveError> {
        let current = &next.projection().generation;
        let old = &self.model.projection().generation;
        if !authorized(current) {
            return Err(SolveError::Cancelled);
        }
        if current.scope() != old.scope() ||
            (old != current && !authorized(old)) ||
            !compatible(old, current) ||
            self.model.projection().providers != next.projection().providers
        {
            return super::solve(next, work, || authorized(current));
        }
        let predecessor_lost = Cell::new(false);
        let check = || {
            if !authorized(current) {
                return false;
            }
            if old != current && !authorized(old) {
                predecessor_lost.set(true);
                return false;
            }
            true
        };
        if !check() {
            return if predecessor_lost.get() {
                super::solve(next, work, || authorized(current))
            } else {
                Err(SolveError::Cancelled)
            };
        }
        let prior = Prior {
            model: self.model,
            components: self
                .components
                .iter()
                .filter_map(|c| c.variables.first().map(|&r| (r, c)))
                .collect(),
        };
        match enumerate::solve(next, work, check, Some(&prior)) {
            Err(SolveError::Cancelled) if predecessor_lost.get() => {
                super::solve(next, work, || authorized(current))
            },
            result => result,
        }
    }
}

pub(super) struct Prior<'a> {
    model: &'a Model,
    components: BTreeMap<&'a Ref, &'a Component<'a>>,
}

impl<'a> Prior<'a> {
    pub(super) fn matching(
        &self,
        next: &Model,
        members: &[usize],
        factors: &[usize],
    ) -> Option<&'a Component<'a>> {
        // Exact membership in both cuts excludes joins and splits, including
        // changes to implicit shared birth and relation edges.
        let first = &next.domains().get(*members.first()?)?.variable;
        let previous = *self.components.get(first)?;
        if previous.members.len() != members.len() ||
            previous.factors.len() != factors.len()
        {
            return None;
        }
        let old = self.model.projection();
        let new = next.projection();
        for (&i, &j) in previous.members.iter().zip(members) {
            let domain = self.model.domains().get(i)?;
            if domain != next.domains().get(j)? {
                return None;
            }
            match domain.variable.kind() {
                Kind::Observation => {
                    if old.observations.get(i)? != new.observations.get(j)? {
                        return None;
                    }
                    for &provider in old.providers.keys() {
                        let group = (provider, domain.variable.clone());
                        if self.model.proposals().get(&group)? !=
                            next.proposals().get(&group)?
                        {
                            return None;
                        }
                    }
                },
                Kind::Relation => {
                    let a = i.checked_sub(old.observations.len())?;
                    let b = j.checked_sub(new.observations.len())?;
                    if old.relations.get(a)? != new.relations.get(b)? {
                        return None;
                    }
                },
                _ => return None,
            }
        }
        for (&i, &j) in previous.factors.iter().zip(factors) {
            let a = self.model.factors().get(i)?;
            let b = next.factors().get(j)?;
            let key = &a.plan.factor;
            let declaration = old.declarations.get(key)?;
            if key != &b.plan.factor ||
                declaration != new.declarations.get(key)? ||
                a.plan.axes != b.plan.axes ||
                a.allowed != b.allowed ||
                a.table.log_potentials() != b.table.log_potentials()
            {
                return None;
            }
            for root in &declaration.roots {
                if old.origins.get(root)? != new.origins.get(root)? {
                    return None;
                }
            }
        }
        Some(previous)
    }
}

/// Preserve canonical order and every mass bit. Rebind labels to new domains
/// so no past authority, obligation or borrowed value survives in the result.
pub(super) fn rebind<'n>(
    previous: &Component<'_>,
    domains: &[&'n Domain],
    check: &impl Fn() -> bool,
) -> Result<Vec<World<'n>>, SolveError> {
    let mut worlds = Vec::with_capacity(previous.worlds.len());
    let mut values = Vec::with_capacity(domains.len());
    for world in &previous.worlds {
        enumerate::live(check)?;
        let mut row = world.ordinal;
        values.clear();
        for domain in domains.iter().rev() {
            let k = domain.values.len();
            values
                .push(domain.values.get(row % k).ok_or(SolveError::Invalid)?);
            row /= k;
        }
        values.reverse();
        worlds.push(World {
            ordinal: world.ordinal,
            values: values.clone(),
            weight: world.weight,
        });
    }
    Ok(worlds)
}
