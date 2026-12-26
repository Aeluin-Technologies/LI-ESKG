//! Iterative component scheduling and checked row-major enumeration.

use std::collections::{BTreeMap, BTreeSet};

use li_factors::admission::{Domain, Emission, Model, Value};

use super::{Component, Posterior, SolveError, World};

pub(super) fn live(check: &impl Fn() -> bool) -> Result<(), SolveError> {
    if check() {
        Ok(())
    } else {
        Err(SolveError::Cancelled)
    }
}

#[derive(Default)]
struct Links {
    neighbors: Vec<usize>,
    factors: Vec<usize>,
}

fn link(nodes: &mut [Links], a: usize, b: usize) -> Result<(), SolveError> {
    nodes
        .get_mut(a)
        .ok_or(SolveError::Invalid)?
        .neighbors
        .push(b);
    nodes
        .get_mut(b)
        .ok_or(SolveError::Invalid)?
        .neighbors
        .push(a);
    Ok(())
}

fn graph(
    model: &Model,
    check: &impl Fn() -> bool,
) -> Result<Vec<Links>, SolveError> {
    let mut nodes: Vec<_> =
        model.domains().iter().map(|_| Links::default()).collect();
    let mut birth = None;
    let mut indices = BTreeMap::new();
    for (i, d) in model.domains().iter().enumerate() {
        live(check)?;
        indices.insert(&d.variable, i);
        if d.values.iter().any(|v| matches!(v, Value::Birth(_))) {
            if let Some(first) = birth {
                link(&mut nodes, first, i)?;
            } else {
                birth = Some(i);
            }
        }
    }
    for r in &model.projection().relations {
        let i = *indices.get(&r.variable).ok_or(SolveError::Invalid)?;
        for role in &r.roles {
            link(
                &mut nodes,
                i,
                *indices.get(role).ok_or(SolveError::Invalid)?,
            )?;
        }
    }
    for (index, f) in model.factors().iter().enumerate() {
        live(check)?;
        let (&first, rest) = f
            .table
            .variables()
            .split_first()
            .ok_or(SolveError::Invalid)?;
        let a = usize::try_from(first).map_err(|_| SolveError::Invalid)?;
        nodes
            .get_mut(a)
            .ok_or(SolveError::Invalid)?
            .factors
            .push(index);
        for &axis in rest {
            link(
                &mut nodes,
                a,
                usize::try_from(axis).map_err(|_| SolveError::Invalid)?,
            )?;
        }
    }
    Ok(nodes)
}

pub(super) fn solve<'a>(
    model: &'a Model,
    mut work: usize,
    check: impl Fn() -> bool,
    prior: Option<&super::reuse::Prior<'_>>,
) -> Result<Posterior<'a>, SolveError> {
    live(&check)?;
    let nodes = graph(model, &check)?;
    let mut seen = BTreeSet::new();
    let mut components = Vec::new();
    for i in 0..nodes.len() {
        if !seen.insert(i) {
            continue;
        }
        let mut pending = vec![i];
        let mut members = Vec::new();
        let mut factors = Vec::new();
        while let Some(index) = pending.pop() {
            live(&check)?;
            members.push(index);
            let node = nodes.get(index).ok_or(SolveError::Invalid)?;
            factors.extend_from_slice(&node.factors);
            for &next in &node.neighbors {
                if seen.insert(next) {
                    pending.push(next);
                }
            }
        }
        members.sort_unstable();
        factors.sort_unstable();
        let domains = members
            .iter()
            .map(|&i| model.domains().get(i).ok_or(SolveError::Invalid))
            .collect::<Result<Vec<_>, _>>()?;
        let tables = factors
            .iter()
            .map(|&i| {
                let f = model.factors().get(i).ok_or(SolveError::Invalid)?;
                Table::compile(f, &members)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let rows = domains
            .iter()
            .try_fold(1usize, |n, d| n.checked_mul(d.values.len()))
            .ok_or(SolveError::Budget)?;
        let width = tables
            .iter()
            .try_fold(domains.len(), |n, t| {
                n.checked_add(1)?.checked_add(t.axes.len())
            })
            .ok_or(SolveError::Budget)?;
        work = rows
            .checked_mul(width)
            .and_then(|cost| work.checked_sub(cost))
            .ok_or(SolveError::Budget)?;
        let reusable = prior
            .and_then(|previous| previous.matching(model, &members, &factors));
        let worlds = match reusable {
            Some(component) => {
                super::reuse::rebind(component, &domains, &check)?
            },
            None => enumerate(&domains, &tables, rows, &check)?,
        };
        components.push(Component {
            members,
            factors,
            variables: domains.iter().map(|d| &d.variable).collect(),
            worlds,
        });
    }
    live(&check)?;
    Ok(Posterior { model, components })
}

struct Table<'a> {
    factor: &'a Emission,
    axes: Vec<usize>,
}

impl<'a> Table<'a> {
    fn compile(
        factor: &'a Emission,
        members: &[usize],
    ) -> Result<Self, SolveError> {
        let axes = factor
            .table
            .variables()
            .iter()
            .map(|&axis| {
                let index =
                    usize::try_from(axis).map_err(|_| SolveError::Invalid)?;
                members
                    .binary_search(&index)
                    .map_err(|_| SolveError::Invalid)
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self { factor, axes })
    }

    fn offset(&self, state: &[usize]) -> Result<usize, SolveError> {
        self.axes
            .iter()
            .zip(self.factor.table.cardinalities())
            .try_fold(0usize, |n, (&axis, &k)| {
                let value = *state.get(axis).ok_or(SolveError::Invalid)?;
                n.checked_mul(usize::from(k))
                    .and_then(|n| n.checked_add(value))
                    .ok_or(SolveError::Invalid)
            })
    }
}

fn enumerate<'a>(
    domains: &[&'a Domain],
    tables: &[Table<'_>],
    rows: usize,
    check: &impl Fn() -> bool,
) -> Result<Vec<World<'a>>, SolveError> {
    let mut worlds = Vec::new();
    let mut peak = f64::NEG_INFINITY;
    let mut state = vec![0usize; domains.len()];
    let mut offsets = vec![0usize; tables.len()];
    let mut values = Vec::new();
    'world: for ordinal in 0..rows {
        let mut row = ordinal;
        live(check)?;
        for (domain, index) in domains.iter().zip(&mut state).rev() {
            let k = domain.values.len();
            *index = row % k;
            row /= k;
        }
        let mut next = 0u16;
        values.clear();
        for (domain, &index) in domains.iter().zip(&state) {
            let value = domain.values.get(index).ok_or(SolveError::Invalid)?;
            if let Value::Birth(label) = value {
                if *label > next {
                    continue 'world;
                }
                if *label == next {
                    next = next.checked_add(1).ok_or(SolveError::Budget)?;
                }
            }
            values.push(value);
        }
        // Check all exclusions before arithmetic. A forbidden row cannot
        // cause an overflow in a soft factor or acquire mass from a reward.
        for (table, offset) in tables.iter().zip(&mut offsets) {
            *offset = table.offset(&state)?;
            if !*table
                .factor
                .allowed
                .get(*offset)
                .ok_or(SolveError::Invalid)?
            {
                continue 'world;
            }
        }
        let mut score = 0.0;
        for (table, &offset) in tables.iter().zip(&offsets) {
            score += table
                .factor
                .table
                .log_potentials()
                .get(offset)
                .ok_or(SolveError::Invalid)?;
        }
        if !score.is_finite() {
            return Err(SolveError::Numeric);
        }
        peak = peak.max(score);
        worlds.push(World {
            ordinal,
            values: values.clone(),
            weight: score,
        });
    }
    if worlds.is_empty() {
        return Err(SolveError::Infeasible);
    }
    let mut sum = 0.0;
    for world in &mut worlds {
        live(check)?;
        world.weight = (world.weight - peak).exp();
        sum += world.weight;
    }
    let mut total = 0.0;
    for world in &mut worlds {
        live(check)?;
        world.weight /= sum;
        if !world.weight.is_finite() || world.weight <= 0.0 {
            return Err(SolveError::Numeric);
        }
        total += world.weight;
    }
    if (total - 1.0).abs() > 1e-10 {
        return Err(SolveError::Numeric);
    }
    Ok(worlds)
}
