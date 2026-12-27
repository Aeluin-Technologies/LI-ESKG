//! Field-restricted heat baths for the private G1 comparison.
//!
//! While one field is active, each of its equal-value classes stays
//! intact and cannot join another class of the same value. Thus every
//! class and its update order can be frozen before the sweep.
use std::collections::BTreeMap;

use super::super::study::Statistics;
use super::{
    Categorical, Fallible, Invalid, Stream, Workspace, at, at_mut, check,
    literal,
};

struct Class {
    key: usize,
    members: Vec<usize>,
}

fn classes(
    state: &Workspace<'_>,
    field: usize,
    live: &impl Fn() -> bool,
) -> Fallible<Vec<Class>> {
    let mut groups = BTreeMap::new();
    let mut first = BTreeMap::new();
    for (i, row) in state.literal_rows.iter().enumerate() {
        check(live)?;
        if let Some(atom) = at(row, field)? {
            let start = *first.entry(atom.key).or_insert(i);
            let slot = at(&state.labels, i)?;
            groups
                .entry((start, slot))
                .or_insert_with(|| Class {
                    key: atom.key,
                    members: Vec::new(),
                })
                .members
                .push(i);
        }
    }
    let mut eligible = Vec::new();
    for ((start, _), group) in groups {
        if (2..=6).contains(&group.members.len()) {
            eligible.push((start, at(&group.members, 0)?, group));
        }
    }
    eligible.sort_unstable_by_key(|(start, i, _)| (*start, *i));
    Ok(eligible.into_iter().map(|(_, _, group)| group).collect())
}

/// Detach once. Between group updates only labels, sizes, counters and
/// occupancy are authoritative. The next ordinary pass rebuilds the rest.
fn detach(
    state: &mut Workspace<'_>,
    group: &Class,
) -> Fallible<(usize, Vec<literal::Row>)> {
    let previous = at(&state.labels, at(&group.members, 0)?)?;
    let mut rows = Vec::with_capacity(group.members.len());
    let counter = at_mut(&mut state.counters, previous)?;
    for &i in &group.members {
        if at(&state.labels, i)? != previous {
            return Err(Invalid);
        }
        let row = at(state.literal_rows, i)?;
        counter.change(row, false)?;
        rows.push(row);
    }
    let block = at_mut(&mut state.blocks, previous)?;
    block.size = block.size.checked_sub(rows.len()).ok_or(Invalid)?;
    if block.size == 0 {
        state.occupied = state.occupied.checked_sub(1).ok_or(Invalid)?;
    }
    Ok((previous, rows))
}

fn destinations(
    state: &mut Workspace<'_>,
    field: usize,
    key: usize,
    rows: &[literal::Row],
    live: &impl Fn() -> bool,
) -> Fallible<Categorical> {
    let mut birth = true;
    for (i, ((b, counter), log)) in state
        .blocks
        .iter()
        .zip(&state.counters)
        .zip(&mut state.mass)
        .enumerate()
    {
        if i.is_multiple_of(64) {
            check(live)?;
        }
        *log = f64::NEG_INFINITY;
        if b.size == 0 {
            if !birth {
                continue;
            }
            birth = false;
        } else if counter.contains(field, key)? {
            continue;
        }
        let mut delta = counter.group(rows)?;
        for size in b.size..b.size + rows.len() {
            delta += if size == 0 {
                at(&state.rates.birth, state.occupied)?
            } else {
                at(&state.rates.join, size)?
            };
        }
        *log = delta;
    }
    if birth {
        return Err(Invalid);
    }
    Categorical::scale(&mut state.mass)
}

pub(super) fn sweep(
    state: &mut Workspace<'_>,
    field: usize,
    rng: &mut Stream,
    stats: &mut Statistics,
    live: &impl Fn() -> bool,
) -> Fallible<()> {
    for group in classes(state, field, live)? {
        check(live)?;
        let (previous, rows) = detach(state, &group)?;
        let distribution = destinations(state, field, group.key, &rows, live)?;
        let slot = distribution.draw(&state.mass, rng);
        let isolated = state.blocks.get(previous).ok_or(Invalid)?.size == 0;
        let block = at_mut(&mut state.blocks, slot)?;
        let bin = rows.len().checked_sub(2).ok_or(Invalid)?;
        *at_mut(&mut stats.updates, bin)? += 1;
        if slot != previous && !(isolated && block.size == 0) {
            *at_mut(&mut stats.changes, bin)? += 1;
        }
        state.occupied += usize::from(block.size == 0);
        block.size += rows.len();
        let counter = at_mut(&mut state.counters, slot)?;
        for (&i, row) in group.members.iter().zip(rows) {
            counter.change(row, true)?;
            *at_mut(&mut state.labels, i)? = slot;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
