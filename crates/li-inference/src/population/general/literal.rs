//! Dirichlet moments on a bounded observable, conditional on presence.
//! The base mass is a row offset. Only within-block reinforcement changes
//! odds.
use std::collections::BTreeMap;

use li_core::dependence::Scenario;

use super::{Fallible, Invalid, Law, Numeric, at_mut, check};

/// Two optional prefixes. A present string emits at most three scalars,
/// with a stop when shorter. Null carries no observation of this field.
pub type Prefixes = [Option<String>; 2];

#[derive(Default)]
struct Position {
    counts: BTreeMap<Option<char>, usize>,
    total: usize,
}

type Alphabet = [[Position; 3]; 2];

fn symbols(value: &str) -> Fallible<impl Iterator<Item = Option<char>> + '_> {
    if value.chars().nth(3).is_some() {
        return Err(Invalid);
    }
    Ok(value.chars().map(Some).chain([None]).take(3))
}

fn fit(training: &[Prefixes], live: &impl Fn() -> bool) -> Fallible<Alphabet> {
    let mut alphabet = Alphabet::default();
    for row in training {
        check(live)?;
        for (field, positions) in row.iter().zip(&mut alphabet) {
            if let Some(value) = field {
                for (symbol, position) in symbols(value)?.zip(positions) {
                    position.total += 1;
                    *position.counts.entry(symbol).or_default() += 1;
                }
            }
        }
    }
    Ok(alphabet)
}

#[derive(Clone, Copy)]
pub(super) struct Atom {
    pub(super) key: usize,
    pub(super) base: f64,
}

pub(super) type Row = [Option<Atom>; 2];

pub(super) fn compile(
    training: &[Prefixes],
    roster: &[Prefixes],
    live: &impl Fn() -> bool,
) -> Fallible<(Law, Vec<Row>)> {
    let alphabet = fit(training, live)?;
    let mut codes = BTreeMap::new();
    let mut rows = Vec::with_capacity(roster.len());
    let mut log_mass = Vec::with_capacity(roster.len());
    for record in roster {
        check(live)?;
        let mut row = [None; 2];
        let mut offset = 0.;
        for ((field, positions), slot) in
            record.iter().zip(&alphabet).zip(&mut row)
        {
            if let Some(value) = field {
                let mut base = 1.;
                for (symbol, position) in symbols(value)?.zip(positions) {
                    let count = position
                        .counts
                        .get(&symbol)
                        .copied()
                        .unwrap_or_default();
                    base *= (count as f64 + 1. / 1_112_065.) /
                        (position.total + 1) as f64;
                }
                if !base.is_normal() || base > 1. {
                    return Err(Numeric);
                }
                offset += base.ln();
                let next = codes.len();
                let key = *codes.entry(value.as_str()).or_insert(next);
                *slot = Some(Atom { key, base });
            }
        }
        rows.push(row);
        log_mass.push(vec![offset]);
    }
    let law = Law::new(
        vec![0],
        vec![Scenario {
            weight: 1.,
            prior: vec![1.],
            log_mass,
        }],
    )
    .map_err(|_| Invalid)?;
    Ok((law, rows))
}

#[derive(Default)]
struct Counts {
    seen: BTreeMap<usize, usize>,
    total: usize,
    log_denominator: f64,
}

/// One sparse counter per field and occupied slot. Never retain zero entries.
#[derive(Default)]
pub(super) struct Block([Counts; 2]);

impl Block {
    pub(super) fn contains(&self, field: usize, key: usize) -> Fallible<bool> {
        Ok(self.0.get(field).ok_or(Invalid)?.seen.contains_key(&key))
    }

    /// Predict an entire class without mutating destination statistics.
    /// Include reinforcement by earlier incoming reports. The base measure
    /// does not vary across destinations and cancels in the heat bath.
    pub(super) fn group(&self, members: &[Row]) -> Fallible<f64> {
        let mut delta = 0.;
        for (f, counts) in self.0.iter().enumerate() {
            let mut observed = counts.total;
            for (i, row) in members.iter().enumerate() {
                let Some(atom) = row.get(f).ok_or(Invalid)? else {
                    continue;
                };
                let earlier = members
                    .get(..i)
                    .ok_or(Invalid)?
                    .iter()
                    .filter_map(|r| r.get(f).copied().flatten())
                    .filter(|a| a.key == atom.key)
                    .count();
                let c = earlier +
                    counts.seen.get(&atom.key).copied().unwrap_or_default();
                delta +=
                    (c as f64 / atom.base).ln_1p() - (observed as f64).ln_1p();
                observed += 1;
            }
        }
        Ok(delta)
    }

    pub(super) fn predict(&self, row: Row) -> f64 {
        let mut delta = 0.;
        for (counts, field) in self.0.iter().zip(row) {
            if let Some(atom) = field {
                delta -= counts.log_denominator;
                if let Some(&c) = counts.seen.get(&atom.key) {
                    delta += (c as f64 / atom.base).ln_1p();
                }
            }
        }
        delta
    }

    pub(super) fn change(&mut self, row: Row, add: bool) -> Fallible<()> {
        for (counts, field) in self.0.iter_mut().zip(row) {
            let Some(atom) = field else { continue };
            if add {
                counts.total += 1;
                *counts.seen.entry(atom.key).or_default() += 1;
            } else {
                counts.total = counts.total.checked_sub(1).ok_or(Invalid)?;
                let count = counts.seen.get_mut(&atom.key).ok_or(Invalid)?;
                *count = count.checked_sub(1).ok_or(Invalid)?;
                if *count == 0 {
                    counts.seen.remove(&atom.key);
                }
            }
            counts.log_denominator = (counts.total as f64).ln_1p();
        }
        Ok(())
    }
}

pub(super) fn adjustment(rows: &[Row], labels: &[usize]) -> Fallible<f64> {
    if rows.is_empty() {
        return Ok(0.);
    }
    if rows.len() != labels.len() {
        return Err(Invalid);
    }
    let mut blocks: Vec<Block> =
        (0..labels.len()).map(|_| Block::default()).collect();
    let mut sum = 0.;
    for (&row, &label) in rows.iter().zip(labels) {
        let block = at_mut(&mut blocks, label)?;
        sum += block.predict(row);
        block.change(row, true)?;
    }
    sum.is_finite().then_some(sum).ok_or(Numeric)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn remove_last_report_without_removing_block() -> Fallible<()> {
        let mut b = Block::default();
        let a = [Some(Atom { key: 0, base: 0.25 }), None];
        let c = [
            None,
            Some(Atom {
                key: 0,
                base: 0.125,
            }),
        ];
        b.change(c, true)?;
        for _ in 0..100 {
            assert_eq!(b.predict(a), 0.);
            b.change(a, true)?;
            assert!((b.predict(a).exp() - 2.5).abs() < 1e-12);
            b.change(a, false)?;
            assert!((b.predict(c).exp() - 4.5).abs() < 1e-12);
        }
        assert!(b.change(a, false).is_err());
        Ok(())
    }
}
