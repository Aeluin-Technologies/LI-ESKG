//! Open support for finite Unicode token sequences with repeated positions.
use std::collections::BTreeMap;

use super::{Fallible, Invalid, Numeric, at, at_mut, check, positive};

const ALPHABET: f64 = 1_112_063.;
const LENGTHS: usize = 6;
pub(super) type Mass = [f64; 4];

fn uniform(v: &str) -> f64 {
    1. / (8. * ALPHABET.powi(v.chars().count() as i32))
}

fn overlap(length: usize, h: usize, hits: usize) -> usize {
    if hits == 0 {
        0
    } else if 3 * hits >= 2 * length.max(h) {
        2
    } else {
        1
    }
}

/// Count child positions. A repeated parent token is only one possible hit.
pub(super) fn relation(h: &[String], x: &[String]) -> usize {
    if h == x {
        return 3;
    }
    let hits = x.iter().filter(|v| h.contains(v)).count();
    overlap(x.len(), h.len(), hits)
}

pub(super) struct Base<'a> {
    values: Vec<&'a [String]>,
    counts: BTreeMap<&'a str, usize>,
    tokens: usize,
    lengths: [usize; LENGTHS],
}

impl<'a> Base<'a> {
    pub(super) fn fit(
        rows: impl Iterator<Item = &'a [String]>,
        live: &impl Fn() -> bool,
    ) -> Fallible<Self> {
        let mut base = Self {
            values: Vec::new(),
            counts: BTreeMap::new(),
            tokens: 0,
            lengths: [0; LENGTHS],
        };
        for row in rows {
            check(live)?;
            base.values.push(row);
            *at_mut(&mut base.lengths, row.len())? += 1;
            for v in row {
                *base.counts.entry(v).or_default() += 1;
                base.tokens += 1;
            }
        }
        if base.values.is_empty() {
            return Err(Invalid);
        }
        Ok(base)
    }

    fn length(&self, n: usize) -> Fallible<f64> {
        Ok((at(&self.lengths, n)? + 1) as f64 /
            (self.values.len() + LENGTHS) as f64)
    }

    fn count(&self, v: &str) -> usize {
        self.counts.get(v).copied().unwrap_or_default()
    }

    fn atom(&self, v: &str) -> f64 {
        (self.count(v) as f64 + uniform(v)) / (self.tokens + 1) as f64
    }

    /// Combine probability sources only within one field to retain tiny
    /// masses.
    pub(super) fn probability(
        &self,
        x: &[String],
        live: &impl Fn() -> bool,
    ) -> Fallible<f64> {
        let mut matches = 0;
        for &v in &self.values {
            check(live)?;
            matches += usize::from(v == x);
        }
        let fresh = self.length(x.len())? *
            x.iter().map(|v| self.atom(v)).product::<f64>();
        positive(
            (positive(fresh)? + matches as f64 / self.values.len() as f64) *
                0.5,
        )
    }

    /// Integrate over every possible child, including unseen and empty
    /// reports.
    pub(super) fn categories(
        &self,
        h: &[String],
        live: &impl Fn() -> bool,
    ) -> Fallible<Mass> {
        let mut distinct: Vec<&str> = Vec::with_capacity(h.len());
        for v in h {
            if !distinct.contains(&v.as_str()) {
                distinct.push(v);
            }
        }
        let inside = distinct.iter().map(|v| self.count(v)).sum::<usize>();
        let q = distinct.iter().map(|v| self.atom(v)).sum::<f64>();
        let residue = 1. - distinct.iter().map(|v| uniform(v)).sum::<f64>();
        let rest = positive(
            ((self.tokens.checked_sub(inside).ok_or(Numeric)?) as f64 +
                residue) /
                (self.tokens + 1) as f64,
        )?;
        if (rest + q - 1.).abs() >= 1e-12 {
            return Err(Numeric);
        }
        let mut mass = [0.; 4];
        for m in 0..LENGTHS {
            check(live)?;
            let length = self.length(m)?;
            let mut choose = 1;
            for t in 0..=m {
                if t == m && m == h.len() {
                    let (same, other) = self.all_hits(h, &distinct, q)?;
                    *at_mut(&mut mass, 3)? += length * same;
                    *at_mut(&mut mass, 2)? += length * other;
                } else {
                    let p = length *
                        choose as f64 *
                        q.powi(t as i32) *
                        rest.powi((m - t) as i32);
                    *at_mut(&mut mass, overlap(m, h.len(), t))? += p;
                }
                choose = choose * (m - t) / (t + 1);
            }
        }
        let mut observed = [0usize; 4];
        for &v in &self.values {
            check(live)?;
            *at_mut(&mut observed, relation(h, v))? += 1;
        }
        for (k, (value, count)) in mass.iter_mut().zip(observed).enumerate() {
            *value = 0.5 * (*value + count as f64 / self.values.len() as f64);
            if h.is_empty() && matches!(k, 1 | 2) {
                if *value != 0. {
                    return Err(Numeric);
                }
            } else {
                positive(*value)?;
            }
        }
        if (mass.iter().sum::<f64>() - 1.).abs() >= 1e-12 {
            return Err(Numeric);
        }
        Ok(mass)
    }

    // Conditional on equal lengths and every token hitting the parent set,
    // split by the first mismatch. Subtraction could erase the small tail.
    fn all_hits(
        &self,
        h: &[String],
        distinct: &[&str],
        q: f64,
    ) -> Fallible<(f64, f64)> {
        let (mut prefix, mut other) = (1., 0.);
        for (i, v) in h.iter().enumerate() {
            let change = distinct
                .iter()
                .filter(|&&w| w != v.as_str())
                .map(|w| self.atom(w))
                .sum::<f64>();
            other += prefix * change * q.powi((h.len() - i - 1) as i32);
            prefix *= self.atom(v);
        }
        if distinct.len() > 1 {
            positive(other)?;
        }
        Ok((positive(prefix)?, other))
    }
}
