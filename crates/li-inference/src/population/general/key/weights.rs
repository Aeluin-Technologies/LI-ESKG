//! Retention polynomials and a shared beta integral in log coordinates.
use std::collections::BTreeMap;
use std::f64::consts::LN_2;

use super::{
    Audit, Fallible, Group, Invalid, Numeric, Problem, Rate, at, at_mut, check,
};

fn add(a: f64, b: f64, audit: &mut Audit) -> f64 {
    if a == f64::NEG_INFINITY {
        return b;
    }
    if b == f64::NEG_INFINITY {
        return a;
    }
    a.max(b) + audit.weight(-(a - b).abs()).ln_1p()
}

fn step(k: usize, m: usize) -> f64 {
    (((k + 1 - m) as f64) / (m as f64)).ln()
}

impl Group {
    pub(super) fn coefficients(self) -> Vec<f64> {
        let mut v = vec![0.];
        let mut value = 0.;
        for m in 1..=self.size {
            value += step(self.size, m);
            if let Some(alpha) = self.alpha {
                value += ((m - 1) as f64 / alpha).ln_1p();
            }
            v.push(value);
        }
        v
    }
}

fn training(
    p: &Problem<'_>,
    audit: &mut Audit,
    live: &impl Fn() -> bool,
) -> Fallible<Vec<f64>> {
    let mut blocks = BTreeMap::<usize, BTreeMap<usize, usize>>::new();
    for (&id, &key) in p.labels.iter().zip(p.training) {
        *blocks.entry(id).or_default().entry(key).or_default() += 1;
    }
    let mut terms = vec![0.];
    for counts in blocks.values() {
        check(live)?;
        let mut coeff =
            vec![f64::NEG_INFINITY; 1 + counts.values().max().ok_or(Invalid)?];
        *coeff.first_mut().ok_or(Invalid)? = 0.;
        for (&key, &k) in counts {
            let log = at(p.masses, key)?.ln();
            let mut binomial = 0.;
            for (s, x) in coeff.iter_mut().enumerate().take(k + 1).skip(1) {
                binomial += step(k, s);
                *x = add(*x, binomial - (s - 1) as f64 * log, audit);
            }
        }
        let mut next = vec![f64::NEG_INFINITY; terms.len() + coeff.len() - 1];
        for (start, &left) in terms.iter().enumerate() {
            if start.is_multiple_of(32) {
                check(live)?;
            }
            for (dest, &right) in next.iter_mut().skip(start).zip(&coeff) {
                *dest = add(*dest, left + right, audit);
            }
        }
        terms = next;
    }
    Ok(terms)
}

pub(super) fn normalize(logs: &mut [f64], audit: &mut Audit) -> Fallible<f64> {
    let max = logs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if !max.is_finite() {
        return Err(Numeric);
    }
    let mut total = 0.;
    for x in &mut *logs {
        *x = audit.weight(*x - max);
        total += *x;
    }
    if !total.is_finite() || total < 1. {
        return Err(Numeric);
    }
    let mut sum = 0.;
    for x in logs {
        let w = *x / total;
        audit.normalized += u64::from(*x > 0. && w == 0.);
        *x = w;
        sum += w;
    }
    if (sum - 1.).abs() >= 1e-12 {
        return Err(Numeric);
    }
    Ok(max + total.ln())
}

struct Integral {
    terms: Vec<f64>,
    factorial: Vec<f64>,
    rate: Rate,
}
impl Integral {
    fn moments(
        &self,
        rows: usize,
        held: usize,
        audit: &mut Audit,
    ) -> Fallible<[f64; 3]> {
        let mut weights = Vec::with_capacity(self.terms.len());
        let d = (rows + 2) as f64;
        for (s, &term) in self.terms.iter().enumerate() {
            let l = match self.rate {
                Rate::Integrated => {
                    at(&self.factorial, s + held)? +
                        at(&self.factorial, rows - s - held)? -
                        at(&self.factorial, rows + 1)?
                },
                Rate::Fixed => -(rows as f64) * LN_2,
            };
            weights.push(term + l);
        }
        let log = normalize(&mut weights, audit)?;
        if self.rate == Rate::Fixed {
            return Ok([log, 0.5, 0.25]);
        }
        let (mut mean, mut second) = (0., 0.);
        for (s, w) in weights.into_iter().enumerate() {
            let a = (1 + s + held) as f64;
            mean += audit.product(w, a / d);
            second += audit.product(w, a * (a + 1.) / (d * (d + 1.)));
        }
        Ok([log, mean, second])
    }
}

pub(super) type Summary = [f64; 3];

pub(super) fn terminal(
    p: &Problem<'_>,
    audit: &mut Audit,
    live: &impl Fn() -> bool,
) -> Fallible<(Summary, Vec<Summary>)> {
    let (t, n) = (p.training.len(), p.observed.len());
    let mut factorial = vec![0.];
    let mut total = 0.;
    for i in 1..=n + t + 1 {
        total += (i as f64).ln();
        factorial.push(total);
    }
    let rule = Integral {
        terms: training(p, audit, live)?,
        factorial,
        rate: p.rate,
    };
    let fit = rule.moments(t, 0, audit)?;
    let mut terminal = Vec::with_capacity(n + 1);
    let mut prior = 0.;
    for m in 0..=n {
        if m.is_multiple_of(16) {
            check(live)?;
        }
        let [log, a, b] = match p.rate {
            Rate::Fixed => [fit[0] - (n as f64) * LN_2, 0.5, 0.25],
            Rate::Integrated => rule.moments(t + n, m, audit)?,
        };
        terminal.push([prior + (log - fit[0]), a, b]);
        prior -= (m as f64 / n as f64).ln_1p();
    }
    Ok((fit, terminal))
}
