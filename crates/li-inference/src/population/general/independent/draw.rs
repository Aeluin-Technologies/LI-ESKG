//! Independent proposals, trajectory assignments and restaurant seats.

use super::envelope::Component;
use super::{
    Fallible, Invalid, Numeric, Stream, at, check, positive, sum, unit,
};

const BASE: f64 = (1_u64 << 53) as f64;

fn log_uniform(rng: &mut Stream) -> Fallible<f64> {
    let mut offset = 0.;
    for _ in 0..21 {
        let u = rng.uniform();
        if u > 0. {
            return Ok(offset + u.ln());
        }
        offset -= BASE.ln();
    }
    Err(Numeric)
}

// Compare to the smaller share, so even a tiny positive category can win.
// An exact match of leading base-2^53 digits requires a new uniform digit.
fn wins(new: f64, old: f64, rng: &mut Stream) -> Fallible<bool> {
    let smaller = new <= old;
    let mut p = positive(new.min(old) / positive(new + old)?)?;
    for _ in 0..21 {
        let u = rng.uniform() * BASE;
        let scaled = p * BASE;
        let cutoff = scaled.floor();
        if u != cutoff || scaled == cutoff {
            return Ok((u < cutoff) == smaller);
        }
        p = scaled - cutoff;
    }
    Err(Numeric)
}

pub(super) fn choose(weights: &[f64], rng: &mut Stream) -> Fallible<usize> {
    let mut selected = 0;
    let mut total = positive(*weights.first().ok_or(Invalid)?)?;
    for (index, &w) in weights.iter().enumerate().skip(1) {
        if wins(positive(w)?, total, rng)? {
            selected = index;
        }
        total = positive(total + w)?;
    }
    Ok(selected)
}

// Separate tables for each history, globally canonical birth order.
pub(in crate::population::general) fn seat_row(
    previous: &mut Vec<usize>,
    alpha: f64,
    next: &mut usize,
    rng: &mut Stream,
) -> Fallible<usize> {
    let count = previous.len();
    let label = if count == 0 || wins(alpha, count as f64, rng)? {
        *next += 1;
        *next - 1
    } else {
        at(previous, (rng.uniform() * count as f64) as usize)?
    };
    previous.push(label);
    Ok(label)
}

impl Component {
    pub(super) fn accept(
        &self,
        unit_gamma: &[f64],
        rng: &mut Stream,
        live: &impl Fn() -> bool,
    ) -> Fallible<Option<Vec<f64>>> {
        let x = unit_gamma
            .iter()
            .zip(&self.rates)
            .map(|(a, b)| positive(a / b))
            .collect::<Fallible<Vec<_>>>()?;
        let mut log =
            -positive(sum(x.iter().zip(&self.slack).map(|(v, s)| v * s)))?;
        for (i, row) in self.rows.iter().enumerate() {
            if i % 256 == 0 {
                check(live)?;
            }
            let r = positive(sum(row.iter().zip(&x).map(|(a, b)| a * b)))?;
            let d = r - 1.;
            let residual = if d.abs() <= 0.5 {
                d.ln_1p() - d
            } else {
                r.ln() - d
            };
            if !residual.is_finite() || residual > 1e-14 {
                return Err(Numeric);
            }
            log += residual.min(0.);
        }
        if !log.is_finite() {
            return Err(Numeric);
        }
        if log_uniform(rng)? > log {
            return Ok(None);
        }
        let mut mass = Vec::with_capacity(self.rows.len() * x.len());
        for (i, row) in self.rows.iter().enumerate() {
            if i % 256 == 0 {
                check(live)?;
            }
            let r = positive(sum(row.iter().zip(&x).map(|(a, b)| a * b)))?;
            for (a, b) in row.iter().zip(&x) {
                mass.push(positive(a * b / r)?);
            }
        }
        Ok(Some(mass))
    }

    pub(super) fn seat(
        &self,
        mass: &[f64],
        rng: &mut Stream,
        live: &impl Fn() -> bool,
    ) -> Fallible<Vec<usize>> {
        let mut tables = vec![Vec::<usize>::new(); self.alpha.len()];
        let mut labels = Vec::with_capacity(self.rows.len());
        let mut next = 0;
        for (i, row) in mass.chunks_exact(self.alpha.len()).enumerate() {
            if i % 256 == 0 {
                check(live)?;
            }
            unit(sum(row.iter().copied()))?;
            let h = choose(row, rng)?;
            let previous = tables.get_mut(h).ok_or(Invalid)?;
            let label =
                seat_row(previous, at(&self.alpha, h)?, &mut next, rng)?;
            labels.push(label);
        }
        Ok(labels)
    }

    pub(super) fn pair(
        &self,
        mass: &[f64],
        i: usize,
        j: usize,
    ) -> Fallible<(f64, f64)> {
        let h = self.alpha.len();
        let row = |k: usize| mass.get(k * h..(k + 1) * h).ok_or(Invalid);
        let (left, right) = (row(i)?, row(j)?);
        let mut suffix = [0.; 16];
        let mut rest = 0.;
        for (x, after) in right.iter().zip(suffix.iter_mut()).rev() {
            *after = rest;
            rest += x;
        }
        let (mut link, mut separate, mut before) = (0., 0., 0.);
        for (((p, q), a), after) in
            left.iter().zip(right).zip(&self.alpha).zip(suffix)
        {
            link += positive(p * q / (1. + a))?;
            separate += positive(p * (q * a / (1. + a) + before + after))?;
            before += q;
        }
        unit(link + separate)?;
        Ok((link, separate))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::finite::SolveError;

    #[test]
    fn zero_first_digit_and_small_choices() -> Fallible<()> {
        let mut rng = Stream(0_u64.wrapping_sub(0x9e3779b97f4a7c15));
        assert!(log_uniform(&mut rng)? < -BASE.ln());
        let mut rng = Stream(0_u64.wrapping_sub(0x9e3779b97f4a7c15));
        assert_eq!(choose(&[1., 1. / BASE], &mut rng)?, 1);
        Ok(())
    }

    #[test]
    fn cancellation_and_separate_tail() -> Fallible<()> {
        let c = Component {
            alpha: vec![0.25, 4.],
            rates: vec![0.5, 0.5],
            slack: vec![1e-12; 2],
            rows: vec![vec![0.25; 2]; 2],
        };
        let mut rng = Stream(1);
        assert!(matches!(
            c.accept(&[1., 1.], &mut rng, &|| false),
            Err(SolveError::Cancelled)
        ));
        let mass = [0.6, 0.4, 0.25, 0.75];
        assert!(matches!(
            c.seat(&mass, &mut rng, &|| false),
            Err(SolveError::Cancelled)
        ));
        let (p, q) = c.pair(&mass, 0, 1)?;
        assert!((p - 0.18).abs() < 1e-14 && (q - 0.82).abs() < 1e-14);
        Ok(())
    }
}
