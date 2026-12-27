//! Deterministic dominating measure. No random adaptation.

use super::{Fallible, Invalid, Law, Numeric, check, positive, sum, unit};

pub(super) struct Plan {
    pub components: Vec<Component>,
    pub shapes: Vec<f64>,
    pub weights: Vec<f64>,
    pub log_bound: f64,
}

pub(super) struct Component {
    pub alpha: Vec<f64>,
    pub rates: Vec<f64>,
    pub slack: Vec<f64>,
    pub rows: Vec<Vec<f64>>,
}

fn dot(x: &[f64], y: &[f64]) -> Fallible<f64> {
    positive(sum(x.iter().zip(y).map(|(a, b)| a * b)))
}

fn gradient(
    rows: &[Vec<f64>],
    scales: &[f64],
    h: usize,
) -> Fallible<Vec<f64>> {
    let mut total = vec![0.; h];
    let mut carry = vec![0.; h];
    for (row, &z) in rows.iter().zip(scales) {
        for ((t, c), &v) in total.iter_mut().zip(&mut carry).zip(row) {
            let term = v / z - *c;
            let next = *t + term;
            *c = (next - *t) - term;
            *t = next;
        }
    }
    total.into_iter().map(positive).collect()
}

impl Component {
    fn build(
        law: &Law,
        theta: f64,
        s: usize,
        live: &impl Fn() -> bool,
    ) -> Fallible<(Self, f64)> {
        let n = law.size();
        let base = law.log_prior(s).ok_or(Invalid)?;
        let alpha: Vec<_> = base.iter().map(|l| l.exp() * theta).collect();
        if alpha.iter().any(|a| !a.is_finite() || *a < 0.125) {
            return Err(Numeric);
        }
        let mut rows = Vec::with_capacity(n);
        let mut width = 0.;
        for i in 0..n {
            if i % 256 == 0 {
                check(live)?;
            }
            let offset = law.offset(i).ok_or(Invalid)?;
            let mut row = Vec::with_capacity(base.len());
            let mut worst = 0_f64;
            for x in law.row(s, i).ok_or(Invalid)? {
                let value = x - offset;
                if !(-100.0..=0.).contains(&value) {
                    return Err(Numeric);
                }
                worst = worst.max(-value);
                row.push(value.exp());
            }
            width += worst;
            rows.push(row);
        }
        let limit = if n <= 8 { 8192. } else { 131072. };
        if width >= limit - 1e-6 {
            return Err(Numeric);
        }

        let mut v: Vec<_> =
            base.iter().map(|l| l.exp() * (theta + n as f64)).collect();
        let mut scales = vec![0.; n];
        for step in 0..=64 {
            check(live)?;
            for (row, z) in rows.iter().zip(&mut scales) {
                *z = dot(row, &v)?;
            }
            let g = gradient(&rows, &scales, base.len())?;
            if step == 64 {
                let expand =
                    (g.into_iter().fold(0., f64::max) / 0.999999).max(1.);
                for (row, z) in rows.iter_mut().zip(&mut scales) {
                    *z = positive(*z * expand)?;
                    for x in row {
                        *x = positive(*x / *z)?;
                    }
                }
                break;
            }
            for ((x, a), slope) in v.iter_mut().zip(&alpha).zip(g) {
                *x = positive(a + *x * slope)?;
            }
        }
        check(live)?;
        let g = gradient(&rows, &vec![1.; n], base.len())?;
        let mut rates = Vec::with_capacity(base.len());
        let mut slack = Vec::with_capacity(base.len());
        for slope in g {
            let rate = positive((1. - slope) - 1e-12)?;
            let margin = (1. - rate) - slope;
            if !(0.5e-12..=1.5e-12).contains(&margin) {
                return Err(Numeric);
            }
            rates.push(rate);
            slack.push(margin);
        }
        let log_mass = law.log_scenario(s).ok_or(Invalid)? +
            sum(scales.iter().map(|z| z.ln())) -
            n as f64 -
            sum(alpha.iter().zip(&rates).map(|(a, b)| a * b.ln()));
        if !log_mass.is_finite() {
            return Err(Numeric);
        }
        Ok((
            Self {
                alpha,
                rates,
                slack,
                rows,
            },
            log_mass,
        ))
    }
}

impl Plan {
    pub(super) fn new(
        law: &Law,
        theta: f64,
        live: &impl Fn() -> bool,
    ) -> Fallible<Self> {
        let mut components = Vec::with_capacity(law.scenarios());
        let mut weights = Vec::with_capacity(law.scenarios());
        let mut shapes = Vec::with_capacity(law.scenarios() * law.states());
        for s in 0..law.scenarios() {
            let (component, m) = Component::build(law, theta, s, live)?;
            shapes.extend_from_slice(&component.alpha);
            components.push(component);
            weights.push(m);
        }
        let peak = weights.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        for w in &mut weights {
            *w = positive((*w - peak).exp())?;
        }
        let total = positive(sum(weights.iter().copied()))?;
        for w in &mut weights {
            *w = positive(*w / total)?;
        }
        unit(sum(weights.iter().copied()))?;
        let denominator =
            sum((0..law.size()).map(|i| (theta + i as f64).ln()));
        let log_bound = peak + total.ln() - denominator + law.total_offset();
        if !log_bound.is_finite() {
            return Err(Numeric);
        }
        Ok(Self {
            components,
            weights,
            shapes,
            log_bound,
        })
    }
}
