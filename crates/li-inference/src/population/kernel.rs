//! Single-site Gibbs with a sparse incident-energy correction. Each
//! reassignment ranges over every occupied slot and exactly one birth.
use li_core::partition::Prior;

use super::{Graph, at, at_mut};
use crate::finite::SolveError::{self, Invalid, Numeric};

/// SplitMix64 for deterministic Monte Carlo replay. The odd increment gives
/// a full period. Successive chains consume disjoint runs from one stream.
/// This is not a source of security tokens.
pub(super) struct Stream(pub u64);
impl Stream {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let x = self.0;
        let x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        let x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
        x ^ (x >> 31)
    }

    pub(super) fn uniform(&mut self) -> f64 {
        ((self.next() >> 11) as f64) / (1_u64 << 53) as f64
    }

    pub(super) fn shuffle(
        &mut self,
        order: &mut [usize],
    ) -> Result<(), SolveError> {
        for end in (1..order.len()).rev() {
            let (last, rest) = order
                .get_mut(..=end)
                .and_then(|s| s.split_last_mut())
                .ok_or(Invalid)?;
            // Multiply high, rounding bias at most 2^-64 per permutation
            // choice.
            let i =
                ((u128::from(self.next()) * (end + 1) as u128) >> 64) as usize;
            if i != end {
                std::mem::swap(last, at_mut(rest, i)?);
            }
        }
        Ok(())
    }
}

pub(super) struct Rates {
    pub(super) birth: Vec<f64>,
    pub(super) join: Vec<f64>,
}
impl Rates {
    pub fn new(prior: Prior, n: usize) -> Result<Self, SolveError> {
        let ppm = |a| f64::from(a) / 1_000_000.;
        let mut birth = Vec::with_capacity(n);
        let mut join = Vec::with_capacity(n);
        // Lookup indices denote k occupied blocks (birth) or s rows
        // already in the destination (join). Drop constants at fixed n.
        for value in 0..n {
            let i = value as f64;
            let ep = |theta: f64, d: f64| (theta + i * d, i - d);
            let geometric =
                |count: f64, p: f64| (count * p, (1. + i) * (1. - p));
            let (b, j) = match prior {
                Prior::EwensPitman {
                    theta_ppm,
                    discount_ppm,
                } => ep(ppm(theta_ppm), ppm(discount_ppm)),
                Prior::MicroEp {
                    lambda_ppm,
                    discount_ppm,
                } => ep(ppm(lambda_ppm) * n as f64, ppm(discount_ppm)),
                Prior::Esc { success_ppm } => {
                    geometric(i + 1., ppm(success_ppm))
                },
                Prior::Kolchin {
                    rate_ppm,
                    success_ppm,
                } => geometric(ppm(rate_ppm) * n as f64, ppm(success_ppm)),
                _ => return Err(Invalid),
            };
            birth.push(b.ln());
            join.push(if value == 0 { 0. } else { j.ln() });
        }
        Ok(Self { birth, join })
    }
}

pub(super) struct State {
    labels: Vec<usize>,
    sizes: Vec<usize>,
    mass: Vec<f64>,
    occupied: usize,
    order: Vec<usize>,
    canonical: Vec<usize>,
}

impl State {
    pub fn new(
        n: usize,
        width: usize,
        rng: &mut Stream,
    ) -> Result<Self, SolveError> {
        let mut order = (0..n).collect::<Vec<_>>();
        rng.shuffle(&mut order)?;
        let mut sizes = vec![0; n];
        let labels = order.iter().map(|&i| i / width).collect::<Vec<_>>();
        for &label in &labels {
            *at_mut(&mut sizes, label)? += 1;
        }
        Ok(Self {
            labels,
            sizes,
            mass: vec![0.; n],
            occupied: n.div_ceil(width),
            order,
            canonical: vec![0; n],
        })
    }

    fn remove(&mut self, i: usize) -> Result<(), SolveError> {
        let size = at_mut(&mut self.sizes, at(&self.labels, i)?)?;
        *size = size.checked_sub(1).ok_or(Invalid)?;
        self.occupied -= usize::from(*size == 0);
        Ok(())
    }

    fn conditional(
        &mut self,
        i: usize,
        g: &Graph,
        rates: &Rates,
    ) -> Result<Distribution, SolveError> {
        self.remove(i)?;
        self.mass.fill(0.);
        for &(j, delta) in g.edges.get(i).ok_or(Invalid)? {
            *at_mut(&mut self.mass, at(&self.labels, j)?)? += delta;
        }
        let birth = self.sizes.iter().position(|&s| s == 0).ok_or(Invalid)?;
        let mut max = at(&rates.birth, self.occupied)?;
        let mut mode = birth;
        for (index, (&size, log)) in
            self.sizes.iter().zip(&mut self.mass).enumerate()
        {
            if size > 0 {
                *log += at(&rates.join, size)? + size as f64 * g.background;
                if *log > max {
                    max = *log;
                    mode = index;
                }
            }
        }
        *at_mut(&mut self.mass, birth)? = at(&rates.birth, self.occupied)?;
        let mut rest = 0.;
        for (index, (&size, weight)) in
            self.sizes.iter().zip(&mut self.mass).enumerate()
        {
            if size > 0 || index == birth {
                *weight = (*weight - max).exp();
                if !weight.is_normal() {
                    return Err(Numeric);
                }
                if index != mode {
                    rest += *weight;
                }
            }
        }
        Ok(Distribution { mode, rest })
    }

    pub fn sweep(
        &mut self,
        g: &Graph,
        rates: &Rates,
        rng: &mut Stream,
        mut tally: Option<&mut [(f64, f64)]>,
        live: &impl Fn() -> bool,
    ) -> Result<(), SolveError> {
        rng.shuffle(&mut self.order)?;
        for step in 0..self.order.len() {
            if !live() {
                return Err(SolveError::Cancelled);
            }
            let i = at(&self.order, step)?;
            let dist = self.conditional(i, g, rates)?;
            if let Some(t) = tally.as_deref_mut() {
                // Query both orientations, each at its own update. The
                // other endpoint's current slot is always occupied.
                for &(j, key) in g.queries.get(i).ok_or(Invalid)? {
                    let slot = at(&self.labels, j)?;
                    let (p, q) = dist.tails(slot, at(&self.mass, slot)?);
                    let sums = at_mut(t, key)?;
                    sums.0 += p;
                    sums.1 += q;
                }
            }
            let chosen = dist.pick(&self.mass, rng.uniform());
            let size = at_mut(&mut self.sizes, chosen)?;
            self.occupied += usize::from(*size == 0);
            *size += 1;
            *at_mut(&mut self.labels, i)? = chosen;
        }
        Ok(())
    }

    pub fn snapshot(
        &mut self,
        g: &Graph,
        rates: &Rates,
    ) -> Result<(Vec<usize>, f64), SolveError> {
        self.canonical.fill(usize::MAX);
        let mut world = Vec::with_capacity(self.labels.len());
        let mut blocks = 0;
        let mut score = 0.;
        for (i, &label) in self.labels.iter().enumerate() {
            let id = at_mut(&mut self.canonical, label)?;
            if *id == usize::MAX {
                *id = blocks;
                score += at(&rates.birth, blocks)?;
                blocks += 1;
                let size = at(&self.sizes, label)?;
                score += g.background * (size * (size - 1) / 2) as f64;
                for s in 1..size {
                    score += at(&rates.join, s)?;
                }
            }
            world.push(*id);
            for &(j, delta) in g.edges.get(i).ok_or(Invalid)? {
                if j > i && label == at(&self.labels, j)? {
                    score += delta;
                }
            }
        }
        Ok((world, score))
    }
}

/// Keep the entire non-mode mass separately. Subtracting a probability
/// rounded to one from one would discard rare disagreements.
struct Distribution {
    mode: usize,
    rest: f64,
}
impl Distribution {
    fn tails(&self, slot: usize, w: f64) -> (f64, f64) {
        let t = 1. + self.rest;
        let other = if slot == self.mode { self.rest } else { t - w };
        (w / t, other / t)
    }

    fn pick(&self, mass: &[f64], u: f64) -> usize {
        // Place the mode last. Any cumulative roundoff therefore affects
        // the dominant slot rather than the tail of a small last slot.
        let mut target = u * (1. + self.rest);
        for (slot, &w) in mass.iter().enumerate() {
            if slot != self.mode {
                if target < w {
                    return slot;
                }
                target -= w;
            }
        }
        self.mode
    }
}

pub(super) mod grouped;

#[cfg(test)]
mod oracle;
