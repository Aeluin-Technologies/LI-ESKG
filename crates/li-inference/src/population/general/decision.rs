//! Bounded Bayes action comparisons, never a release decision.
use std::collections::{BTreeMap, BTreeSet};

use super::{Fallible, Invalid, Numeric, SolveError, at, at_mut, check};

/// One advisory action. Even a unique optimum is non-publishable.
#[derive(Debug)]
pub struct Action {
    /// Policy identifier.
    pub name: &'static str,
    /// Expected loss. Pairwise losses are normalized by pair count.
    pub risk: f64,
    /// Number of optima in the search, within numerical tolerance.
    pub ties: usize,
    /// A unique suggestion before abstention.
    pub labels: Option<Vec<usize>>,
}

/// A borrowed, research-only projection of the retained joint law.
pub struct Posterior<'a> {
    /// Canonical contiguous labels, repeats retained.
    pub worlds: &'a [Vec<usize>],
    /// Probability masses including repetitions.
    pub masses: &'a [f64],
    /// Marginal log targets for the MAP search.
    pub scores: &'a [f64],
    /// Exhaustive ordered support or a bounded sample.
    pub exact: bool,
}

fn groups(labels: &[usize]) -> Fallible<Vec<Vec<usize>>> {
    let mut groups = Vec::new();
    for (i, &label) in labels.iter().enumerate() {
        if label == groups.len() {
            groups.push(Vec::new())
        }
        at_mut(&mut groups, label)?.push(i);
    }
    Ok(groups)
}

fn action(
    name: &'static str,
    losses: &[f64],
    candidates: &[Vec<usize>],
) -> Fallible<Action> {
    if losses.iter().any(|x| !x.is_finite()) {
        return Err(Numeric);
    }
    let risk = losses.iter().copied().fold(f64::INFINITY, f64::min);
    let mut winners = losses
        .iter()
        .zip(candidates)
        .filter(|(x, _)| (**x - risk).abs() <= 1e-12);
    let (_, first) = winners.next().ok_or(Invalid)?;
    let ties = 1 + winners.count();
    Ok(Action {
        name,
        risk,
        ties,
        labels: (ties == 1).then(|| first.clone()),
    })
}

struct Tables<'a> {
    distribution: Posterior<'a>,
    sizes: Vec<Vec<usize>>,
    counts: Vec<usize>,
    logs: Vec<f64>,
    cache: BTreeMap<Vec<usize>, [f64; 3]>,
}

impl Tables<'_> {
    // For row i the two errors count members of A_i and P_i outside
    // their intersection. The two ordered contributions are symmetric.
    fn block(&mut self, rows: &[usize]) -> Fallible<[f64; 3]> {
        if let Some(result) = self.cache.get(rows) {
            return Ok(*result);
        }
        let s = rows.len();
        let mut totals = [0.; 3];
        for ((world, &mass), sizes) in self
            .distribution
            .worlds
            .iter()
            .zip(self.distribution.masses)
            .zip(&self.sizes)
        {
            for &i in rows {
                *at_mut(&mut self.counts, at(world, i)?)? += 1
            }
            for &i in rows {
                let slot = at(world, i)?;
                let k = at(sizes, slot)?;
                let overlap = at(&self.counts, slot)?;
                totals[0] += mass * (s - overlap) as f64;
                totals[1] += mass * (k - overlap) as f64;
                totals[2] += mass *
                    (at(&self.logs, s)? + at(&self.logs, k)? -
                        2. * at(&self.logs, overlap)?);
            }
            for &i in rows {
                *at_mut(&mut self.counts, at(world, i)?)? = 0
            }
        }
        if self.distribution.exact || s == 1 {
            self.cache.insert(rows.to_vec(), totals);
        }
        Ok(totals)
    }
}

/// Compare marginal MAP, Binder, asymmetric Binder, VI and weighted
/// correlation clustering. The latter has the asymmetric Binder objective.
/// For samples search up to 64 evenly spaced draws plus both extremes.
/// MAP searches every visited world by target score and reports empirical
/// zero-one risk for a unique winner. An ambiguous score gives no labels.
///
/// # Errors
/// Invalid support, costs, budget, cancellation or numerical failure.
pub fn compare(
    distribution: Posterior<'_>,
    merge: f64,
    split: f64,
    live: impl Fn() -> bool,
) -> Fallible<Vec<Action>> {
    check(&live)?;
    let Posterior {
        worlds,
        masses,
        scores,
        exact,
    } = distribution;
    let n = worlds.first().ok_or(Invalid)?.len();
    let d = worlds.len();
    if !(2..=864).contains(&n) ||
        d > 8192 ||
        d != masses.len() ||
        d != scores.len() ||
        ![merge, split]
            .iter()
            .all(|v| v.is_normal() && *v > 0. && *v <= 1e12) ||
        masses.iter().any(|m| !m.is_normal() || *m <= 0.) ||
        (masses.iter().sum::<f64>() - 1.).abs() >= 1e-10 ||
        worlds.iter().any(|w| w.len() != n)
    {
        return Err(Invalid);
    }
    if exact &&
        (d != at(&[1, 1, 2, 5, 15, 52, 203, 877, 4140], n)? ||
            worlds.windows(2).any(|p| p.first() >= p.last()))
    {
        return Err(Invalid);
    }
    if exact {
        let baseline = at(scores, 0)? - at(masses, 0)?.ln();
        if scores.iter().zip(masses).any(|(&score, &mass)| {
            (score - mass.ln() - baseline).abs() > 1e-10
        }) {
            return Err(Invalid);
        }
    } else if masses.iter().any(|&m| (m - 1. / d as f64).abs() > 1e-14) {
        return Err(Invalid);
    }
    if d * n > 4_000_000 {
        return Err(SolveError::Budget);
    }
    let mut sizes = Vec::with_capacity(d);
    let mut distinct = BTreeMap::new();
    for (w, &score) in worlds.iter().zip(scores) {
        check(&live)?;
        sizes.push(groups(w)?.iter().map(Vec::len).collect());
        if !score.is_finite() ||
            distinct.insert(w, -score).is_some_and(|x| x != -score)
        {
            return Err(Invalid);
        }
    }
    let losses = distinct.values().copied().collect::<Vec<_>>();
    let candidates = distinct.keys().map(|w| (*w).clone()).collect::<Vec<_>>();
    let mut map = action("MAP", &losses, &candidates)?;
    let opt = map.risk;
    // Conservative worst zero-one risk in case of tied target scores.
    let mut frequencies = BTreeMap::new();
    for ((w, &score), &mass) in worlds.iter().zip(scores).zip(masses) {
        if (-score - opt).abs() <= 1e-12 {
            *frequencies.entry(w).or_insert(0.) += mass
        }
    }
    let (&worst, _) = frequencies
        .iter()
        .min_by(|a, b| f64::total_cmp(a.1, b.1))
        .ok_or(Invalid)?;
    map.risk = worlds
        .iter()
        .zip(masses)
        .filter_map(|(w, &mass)| (w != worst).then_some(mass))
        .sum();
    let actions = if exact {
        candidates
    } else {
        let mut search = BTreeSet::from([vec![0; n], (0..n).collect()]);
        for i in 0..64.min(d) {
            let slot = if d <= 64 { i } else { i * (d - 1) / 63 };
            search.insert(worlds.get(slot).ok_or(Invalid)?.clone());
        }
        search.into_iter().collect()
    };
    let mut tables = Tables {
        distribution,
        sizes,
        counts: vec![0; n],
        logs: (0..=n).map(|i| (i.max(1) as f64).ln()).collect(),
        cache: BTreeMap::new(),
    };
    let (mut binder, mut weighted, mut vi) = (vec![], vec![], vec![]);
    let denominator = (n * (n - 1)) as f64;
    for candidate in &actions {
        check(&live)?;
        let (mut fp, mut missed, mut distance) = (0., 0., 0.);
        for rows in groups(candidate)? {
            let [a, b, c] = tables.block(&rows)?;
            fp += a;
            missed += b;
            distance += c;
        }
        binder.push((fp + missed) / denominator);
        weighted.push((merge * fp + split * missed) / denominator);
        vi.push(distance / (n as f64 * (n as f64).ln()));
    }
    check(&live)?;
    Ok(vec![
        map,
        action("Binder", &binder, &actions)?,
        action("asymmetric", &weighted, &actions)?,
        action("VI", &vi, &actions)?,
        action("correlation", &weighted, &actions)?,
    ])
}
