//! Whole-block loss contributions and two distinct optima for each policy.
use super::{Fallible, MAX, Numeric, Problem, Sum, at, at_mut, check, splits};

pub(super) type Costs = [f64; 3];

/// Empirical counts can have structural zeroes. Positive posterior
/// probabilities and their risk contributions retain strict checks.
pub(super) enum Blocks<'a> {
    Posterior(&'a [f64]),
    Sample { counts: &'a [f64], draws: usize },
}

pub(super) struct Risks {
    pub(super) minimum: Costs,
    pub(super) runner_up: Costs,
    pub(super) supplied: Vec<Costs>,
}

pub(super) fn table(
    n: usize,
    blocks: Blocks<'_>,
    merge_cost: f64,
    split_cost: f64,
    live: &impl Fn() -> bool,
) -> Fallible<Vec<Costs>> {
    let (masses, denominator, allow_zero) = match blocks {
        Blocks::Posterior(masses) => (masses, 1., false),
        Blocks::Sample { counts, draws } => (counts, draws as f64, true),
    };
    let logs = (0..=n).map(|k| (k.max(1) as f64).ln()).collect::<Vec<_>>();
    let pair_scale = (n * (n - 1)) as f64 * denominator;
    let vi_scale = n as f64 * at(&logs, n)? * denominator;
    let mut result = vec![[0.; 3]; masses.len()];
    for (a, row) in result.iter_mut().enumerate().skip(1) {
        check(live)?;
        let size = a.count_ones() as usize;
        let log_a = at(&logs, size)?;
        let (mut fp, mut missed, mut vi) =
            (Sum::default(), Sum::default(), Sum::default());
        for (b, &mass) in masses.iter().enumerate().skip(1) {
            if b % 512 == 0 {
                check(live)?;
            }
            let overlap = (a & b).count_ones() as usize;
            if overlap == 0 || (allow_zero && mass == 0.) {
                continue;
            }
            let count = b.count_ones() as usize;
            let scale = mass * overlap as f64;
            let shared = at(&logs, overlap)?;
            fp.add(scale * (size - overlap) as f64);
            missed.add(scale * (count - overlap) as f64);
            vi.add(scale * ((log_a - shared) + (at(&logs, count)? - shared)));
        }
        *row = [
            (fp.total + missed.total) / pair_scale,
            (merge_cost * fp.total + split_cost * missed.total) / pair_scale,
            vi.total / vi_scale,
        ];
        if row
            .iter()
            .any(|v| !(allow_zero && *v == 0. || v.is_normal() && *v > 0.))
        {
            return Err(Numeric);
        }
    }
    Ok(result)
}

#[derive(Clone, Copy)]
pub(super) struct Best {
    pub(super) first: f64,
    pub(super) second: f64,
    pub(super) block: usize,
}

impl Best {
    const EMPTY: Self = Self {
        first: f64::INFINITY,
        second: f64::INFINITY,
        block: 0,
    };

    fn offer(&mut self, cost: f64, block: usize) {
        if cost < self.first {
            self.second = self.first;
            self.first = cost;
            self.block = block;
        } else if cost < self.second {
            // Different partitions can have equal risk. Keep this tie.
            self.second = cost;
        }
    }
}

pub(super) fn optimize(
    loss: &[Costs],
    live: &impl Fn() -> bool,
) -> Fallible<Vec<[Best; 3]>> {
    let mut dp = Vec::with_capacity(loss.len());
    dp.push(
        [Best {
            first: 0.,
            ..Best::EMPTY
        }; 3],
    );
    for mask in 1..loss.len() {
        check(live)?;
        let mut row = [Best::EMPTY; 3];
        for (index, (block, rest)) in splits(mask).enumerate() {
            if index % 256 == 0 {
                check(live)?;
            }
            let child = at(&dp, rest)?;
            for ((entry, base), cost) in
                row.iter_mut().zip(child).zip(at(loss, block)?)
            {
                entry.offer(base.first + cost, block);
                entry.offer(base.second + cost, block);
            }
        }
        dp.push(row);
    }
    let optimum = at(&dp, loss.len() - 1)?;
    if optimum
        .iter()
        .any(|x| !x.second.is_finite() || x.first > x.second)
    {
        return Err(Numeric);
    }
    Ok(dp)
}

pub(super) fn masks(
    labels: &[usize],
) -> Fallible<impl Iterator<Item = usize>> {
    let mut masks = [0usize; MAX];
    for (i, &id) in labels.iter().enumerate() {
        *at_mut(&mut masks, id)? |= 1 << i;
    }
    Ok(masks.into_iter().take_while(|m| *m != 0))
}

pub(super) fn score(labels: &[usize], loss: &[Costs]) -> Fallible<Costs> {
    let mut result = [Sum::default(); 3];
    for mask in masks(labels)? {
        for (entry, cost) in result.iter_mut().zip(at(loss, mask)?) {
            entry.add(cost);
        }
    }
    Ok(result.map(|v| v.total))
}

pub(super) fn evaluate(
    n: usize,
    masses: &[f64],
    p: &Problem<'_>,
    live: &impl Fn() -> bool,
) -> Fallible<Risks> {
    let loss = table(
        n,
        Blocks::Posterior(masses),
        p.merge_cost,
        p.split_cost,
        live,
    )?;
    check(live)?;
    let dp = optimize(&loss, live)?;
    let optimum = at(&dp, loss.len() - 1)?;
    let minimum = optimum.map(|x| x.first);
    let runner_up = optimum.map(|x| x.second);
    let mut supplied = Vec::with_capacity(p.actions.len());
    for labels in p.actions {
        check(live)?;
        let risk = score(labels, &loss)?;
        if risk
            .iter()
            .zip(minimum)
            .any(|(x, best)| !x.is_finite() || *x < best - 1e-10)
        {
            return Err(Numeric);
        }
        supplied.push(risk);
    }
    Ok(Risks {
        minimum,
        runner_up,
        supplied,
    })
}
