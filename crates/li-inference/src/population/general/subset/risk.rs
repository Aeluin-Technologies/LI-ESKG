//! Whole-block loss contributions and two distinct optima for each policy.
use super::{Fallible, MAX, Numeric, Problem, Sum, at, at_mut, check, splits};

type Costs = [f64; 3];

pub(super) struct Risks {
    pub(super) minimum: Costs,
    pub(super) runner_up: Costs,
    pub(super) supplied: Vec<Costs>,
}

fn table(
    n: usize,
    masses: &[f64],
    p: &Problem<'_>,
    live: &impl Fn() -> bool,
) -> Fallible<Vec<Costs>> {
    let logs = (0..=n).map(|k| (k.max(1) as f64).ln()).collect::<Vec<_>>();
    let pair_scale = (n * (n - 1)) as f64;
    let vi_scale = n as f64 * at(&logs, n)?;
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
            if overlap == 0 {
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
            (p.merge_cost * fp.total + p.split_cost * missed.total) /
                pair_scale,
            vi.total / vi_scale,
        ];
        if row.iter().any(|v| !v.is_normal() || *v <= 0.) {
            return Err(Numeric);
        }
    }
    Ok(result)
}

#[derive(Clone, Copy)]
struct Best {
    first: f64,
    second: f64,
}

impl Best {
    const EMPTY: Self = Self {
        first: f64::INFINITY,
        second: f64::INFINITY,
    };

    fn offer(&mut self, cost: f64) {
        if cost < self.first {
            self.second = self.first;
            self.first = cost;
        } else if cost < self.second {
            // Different partitions can have equal risk. Keep this tie.
            self.second = cost;
        }
    }
}

fn optimize(loss: &[Costs], live: &impl Fn() -> bool) -> Fallible<[Best; 3]> {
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
                entry.offer(base.first + cost);
                entry.offer(base.second + cost);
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
    Ok(optimum)
}

fn score(labels: &[usize], loss: &[Costs]) -> Fallible<Costs> {
    let mut masks = [0usize; MAX];
    for (i, &id) in labels.iter().enumerate() {
        *at_mut(&mut masks, id)? |= 1 << i;
    }
    let mut result = [Sum::default(); 3];
    for mask in masks.into_iter().take_while(|m| *m != 0) {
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
    let loss = table(n, masses, p, live)?;
    check(live)?;
    let optimum = optimize(&loss, live)?;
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
