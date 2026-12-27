//! Count-indexed sums and marked whole-block probabilities.
use super::{
    Fallible, Invalid, Law, MAX, Numeric, Rates, Sum, agree, at, at_mut,
    check, positive, splits,
};

pub(super) struct Posterior {
    pub(super) log_evidence: f64,
    pub(super) counts: Vec<f64>,
    pub(super) scenarios: Vec<f64>,
    pub(super) probabilities: Vec<f64>,
    pub(super) complements: Vec<f64>,
    pub(super) blocks: Vec<f64>,
}

pub(super) fn coefficients(logs: &[f64]) -> Fallible<Vec<f64>> {
    let mut out = vec![1.];
    let mut log = Sum::default();
    for &x in logs {
        log.add(x);
        out.push(positive(log.total.exp())?);
    }
    Ok(out)
}

pub(super) fn blocks(
    n: usize,
    sizes: &[f64],
    model: Option<(&Law, usize)>,
    live: &impl Fn() -> bool,
) -> Fallible<Vec<f64>> {
    let mut members = Vec::with_capacity(n);
    let mut result = vec![0.; 1 << n];
    for (mask, entry) in result.iter_mut().enumerate().skip(1) {
        check(live)?;
        let factor = at(sizes, mask.count_ones() as usize)?;
        *entry = if let Some((law, t)) = model {
            members.clear();
            members.extend((0..n).filter(|i| (mask >> i) & 1 == 1));
            let x = law.centered_block(t, &members).map_err(|_| Numeric)?;
            positive(factor * x.exp())?
        } else {
            factor
        };
    }
    Ok(result)
}

type Counts = [f64; MAX + 1];

// Only the empty subset admits zero blocks. All counts 1..=|S| are
// possible for each nonempty S admitted by this reference.
fn partition_sums(
    factors: &[f64],
    live: &impl Fn() -> bool,
) -> Fallible<Vec<Counts>> {
    let mut table = vec![[0.; MAX + 1]; factors.len()];
    *at_mut(table.first_mut().ok_or(Invalid)?, 0)? = 1.;
    for mask in 1..factors.len() {
        check(live)?;
        let mut totals = [Sum::default(); MAX + 1];
        for (index, (block, child)) in splits(mask).enumerate() {
            if index % 256 == 0 {
                check(live)?;
            }
            let rate = at(factors, block)?;
            let previous = table.get(child).ok_or(Invalid)?;
            for (k, &value) in previous
                .iter()
                .take(child.count_ones() as usize + 1)
                .enumerate()
            {
                if k == 0 && child != 0 {
                    continue;
                }
                at_mut(&mut totals, k + 1)?.add(positive(rate * value)?);
            }
        }
        let row = at_mut(&mut table, mask)?;
        for k in 1..=mask.count_ones() as usize {
            *at_mut(row, k)? = positive(at(&totals, k)?.total)?;
        }
    }
    Ok(table)
}

fn sum(values: impl Iterator<Item = f64>) -> Fallible<f64> {
    let mut result = Sum::default();
    for x in values {
        result.add(x);
    }
    positive(result.total)
}

// Select exactly one block before summing the remaining partition.
// The birth coefficient shifts by one irrespective of the block size.
fn mark(
    factors: &[f64],
    table: &[Counts],
    births: &[f64],
    weight: f64,
    totals: &mut [Sum],
    live: &impl Fn() -> bool,
) -> Fallible<()> {
    let full = factors.len() - 1;
    for (block, out) in totals.iter_mut().enumerate().skip(1) {
        if block % 128 == 0 {
            check(live)?;
        }
        let rest = table.get(full ^ block).ok_or(Invalid)?;
        let tail =
            sum(rest.iter().zip(births.iter().skip(1)).map(|(f, b)| f * b))?;
        out.add(positive(weight * at(factors, block)? * tail)?);
    }
    Ok(())
}

fn distribution(values: Vec<f64>, z: f64) -> Fallible<Vec<f64>> {
    let values = values
        .into_iter()
        .map(|x| positive(x / z))
        .collect::<Fallible<Vec<_>>>()?;
    agree(sum(values.iter().copied())?, 1.)?;
    Ok(values)
}

fn pairs(
    n: usize,
    masses: &[f64],
    live: &impl Fn() -> bool,
) -> Fallible<(Vec<f64>, Vec<f64>)> {
    let (mut yes, mut no) = (Vec::new(), Vec::new());
    for i in 0..n {
        check(live)?;
        let rows = || {
            masses
                .iter()
                .enumerate()
                .skip(1)
                .filter(|(mask, _)| mask & (1 << i) != 0)
        };
        agree(sum(rows().map(|(_, m)| *m))?, 1.)?;
        for j in i + 1..n {
            check(live)?;
            let (mut p, mut q) = (Sum::default(), Sum::default());
            for (mask, &mass) in rows() {
                if mask & (1 << j) != 0 {
                    p.add(mass);
                } else {
                    q.add(mass);
                }
            }
            let total = p.total + q.total;
            agree(total, 1.)?;
            yes.push(positive(p.total / total)?);
            no.push(positive(q.total / total)?);
        }
    }
    Ok((yes, no))
}

pub(super) fn posterior(
    law: &Law,
    rates: &Rates,
    live: &impl Fn() -> bool,
) -> Fallible<Posterior> {
    let n = law.size();
    let births = coefficients(&rates.birth)?;
    let sizes = coefficients(&rates.join)?;
    let prior = {
        let factors = blocks(n, &sizes, None, live)?;
        let table = partition_sums(&factors, live)?;
        let root = table.last().ok_or(Invalid)?;
        sum(root.iter().zip(&births).map(|(f, b)| f * b))?
    };
    let mut scenarios = Vec::with_capacity(law.scenarios());
    let mut counts = vec![Sum::default(); n];
    let mut marked = vec![Sum::default(); 1 << n];
    for t in 0..law.scenarios() {
        check(live)?;
        let weight = positive(law.log_scenario(t).ok_or(Invalid)?.exp())?;
        let factors = blocks(n, &sizes, Some((law, t)), live)?;
        let table = partition_sums(&factors, live)?;
        let root = table.last().ok_or(Invalid)?;
        let mut total = Sum::default();
        for (k, entry) in counts.iter_mut().enumerate() {
            let value =
                positive(weight * at(root, k + 1)? * at(&births, k + 1)?)?;
            entry.add(value);
            total.add(value);
        }
        scenarios.push(positive(total.total)?);
        mark(&factors, &table, &births, weight, &mut marked, live)?;
    }
    check(live)?;
    let z = sum(scenarios.iter().copied())?;
    let log_evidence = z.ln() - prior.ln() + law.total_offset();
    if !log_evidence.is_finite() {
        return Err(Numeric);
    }
    let scenarios = distribution(scenarios, z)?;
    let counts =
        distribution(counts.into_iter().map(|c| c.total).collect(), z)?;
    let mut blocks = Vec::with_capacity(marked.len());
    blocks.push(0.);
    for entry in marked.into_iter().skip(1) {
        blocks.push(positive(entry.total / z)?);
    }
    agree(
        sum(blocks.iter().copied())?,
        sum(counts.iter().enumerate().map(|(i, x)| (i + 1) as f64 * x))?,
    )?;
    let (probabilities, complements) = pairs(n, &blocks, live)?;
    Ok(Posterior {
        log_evidence,
        counts,
        scenarios,
        probabilities,
        complements,
        blocks,
    })
}
