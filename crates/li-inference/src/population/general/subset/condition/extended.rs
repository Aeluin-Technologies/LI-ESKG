//! Larger rosters have no subset table. Fold rows into shared state sums
//! in order of first surviving occurrence, never by the original block id.
use super::placements::{Mixture, Placements};
use super::{
    Fallible, Invalid, Law, Numeric, Observation, Rates, Sum, at, at_mut,
    check,
};

fn prefix(logs: &[f64]) -> Fallible<Vec<f64>> {
    let mut total = Sum::default();
    let mut result = vec![0.];
    for &v in logs {
        total.add(v);
        if !total.total.is_finite() {
            return Err(Numeric);
        }
        result.push(total.total);
    }
    Ok(result)
}

struct Scenario<'a> {
    prior: &'a [f64],
    weight: f64,
    rows: Vec<Vec<f64>>,
}

fn prepare<'a>(
    law: &'a Law,
    live: &impl Fn() -> bool,
) -> Fallible<Vec<Scenario<'a>>> {
    let mut widths = vec![0f64; law.size()];
    let mut scenarios = vec![];
    for t in 0..law.scenarios() {
        let mut rows = Vec::with_capacity(law.size());
        for (i, width) in widths.iter_mut().enumerate() {
            if i % 32 == 0 {
                check(live)?
            }
            let offset = law.offset(i).ok_or(Invalid)?;
            let mut row = Vec::with_capacity(law.states());
            for &value in law.row(t, i).ok_or(Invalid)? {
                let x = value - offset;
                if !x.is_finite() {
                    return Err(Numeric);
                }
                *width = width.max(x.abs());
                row.push(x);
            }
            rows.push(row);
        }
        scenarios.push(Scenario {
            prior: law.log_prior(t).ok_or(Invalid)?,
            weight: law.log_scenario(t).ok_or(Invalid)?,
            rows,
        });
    }
    if widths.iter().sum::<f64>() > 131072. {
        return Err(Numeric);
    }
    Ok(scenarios)
}

struct Block {
    size: usize,
    states: Vec<Sum>,
}

impl Block {
    fn new(h: usize) -> Self {
        Self {
            size: 0,
            states: vec![Sum::default(); h],
        }
    }

    fn reset(&mut self, prior: &[f64]) {
        self.size = 0;
        for (state, &v) in self.states.iter_mut().zip(prior) {
            *state = Sum {
                total: v,
                carry: 0.,
            };
        }
    }

    fn factors(
        &self,
        left: &[f64],
        right: &[f64],
        sizes: &[f64],
    ) -> Fallible<[f64; 4]> {
        let mut entries = [[0.; 4]; 64];
        let entries = entries.get_mut(..self.states.len()).ok_or(Invalid)?;
        let mut maxima = [f64::NEG_INFINITY; 4];
        for (((entry, state), &x), &y) in
            entries.iter_mut().zip(&self.states).zip(left).zip(right)
        {
            let base = state.total;
            *entry = [base, base + x, base + y, base + x + y];
            for (top, v) in maxima.iter_mut().zip(*entry) {
                *top = top.max(v);
            }
        }
        let mut sums = [Sum::default(); 4];
        for entry in entries {
            for ((sum, top), value) in sums.iter_mut().zip(maxima).zip(*entry)
            {
                sum.add((value - top).exp());
            }
        }
        for ((top, sum), extra) in
            maxima.iter_mut().zip(sums).zip([0, 1, 1, 2])
        {
            *top += sum.total.ln() + at(sizes, self.size + extra)?;
            if !top.is_finite() {
                return Err(Numeric);
            }
        }
        Ok(maxima)
    }
}

struct Workspace {
    births: Vec<f64>,
    sizes: Vec<f64>,
    slots: Vec<usize>,
    blocks: Vec<Block>,
    fresh: Block,
}

impl Workspace {
    fn accumulate(
        &mut self,
        scenario: &Scenario<'_>,
        labels: &[usize],
        (i, j): (usize, usize),
        total: &mut Mixture<true>,
        live: &impl Fn() -> bool,
    ) -> Fallible<()> {
        self.slots.fill(usize::MAX);
        let mut k = 0;
        for (r, (&id, row)) in labels.iter().zip(&scenario.rows).enumerate() {
            if r % 32 == 0 {
                check(live)?
            }
            if r == i || r == j {
                continue;
            }
            let index = at_mut(&mut self.slots, id)?;
            if *index == usize::MAX {
                *index = k;
                at_mut(&mut self.blocks, k)?.reset(scenario.prior);
                k += 1;
            }
            let block = at_mut(&mut self.blocks, *index)?;
            block.size += 1;
            for (state, &v) in block.states.iter_mut().zip(row) {
                state.add(v);
            }
        }

        let x = scenario.rows.get(i).ok_or(Invalid)?;
        let y = scenario.rows.get(j).ok_or(Invalid)?;
        self.fresh.reset(scenario.prior);
        let [_, u, v, w] = self.fresh.factors(x, y, &self.sizes)?;
        let mut partial = Placements::empty();
        let mut common = Sum {
            total: scenario.weight,
            carry: 0.,
        };
        for (idx, block) in self.blocks.iter().take(k).enumerate() {
            if idx % 32 == 0 {
                check(live)?
            }
            let [g, a, b, c] = block.factors(x, y, &self.sizes)?;
            // Restore the removed multipliers *before* mixing scenarios.
            common.add(g);
            partial.extend([0., a - g, b - g, c - g]);
        }
        partial.finish(&self.births, [u, v, w], common.total, total)
    }
}

pub(super) fn collect(
    p: &Observation<'_>,
    law: &Law,
    rates: &Rates,
    tails: &mut Vec<(f64, f64)>,
    live: &impl Fn() -> bool,
) -> Fallible<()> {
    let scenarios = prepare(law, live)?;
    let mut workspace = Workspace {
        births: prefix(&rates.birth)?,
        sizes: prefix(&rates.join)?,
        slots: vec![usize::MAX; law.size()],
        blocks: (0..law.size()).map(|_| Block::new(law.states())).collect(),
        fresh: Block::new(law.states()),
    };
    for labels in p.draws {
        check(live)?;
        for &pair in p.queries {
            check(live)?;
            let mut total = Mixture::<true>::empty();
            for scenario in &scenarios {
                workspace
                    .accumulate(scenario, labels, pair, &mut total, live)?;
            }
            tails.push(total.probabilities()?);
        }
    }
    Ok(())
}
