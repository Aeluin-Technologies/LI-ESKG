//! T5. Discard the partition before a history sweep and restore the
//! entire conditional partition afterwards. See SetTruthReseating.md.
use li_core::population::PopulationPin;

use super::super::{SolveError, feasibility, independent};
use super::{
    Categorical, Fallible, Invalid, Law, Numeric, Request, Stream, Workspace,
    at, at_mut, check,
};

pub(in crate::population::general) fn reserve(
    law: &Law,
    r: &Request<'_>,
) -> Fallible<(u64, u64, usize)> {
    let b = r.budget;
    if !b.valid() {
        return Err(SolveError::Budget);
    }
    let n = law.size() as u64;
    let h = law.states() as u64;
    let t = law.scenarios() as u64;
    let q = r.queries.len() as u64;
    let m = r.guides.len() as u64;
    // The population, pair lists, Law and budget already enforce the
    // independent maxima. Include both query directions, block refresh,
    // reseating and two complete integrated scores per sweep.
    let draws = (b.chains * b.draws) as u64;
    let sweeps = ((b.burn + b.draws + 1) * b.chains) as u64;
    let work = sweeps * (n * (h * (96 + 32 * t) + 256) + 16 * q) + q + m;
    let bytes = 65536 +
        1536 * n +
        96 * n * h * (t + 1) +
        256 * q +
        32 * m +
        draws * (8 * n + 128);
    if work > b.work || bytes > b.bytes {
        return Err(SolveError::Budget);
    }
    Ok((work, bytes, draws as usize))
}

pub(super) struct Allocation {
    theta: f64,
    histories: Vec<usize>,
    counts: Vec<usize>,
    alpha: Vec<f64>,
    weights: Vec<f64>,
    tables: Vec<Vec<usize>>,
}

impl Allocation {
    pub(super) fn new(law: &Law, r: &Request<'_>) -> Fallible<Self> {
        let pin = PopulationPin::new(r.selection, law.size())
            .map_err(|_| Invalid)?;
        let theta = feasibility::concentration(pin).ok_or(Invalid)?;
        let h = law.states();
        Ok(Self {
            theta,
            histories: vec![0; law.size()],
            counts: vec![0; h],
            alpha: vec![0.; h],
            weights: vec![0.; h],
            tables: vec![Vec::new(); h],
        })
    }

    fn refresh(
        &mut self,
        state: &Workspace<'_>,
        prior: &[f64],
    ) -> Fallible<()> {
        self.counts.fill(0);
        for (a, &log) in self.alpha.iter_mut().zip(prior) {
            *a = self.theta * log.exp();
            if !a.is_normal() || *a <= 0. {
                return Err(Numeric);
            }
        }
        for (z, &slot) in self.histories.iter_mut().zip(&state.labels) {
            *z = state.blocks.get(slot).ok_or(Invalid)?.retained;
            *at_mut(&mut self.counts, *z)? += 1;
        }
        Ok(())
    }

    fn conditional(&mut self, i: usize, row: &[f64]) -> Fallible<Categorical> {
        let count = at_mut(&mut self.counts, at(&self.histories, i)?)?;
        *count = count.checked_sub(1).ok_or(Invalid)?;
        for ((log, &f), (&a, &n)) in self
            .weights
            .iter_mut()
            .zip(row)
            .zip(self.alpha.iter().zip(&self.counts))
        {
            *log = (a + n as f64).ln() + f;
        }
        Categorical::scale(&mut self.weights)
    }

    // Integrate this row's assignment and both rows' seats. Compute
    // separation from the other histories plus a same-history split.
    fn tails(
        &self,
        distribution: &Categorical,
        j: usize,
    ) -> Fallible<(f64, f64)> {
        let h = at(&self.histories, j)?;
        let a = at(&self.alpha, h)?;
        let selected = at(&self.weights, h)?;
        let total = 1. + distribution.rest;
        let other = if distribution.mode == h {
            distribution.rest
        } else {
            total - selected
        };
        let yes = (selected / total) / (1. + a);
        let no = other / total + yes * a;
        if !yes.is_normal() || !no.is_normal() || (yes + no - 1.).abs() > 1e-12
        {
            return Err(Numeric);
        }
        Ok((yes, no))
    }

    pub(super) fn sweep(
        &mut self,
        state: &mut Workspace<'_>,
        prior: &[f64],
        rng: &mut Stream,
        mut tally: Option<&mut [(f64, f64)]>,
        live: &impl Fn() -> bool,
    ) -> Fallible<()> {
        self.refresh(state, prior)?;
        for &i in &state.order {
            check(live)?;
            let conditional =
                self.conditional(i, state.rows.get(i).ok_or(Invalid)?)?;
            if let Some(pairs) = tally.as_deref_mut() {
                for &(j, key) in state.queries.get(i).ok_or(Invalid)? {
                    let (p, q) = self.tails(&conditional, j)?;
                    let totals = at_mut(pairs, key)?;
                    totals.0 += p;
                    totals.1 += q;
                }
            }
            let h = conditional.draw(&self.weights, rng);
            *at_mut(&mut self.histories, i)? = h;
            *at_mut(&mut self.counts, h)? += 1;
        }
        for table in &mut self.tables {
            table.clear();
        }
        let mut next = 0;
        for (&h, slot) in self.histories.iter().zip(&mut state.labels) {
            check(live)?;
            let previous = self.tables.get_mut(h).ok_or(Invalid)?;
            *slot = independent::seat_row(
                previous,
                at(&self.alpha, h)?,
                &mut next,
                rng,
            )?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn remove_the_row_before_integrating_its_history_and_table() -> Fallible<()>
    {
        // With two rows initially on h=0, removal gives predictive weights
        // (1.5, 1.5). The peer has h=0. Only 2/3 of the coincident histories
        // share a table, regardless of the previous partition.
        let mut allocation = Allocation {
            theta: 2.,
            histories: vec![0, 0],
            counts: vec![2, 0],
            alpha: vec![0.5, 1.5],
            weights: vec![0.; 2],
            tables: vec![vec![], vec![]],
        };
        let conditional =
            allocation.conditional(0, &[0.3_f64.ln(), 0.7_f64.ln()])?;
        assert_eq!(allocation.counts, [1, 0]);
        let (yes, no) = allocation.tails(&conditional, 1)?;
        assert!((yes - 0.2).abs() < 1e-14);
        assert!((no - 0.8).abs() < 1e-14);
        Ok(())
    }
}
