//! Small rosters share the exact solver's bounded positive block factors.
use super::placements::{Mixture, Placements};
use super::{
    Fallible, Invalid, Law, MAX, Observation, Rates, at, check, envelope,
    mass, positive, risk,
};

pub(super) fn collect(
    p: &Observation<'_>,
    law: &Law,
    rates: &Rates,
    tails: &mut Vec<(f64, f64)>,
    live: &impl Fn() -> bool,
) -> Fallible<()> {
    envelope(law, rates)?;
    let births = mass::coefficients(&rates.birth)?;
    let sizes = mass::coefficients(&rates.join)?;
    let mut scenarios = vec![];
    for t in 0..law.scenarios() {
        scenarios.push((
            positive(law.log_scenario(t).ok_or(Invalid)?.exp())?,
            mass::blocks(law.size(), &sizes, Some((law, t)), live)?,
        ));
    }
    let mut reduced = Vec::with_capacity(MAX);
    for labels in p.draws {
        check(live)?;
        let masks: Vec<usize> = risk::masks(labels)?.collect();
        for &(i, j) in p.queries {
            check(live)?;
            let (x, y) = (1usize << i, 1usize << j);
            reduced.clear();
            reduced.extend(
                masks.iter().map(|m| m & !(x | y)).filter(|&b| b != 0),
            );
            // Erasure can change which block appears first.
            reduced.sort_unstable_by_key(|mask| mask.trailing_zeros());
            let mut total = Mixture::<false>::empty();
            for (weight, row) in &scenarios {
                let mut partial = Placements::empty();
                for &b in &reduced {
                    partial.extend([
                        at(row, b)?,
                        at(row, b | x)?,
                        at(row, b | y)?,
                        at(row, b | x | y)?,
                    ]);
                }
                partial.finish(
                    &births,
                    [at(row, x)?, at(row, y)?, at(row, x | y)?],
                    *weight,
                    &mut total,
                )?;
            }
            tails.push(total.probabilities()?);
        }
    }
    Ok(())
}
