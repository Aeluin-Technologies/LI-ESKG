//! Restricted-growth enumeration and absolute evidence.
use super::{
    Fallible, Invalid, Law, Numeric, Rates, Request, Run, Selection, at,
    check, log_prior, score,
};

pub(super) fn count(n: usize) -> Fallible<usize> {
    at(&[1, 1, 2, 5, 15, 52, 203, 877, 4140], n)
}

pub(super) fn normalize(values: &mut [f64]) -> Fallible<f64> {
    let max = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut sum = 0.;
    for x in values.iter_mut() {
        *x = (*x - max).exp();
        sum += *x;
    }
    for x in values {
        *x /= sum;
        if !x.is_normal() {
            return Err(Numeric);
        }
    }
    Ok(max + sum.ln())
}

/// Log probability of the observations for a completed exhaustive run
/// under its original law and selection. Restores the row offsets.
///
/// # Errors
/// Reject sampled, malformed or numerically unsupported inputs. This
/// calculation does not authenticate the provenance of the run.
pub fn log_evidence(
    law: &Law,
    selection: Selection,
    run: &Run,
) -> Fallible<f64> {
    evidence(law, selection, run, &|| true)
}

pub(super) fn evidence(
    law: &Law,
    selection: Selection,
    run: &Run,
    live: &impl Fn() -> bool,
) -> Fallible<f64> {
    let n = law.size();
    let count = count(n)?;
    if !selection.valid() ||
        !run.scenarios.is_empty() ||
        run.report.worlds.len() != count ||
        run.report.log_weights.len() != count ||
        run.report.worlds.iter().any(|w| w.len() != n)
    {
        return Err(Invalid);
    }
    let rates = Rates::new(selection.prior, n)?;
    let mut prior = run
        .report
        .worlds
        .iter()
        .map(|world| {
            check(live)?;
            log_prior(world, &rates)
        })
        .collect::<Fallible<Vec<_>>>()?;
    let value = normalize(&mut run.report.log_weights.clone())? -
        normalize(&mut prior)? +
        law.total_offset();
    value.is_finite().then_some(value).ok_or(Numeric)
}

pub(super) fn enumerate(
    law: &Law,
    r: &Request<'_>,
    rates: &Rates,
    run: &mut Run,
    live: &impl Fn() -> bool,
    rows: &[super::literal::Row],
) -> Fallible<()> {
    let report = &mut run.report;
    visit(law.size(), live, |world| {
        let target = score(law, world, rates)? +
            super::literal::adjustment(rows, world)?;
        // Opposing regimes can leave huge common terms after row centering.
        // Do not infer small prior contrasts from a rounded absolute log
        // score.
        if target.abs() > 8192. {
            return Err(Numeric);
        }
        report.log_weights.push(target);
        report.worlds.push(world.to_vec());
        Ok(())
    })?;
    run.masses.clone_from(&report.log_weights);
    normalize(&mut run.masses)?;
    for &(i, j) in r.queries {
        check(live)?;
        let (mut p, mut q) = (0., 0.);
        for (w, &mass) in report.worlds.iter().zip(&run.masses) {
            if at(w, i)? == at(w, j)? {
                p += mass
            } else {
                q += mass
            }
        }
        let total = p + q;
        if !p.is_normal() || !q.is_normal() || (total - 1.).abs() >= 1e-10 {
            return Err(Numeric);
        }
        report.probabilities.push(p / total);
        report.complements.push(q / total);
    }
    Ok(())
}

pub(super) fn visit(
    size: usize,
    live: &impl Fn() -> bool,
    mut consume: impl FnMut(&[usize]) -> Fallible<()>,
) -> Fallible<()> {
    let mut world = vec![0; size];
    loop {
        check(live)?;
        consume(&world)?;
        let Some(i) = (1..world.len()).rev().find(|&i| {
            let Some((head, tail)) = world.split_at_checked(i) else {
                return false;
            };
            tail.first() <= head.iter().max()
        }) else {
            break;
        };
        let tail = world.get_mut(i..).ok_or(Invalid)?;
        let (next, rest) = tail.split_first_mut().ok_or(Invalid)?;
        *next += 1;
        rest.fill(0);
    }
    Ok(())
}
