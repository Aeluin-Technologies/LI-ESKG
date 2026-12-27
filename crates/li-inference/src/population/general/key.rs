//! K1. Exact elimination for a retained literal or an independent redraw.
//! The caller owns the fitted background, grouped training authority and
//! joint T/U dictionary. No partition, action or receipt is issued.
mod moments;
mod weights;

use li_core::partition::{Prior, Profile, Selection};

use super::{Fallible, Invalid, Numeric, SolveError, at, at_mut, check};

/// Treatment of a single probability shared by both rosters.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Rate {
    /// Retain with probability one half.
    Fixed,
    /// Uniform prior, integrated over training and prediction.
    Integrated,
}

/// Pre-authorized, untrusted compact key projections.
pub struct Problem<'a> {
    /// Explicit standard M-EP(1,0) only.
    pub selection: Selection,
    /// Shared rate law, specified before scoring.
    pub rate: Rate,
    /// Key indices for the labelled population.
    pub training: &'a [usize],
    /// Verified membership in first-occurrence order for training only.
    pub labels: &'a [usize],
    /// Key indices for the full, independent prediction roster.
    pub observed: &'a [usize],
    /// Common positive background masses for T then U in first-occurrence
    /// order.
    pub masses: &'a [f64],
    /// Authorized operation units.
    pub work: u64,
    /// Authorized solver storage.
    pub bytes: u64,
}

/// Confidential exact-law summaries. Ratios omit full observation background
/// terms.
pub struct Estimate {
    /// Per-row groups. All singleton keys are in a final shared group.
    pub groups: Vec<usize>,
    /// Group indices, link and separation for two distinct rows.
    pub tails: Vec<(usize, usize, f64, f64)>,
    /// Training log evidence ratio and first two raw retention moments.
    pub training: [f64; 3],
    /// Predictive log evidence ratio followed by the two updated raw moments.
    pub prediction: [f64; 3],
    /// Underflows in exponentials, normalized probabilities and weighted
    /// products.
    pub dropped: [u64; 3],
    /// Preflighted solver work reservation.
    pub work: u64,
    /// Preflighted solver storage reservation.
    pub bytes: u64,
}

#[derive(Default)]
struct Audit {
    exp: u64,
    normalized: u64,
    products: u64,
}
impl Audit {
    fn weight(&mut self, log: f64) -> f64 {
        let w = log.exp();
        self.exp += u64::from(w == 0. && log.is_finite());
        w
    }

    fn product(&mut self, a: f64, b: f64) -> f64 {
        let w = a * b;
        self.products += u64::from(w == 0. && a != 0. && b != 0.);
        w
    }
}

#[derive(Clone, Copy)]
struct Group {
    size: usize,
    // None represents a pool of distinct singleton literals.
    alpha: Option<f64>,
}

fn dense(seq: impl Iterator<Item = usize>) -> Fallible<usize> {
    let mut size = 0;
    for i in seq {
        if i > size {
            return Err(Invalid);
        }
        size += usize::from(i == size);
    }
    Ok(size)
}

fn reserve(p: &Problem<'_>) -> Fallible<(u64, u64)> {
    let t = p.training.len() as u64;
    let n = p.observed.len() as u64;
    if !(2..=512).contains(&t) ||
        !(2..=512).contains(&n) ||
        p.labels.len() != p.training.len() ||
        p.masses.len() > p.training.len() + p.observed.len() ||
        p.selection !=
            (Selection {
                profile: Profile::StandardEntityResolution,
                prior: Prior::MicroEp {
                    lambda_ppm: 1_000_000,
                    discount_ppm: 0,
                },
            })
    {
        return Err(Invalid);
    }
    let work = 64 * (t + n + 1).pow(2) + 64 * (n + 1).pow(3);
    let bytes = 1_048_576 + 512 * (n + 1).pow(2) + 128 * (t + n + 1);
    if !(work..=10_000_000_000).contains(&p.work) ||
        !(bytes..=268_435_456).contains(&p.bytes)
    {
        return Err(SolveError::Budget);
    }
    dense(p.labels.iter().copied())?;
    if dense(p.training.iter().chain(p.observed).copied())? != p.masses.len() ||
        p.masses.iter().any(|q| !(1e-200..=1.).contains(q)) ||
        p.masses.iter().sum::<f64>() > 1. + 1e-12
    {
        return Err(Invalid);
    }
    Ok((work, bytes))
}

fn grouping(p: &Problem<'_>) -> Fallible<(Vec<Group>, Vec<usize>)> {
    let mut sizes = vec![0usize; p.masses.len()];
    for &k in p.observed {
        *at_mut(&mut sizes, k)? += 1;
    }
    let mut groups = Vec::new();
    let mut ids = vec![None; sizes.len()];
    let mut singles = 0;
    for ((&size, &q), id) in sizes.iter().zip(p.masses).zip(&mut ids) {
        if size == 1 {
            singles += 1;
        }
        if size >= 2 {
            *id = Some(groups.len());
            groups.push(Group {
                size,
                alpha: Some(p.observed.len() as f64 * q),
            });
        }
    }
    let pool = groups.len();
    if singles > 0 {
        groups.push(Group {
            size: singles,
            alpha: None,
        });
    }
    let rows = p
        .observed
        .iter()
        .map(|&k| Ok(at(&ids, k)?.unwrap_or(pool)))
        .collect::<Fallible<_>>()?;
    Ok((groups, rows))
}

/// Integrate the complete prediction roster with no pair pruning.
///
/// # Errors
/// Returns a contract, budget, cancellation or numerical failure. A partial
/// answer cannot be returned. Storage and work reservations exclude the host.
pub fn infer(p: &Problem<'_>, live: impl Fn() -> bool) -> Fallible<Estimate> {
    check(&live)?;
    let (work, bytes) = reserve(p)?;
    let (bins, groups) = grouping(p)?;
    let mut audit = Audit::default();
    let (training, terminal) = weights::terminal(p, &mut audit, &live)?;
    let (prediction, tails) =
        moments::eliminate(&bins, terminal, &mut audit, &live)?;
    check(&live)?;
    for [log, mean, second] in [training, prediction] {
        if !log.is_finite() ||
            !(0.0..1.0).contains(&mean) ||
            !(0.0..=mean).contains(&second) ||
            second + 1e-12 < mean * mean
        {
            return Err(Numeric);
        }
    }
    // The fixed law is a point mass. Check the propagated moments,
    // then report the analytical constants without summation drift.
    let prediction = match (p.rate, prediction) {
        (Rate::Fixed, [log, mean, second])
            if (mean - 0.5).abs() < 1e-10 && (second - 0.25).abs() < 1e-10 =>
        {
            [log, 0.5, 0.25]
        },
        (Rate::Fixed, _) => return Err(Numeric),
        (Rate::Integrated, values) => values,
    };
    Ok(Estimate {
        groups,
        tails,
        training,
        prediction,
        dropped: [audit.exp, audit.normalized, audit.products],
        work,
        bytes,
    })
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use super::*;

    #[test]
    fn cancellation_inside_elimination() -> Fallible<()> {
        let selection = Selection {
            profile: Profile::StandardEntityResolution,
            prior: Prior::MicroEp {
                lambda_ppm: 1_000_000,
                discount_ppm: 0,
            },
        };
        let observed: Vec<_> = (0..512).map(|i| i / 2).collect();
        let p = Problem {
            selection,
            observed: &observed,
            training: &[0, 1],
            labels: &[0, 1],
            masses: &[1. / 256.; 256],
            rate: Rate::Fixed,
            work: 10_000_000_000,
            bytes: 268_435_456,
        };
        let polls = Cell::new(0);
        let result = infer(&p, || {
            polls.set(polls.get() + 1);
            polls.get() <= 75
        });
        assert!(matches!(result, Err(SolveError::Cancelled)));
        Ok(())
    }
}
