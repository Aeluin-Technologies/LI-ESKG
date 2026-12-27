//! Source-rate equivalence on the K2 hierarchical grid, conditional on
//! the declared nonconstant dictionary and exogenous source labels.
use super::{
    Cell, Estimate, Fallible, Invalid, Problem, at_mut, check, prepare, sum,
};

/// Structurally distinguishable functions on the four-cell grid.
/// No variant asserts precision, order of quality or transfer.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Resolution {
    /// Each training group is a singleton.
    None,
    /// Only the first source rate is resolved.
    SourceZero,
    /// Only the second source rate is resolved.
    SourceOne,
    /// The two mixed cells have identical distributions.
    Unordered,
    /// Every ordered cell has its own distribution.
    Ordered,
}

/// Confidential design diagnostics. Stage membership may disclose
/// whether verified groups contain repeated reports from one source.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SourceDesign {
    /// Verified training groups, conditional on their memberships.
    pub training: Resolution,
    /// Unlabelled prediction roster with unrestricted partitions.
    pub prediction: Resolution,
    /// Independent rosters sharing a common rate cell.
    pub combined: Resolution,
}

#[derive(Default)]
struct Counts {
    zero: usize,
    one: usize,
}
impl Counts {
    fn record(&mut self, source: usize) -> Fallible<()> {
        match source {
            0 => self.zero += 1,
            1 => self.one += 1,
            _ => return Err(Invalid),
        }
        Ok(())
    }

    fn pairs(&self) -> Pairs {
        Pairs {
            zero: self.zero >= 2,
            one: self.one >= 2,
            cross: self.zero > 0 && self.one > 0,
        }
    }
}

#[derive(Default, Clone, Copy)]
struct Pairs {
    zero: bool,
    one: bool,
    cross: bool,
}

impl Pairs {
    fn union(self, other: Self) -> Self {
        Self {
            zero: self.zero || other.zero,
            one: self.one || other.one,
            cross: self.cross || other.cross,
        }
    }

    fn resolution(self) -> Resolution {
        match (self.zero, self.cross, self.one) {
            (false, false, false) => Resolution::None,
            (true, false, false) => Resolution::SourceZero,
            (false, false, true) => Resolution::SourceOne,
            (false, true, false) => Resolution::Unordered,
            _ => Resolution::Ordered,
        }
    }
}

fn classify(p: &Problem<'_>) -> Fallible<SourceDesign> {
    let mut groups: Vec<Counts> =
        (0..p.training.len()).map(|_| Counts::default()).collect();
    for (&source, &label) in p.train_sources.iter().zip(p.labels) {
        at_mut(&mut groups, label)?.record(source)?;
    }
    let train = groups
        .into_iter()
        .fold(Pairs::default(), |all, g| all.union(g.pairs()));
    let mut roster = Counts::default();
    for &source in p.sources {
        roster.record(source)?;
    }
    let observed = roster.pairs();
    Ok(SourceDesign {
        training: train.resolution(),
        prediction: observed.resolution(),
        combined: train.union(observed).resolution(),
    })
}

/// Infer one K2 hierarchical rate cell and report the resolution of
/// its four-cell experiment. The caller must supply a common authentic
/// background. Pair types are combined across stages, never across rows
/// of independent rosters.
///
/// # Errors
/// Returns the same refusals as [super::infer]. Additionally rejects
/// other cells and unconfirmed nonconstant support.
pub fn infer_rates(
    p: &Problem<'_>,
    live: impl Fn() -> bool,
) -> Fallible<(Estimate, SourceDesign)> {
    let plan = prepare(p, &live)?;
    if !matches!(
        p.cell,
        Cell::LowLow | Cell::LowHigh | Cell::HighLow | Cell::HighHigh
    ) || matches!(p.fine,[q] if *q>=1.-1e-12)
    {
        return Err(Invalid);
    }
    let design = classify(p)?;
    check(&live)?;
    Ok((sum(p, plan, live)?, design))
}

#[cfg(test)]
mod tests {
    use li_core::partition::{Prior, Profile, Selection};

    use super::*;
    use crate::finite::SolveError;

    #[test]
    fn refuses_cancelled_design() {
        let p = Problem {
            selection: Selection {
                profile: Profile::StandardEntityResolution,
                prior: Prior::MicroEp {
                    lambda_ppm: 1_000_000,
                    discount_ppm: 0,
                },
            },
            cell: Cell::HighLow,
            training: &[0, 1],
            train_sources: &[0, 1],
            labels: &[0, 1],
            observed: &[0, 1],
            sources: &[0, 1],
            parent: &[0, 0],
            fine: &[0.1, 0.2],
            coarse: &[0.3],
            work: 60_000_000_000,
            bytes: 268_435_456,
        };
        let polls = std::cell::Cell::new(0);
        let x = infer_rates(&p, || {
            polls.set(polls.get() + 1);
            polls.get() < 2
        });
        assert!(matches!(x, Err(SolveError::Cancelled)));
        assert_eq!(polls.get(), 2);
    }
}
