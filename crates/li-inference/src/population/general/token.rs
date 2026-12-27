//! F2 private ordered copying experiment. Only a sampled parent can
//! contribute to a child. See docs/general/TokenProtocol.md for the law.
//! No receipt, production dispatch, release decision or external authority.

mod background;
mod partition;
mod tilt;

use background::Base;
pub use partition::{PartitionMass, PartitionScore, partition_score};
use tilt::Tilt;

use super::{Fallible, Invalid, Numeric, SolveError, at, at_mut, check};

/// A pair of independently nullable token sequences. Empty is present.
pub type Report = [Option<Vec<String>>; 2];

/// Training frame only. Every test parent remains possible.
#[derive(Clone, Copy)]
pub enum Design<'a> {
    /// All training pairs, including same-source pairs.
    All,
    /// Only cross-file training pairs using validated binary source labels.
    Cross(&'a [u8]),
}

/// Three prespecified training contrasts sharing the same root law.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Arm {
    /// Product of two exact agreement versus difference ratios.
    Equality,
    /// Product of marginal overlap ratios.
    Overlap,
    /// Ratio of two shrunken joint probability tables.
    Joint,
}

/// F3 distortion exponents applied to the unnormalized joint table.
#[derive(Clone, Copy)]
pub enum Strength {
    /// Square root.
    Half,
    /// F2 joint channel.
    Unit,
    /// Power 1.5.
    ThreeHalves,
    /// Square.
    Double,
}

impl Strength {
    fn apply(self, value: f64) -> Fallible<f64> {
        positive(match self {
            Self::Half => value.sqrt(),
            Self::Unit => value,
            Self::ThreeHalves => value * value.sqrt(),
            Self::Double => value * value,
        })
    }
}

/// Private authorized input. The host must ensure independent training
/// groups, projection integrity and permission for both populations.
pub struct Problem<'a> {
    /// Training reports only.
    pub training: &'a [Report],
    /// Canonical training partition.
    pub groups: &'a [usize],
    /// Admissible training pairs.
    pub design: Design<'a>,
    /// Evaluation reports without labels.
    pub rows: &'a [Report],
    /// Fixed observation alternative.
    pub arm: Arm,
    /// Solver work ceiling.
    pub work: u64,
    /// Solver storage allowance, separate from wire limits.
    pub bytes: u64,
}

/// Confidential likelihoods for one ordered experiment. Ratios apply to
/// mutually exclusive parents and must never be multiplied over parents.
#[derive(PartialEq)]
pub struct Channel {
    /// Log of the root density product in original row order.
    pub log_root: f64,
    /// Child-major density ratios, in ascending parent order without self.
    pub ratios: Vec<f64>,
    /// Complete eligible positive training pairs.
    pub linked: usize,
    /// Complete eligible negative training pairs.
    pub unlinked: usize,
    /// Deterministic work charge.
    pub work: u64,
    /// Deterministic storage charge.
    pub bytes: u64,
}

impl std::fmt::Debug for Channel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Channel").finish_non_exhaustive()
    }
}

fn positive(v: f64) -> Fallible<f64> {
    (v > 0. && v.is_normal()).then_some(v).ok_or(Numeric)
}

fn validate(
    p: &Problem<'_>,
    live: &impl Fn() -> bool,
) -> Fallible<(u64, u64)> {
    let t = p.training.len();
    let n = p.rows.len();
    if !(2..=512).contains(&t) ||
        !(2..=512).contains(&n) ||
        p.groups.len() != t
    {
        return Err(Invalid);
    }
    if let Design::Cross(s) = p.design &&
        (s.len() != t ||
            !s.contains(&0) ||
            !s.contains(&1) ||
            s.iter().any(|&v| v > 1))
    {
        return Err(Invalid);
    }
    let mut next = 0;
    for &v in p.groups {
        check(live)?;
        if v > next {
            return Err(Invalid);
        }
        next += usize::from(v == next);
    }
    for row in p.training.iter().chain(p.rows) {
        check(live)?;
        for field in row.iter().flatten() {
            if field.len() > 5 ||
                field.iter().any(|v| {
                    v.is_empty() ||
                        v.len() > 32 ||
                        v.contains(' ') ||
                        v.chars().count() > 8
                })
            {
                return Err(Invalid);
            }
        }
    }
    // At most 1,024 total rows, 130,816 training pairs and 261,632 ratios.
    let s = (t + n) as u64;
    let n = n as u64;
    let work = 16384 * s * s + 65536 * s + 65536;
    let bytes = 16384 * s + 16 * n * (n - 1) + 1048576;
    if !(work..=1_000_000_000_000).contains(&p.work) ||
        !(bytes..=536870912).contains(&p.bytes)
    {
        return Err(SolveError::Budget);
    }
    Ok((work, bytes))
}

/// Fit and normalize the private text channel on a complete roster.
///
/// # Errors
/// Return no partial data on malformed projections, empty training
/// classes, resource excess, cancellation or loss of representable mass.
pub fn channel(p: &Problem<'_>, live: impl Fn() -> bool) -> Fallible<Channel> {
    evaluate(p, Strength::Unit, live)
}

/// Evaluate one F3 joint distortion with its own conditional normalizer.
///
/// # Errors
/// Reject non-joint requests and propagate all [`channel`] failures.
pub fn joint_channel(
    p: &Problem<'_>,
    strength: Strength,
    live: impl Fn() -> bool,
) -> Fallible<Channel> {
    if p.arm != Arm::Joint {
        return Err(Invalid);
    }
    evaluate(p, strength, live)
}

fn evaluate(
    p: &Problem<'_>,
    strength: Strength,
    live: impl Fn() -> bool,
) -> Fallible<Channel> {
    check(&live)?;
    let (work, bytes) = validate(p, &live)?;
    check(&live)?;
    let tilt = Tilt::fit(p, strength, &live)?;
    check(&live)?;
    let a =
        Base::fit(p.training.iter().filter_map(|[x, _]| x.as_deref()), &live)?;
    let b =
        Base::fit(p.training.iter().filter_map(|[_, x]| x.as_deref()), &live)?;
    check(&live)?;
    let mut log_root = 0.;
    let mut carry = 0.;
    let mut parents = Vec::with_capacity(p.rows.len());
    for row in p.rows {
        check(&live)?;
        let mut events = [None, None];
        for ((value, base), mass) in row.iter().zip([&a, &b]).zip(&mut events)
        {
            if let Some(x) = value {
                let term = base.probability(x, &live)?.ln() - carry;
                let next = log_root + term;
                carry = (next - log_root) - term;
                log_root = next;
                *mass = Some(base.categories(x, &live)?);
            }
        }
        parents.push(tilt.prepare(events)?);
    }
    if !log_root.is_finite() || log_root > 0. {
        return Err(Numeric);
    }
    check(&live)?;
    let mut ratios = Vec::with_capacity(p.rows.len() * (p.rows.len() - 1));
    for (i, x) in p.rows.iter().enumerate() {
        check(&live)?;
        for (j, (h, mass)) in p.rows.iter().zip(&parents).enumerate() {
            if j.is_multiple_of(32) {
                check(&live)?;
            }
            if i != j {
                ratios.push(tilt.ratio(h, x, mass)?);
            }
        }
    }
    check(&live)?;
    Ok(Channel {
        log_root,
        ratios,
        linked: tilt.linked,
        unlinked: tilt.unlinked,
        work,
        bytes,
    })
}
