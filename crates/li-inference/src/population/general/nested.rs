//! K2. Exact elimination with fine, coarsened and redrawn reports.
//! All compact projections, training memberships and outputs are private.
//! The caller owns authorization, provenance and any complete Q factors.
mod counts;
mod marks;
mod resolution;
mod root;

use std::collections::BTreeMap;

use li_core::partition::{Prior, Profile, Selection};
pub use resolution::{Resolution, SourceDesign, infer_rates};

use super::{Fallible, Invalid, Numeric, SolveError, at, at_mut, check};

/// One predeclared cell of the two-source law. The host integrates
/// complete predictions using the corresponding T and U evidence.
#[derive(Clone, Copy)]
pub enum Cell {
    /// K1 with retention one half.
    Joint,
    /// Half the rows retain at least one key.
    Equal,
    /// Half the rows retain both keys.
    Partial,
    /// Both sources have low fine preservation.
    LowLow,
    /// Only the second source has high fine preservation.
    LowHigh,
    /// Only the first source has high fine preservation.
    HighLow,
    /// Both sources have high fine preservation.
    HighHigh,
}
/// Two finite source preservation rates for a fixed half-coarse channel.
/// Neither a posterior weight nor a source identification claim.
#[derive(Clone, Copy)]
pub struct Retention([f64; 2]);

impl Retention {
    /// Check the two coordinates before evaluating any report.
    ///
    /// # Errors
    /// Rejects nonfinite values and rates outside the admitted interior.
    pub fn new(rates: [f64; 2]) -> Result<Self, SolveError> {
        if rates.iter().all(|x| (1e-8..=1. - 1e-8).contains(x)) {
            Ok(Self(rates))
        } else {
            Err(Invalid)
        }
    }
}

trait Channel: Copy {
    fn rates(self) -> ([f64; 2], f64);
}

impl Channel for Retention {
    fn rates(self) -> ([f64; 2], f64) {
        (self.0, 0.5)
    }
}

impl Channel for Cell {
    fn rates(self) -> ([f64; 2], f64) {
        match self {
            Self::Joint => ([0.5; 2], 0.),
            Self::Equal => ([0.25; 2], 1. / 3.),
            Self::Partial => ([0.5; 2], 0.5),
            Self::LowLow => ([0.25; 2], 0.5),
            Self::LowHigh => ([0.25, 0.75], 0.5),
            Self::HighLow => ([0.75, 0.25], 0.5),
            Self::HighHigh => ([0.75; 2], 0.5),
        }
    }
}

/// One bounded experiment with preauthorized T and U rosters.
pub struct Problem<'a, C = Cell> {
    /// Standard M-EP(1,0) only.
    pub selection: Selection,
    /// Predeclared rate cell.
    pub cell: C,
    /// Fine keys of labelled training reports.
    pub training: &'a [usize],
    /// Source indices of training reports.
    pub train_sources: &'a [usize],
    /// Canonical membership labels of T only.
    pub labels: &'a [usize],
    /// Fine keys on the complete prediction roster.
    pub observed: &'a [usize],
    /// Prediction source indices.
    pub sources: &'a [usize],
    /// Coarse key per fine key, in first occurrence order.
    pub parent: &'a [usize],
    /// Positive fine masses from a common background.
    pub fine: &'a [f64],
    /// Positive parent masses, including unobserved children.
    pub coarse: &'a [f64],
    /// Caller work ceiling.
    pub work: u64,
    /// Caller solver memory ceiling.
    pub bytes: u64,
}

/// Confidential co-reference tails and observation log ratios to Q.
pub struct Estimate {
    /// Row to equivalence-class mapping.
    pub groups: Vec<usize>,
    /// Ordered group cells with link and separation probabilities.
    pub tails: Vec<(usize, usize, f64, f64)>,
    /// Conditional training log ratio for the supplied memberships.
    pub training: f64,
    /// Prediction log ratio at the given cell.
    pub prediction: f64,
    /// Counts of underflows in exponentiation, normalization and weighted
    /// sums.
    pub dropped: [u64; 3],
    /// Work reservation.
    pub work: u64,
    /// Solver storage reservation excluding caller and codec.
    pub bytes: u64,
}

#[derive(Default)]
struct Audit {
    exp: u64,
    normalized: u64,
    products: u64,
}
impl Audit {
    fn exp(&mut self, log: f64) -> f64 {
        let x = log.exp();
        self.exp += u64::from(x == 0. && log.is_finite());
        x
    }

    fn product(&mut self, x: f64, y: f64) -> f64 {
        let z = x * y;
        self.products += u64::from(z == 0. && x != 0. && y != 0.);
        z
    }

    fn normalize(&mut self, v: &mut [f64]) -> Fallible<f64> {
        let max = v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        if !max.is_finite() {
            return Err(Numeric);
        }
        let mut sum = 0.;
        for x in &mut *v {
            *x = self.exp(*x - max);
            sum += *x;
        }
        let mut total = 0.;
        for x in v {
            let w = *x / sum;
            self.normalized += u64::from(*x > 0. && w == 0.);
            *x = w;
            total += w;
        }
        if (total - 1.).abs() < 1e-12 {
            Ok(max + sum.ln())
        } else {
            Err(Numeric)
        }
    }
}

fn dense(v: impl Iterator<Item = usize>) -> Fallible<usize> {
    let mut n = 0;
    for i in v {
        if i > n {
            return Err(Invalid);
        }
        n += usize::from(i == n);
    }
    Ok(n)
}

fn validate(p: &Problem<'_, impl Channel>) -> Fallible<()> {
    let t = p.training.len();
    let n = p.observed.len();
    if !(2..=512).contains(&t) ||
        !(2..=512).contains(&n) ||
        p.train_sources.len() != t ||
        p.sources.len() != n ||
        p.labels.len() != t ||
        p.parent.len() != p.fine.len() ||
        p.fine.len() > n + t ||
        p.coarse.len() > p.fine.len() ||
        p.selection !=
            (Selection {
                profile: Profile::StandardEntityResolution,
                prior: Prior::MicroEp {
                    lambda_ppm: 1_000_000,
                    discount_ppm: 0,
                },
            }) ||
        p.sources.iter().chain(p.train_sources).any(|&s| s > 1) ||
        dense(p.training.iter().chain(p.observed).copied())? != p.fine.len() ||
        dense(p.parent.iter().copied())? != p.coarse.len() ||
        p.fine
            .iter()
            .chain(p.coarse)
            .any(|q| !(1e-200..=1.).contains(q)) ||
        p.coarse.iter().sum::<f64>() > 1. + 1e-12
    {
        return Err(Invalid);
    }
    dense(p.labels.iter().copied())?;
    let mut sums = vec![0.; p.coarse.len()];
    for (&j, &mass) in p.parent.iter().zip(p.fine) {
        *at_mut(&mut sums, j)? += mass / at(p.coarse, j)?;
    }
    if sums.iter().any(|&x| x > 1. + 1e-12) {
        return Err(Invalid);
    }
    Ok(())
}

#[derive(Default)]
struct Leaf {
    alpha: Option<f64>,
    rows: BTreeMap<usize, Vec<usize>>,
}
struct Parent {
    alpha: Option<f64>,
    leaves: Vec<Leaf>,
    size: usize,
}
impl Parent {
    fn width(&self) -> usize {
        self.leaves.iter().map(|l| l.rows.len()).sum()
    }
}

fn groups(p: &Problem<'_, impl Channel>) -> Fallible<Vec<Parent>> {
    let n = p.observed.len() as f64;
    let mut by_parent =
        BTreeMap::<usize, BTreeMap<usize, Vec<(usize, usize)>>>::new();
    for (i, (&key, &s)) in p.observed.iter().zip(p.sources).enumerate() {
        by_parent
            .entry(at(p.parent, key)?)
            .or_default()
            .entry(key)
            .or_default()
            .push((s, i));
    }
    let mut global = Leaf::default();
    let mut out = Vec::new();
    for (a, children) in by_parent {
        let size = children.values().map(Vec::len).sum::<usize>();
        let mut leaves = Vec::new();
        let mut singles = Leaf::default();
        for (h, rows) in children {
            let mut repeated = Leaf {
                alpha: Some(n * at(p.fine, h)?),
                ..Leaf::default()
            };
            let target = if size == 1 {
                &mut global
            } else if rows.len() == 1 {
                &mut singles
            } else {
                &mut repeated
            };
            for (s, i) in rows {
                target.rows.entry(s).or_default().push(i);
            }
            if !repeated.rows.is_empty() {
                leaves.push(repeated);
            }
        }
        if !singles.rows.is_empty() {
            leaves.push(singles);
        }
        if size > 1 {
            out.push(Parent {
                alpha: Some(n * at(p.coarse, a)?),
                leaves,
                size,
            });
        }
    }
    if !global.rows.is_empty() {
        out.push(Parent {
            alpha: None,
            size: global.rows.values().map(Vec::len).sum(),
            leaves: vec![global],
        });
    }
    Ok(out)
}

fn reserve(
    p: &Problem<'_, impl Channel>,
    nodes: &[Parent],
) -> Fallible<(u64, u64)> {
    let t = p.training.len() as u64;
    let n = p.observed.len() as u64;
    let mut work = 128 * (t + n + 1).pow(2) + 128 * (n + 1).pow(3);
    let mut bytes = 2_097_152 + 384 * (n + 1).pow(2) + 128 * (t + n + 1);
    for node in nodes.iter().filter(|x| x.alpha.is_some()) {
        let k = node.size as u64 + 1;
        let v = node.width() as u64 + 1;
        work += 512 * k * k * v * v;
        bytes += 512 * k * v * v;
    }
    if !(work..=60_000_000_000).contains(&p.work) ||
        !(bytes..=268_435_456).contains(&p.bytes)
    {
        return Err(SolveError::Budget);
    }
    Ok((work, bytes))
}

/// Sum the law on a complete roster without pruning by observed agreement.
///
/// # Errors
/// Rejects invalid projections, insufficient quotas, cancellation or
/// numerical failures. No partial result or identity decision is returned.
pub fn infer(p: &Problem<'_>, live: impl Fn() -> bool) -> Fallible<Estimate> {
    sum(p, prepare(p, &live)?, live)
}

/// Evaluate a single explicit-rate cell on the complete roster. The
/// research host owns the training distribution and mixing weights.
///
/// # Errors
/// Returns the same validation, budget, cancellation and numerical
/// failures as [infer]. No structural classification is inferred.
pub fn infer_at(
    p: &Problem<'_, Retention>,
    live: impl Fn() -> bool,
) -> Fallible<Estimate> {
    sum(p, prepare(p, &live)?, live)
}

struct Plan {
    nodes: Vec<Parent>,
    work: u64,
    bytes: u64,
}

fn prepare(
    p: &Problem<'_, impl Channel>,
    live: &impl Fn() -> bool,
) -> Fallible<Plan> {
    check(live)?;
    validate(p)?;
    let nodes = groups(p)?;
    let (work, bytes) = reserve(p, &nodes)?;
    Ok(Plan { nodes, work, bytes })
}

fn sum(
    p: &Problem<'_, impl Channel>,
    plan: Plan,
    live: impl Fn() -> bool,
) -> Fallible<Estimate> {
    let Plan { nodes, work, bytes } = plan;
    let mut groups = vec![0; p.observed.len()];
    let mut sizes = Vec::new();
    for node in &nodes {
        for rows in node.leaves.iter().flat_map(|x| x.rows.values()) {
            for &i in rows {
                *at_mut(&mut groups, i)? = sizes.len();
            }
            sizes.push(rows.len());
        }
    }
    let mut audit = Audit::default();
    let training = counts::training(p, &mut audit, &live)?;
    let mut tables = Vec::new();
    for node in nodes {
        check(&live)?;
        tables.push(counts::coarse(node, p.cell, &mut audit, &live)?);
    }
    let (prediction, tails) =
        root::infer(tables, &sizes, p.observed.len(), &mut audit, &live)?;
    check(&live)?;
    if !training.is_finite() || !prediction.is_finite() {
        return Err(Numeric);
    }
    Ok(Estimate {
        training,
        prediction,
        tails,
        groups,
        dropped: [audit.exp, audit.normalized, audit.products],
        work,
        bytes,
    })
}

#[cfg(test)]
mod tests {
    use std::cell::Cell as Polls;

    use super::*;
    #[test]
    fn continuous_admission_and_cancellation() -> Result<(), SolveError> {
        for f in [0., 1., -0.1, f64::INFINITY, f64::NAN] {
            assert!(Retention::new([0.3, f]).is_err());
            assert!(Retention::new([f, 0.3]).is_err());
        }
        let p = Problem {
            selection: Selection {
                profile: Profile::StandardEntityResolution,
                prior: Prior::MicroEp {
                    lambda_ppm: 1_000_000,
                    discount_ppm: 0,
                },
            },
            cell: Retention::new([1e-8, 1. - 1e-8])?,
            training: &[0, 1],
            labels: &[0, 0],
            train_sources: &[0, 1],
            observed: &[0, 1],
            sources: &[1, 0],
            parent: &[0, 0],
            fine: &[0.1, 0.1],
            coarse: &[0.3],
            bytes: 268_435_456,
            work: 60_000_000_000,
        };
        let polls = Polls::new(0);
        let got = infer_at(&p, || {
            polls.set(polls.get() + 1);
            polls.get() < 3
        });
        assert!(matches!(got, Err(SolveError::Cancelled)));
        assert_eq!(polls.get(), 3);
        Ok(())
    }

    #[test]
    fn cancel_during_marked_convolution() {
        let mut audit = Audit::default();
        let mut leaf = Leaf {
            alpha: Some(1.),
            ..Leaf::default()
        };
        leaf.rows.insert(0, (0..128).collect());
        let node = Parent {
            alpha: Some(2.),
            leaves: vec![leaf],
            size: 128,
        };
        let calls = Polls::new(0);
        let result = counts::coarse(node, Cell::Partial, &mut audit, &|| {
            calls.set(calls.get() + 1);
            calls.get() < 100
        });
        assert!(matches!(result, Err(SolveError::Cancelled)));
    }
}
