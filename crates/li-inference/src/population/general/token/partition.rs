//! Exact likelihood of a complete partition, marginalizing the finite order
//! design. The parent of each row must lead to the unique earliest root of its
//! block.

use super::{
    Arm, Channel, Fallible, Invalid, Numeric, Problem, SolveError, Strength,
    at, at_mut, check, joint_channel, positive, validate,
};

const CONCENTRATIONS: [f64; 4] = [0.25, 1., 4., 16.];

/// One F4 conditional distribution. The other event has probability
/// `1 - exp(log_minor)`, kept symbolic even when the small mass underflows.
#[derive(Clone, Copy, PartialEq)]
pub struct PartitionMass {
    /// M-EP concentration per observation.
    pub lambda: f64,
    /// Log feature likelihood relative to the product of root probabilities.
    pub log_reports: f64,
    /// Log of the smaller event probability, at most log(1/2).
    pub log_minor: f64,
    /// True if the scored partition is the smaller event, including ties.
    pub partition_is_minor: bool,
}

/// Private score, without raw labels, order weights or authorization.
#[derive(PartialEq)]
pub struct PartitionScore {
    /// Conditional probabilities in the fixed F3 concentration order.
    pub grid: [PartitionMass; 4],
    /// Log of the common root probability product.
    pub log_root: f64,
    /// Complete positive dictionary pair count.
    pub linked: usize,
    /// Complete negative dictionary pair count.
    pub unlinked: usize,
    /// Work reserved before fitting.
    pub work: u64,
    /// Solver storage reserved before fitting.
    pub bytes: u64,
}

impl std::fmt::Debug for PartitionScore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PartitionScore").finish_non_exhaustive()
    }
}

#[derive(Default, Clone, Copy)]
struct Sum {
    total: f64,
    carry: f64,
}

impl Sum {
    fn add(&mut self, value: f64) {
        let adjusted = value - self.carry;
        let next = self.total + adjusted;
        self.carry = (next - self.total) - adjusted;
        self.total = next;
    }
}

fn log_add(a: f64, b: f64) -> f64 {
    a.max(b) + (-(a - b).abs()).exp().ln_1p()
}

fn log_other(x: f64) -> Fallible<f64> {
    if !x.is_finite() || x >= 0. {
        return Err(Numeric);
    }
    Ok(if x < -std::f64::consts::LN_2 {
        (-x.exp()).ln_1p()
    } else {
        (-x.exp_m1()).ln()
    })
}

#[derive(Default, Clone, Copy)]
struct Integrated {
    sums: Option<(f64, f64, f64)>,
}

impl Integrated {
    fn add(&mut self, reports: f64, conditional: f64) -> Fallible<()> {
        let first = reports + conditional;
        let other = reports + log_other(conditional)?;
        if !reports.is_finite() || !first.is_finite() || !other.is_finite() {
            return Err(Numeric);
        }
        self.sums = Some(match self.sums {
            Some((d, a, b)) => {
                (log_add(d, reports), log_add(a, first), log_add(b, other))
            },
            None => (reports, first, other),
        });
        Ok(())
    }

    fn finish(
        self,
        lambda: f64,
        m: usize,
        root: f64,
    ) -> Fallible<PartitionMass> {
        let (reports, first, other) = self.sums.ok_or(Invalid)?;
        let log_reports = reports - (m as f64).ln();
        let delta = (first - other).abs();
        let log_minor = -delta - (-delta).exp().ln_1p();
        if !log_minor.is_finite() ||
            log_minor > -std::f64::consts::LN_2 ||
            !log_reports.is_finite() ||
            root + log_reports >= 1e-10 ||
            (log_add(first, other) - reports).abs() >= 1e-10
        {
            return Err(Numeric);
        }
        Ok(PartitionMass {
            lambda,
            log_reports,
            log_minor,
            partition_is_minor: first <= other,
        })
    }
}

fn admit(
    p: &Problem<'_>,
    labels: &[usize],
    orders: &[Vec<usize>],
    live: &impl Fn() -> bool,
) -> Fallible<(u64, u64)> {
    if p.arm != Arm::Joint ||
        labels.len() != p.rows.len() ||
        !(1..=100).contains(&orders.len())
    {
        return Err(Invalid);
    }
    let (work, bytes) = validate(p, live)?;
    let n = labels.len();
    let m = orders.len() as u64;
    let size = n as u64;
    let work = work + 256 * m * size * size + 65536;
    let bytes = bytes + 64 * m * size + 65536;
    if work > p.work || bytes > p.bytes {
        return Err(SolveError::Budget);
    }
    let mut next = 0;
    for &label in labels {
        check(live)?;
        if label > next {
            return Err(Invalid);
        }
        next += usize::from(label == next);
    }
    for order in orders {
        if order.len() != n {
            return Err(Invalid);
        }
        let mut seen = [false; 512];
        for &idx in order {
            check(live)?;
            if idx >= n || std::mem::replace(at_mut(&mut seen, idx)?, true) {
                return Err(Invalid);
            }
        }
    }
    Ok((work, bytes))
}

fn integrate(
    channel: &Channel,
    labels: &[usize],
    order: &[usize],
    grid: &mut [Integrated; 4],
    live: &impl Fn() -> bool,
) -> Fallible<()> {
    let n = labels.len();
    let mut rows = [(Sum::default(), Sum::default()); 4];
    for (i, &child) in order.iter().enumerate().skip(1) {
        check(live)?;
        let block = at(labels, child)?;
        let mut same = Sum::default();
        let mut different = Sum::default();
        for (j, &parent) in order.iter().take(i).enumerate() {
            if j.is_multiple_of(32) {
                check(live)?;
            }
            let offset =
                child * (n - 1) + parent - usize::from(parent > child);
            let weight = at(&channel.ratios, offset)?;
            if at(labels, parent)? == block {
                same.add(weight);
            } else {
                different.add(weight);
            }
        }
        // Exactly the first occurrence of a block must choose the root.
        for ((reports, conditional), lambda) in
            rows.iter_mut().zip(CONCENTRATIONS)
        {
            let theta = n as f64 * lambda;
            let (a, b) = if same.total == 0. {
                (theta, different.total)
            } else {
                (same.total, theta + different.total)
            };
            conditional.add(-positive(b / positive(a)?)?.ln_1p());
            reports.add(
                positive(
                    (theta + same.total + different.total) /
                        (theta + i as f64),
                )?
                .ln(),
            );
        }
    }
    for (slot, (reports, conditional)) in grid.iter_mut().zip(rows) {
        slot.add(reports.total, conditional.total)?;
    }
    Ok(())
}

/// Score a complete preauthorized partition against a multiset of orders.
/// All reports, labels and permutations refer to the original row indices.
/// Repeated whole orders contribute their multiplicity. Per-row labels
/// must follow first-appearance order. The host must authenticate coverage.
///
/// # Errors
/// Return no partial data for malformed frames, cancellation, budget
/// exhaustion or an inconsistent likelihood or probability identity.
pub fn partition_score(
    p: &Problem<'_>,
    strength: Strength,
    labels: &[usize],
    orders: &[Vec<usize>],
    live: impl Fn() -> bool,
) -> Fallible<PartitionScore> {
    check(&live)?;
    let (work, bytes) = admit(p, labels, orders, &live)?;
    let channel = joint_channel(p, strength, &live)?;
    let mut grid = [Integrated::default(); 4];
    for order in orders {
        check(&live)?;
        integrate(&channel, labels, order, &mut grid, &live)?;
    }
    let [a, b, c, d] = grid;
    let [x, y, z, t] = CONCENTRATIONS;
    let finish =
        |s: Integrated, l| s.finish(l, orders.len(), channel.log_root);
    let grid = [finish(a, x)?, finish(b, y)?, finish(c, z)?, finish(d, t)?];
    check(&live)?;
    Ok(PartitionScore {
        grid,
        log_root: channel.log_root,
        linked: channel.linked,
        unlinked: channel.unlinked,
        work,
        bytes,
    })
}
