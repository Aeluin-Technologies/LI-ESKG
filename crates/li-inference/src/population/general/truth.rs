//! Inference and one authorized field query on a finite history model.
//!
//! The run and the field posterior are calculated together. No caller
//! may inject a partition distribution into a trusted field assessment.
use li_core::partition::Selection;
use li_core::population::Budget;
use li_core::truth::{Projection, Trajectory};

use super::{
    Fallible, Invalid, Law, Method, Numeric, Request, Run, SolveError, at,
    check, infer, log_evidence,
};

/// Query one field for the entity containing a given observation.
#[derive(Clone, Copy)]
pub struct Anchor {
    /// Index in the authorized roster.
    pub row: usize,
    /// Index in the pinned schema.
    pub field: usize,
    /// Earlier valid instant. Must be covered by all histories.
    pub earlier: i64,
}

/// Frozen partition settings. Routing never consumes labels or fit results.
pub struct Plan<'a> {
    /// Explicit registry selection.
    pub selection: Selection,
    /// Compute, memory and replay limits.
    pub budget: Budget,
    /// Marginals requested in canonical order.
    pub queries: &'a [(usize, usize)],
    /// Proposal guides, never exclusions.
    pub guides: &'a [(usize, usize)],
    /// The one authorized trajectory summary.
    pub anchor: Anchor,
}

/// Log mass of the event and of its complement. None denotes a structural
/// zero in the finite support, independently of floating point precision.
pub type LogTails = [Option<f64>; 2];

/// Conditional field uncertainty. Every result remains advisory.
pub struct Posterior {
    /// Normalized log probabilities in the original trajectory order.
    pub log_states: Vec<f64>,
    /// Current simultaneous membership, one event per vocabulary option.
    pub membership: Vec<LogTails>,
    /// More than one currently true value.
    pub multiple: LogTails,
    /// Sets differ between the requested valid instants.
    pub changed: LogTails,
    /// A checked set differs from truth. Unmeasured fields are excluded.
    pub disagrees: Option<LogTails>,
    /// Two trajectories disagree on this query but give equal observed
    /// row likelihoods under every scenario. Absence of such a tie is
    /// insufficient to establish identification.
    pub observational_tie: bool,
}

/// One private computation, without a receipt or publication capability.
pub struct Analysis {
    /// Deterministic algorithm choice.
    pub method: Method,
    /// Conditional comparisons on the same roster.
    pub run: Run,
    /// Additional work reserved for the field query, outside the replayed
    /// run.
    pub diagnostic_work: u64,
    /// Additional space reserved for the field query, outside the replayed
    /// run.
    pub diagnostic_bytes: u64,
    /// Source and partition uncertainty integrated in the field query.
    pub posterior: Posterior,
    /// Absolute log evidence only for exact enumeration.
    pub evidence: Option<f64>,
    /// Compiled private emissions for matched scientific comparisons.
    pub law: Law,
}

/// Choose from existing kernels under the v1 set-trajectory protocol.
/// A roster with more than 256 rows and more guides than rows uses
/// indexed elimination to avoid repeated scans. No method is promoted.
pub fn route(law: &Law, guide_count: usize) -> Method {
    let n = law.size();
    if n <= 8 {
        Method::Exact
    } else if n > 864 || (n > 256 && guide_count > n) {
        Method::IndexedCollapsed
    } else if guide_count > 0 {
        Method::GuidedSplit
    } else if (2..law.states()).contains(&law.classes()) {
        Method::Partial
    } else {
        Method::Collapsed
    }
}

fn add(a: f64, b: f64) -> f64 {
    if a == f64::NEG_INFINITY {
        return b;
    }
    if b == f64::NEG_INFINITY {
        return a;
    }
    a.max(b) + (-(a - b).abs()).exp().ln_1p()
}

fn total(values: &[f64]) -> Fallible<f64> {
    let z = values.iter().copied().fold(f64::NEG_INFINITY, add);
    if !z.is_finite() {
        return Err(Numeric);
    }
    Ok(z)
}

fn history_probabilities(
    law: &Law,
    run: &Run,
    row: usize,
    live: &impl Fn() -> bool,
) -> Fallible<Vec<f64>> {
    let mut result = vec![f64::NEG_INFINITY; law.states()];
    let mut members = Vec::with_capacity(law.size());
    let mut scenarios = Vec::with_capacity(law.scenarios());
    for (i, (world, &mass)) in
        run.report.worlds.iter().zip(&run.masses).enumerate()
    {
        check(live)?;
        let label = at(world, row)?;
        members.clear();
        members.extend(
            world
                .iter()
                .enumerate()
                .filter_map(|(j, &k)| (k == label).then_some(j)),
        );
        scenarios.clear();
        if run.scenarios.is_empty() {
            for t in 0..law.scenarios() {
                let score = law.log_scenario(t).ok_or(Invalid)? +
                    law.centered_world(t, world).map_err(|_| Numeric)?;
                scenarios.push(score);
            }
            let z = total(&scenarios)?;
            for w in &mut scenarios {
                *w -= z
            }
        } else {
            // The retained scenario and partition are a single joint draw.
            scenarios.resize(law.scenarios(), f64::NEG_INFINITY);
            *scenarios.get_mut(at(&run.scenarios, i)?).ok_or(Invalid)? = 0.;
        }
        for (t, &weight) in scenarios.iter().enumerate() {
            if weight == f64::NEG_INFINITY {
                continue;
            }
            let terms =
                law.trajectory_logs(t, &members).map_err(|_| Numeric)?;
            for (p, log) in result.iter_mut().zip(terms) {
                *p = add(*p, mass.ln() + weight + log);
            }
        }
    }
    let z = total(&result)?;
    if z.abs() >= 1e-10 || !result.iter().all(|x| x.is_finite()) {
        return Err(Numeric);
    }
    for log in &mut result {
        *log -= z
    }
    Ok(result)
}

fn field(state: &Trajectory, time: i64, j: usize) -> Fallible<&[usize]> {
    state
        .at(time)
        .and_then(|v| v.values.get(j))
        .map(Vec::as_slice)
        .ok_or(Invalid)
}

fn tails(
    logs: &[f64],
    events: impl Iterator<Item = bool>,
) -> Fallible<LogTails> {
    let (mut yes, mut no) = (f64::NEG_INFINITY, f64::NEG_INFINITY);
    for (&x, flag) in logs.iter().zip(events) {
        if flag {
            yes = add(yes, x)
        } else {
            no = add(no, x)
        }
    }
    if add(yes, no).abs() >= 1e-10 {
        return Err(Numeric);
    }
    Ok([yes, no].map(|x| x.is_finite().then_some(x)))
}

fn equivalent(
    law: &Law,
    sets: &[(&[usize], &[usize])],
    live: &impl Fn() -> bool,
) -> Fallible<bool> {
    for (i, state) in sets.iter().enumerate() {
        for (j, other) in sets.iter().enumerate().take(i) {
            if state == other {
                continue;
            }
            check(live)?;
            let tied = (0..law.scenarios()).all(|t| {
                (0..law.size()).all(|k| {
                    law.row(t, k)
                        .and_then(|x| x.get(i).zip(x.get(j)))
                        .is_some_and(|(x, y)| (x - y).abs() <= 1e-12)
                })
            });
            if tied {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

/// Compile a preauthorized snapshot, solve its registered prior and
/// average field histories for the block containing the requested row.
/// Requires the host to maintain its lease for the complete operation.
///
/// # Errors
/// Invalid inputs, cancellation, budget failures or lost required
/// numerical support withhold the complete result.
pub fn analyze(
    p: &Projection,
    plan: &Plan<'_>,
    live: impl Fn() -> bool,
) -> Fallible<Analysis> {
    assess(p, plan, live, route)
}

/// Assess the same anchor using a globally resampled partition under
/// explicit zero-discount DP or M-EP. Requires full roster authorization.
/// This opt-in comparator never overrides the ordinary routing rule.
///
/// # Errors
/// As for [analyze], including rejection of incompatible priors.
pub fn analyze_reseating(
    p: &Projection,
    plan: &Plan<'_>,
    live: impl Fn() -> bool,
) -> Fallible<Analysis> {
    assess(p, plan, live, |_, _| Method::TrajectoryReseat)
}

fn assess(
    p: &Projection,
    plan: &Plan<'_>,
    live: impl Fn() -> bool,
    select: impl FnOnce(&Law, usize) -> Method,
) -> Fallible<Analysis> {
    check(&live)?;
    let a = plan.anchor;
    let row = p.rows.get(a.row).ok_or(Invalid)?;
    if a.earlier > row.valid_at || !plan.budget.valid() {
        return Err(Invalid);
    }
    let report = row.reports.get(a.field).ok_or(Invalid)?;
    let law = p.compile_checked(&live).map_err(|e| match e {
        li_core::dependence::ModelError::Cancelled => SolveError::Cancelled,
        li_core::dependence::ModelError::Mass => Numeric,
        _ => Invalid,
    })?;
    let sets = p
        .states
        .iter()
        .map(|state| {
            Ok((
                field(state, row.valid_at, a.field)?,
                field(state, a.earlier, a.field)?,
            ))
        })
        .collect::<Fallible<Vec<_>>>()?;
    let width = at(&p.domains, a.field)?;
    let method = select(&law, plan.guides.len());
    let draws = if method == Method::Exact {
        super::exact::count(law.size())?
    } else {
        plan.budget.chains * plan.budget.draws
    };
    let (n, h, t) = (
        law.size() as u64,
        law.states() as u64,
        law.scenarios() as u64,
    );
    let extra = draws as u64 * n * (8 * h * t + 16) +
        n * t * h * h +
        4 * h * width as u64;
    let space = 65536 + 64 * n + 128 * h * width as u64;
    let mut budget = plan.budget;
    budget.work = budget.work.checked_sub(extra).ok_or(SolveError::Budget)?;
    budget.bytes =
        budget.bytes.checked_sub(space).ok_or(SolveError::Budget)?;
    let run = infer(
        &law,
        &Request {
            method,
            budget,
            selection: plan.selection,
            queries: plan.queries,
            guides: plan.guides,
        },
        &live,
    )?;
    let evidence = (method == Method::Exact)
        .then(|| log_evidence(&law, plan.selection, &run))
        .transpose()?;
    let logs = history_probabilities(&law, &run, a.row, &live)?;
    let multiple = tails(&logs, sets.iter().map(|(x, _)| x.len() > 1))?;
    let changed = tails(&logs, sets.iter().map(|(x, y)| x != y))?;
    let disagrees = report
        .as_ref()
        .map(|observed| {
            tails(&logs, sets.iter().map(|(x, _)| *x != observed.as_slice()))
        })
        .transpose()?;
    let membership = (0..width)
        .map(|k| {
            tails(&logs, sets.iter().map(|(x, _)| x.binary_search(&k).is_ok()))
        })
        .collect::<Fallible<_>>()?;
    let observational_tie = equivalent(&law, &sets, &live)?;
    check(&live)?;
    Ok(Analysis {
        method,
        run,
        diagnostic_work: extra,
        diagnostic_bytes: space,
        evidence,
        law,
        posterior: Posterior {
            log_states: logs,
            membership,
            multiple,
            changed,
            disagrees,
            observational_tie,
        },
    })
}
